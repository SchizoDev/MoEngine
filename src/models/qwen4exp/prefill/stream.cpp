#include "run.hpp"
#include "moengine/models/qwen4exp/prefill/prefill.hpp"
#include "moengine/models/qwen4exp/decode/mtp.hpp"
#include "moengine/core/progress.hpp"
#include "moengine/core/on_device.hpp"
#include "moengine/kernels/cpu/expert_layout.hpp"
#include "moengine/models/qwen4exp/geometry.hpp"
#include "moengine/models/qwen4exp/decode/native_head.hpp"
#include "moengine/core/peer_experts.hpp"
#include "moengine/log.hpp"
#include <algorithm>
#include <thread>
#include <utility>
#include <vector>

namespace moengine::prefill {
using namespace detail;

bool Prefill::Run::Chunk::publish_route(int64_t layer) {
    if (!route_snapshot.counts) return true;
    const size_t stride = (size_t) g.n_expert, offset = (size_t) layer * stride;
    if (cudaMemcpyAsync(route_snapshot.counts + offset, m.hist + offset, stride * sizeof(uint32_t),
                        cudaMemcpyDeviceToHost, cs) != cudaSuccess) {
        err = "prefill: could not read routing counts";
        return false;
    }
    if (cudaEventRecord(route_snapshot.ready[(size_t) layer], cs) != cudaSuccess) {
        cudaStreamSynchronize(cs);  // the copy still owns the host row until it finishes
        err = "prefill: could not record routing readiness";
        return false;
    }
    route_snapshot.recorded.store(layer, std::memory_order_release);
    return true;
}

bool Prefill::Run::Chunk::start_stream() {
    if (stream_all && first_stage && single_chunk && LB == 0 && LE == g.n_layers && !ppc && m.hist_on) {
        const size_t bytes = (size_t) g.n_layers * g.n_expert * sizeof(uint32_t);
        route_snapshot.stream = cs;
        uint32_t* counts = nullptr;
        if (cudaMallocHost((void**) &counts, bytes) == cudaSuccess) {
            route_snapshot.ready.resize((size_t) g.n_layers, nullptr);
            bool ready = true;
            for (cudaEvent_t& event : route_snapshot.ready) {
                if (cudaEventCreateWithFlags(&event, cudaEventDisableTiming) != cudaSuccess) {
                    ready = false;
                    break;
                }
            }
            // A missing hint leaves the original streaming path available.
            if (ready) route_snapshot.counts = counts;
            else cudaFreeHost(counts);
        }
    }
    if (stream_all) {
        seq_start.assign((size_t) g.n_layers + 1, 0);
        std::vector<Stager::Job> js;
        for (int64_t l = LB; l < LE; ++l) {
            seq_start[(size_t) l] = seq.size();
            for (int32_t e = 0; e < m.g->n_expert; ++e) {
                if (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0) continue;
                if (ppc && ppc->peer && ppc->peer->has(l, e)) continue;   // multi-GPU: computed on (or read from) the peer
                int job = -1;
                const uint8_t* b = nullptr;
                if (m.ring_peer && m.ring_peer->exclusive() && m.ring_peer->has(l, e)) {   // no host copy: from the peer
                    seq.push_back({(int32_t) l, e, nullptr, -1, m.ring_peer->slot_ptr(l, e)});
                    continue;
                }
                if (const uint8_t* rp = remote_blob(l, e)) {   // no pinned host copy: from the other card's cache
                    seq.push_back({(int32_t) l, e, nullptr, -1, rp});
                    continue;
                }
                {
                    b = m.src->blob(l, e);
                    if (!b) { err = "prefill: expert source has no blob"; return false; }
                    if (!m.src->pinned(l, e)) {
                        job = (int) js.size();
                        js.push_back(make_job(*m.src, l, e, b, (size_t) lay0.blob_bytes(l)));
                    }
                }
                seq.push_back({(int32_t) l, e, b, job, nullptr});
            }
        }
        for (int64_t l = LE; l <= g.n_layers; ++l) {
            seq_start[(size_t) l] = seq.size();
        }
        m.stager->start(std::move(js));
    }
    chunk_stager_done.st = stream_all ? m.stager.get() : nullptr;
    peer_async = remote_device >= 0 && m.peer_stage.setup(remote_device, (size_t) MAXBLOB());
    if (threaded_issue) {
        issuer = std::thread([this] {
            const core::OnDevice od(m.device);
            PinnedCopyDecision pinned_copy;
            bool probed_skip = false;
            size_t probed_at = 0;
            bool probed_value = false;
            for (size_t idx = 0; idx < seq.size();) {
                if (idx >= a_consumed.load(std::memory_order_acquire) + (size_t) m.ring) {
                    (void) cudaStreamQuery(m.copy);
                    while (idx >= a_consumed.load(std::memory_order_acquire) + (size_t) m.ring) {
                        if (a_stop.load(std::memory_order_acquire)) return;
                        std::this_thread::yield();
                    }
                }
                const StreamEntry& en = seq[idx];
                const int sl0 = (int) (idx % (size_t) m.ring);
                const auto th = Clock::now();
                bool skip;
                if (probed_skip && probed_at == idx) {
                    skip = probed_value;
                    probed_skip = false;
                } else {
                    probed_skip = false;
                    skip = pinned_copy.skip(en, route_snapshot.counts != nullptr, m.stage_live[sl0],
                        [&] { cudaEventSynchronize(m.used[m.used_of[sl0]]); },
                        [&] { return route_snapshot.recorded.load(std::memory_order_acquire); },
                        [&](int32_t layer) -> const uint32_t* {
                            if (cudaEventQuery(route_snapshot.ready[(size_t) layer]) != cudaSuccess) return nullptr;
                            return route_snapshot.counts + (size_t) layer * g.n_expert;
                        });
                }
                const size_t bytes = (size_t) lay0.blob_bytes(en.l);
                const size_t a = a_consumed.load(std::memory_order_acquire);
                const size_t window = a + (size_t) m.ring > idx ? a + (size_t) m.ring - idx : 0;
                const size_t avail = std::min(seq.size() - idx, window);
                CoalesceRun run{1, 0, 0};
                if (!skip && en.job < 0 && en.pdev == nullptr && en.blob != nullptr && avail > 1) {
                    run = pinned_run(seq, idx, (int64_t) bytes, sl0, m.ring, avail, m.stage_dev,
                        [&](size_t j) {
                            if (j == 0) return skip;
                            const int sj = sl0 + (int) j;
                            const StreamEntry& ej = seq[idx + j];
                            const bool s = pinned_copy.skip(ej, route_snapshot.counts != nullptr, m.stage_live[sj],
                                [&] { cudaEventSynchronize(m.used[m.used_of[sj]]); },
                                [&] { return route_snapshot.recorded.load(std::memory_order_acquire); },
                                [&](int32_t layer) -> const uint32_t* {
                                    if (cudaEventQuery(route_snapshot.ready[(size_t) layer]) != cudaSuccess) return nullptr;
                                    return route_snapshot.counts + (size_t) layer * g.n_expert;
                                });
                            probed_skip = true;
                            probed_at = idx + j;
                            probed_value = s;
                            return s;
                        });
                }
                const size_t n = run.n;
                if (n > 1) {
                    for (size_t j = 0; j < n; ++j) {
                        const int sj = sl0 + (int) j;
                        if (m.stage_live[sj]) cudaStreamWaitEvent(m.copy, m.used[m.used_of[sj]], 0);
                    }
                    cudaMemcpy2DAsync(m.stage_dev[sl0], (size_t) run.dst_pitch, en.blob, (size_t) run.src_pitch,
                                      bytes, n, cudaMemcpyHostToDevice, m.copy);
                    iss_dma += (int64_t) n;
                    for (size_t j = 0; j < n; ++j) {
                        const int sj = sl0 + (int) j;
                        cudaEventRecord(m.copied[sj], m.copy);
                        m.stage_live[sj] = true;
                    }
                    // Flush the copy stream periodically so queued copies and their events reach the compute stream.
                    if ((idx + n) / 16 > idx / 16 || idx + n == seq.size()) (void) cudaStreamQuery(m.copy);
                    iss_ms += ms_since(th);
                    iss_streamed += (int64_t) n;
                    idx += n;
                    a_issued.store(idx, std::memory_order_release);
                    continue;
                }
                if (m.stage_live[sl0]) cudaStreamWaitEvent(m.copy, m.used[m.used_of[sl0]], 0);
                if (!skip) {
                    if (en.pdev != nullptr) {
                        if (peer_async) m.peer_stage.copy(m.stage_dev[sl0], en.pdev, bytes, m.copy);
                        else cudaMemcpyPeerAsync(m.stage_dev[sl0], m.device, en.pdev, remote_device, bytes, m.copy);
                        ++iss_dma;
                    } else if (en.job < 0) {
                        cudaMemcpyAsync(m.stage_dev[sl0], en.blob, bytes, cudaMemcpyHostToDevice, m.copy);
                        ++iss_dma;
                    } else {
                        const uint8_t* hb = m.stager->wait(en.job);
                        cudaMemcpyAsync(m.stage_dev[sl0], hb, bytes, cudaMemcpyHostToDevice, m.copy);
                        m.stager->issued_one(en.job, m.copy);
                    }
                }
                // Preserve the ring dependency even when routing proves the copy is unnecessary.
                cudaEventRecord(m.copied[sl0], m.copy);
                // Flush the copy stream periodically so queued copies and their events reach the compute stream.
                if ((idx & 15) == 15 || idx + 1 == seq.size() || en.job >= 0) (void) cudaStreamQuery(m.copy);
                m.stage_live[sl0] = true;
                iss_ms += ms_since(th);
                if (!skip) ++iss_streamed;
                idx += 1;
                a_issued.store(idx, std::memory_order_release);
            }
        });
    }
    return true;
}

}  // namespace moengine::prefill
