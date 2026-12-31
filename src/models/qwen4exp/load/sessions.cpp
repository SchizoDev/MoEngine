#include "moengine/core/gpu_mem_info.hpp"
#include "moengine/core/device_copy.hpp"
#include "moengine/models/qwen4exp/shared_names.hpp"
#include "moengine/core/elastic_kv.hpp"
#include "moengine/program/vram_budget.hpp"
#include "context.hpp"
#include "moengine/core/quant_types.hpp"

namespace moengine::models::qwen4exp::generate {

namespace {
// Creates the stage device's context before the host arena registers pinned memory; spin scheduling and mapped host
// memory must be set before the context exists.
bool stage_preflight(int device, std::string& err) {
    const auto fail = [&](const char* what, cudaError_t e) {
        err = "CUDA" + std::to_string(device) + ": " + what + ": " + cudaGetErrorString(e);
        return false;
    };
    int count = 0;
    if (const cudaError_t e = cudaGetDeviceCount(&count); e != cudaSuccess) return fail("cudaGetDeviceCount", e);
    if (device < 1 || device >= count) {
        err = "CUDA" + std::to_string(device) + ": CUDA device is not visible";
        return false;
    }
    cudaInitDevice(device, cudaDeviceScheduleSpin | cudaDeviceMapHost, 0);
    cudaGetLastError();
    int previous = -1;
    if (const cudaError_t e = cudaGetDevice(&previous); e != cudaSuccess) return fail("cudaGetDevice", e);
    if (const cudaError_t e = cudaSetDevice(device); e != cudaSuccess) return fail("cudaSetDevice", e);
    size_t free_bytes = 0, total_bytes = 0;
    const cudaError_t e = moengine::core::gpu_mem_info(&free_bytes, &total_bytes);
    cudaSetDevice(previous);
    return e == cudaSuccess ? true : fail("preflight free memory", e);
}
} // namespace

int sessions(Context& context) {
    auto& o = *context.o;
    auto& srcs = *context.srcs;
    auto& model_file = *context.model_file;
    auto& pack_files = *context.pack_files;
    auto& split_at = *context.split_at;
    auto& split_devs = *context.split_devs;
    auto& split_same = *context.split_same;
    auto& multi_gpu = *context.multi_gpu;
    auto& pipe_want = *context.pipe_want;
    auto& err = *context.err;
    auto& g = *context.g;
    auto& K = *context.K;
    auto& skip = *context.skip;
    auto& profile = *context.profile;
    auto& skip_base = *context.skip_base;
    auto& stage_trim = *context.stage_trim;
    auto& add_foreign = context.add_foreign;
    auto& pool_bytes = *context.pool_bytes;
    auto& wt = *context.wt;
    auto& mrope_host = *context.mrope_host;
    auto& ss = *context.ss;
    auto& sbuf = *context.sbuf;
    auto& main_cs = *context.main_cs;
    auto& ple_table = *context.ple_table;

    const auto budget_options = moengine::program::kv_budget_options(o);
    const bool budget_requested = moengine::program::kv_budget_constrained(budget_options);
    if (budget_requested && multi_gpu) {
        return fatal_start_error("qwen4exp: KV budget caps are not unified across a layer split; use one GPU or omit "
                                 "--gpu-memory-utilization/--kv-max-tokens/--kv-max-mib");
    }

    // ---- layer split across GPUs: each later stage's own copy of the dense weights, its session and (the last) the
    // head, made on its device before the host arena is mapped (as the drafter below, for the same reason)
    std::vector<std::unique_ptr<GpuStage>> stages;
    for (size_t i = 0; multi_gpu && i < split_devs.size(); ++i) {
        stages.push_back(std::make_unique<GpuStage>());
        GpuStage& st = *stages.back();
        st.dev = split_devs[i];
        if (!stage_preflight(st.dev, err)) return fatal_start_error(err);
        const moengine::core::OnDevice on(st.dev);
        std::set<std::string> skip_s = skip_base;
        uint64_t pool_s = pool_bytes;
        struct LayerRangeGuard {
            bool active = false;
            ~LayerRangeGuard() { if (active) moengine::core::NativeDense::set_layer_range(-1, -1); }
        } layer_range_guard;
        if (stage_trim) {
            const int64_t lb = split_at[i], le = i + 1 < split_at.size() ? split_at[i + 1] : g.n_layers;
            add_foreign(lb, le, skip_s);
            moengine::core::NativeDense::set_layer_range((int) lb, (int) le);
            layer_range_guard.active = true;
            if (!moengine::core::WeightTable::pool_bytes(pack_files, pool_s, err, &skip_s)) {
                return fatal_start_error(err);
            }
            moengine::log::info("moengine generate", "layer split: CUDA%d loads the dense weights of layers %lld-%lld only",
                         st.dev, (long long) lb, (long long) le - 1);
        } else {
            skip_s = skip;
        }
        void* arena_s = nullptr;
        if (cudaMalloc(&arena_s, pool_s) != cudaSuccess ||
            !st.wt.load(pack_files, arena_s, pool_s, err, skip_s.empty() ? nullptr : &skip_s, true, context.reads)) {
            if (arena_s != nullptr) cudaFree(arena_s);
            cudaGetLastError();
            size_t free_b = 0, total_b = 0;   // what that card had free
            moengine::core::gpu_mem_info(&free_b, &total_b);
            moengine::log::error("moengine generate", "layer split, CUDA%d weights: %s (%llu MiB needed, %llu MiB of %llu "
                                 "MiB free on that card)", st.dev,
                         err.empty() ? "the weight arena does not fit" : err.c_str(),
                         (unsigned long long) (pool_s >> 20), (unsigned long long) (free_b >> 20),
                         (unsigned long long) (total_b >> 20));
            return 1;
        }
        if (!st.dense.load(o.native_shards, st.wt, err, true, 0, -1, nullptr, 0, context.reads)) {
            moengine::log::error("moengine generate", "layer split, CUDA%d native dense projections: %s", st.dev,
                         err.c_str());
            return 1;
        }
        // THE SESSION AND THE HEAD WAIT FOR THE SPLIT SEARCH.  `session_bytes` prices a stage's session by its LAYER
        // RANGE (the carve), so the sessions are allocated after the search below has set `st.lb`/`st.le`; the last
        // stage's head follows.
        if (cudaStreamCreateWithFlags(&st.stream, cudaStreamNonBlocking) != cudaSuccess ||
            cudaStreamCreateWithFlags(&st.adapt_stream, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&st.adapt_ev, cudaEventDisableTiming) != cudaSuccess) {
            moengine::log::error("moengine generate", "layer split, CUDA%d: its streams failed", st.dev);
            return 1;
        }
        // a control vector (the speed projection): its tables on this device too - the stage's layers apply it here
        if (!moengine::kernels::cvec_replicate(err)) {
            moengine::log::error("moengine generate", "layer split, CUDA%d: %s", st.dev, err.c_str());
            return 1;
        }
        // --vision: this device's image-position table (the identity until a picture request), read by every rope
        // kernel its stage runs - set before any of its graphs is captured
        if (o.vision) {
            if (cudaMalloc(&st.mrope, mrope_host.size() * sizeof(int32_t)) != cudaSuccess ||
                moengine::core::device_copy(st.mrope, mrope_host.data(), mrope_host.size() * sizeof(int32_t), cudaMemcpyHostToDevice) !=
                    cudaSuccess) {
                moengine::log::error("moengine generate", "layer split, CUDA%d: the image position table failed", st.dev);
                return 1;
            }
            moengine::kernels::mrope_table_set(st.mrope);
        }
        // its own PCIe share of the missed experts (the same rule as CUDA0's above: its link is probed)
        st.pcie_frac = o.pcie_frac;
        {
            std::string bursts;
            const double bw = moengine::core::probe_h2d_gbps(&bursts);
            if (bw > 0.0 && !o.diag_fixed_experts) st.pcie_frac = pcie_frac_for_gbps(bw, 0.55);
            moengine::log::info("moengine generate", "layer split: CUDA%d PCIe probe %.1f GB/s (best of %s) -> pcie_frac "
                                 "%.2f", st.dev, bw, bursts.c_str(), st.pcie_frac);
        }
        size_t fb = 0, tb = 0;
        moengine::core::gpu_mem_info(&fb, &tb);
        moengine::log::info("moengine generate", "layer split: CUDA%d holds its weights; %.2f GiB free (its session "
                             "follows the split search)", st.dev, (double) fb / 1073741824.0);
    }
    GpuStage* const last_st = stages.empty() ? nullptr : stages.back().get();

    // the stage that runs a layer (0: CUDA0's)
    auto stage_of = [&](int64_t l) -> int {
        int st = 0;
        while (st < (int) split_at.size() && l >= split_at[(size_t) st]) ++st;
        return st;
    };
    std::vector<std::pair<int32_t, int32_t>> profile_all;   // a layer split: the whole ranking (`profile` keeps CUDA0's share)
    if (multi_gpu) {
        profile_all = profile;
        std::vector<std::pair<int32_t, int32_t>> mine;
        for (const auto& pr : profile) {
            const int st = stage_of(pr.first);
            (st == 0 ? mine : stages[(size_t) st - 1]->profile).push_back(pr);
        }
        profile.swap(mine);
        for (size_t i = 0; i < stages.size(); ++i) {
            stages[i]->lb = split_at[i];
            stages[i]->le = i + 1 < stages.size() ? split_at[i + 1] : g.n_layers;
        }
    }

    uint64_t solo_kv_bytes = 0;   // the solo session's state on CUDA0, reported once it is known to be a session of its own
    // ---- THE ELASTIC KV.  A server on one GPU backs only the first core::kElasticKvBase cells of each session's K/V pools at
    // start; the rest of their VRAM goes to the expert cache as its tail, and a request that needs more cells takes
    // them back from that tail (kv_fit below), so a short request decodes with the larger cache.  Not with KV
    // streaming (its pools are a fixed set of VRAM pages) nor with --vram-elastic (that resizes the same tail).
    // With slots a session's base is smaller: the slots' sessions are many, and an idle or short one would hold its
    // whole base out of the expert cache.
    const int64_t kv_base = o.batch > 0 ? moengine::core::kElasticKvBaseBatch : moengine::core::kElasticKvBase;
    // (a dense model has no expert cache to give the unbacked cells' VRAM to: its K/V is backed whole)
    const int64_t kv_floor = o.serve && !multi_gpu && !g.dense() && o.kv_resident == 0 && !o.vram_elastic &&
                             o.max_context > kv_base ? kv_base : 0;
    // Early geometry-only KV budget preflight BEFORE the first context-sized allocation (`sbuf` or batch slots).
    // Preserves the exact session geometry while refusing impossible budgets without wasting VRAM allocations.
    if (budget_requested && !multi_gpu) {
        const bool batch_enabled = o.batch > 0 && o.serve && !split_same;
        const int planned_slots = batch_enabled ? o.batch : 1;
        uint64_t full_kv_bytes = 0, fixed_kv_bytes = 0, initial_kv_bytes = 0;
        int64_t full_kv_tokens = 0, initial_kv_tokens = 0;
        for (int s = 0; s < planned_slots; ++s) {
            const bool is_solo = s == 0;
            const int64_t init_cells = kv_floor > 0 ? (is_solo ? std::min<int64_t>(kv_floor, o.max_context) : 0) : o.max_context;
            uint64_t slot_full = 0, slot_fixed = 0, slot_init = 0;
            for (int64_t j = 0; j < g.n_qsa_layers(); ++j) {
                const bool with_rope = is_solo && j == 0;
                slot_full = moengine::program::saturating_add_bytes(
                    slot_full, moengine::core::qsa_state_bytes(g, o.max_context, with_rope, 0, j));
                slot_fixed = moengine::program::saturating_add_bytes(
                    slot_fixed, moengine::core::qsa_state_bytes(g, 0, false, 0, j));
                if (init_cells > 0) {
                    slot_init = moengine::program::saturating_add_bytes(
                        slot_init, moengine::core::qsa_state_bytes(g, init_cells, with_rope, 0, j));
                }
            }
            full_kv_bytes = moengine::program::saturating_add_bytes(full_kv_bytes, slot_full);
            fixed_kv_bytes = moengine::program::saturating_add_bytes(fixed_kv_bytes, slot_fixed);
            initial_kv_bytes = moengine::program::saturating_add_bytes(initial_kv_bytes, slot_init);
            full_kv_tokens = o.max_context > INT64_MAX - full_kv_tokens ? INT64_MAX : full_kv_tokens + o.max_context;
            initial_kv_tokens = init_cells > INT64_MAX - initial_kv_tokens ? INT64_MAX : initial_kv_tokens + init_cells;
        }
        size_t free_b = 0, total_b = 0;
        moengine::core::gpu_mem_info(&free_b, &total_b);
        const uint64_t reserve = (uint64_t) std::max<int64_t>(0, o.vram_reserve_mib) << 20;
        const uint64_t room = free_b > reserve ? (uint64_t) free_b - reserve : 0;
        auto preflight_in = moengine::program::kv_budget_input(budget_options);
        preflight_in.total_vram_bytes = total_b;
        preflight_in.non_kv_used_bytes = moengine::program::post_session_non_kv_used_bytes(total_b, free_b, 0, reserve);
        const uint64_t variable_kv_bytes = full_kv_bytes > fixed_kv_bytes ? full_kv_bytes - fixed_kv_bytes : 0;
        preflight_in.bytes_per_token = full_kv_tokens > 0 ? variable_kv_bytes / (uint64_t) full_kv_tokens : 0;
        preflight_in.fixed_bytes = fixed_kv_bytes;
        preflight_in.free_room_bytes = room;
        preflight_in.free_room_given = true;
        const auto preflight = moengine::program::resolve_kv_pool_budget(preflight_in);
        if (!preflight.valid) {
            return fatal_start_error(std::string("qwen4exp: invalid KV budget: ") +
                                     (preflight.error ? preflight.error : "unknown resolver error"));
        }
        const uint64_t required_bytes = kv_floor > 0 ? initial_kv_bytes : full_kv_bytes;
        const int64_t required_tokens = kv_floor > 0 ? initial_kv_tokens : full_kv_tokens;
        const auto fit_res = moengine::program::check_kv_budget_fit(budget_options, preflight, required_bytes, required_tokens);
        if (!fit_res.ok) {
            return fatal_start_error("qwen4exp: the configured KV budget (" +
                                     std::string(preflight.binding_constraint) + ") rejects startup before session allocation: needs " +
                                     std::to_string(required_bytes) + " bytes and " + std::to_string(required_tokens) +
                                     " tokens (byte limit " + std::to_string(preflight.byte_limit_bytes) +
                                     ", token cap " + (moengine::program::kv_token_cap_given(budget_options) ? std::to_string(o.kv_max_tokens) : "auto") +
                                     "); use elastic KV or raise the cap");
        }
    }
    moengine::core::qsa_set_kv_elastic(kv_floor);
    struct KvElasticGuard {
        bool active = true;
        void reset() { if (active) { moengine::core::qsa_set_kv_elastic(0); active = false; } }
        ~KvElasticGuard() { reset(); }
    } kv_elastic_guard;
    // ---- CUDA0's session, and the stages' sessions: sized to each device's own layer range (the carve).  A
    // stage that runs [lb, le) carves only those layers' GDN rows and QSA pools - before the carve every stage
    // held all 48 layers' state whatever layers it ran, which is the same disease the chunked-QSA-prefill PR
    // fixed in llama.cpp: allocation sized by the whole model instead of the device's own work.
    {
        const moengine::core::OnDevice on0(0);
        const int64_t hi0 = multi_gpu ? split_at[0] : -1;
        if (cudaMalloc(&sbuf, moengine::core::session_bytes(g, o.max_context, K, 0, hi0)) != cudaSuccess) {
            moengine::log::error("moengine generate", "session state allocation failed");
            return 1;
        }
        solo_kv_bytes = moengine::core::session_bytes(g, o.max_context, K, 0, hi0);
        if (moengine::core::session_init(g, o.max_context, K, sbuf, ss, 0, hi0) == 0) {
            moengine::log::error("moengine generate", "session_init failed");
            return 1;
        }
        if (g.n_qsa_layers() > 0 && ss.qsa_states[ss.qsa_primary()].kv_mode == 1)
            moengine::log::info("moengine generate", "KV streaming: %lld of %lld cells per QSA layer in VRAM, the K/V in "
                                 "%.2f GiB of pinned RAM",
                         (long long) (ss.qsa_states[ss.qsa_primary()].n_slots * 4),
                         (long long) o.max_context, (double) moengine::core::qsa_kv_host_bytes() / 1073741824.0);
        // the PLE block above built everything but the history, which session_init has just carved
        ss.ple.hist = ss.ple_hist;
        // generate mode starts from an empty sequence, and nothing else zeroes this state before the prompt path or
        // the verifier reads it (--serve zeroes it per request when nothing is reused)
        moengine::core::session_zero(ss, g, nullptr, main_cs);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            moengine::log::error("moengine generate", "zeroing the session state failed");
            return 1;
        }
        if (wt.find("blk.1.ple_key.weight") != nullptr) {
            if (!ss.ple.ready()) {
                moengine::log::error("moengine generate", "the PLE run is not ready after construction");
                return 1;
            }
            moengine::log::info("moengine generate", "PLE on, table %llu rows of %s",
                         (unsigned long long) ple_table.rows(), o.model.c_str());
        }
    }
    for (size_t i = 0; i < stages.size(); ++i) {
        GpuStage& st = *stages[i];
        const moengine::core::OnDevice on(st.dev);
        void* sbuf_s = nullptr;
        if (cudaMalloc(&sbuf_s, moengine::core::session_bytes(g, o.max_context, K, st.lb, st.le)) != cudaSuccess ||
            moengine::core::session_init(g, o.max_context, K, sbuf_s, st.ss, st.lb, st.le) == 0) {
            if (sbuf_s != nullptr) cudaFree(sbuf_s);
            moengine::log::error("moengine generate", "layer split, CUDA%d: the session state failed", st.dev);
            return 1;
        }
        moengine::core::LoadProgress::kv(moengine::core::LoadProgress::cuda(st.dev),
                                       moengine::core::session_bytes(g, o.max_context, K, st.lb, st.le), o.max_context);
        const bool last = i + 1 == stages.size();
        const moengine::core::WeightRef* wo_s = st.wt.find("output.weight");
        if (wo_s == nullptr ||
            (last && !st.head.load(o.native_shards, g.n_embd, wo_s->ne1, *context.reads, err))) {
            moengine::log::error("moengine generate", "layer split, CUDA%d head: %s%s", st.dev,
                         wo_s == nullptr ? "output.weight is missing" : err.c_str(),
                         wo_s == nullptr ? "" : vram_free_note().c_str());
            return 1;
        }
        if (last)
            context.after->push_back([&st](std::string& e) {
                const moengine::core::OnDevice on(st.dev);
                return st.head.finish(e);
            });
        size_t fb = 0, tb = 0;
        moengine::core::gpu_mem_info(&fb, &tb);
        moengine::log::info("moengine generate", "layer split: CUDA%d holds its weights, session [%lld, %lld)%s; "
                             "%.2f GiB free", st.dev, (long long) st.lb, (long long) st.le,
                     last ? " and the head" : "", (double) fb / 1073741824.0);
    }

    // the slots: every stage carves o.batch more sessions like its own (same layer range and context), one per
    // slot of the batch windows.  Before the expert cache is sized, so `--expert-cache auto` leaves them room.
    // Recommend, never force: a setup the engine cannot batch is said and batching left off - the
    // engine still starts and serves one request at a time.
    std::vector<std::vector<SlotSession>> bslot_ss;
    std::vector<int64_t> slot_cap;   // each batch slot's context (cells)
    uint64_t slot_kv_cuda0 = 0;      // the batch slots' sessions on CUDA0 beyond the solo one: VRAM the expert cache does not get
    bool slot0_is_solo = false;      // slot 0 is the solo session (no separate solo state)
    if (o.batch != 0) {
        // one slot of a KV format batch windows cannot read is no slot: requests run one at a time, as with one slot
        const char* off = !o.serve ? "it needs --serve" : o.batch < 1 ? "it needs 1 or more slots"
                        : split_same ? "it needs each stage of a layer split on its own GPU" : nullptr;
        if (off != nullptr) {
            moengine::log::warn("moengine generate", "%d slots are off: %s", o.batch, off);
            o.batch = 0;
        }
    }
    if (o.batch > 0) {
        bslot_ss.resize(1 + stages.size());
        slot_cap.assign((size_t) o.batch, o.max_context);
        slot0_is_solo = stages.empty();   // one GPU: the solo session's state is slot 0's
        int fit = o.batch;   // the slots every stage could carve
        for (size_t k = 0; k < bslot_ss.size(); ++k) {
            const int dev = k == 0 ? 0 : stages[k - 1]->dev;
            const int64_t lo = k == 0 ? 0 : stages[k - 1]->lb;
            const int64_t hi = k == 0 ? (multi_gpu ? split_at[0] : -1) : stages[k - 1]->le;
            const moengine::core::OnDevice on_k(dev);
            uint64_t total = 0;
            for (int b = 0; b < fit; ++b) {
                // a slot past the first keeps only the state a sequence has (the scratch a window runs on is the verifier's)
                const uint64_t bytes = k == 0 && b == 0 && slot0_is_solo
                                           ? moengine::core::session_bytes(g, slot_cap[(size_t) b], K, lo, hi)
                                           : moengine::core::slot_state_bytes(g, slot_cap[(size_t) b], lo, hi);
                if (k == 0 && b == 0 && slot0_is_solo) {
                    bslot_ss[0].push_back(SlotSession(&ss, SlotDelete{false}));
                    moengine::log::info("moengine generate", "slots: slot 0 on CUDA%d is the solo session (%.2f GiB)", dev,
                                 (double) bytes / 1073741824.0);
                    continue;
                }
                SlotSession u(new moengine::core::SessionState(), SlotDelete{true, dev, nullptr});
                void* buf = nullptr;
                // with the elastic KV a slot past the first costs nothing until it holds a position: its state and its
                // first cells are ranges the first kv_back maps (and the last kv_trim gives back)
                moengine::core::KvArena* lazy = nullptr;
                if (kv_floor > 0) {
                    lazy = new moengine::core::KvArena();
                    std::string ae;
                    if (!lazy->open({bytes}, 1, slot_cap[(size_t) b], ae)) { delete lazy; lazy = nullptr; }
                    else buf = lazy->array(0);
                }
                moengine::core::qsa_set_kv_lazy(lazy != nullptr);
                if ((lazy == nullptr && cudaMalloc(&buf, bytes) != cudaSuccess) ||
                    moengine::core::slot_state_init(g, slot_cap[(size_t) b], K, buf, *u, k == 0 ? ss : stages[k - 1]->ss, lo, hi) == 0) {
                    cudaGetLastError();
                    moengine::core::qsa_set_kv_lazy(false);
                    if (lazy != nullptr) delete lazy;
                    else if (buf != nullptr) cudaFree(buf);
                    size_t fb = 0, tb = 0;
                    moengine::core::gpu_mem_info(&fb, &tb);
                    if (budget_requested || o.max_running_given) {
                        return fatal_start_error("qwen4exp: requested " + std::to_string(o.batch) + " slots, but slot " +
                                                 std::to_string(b) + " does not fit on CUDA" + std::to_string(dev) +
                                                 " (" + std::to_string(bytes >> 20) + " MiB needed, " +
                                                 std::to_string(fb >> 20) + " MiB free)");
                    }
                    moengine::log::warn("moengine generate", "%d slots: slot %d's session does not fit on CUDA%d "
                                         "(%.2f GiB, %.2f GiB free); %d slot%s", o.batch, b, dev,
                                 (double) bytes / 1073741824.0, (double) fb / 1073741824.0, b, b == 1 ? "" : "s");
                    fit = b;
                    break;
                }
                moengine::core::qsa_set_kv_lazy(false);
                if (lazy != nullptr) {
                    u.get_deleter().arena = lazy;
                    u->kv_extra.push_back(lazy);
                    u->ple_prev[0] = u->ple_prev[1] = u->ple_token = -1;
                } else {
                    u.get_deleter().buf = buf;
                    moengine::core::slot_state_zero(*u, g, nullptr);
                }
                bslot_ss[k].push_back(std::move(u));
                total += bytes;
                moengine::log::info("moengine generate", "slots: slot %d on CUDA%d holds %lld tokens (%.2f GiB)", b, dev,
                             (long long) slot_cap[(size_t) b], (double) bytes / 1073741824.0);
            }
            cudaDeviceSynchronize();
            size_t fb = 0, tb = 0;
            moengine::core::gpu_mem_info(&fb, &tb);
            moengine::log::info("moengine generate", "slots: %d slot sessions on CUDA%d (%.2f GiB in all); %.2f GiB free",
                         (int) bslot_ss[k].size(), dev, (double) total / 1073741824.0, (double) fb / 1073741824.0);
        }
        for (auto& v : bslot_ss) if ((int) v.size() > fit) v.resize((size_t) fit);   // the same count on every stage
        if (fit < 1) {
            moengine::log::warn("moengine generate", "slots are off: no slot session fits (a smaller "
                                 "--max-context, or KV streaming, --kv-resident, makes them smaller)");
            bslot_ss.clear();
            slot_cap.clear();
            o.batch = 0;
            slot0_is_solo = false;
        } else {
            o.batch = fit;
            for (size_t k = 0; k < bslot_ss.size(); ++k)   // every slot session allocated, solo state included
                for (int b = 0; b < o.batch; ++b)
                {
                    const uint64_t full = moengine::core::slot_state_bytes(g, slot_cap[(size_t) b], k == 0 ? 0 : stages[k - 1]->lb,
                                                                        k == 0 ? (multi_gpu ? split_at[0] : -1) : stages[k - 1]->le);
                    const moengine::core::SessionState& u = *bslot_ss[k][(size_t) b];
                    // a lazy idle slot backs 0 bytes of state until its first kv_back
                    const uint64_t state_now = bslot_ss[k][(size_t) b].get_deleter().arena != nullptr ? 0 : full;
                    moengine::core::LoadProgress::kv(
                        moengine::core::LoadProgress::cuda(k == 0 ? 0 : stages[k - 1]->dev),
                        state_now + moengine::core::session_kv_mapped_bytes(u), slot_cap[(size_t) b], "slot",
                        state_now + moengine::core::session_kv_bytes_for(u, u.max_cells));
                }
            slot_cap.resize((size_t) fit);
            // the sessions' VRAM is the expert cache's: say what it costs (the slots carved on CUDA0 may be fewer than
            // were first carved when a later stage ran out)
            uint64_t kept = 0;
            for (int b = slot0_is_solo ? 1 : 0; b < o.batch; ++b)
                kept += moengine::core::slot_state_bytes(g, slot_cap[(size_t) b], 0, multi_gpu ? split_at[0] : -1);
            slot_kv_cuda0 = kept;
            const uint64_t per_slot = moengine::core::slot_state_bytes(g, slot_cap[0], 0, multi_gpu ? split_at[0] : -1);
            moengine::log::info("moengine generate", "%d slots: %.2f GiB of KV cache and state per slot (%lld tokens), "
                                 "%.2f GiB in all; the slots beyond the solo one take %.2f GiB of VRAM on CUDA0 that "
                                 "the expert cache would otherwise hold", o.batch, (double) per_slot / 1073741824.0,
                         (long long) slot_cap[0], (double) (per_slot * (uint64_t) o.batch) / 1073741824.0,
                         (double) kept / 1073741824.0);
        }
    }

    // the drafter's K/V is elastic like the sessions' (MtpDrafter::load keeps it whole with a K/V per batch slot)
    moengine::core::qsa_set_kv_elastic(kv_floor);
    if (!slot0_is_solo)
        moengine::core::LoadProgress::kv(moengine::core::LoadProgress::cuda(0),
                                       solo_kv_bytes + moengine::core::session_kv_mapped_bytes(ss), o.max_context, "",
                                       solo_kv_bytes + moengine::core::session_kv_bytes_for(ss, ss.max_cells));
    // Secure MTP's CUDA0 allocations before the large host arena is registered with both CUDA contexts: the driver can
    // refuse the draft weights after mapping tens of GiB of host pages.
    moengine::core::MtpDrafter mtp;
    if (!o.mtp.empty()) {
        if (o.spec < 2) o.mtp.clear();
        if (!o.mtp.empty()) mtp.set_prompt_len((int64_t) o.tokens.size());
        if (o.batch > 0) mtp.set_stores(o.batch, slot_cap, kv_floor > 0);   // a draft K/V per batch slot, backed with the slot's cells
        // the draft layer is the canonical model's MTP head (all its experts) even when the target is pruned: the model's
        // widths with the drafter's own expert count; `static` because MtpDrafter keeps a reference
        static moengine::core::ModelGeometry draft_geometry;
        draft_geometry = moengine::core::MtpDrafter::draft_geometry(moengine::core::MtpFiles::from(srcs), g);
        // with a layer split across GPUs the drafter stays on CUDA0 (the fastest card) and reads the last stage's
        // residual rows through a relay
        if (!o.mtp.empty() && !mtp.load(moengine::core::MtpFiles::from(srcs), draft_geometry, ss, pipe_want ? moengine::core::kMtpChainMax : o.spec, *context.reads, err, o.mtp_window)) { moengine::log::error("moengine generate", "%s%s", err.c_str(), vram_free_note().c_str()); return 1; }
        mtp.set_ple_session(&ss);
        // a slot's draft K/V ring is backed and given back with its cells (the solo session's, with its floor)
        if (o.batch > 0 && kv_floor > 0 && mtp.main_store() > 0) {
            for (int b = 0; b < o.batch; ++b)
                if (moengine::core::KvArena* a = mtp.store_arena(b)) bslot_ss[0][(size_t) b]->kv_extra.push_back(a);
            if (moengine::core::KvArena* a = mtp.store_arena(mtp.main_store())) {
                ss.kv_extra.push_back(a);
                if (!a->map(std::min<int64_t>(kv_floor, ss.max_cells), err)) { moengine::log::error("moengine generate", "%s", err.c_str()); return 1; }
            }
        }
    }
    // the block drafter (the pack's dflash2 section) in place of the MTP: one ring set per slot
    moengine::core::Dflash2Drafter dflash2;
    if (!o.dflash2.empty() && o.spec >= 2 &&
        !dflash2.load(srcs.dflash2, model_file.meta(), g, std::max(o.batch, 1),
                      moengine::core::dflash2_weights_of(o.dflash2_weights), err)) {
        moengine::log::error("moengine generate", "%s%s", err.c_str(), vram_free_note().c_str());
        return 1;
    }
    const bool df_on = dflash2.on();
    kv_elastic_guard.reset();   // every later state: whole
    const bool mtp_on = !o.mtp.empty();
    const moengine::core::QsaState* const mtp_kv = mtp_on ? &mtp.kv_state() : nullptr;   // the draft layer's K/V, if any
    // THE HEAD BEFORE THE CACHE, AND BEFORE THE ARENA.  The expert cache takes what is free minus the reserve, so
    // everything allocated after it comes out of the reserve.  Loaded first, the cache is sized around the native
    // head, and the head is not refused after the expert arena has registered tens of GiB of host pages, like the
    // drafter above.
    const moengine::core::WeightRef* wo = wt.find("output.weight");
    if (wo == nullptr) { moengine::log::error("moengine generate", "output.weight is missing"); return 1; }
    const int64_t n_vocab = wo->ne1;
    // --grammar on: the token texts the grammar walks, read from the pack's tokenizer files
    std::optional<moengine::program::grammar::PackVocab> grammar_vocab;
    if (o.serve && o.grammar) {
        std::vector<uint8_t> vj, tj;
        std::string gerr;
        moengine::program::grammar::PackVocab pv;
        if (!moengine::core::read_range(model_file.range("tokenizer/vocab.json"), vj, gerr) ||
            !moengine::core::read_range(model_file.range("tokenizer/token_type.json"), tj, gerr))
            return fatal_start_error("--grammar on: the pack has no tokenizer files: " + gerr);
        std::vector<int32_t> ends;
        for (int64_t e : o.eos_ids) ends.push_back((int32_t) e);
        if (!moengine::program::grammar::vocab_from_pack(std::string_view((const char*) vj.data(), vj.size()),
                                                       std::string_view((const char*) tj.data(), tj.size()),
                                                       (size_t) n_vocab, ends, pv, gerr))
            return fatal_start_error("--grammar on: " + gerr);
        grammar_vocab = std::move(pv);
    }
    moengine::core::NativeHead native_head;
    moengine::core::NativeHead mtp_head;   // a layer split: the drafter's copy of the head on CUDA0
    if (multi_gpu && mtp_on) {
        if (!mtp_head.load(o.native_shards, g.n_embd, n_vocab, *context.reads, err)) {
            moengine::log::error("moengine generate", "%s%s", err.c_str(), vram_free_note().c_str());
            return 1;
        }
        context.after->push_back([&mtp_head](std::string& e) {
            const moengine::core::OnDevice on(0);
            return mtp_head.finish(e);
        });
    }
    if (!multi_gpu) {   // a layer split's head is on its last stage
        const auto head_t0 = std::chrono::steady_clock::now();
        if (!native_head.load(o.native_shards, g.n_embd, n_vocab, *context.reads, err)) {
            moengine::log::error("moengine generate", "%s%s", err.c_str(), vram_free_note().c_str());
            return 1;
        }
        if (native_head.loaded()) {
            context.after->push_back([&native_head](std::string& e) {
                const moengine::core::OnDevice on(0);
                return native_head.finish(e);
            });
            moengine::log::info("moengine generate", "native head: %s, %llu bytes, in %.1f s",
                         moengine::core::quant_type_name((uint32_t) native_head.type()),
                         (unsigned long long) native_head.weight_bytes(),
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - head_t0).count());
        } else {
            moengine::log::info("moengine generate", "head: resident BF16 output.weight in dense arena");
        }
    }
    std::vector<float> logits((size_t) n_vocab);
    float* d_logits = nullptr;
    if (cudaMalloc(&d_logits, (size_t) n_vocab * 4) != cudaSuccess) {
        (void) cudaGetLastError();
        moengine::log::error("moengine generate", "the logits buffer failed%s", vram_free_note().c_str());
        return 1;
    }


    context.stages = &stages;
    context.last_st = &last_st;
    context.stage_of = stage_of;
    context.profile_all = &profile_all;
    context.kv_floor = &kv_floor;
    context.bslot_ss = &bslot_ss;
    context.slot_cap = &slot_cap;
    context.slot_kv_cuda0 = &slot_kv_cuda0;
    context.slot0_is_solo = &slot0_is_solo;
    context.mtp = &mtp;
    context.mtp_on = &mtp_on;
    context.mtp_kv = &mtp_kv;
    context.n_vocab = &n_vocab;
    context.grammar_vocab = &grammar_vocab;
    context.native_head = &native_head;
    context.mtp_head = &mtp_head;
    context.dflash2 = &dflash2;
    context.df_on = &df_on;
    context.d_logits = &d_logits;
    return sources(context);
}

}
