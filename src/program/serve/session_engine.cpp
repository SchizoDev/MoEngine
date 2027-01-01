// src/program/serve/session_engine.cpp - the shared server over a model's ModelSession: one token per window.
#include "moengine/json.hpp"
#include "moengine/program/info_encoding.hpp"
#include "moengine/core/gpu_mem_info.hpp"
#include "session_engine.hpp"

#include "batch_plan.hpp"
#include "image_blocks.hpp"
#include "prompt_parts.hpp"
#include "prompt_window.hpp"
#include "decode_loop.hpp"
#include "moengine/core/checkpoint_transfer.hpp"
#include "moengine/core/diag.hpp"
#include "moengine/core/device.hpp"
#include "moengine/core/on_device.hpp"
#include "moengine/core/progress.hpp"
#include "moengine/core/residency_ladder.hpp"
#include "moengine/core/trace.hpp"
#include "moengine/model/batch_driver.hpp"
#include "moengine/program/admission_policy.hpp"
#include "moengine/program/conv_cache.hpp"
#include "moengine/program/ram_budget.hpp"
#include "moengine/program/probe_rates.hpp"
#include "moengine/protocol.hpp"
#include "moengine/spec/draft_policy.hpp"
#include "moengine/vision/ffmpeg_api.hpp"
#include "moengine/vision/video.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstring>
#include <iterator>
#include <limits>
#include <sstream>
#include <thread>

namespace moengine::program::serve {

namespace {

// The quant label of a model from its name: the last word, without the publisher's prefixes; "unknown" when
// empty or when that word is no format name (a quant label starts with a letter and carries a digit).
std::string pack_quant_label(const std::string& name) {
    size_t b = 0, e = name.size();
    while (b < e && std::isspace((unsigned char) name[b])) ++b;
    while (e > b && std::isspace((unsigned char) name[e - 1])) --e;
    const std::string t = name.substr(b, e - b);
    const size_t sp = t.rfind(' ');
    if (sp == std::string::npos) return "unknown";
    std::string q = t.substr(sp + 1);
    const auto strip = [&q](const char* pre) {
        const size_t n = std::strlen(pre);
        if (q.size() < n) return;
        for (size_t i = 0; i < n; ++i)
            if (std::tolower((unsigned char) q[i]) != std::tolower((unsigned char) pre[i])) return;
        q.erase(0, n);
    };
    for (size_t before = 0; q.size() != before;) {
        before = q.size();
        for (const char* pre : {"NVIDIA-", "UD-"}) strip(pre);
    }
    const bool digit = std::any_of(q.begin(), q.end(), [](char c) { return std::isdigit((unsigned char) c) != 0; });
    const auto all_digits = [](const std::string& s, size_t from, size_t to) {
        if (from >= to) return false;
        for (size_t i = from; i < to; ++i)
            if (std::isdigit((unsigned char) s[i]) == 0) return false;
        return true;
    };
    const bool active = q.size() >= 3 && (q.front() == 'A' || q.front() == 'a') && (q.back() == 'B' || q.back() == 'b') &&
                        all_digits(q, 1, q.size() - 1);
    size_t k = 0;
    while (k < q.size() && std::isdigit((unsigned char) q[k]) != 0) ++k;
    const bool bits = k > 0 && q.size() == k + 3 && (q.compare(k, 3, "bit") == 0 || q.compare(k, 3, "BIT") == 0 || q.compare(k, 3, "Bit") == 0);
    const bool letter = !q.empty() && std::isalpha((unsigned char) q.front()) != 0;
    return digit && !active && (letter || bits) ? q : "unknown";
}

class SessionRuntime;

using Block = ImageBlock;

class SessionRuntime final : public Runtime {
public:
    SessionRuntime(CommonOptions& options, const moengine::core::ModelFile& file, std::string& error, moengine::model::Started& started)
        : Runtime(options, file, error, started.model->desc().n_vocab, vocab_), model_(*started.model),
          sessions_(std::move(started.sessions)), reserve_mib_((long long) options.vram_reserve_mib),
          reserve_floor_mib_((long long) options.vram_reserve_mib) {}

    int init_before_input() override {
        if (const int code = load_steering_profiles()) return code;
        if (const int code = load_lora_adapters()) return code;
        if (sessions_.size() != (size_t) std::max(o.batch, 1)) {   // the start makes one per slot
            moengine::log::error("moengine serve", "the model has %zu sessions for %d slots", sessions_.size(), std::max(o.batch, 1));
            return 1;
        }
        // one policy for the solo windows and one for the batch windows, whose rounds cost differently
        const double off_card = session().off_card_expert_share();
        policy.emplace(session().max_window(), 0.03, true, off_card);
        bpolicy.emplace(session().max_window(), 0.03, true, off_card);
        if (lookup_on()) sfx.emplace(std::max(1, o.suffix_draft), 64, (size_t) o.max_context + 4096);
        if (o.batch > 0) {
            bs.resize((size_t) o.batch);
            slot_sampling.resize((size_t) o.batch);
        }
        // The prefix tree over what this engine reads: whole token blocks, and a recurrent checkpoint period that is the
        // model's own read chunk (a session resumes only where its read committed a state), snapped to whole blocks.  One
        // block a slot's cells: the tree indexes blocks, it never owns a session's cells (this engine's KV is one
        // arena of one branch of history per session).
        const int32_t boundary_period = session().running_bytes() > 0 ? 1024 : 16384;
        radix_geometry = moengine::core::RadixGeometry{kRadixBlockTokens, boundary_period}.normalized();
        radix.emplace(radix_geometry);
        const bool use_tmpfs = o.conversation_cache_tmpfs_mib > 0 && !o.conversation_cache_tmpfs_dir.empty();
        const bool use_disk = !use_tmpfs && o.conversation_cache_disk_mib > 0 && !o.conversation_cache_dir.empty();
        const uint64_t total_conv_bytes = (uint64_t) o.conversation_cache_mib << 20;
        unified_host_kv_budget_bytes_ = total_conv_bytes;
        const size_t block_kv_bytes = session().shareable_block_bytes(kRadixBlockTokens);
        const bool enable_paged_ram =
            session().supports_paged_ram_kv() && block_kv_bytes > 0 && total_conv_bytes > 0 && !use_tmpfs && !use_disk;
        if (enable_paged_ram) {
            const moengine::program::PagedCacheSplit split =
                moengine::program::compute_paged_cache_split(total_conv_bytes);
            const uint64_t meta_b = split.meta_bytes;
            const uint64_t pool_b = split.pool_bytes;
            conversations.emplace((size_t) meta_b, (size_t) o.conversation_cache_slots);
            if (pool_b >= block_kv_bytes) {
                moengine::core::RamKvPoolConfig pcfg{};
                pcfg.budget_bytes = pool_b;
                const uint64_t pinnable = moengine::platform::pinnable_memory();
                pcfg.pinned_cap_bytes = std::min<uint64_t>(pool_b, pinnable / 2);
                pcfg.page_bytes = block_kv_bytes;
                pcfg.slab_pages = 8;
                pcfg.host_pin = moengine::core::kCheckpointPin;
                ram_kv_pool = std::make_unique<moengine::core::RamKvPagePool>(pcfg);
                radix->set_boundary_budget(split.boundary_bytes);
                std::string lsig = model_.desc().arch + "|" + std::to_string(block_kv_bytes) + "|" +
                                   std::to_string(session().running_bytes()) + "|" + std::to_string(o.max_context);
                kv_layout_hash = moengine::core::conversation_store_hash(lsig.data(), lsig.size(), 0x51a7ull);
                moengine::log::info("moengine serve",
                                    "paged RAM KV pool enabled: page=%zu KiB slab=%zu pages pool_budget=%llu MiB "
                                    "meta_budget=%llu MiB pinned_cap=%llu MiB",
                                    ram_kv_pool->page_bytes() >> 10, ram_kv_pool->slab_pages(),
                                    (unsigned long long) (pool_b >> 20), (unsigned long long) (meta_b >> 20),
                                    (unsigned long long) (pcfg.pinned_cap_bytes >> 20));
            }
        } else {
            conversations.emplace((size_t) total_conv_bytes, (size_t) o.conversation_cache_slots);
        }
        const int64_t spill_mib = use_tmpfs ? o.conversation_cache_tmpfs_mib : o.conversation_cache_disk_mib;
        const std::string& spill_dir = use_tmpfs ? o.conversation_cache_tmpfs_dir : o.conversation_cache_dir;
        const char* const spill_kind = use_tmpfs ? "tmpfs" : "disk";
        if (use_tmpfs || use_disk) {
            const auto t0 = Clock::now();
            std::string text = "moengine conversation state " + model_.desc().arch + " vision_in_engine " + (o.vision_in_engine ? "1" : "0");
            if (const std::string rope = moengine::model::rope_flag_words(o.rope); !rope.empty()) text += " " + rope;
            const uint64_t identity = moengine::core::conversation_store_hash_file(
                o.model, moengine::core::conversation_store_hash(text.data(), text.size(), 1));
            std::string de;
            disk.set_row_cells(session().disk_row_cells());
            if (o.prompt_cache <= 0) {
                moengine::log::warn("moengine serve", "conversation cache on %s off: --prompt-cache 0", spill_kind);
            } else if (!disk.open(spill_dir, identity, (uint64_t) spill_mib << 20, de)) {
                moengine::log::warn("moengine serve", "conversation cache on %s off: %s", spill_kind, de.c_str());
            } else {
                conversations->set_spill(true);
                const auto st = disk.stats();
                moengine::log::info("moengine serve", "conversation cache on %s: %s, %zu conversations of this model "
                                  "(%.2f GiB), budget %lld MiB, indexed in %.0f ms", spill_kind, spill_dir.c_str(),
                                  st.files, (double) st.bytes / 1073741824.0, (long long) spill_mib,
                                  std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
            }
        }
        if (o.grammar) {   // the token texts the grammar walks, read from the pack's tokenizer files
            std::vector<uint8_t> vj, tj;
            std::string gerr;
            moengine::program::grammar::PackVocab pv;
            std::vector<int32_t> ends(o.eos_ids.begin(), o.eos_ids.end());
            if (!moengine::core::read_range(model_file.range("tokenizer/vocab.json"), vj, gerr) ||
                !moengine::core::read_range(model_file.range("tokenizer/token_type.json"), tj, gerr) ||
                !moengine::program::grammar::vocab_from_pack(std::string_view((const char*) vj.data(), vj.size()),
                                                           std::string_view((const char*) tj.data(), tj.size()),
                                                           (size_t) n_vocab, ends, pv, gerr)) {
                moengine::log::error("moengine serve", "--grammar on: %s", gerr.c_str());
                return 2;
            }
            vocab_ = std::move(pv);
        }
        return 0;
    }
    // the pack's quantization label and the PCI bus ids of the cards this engine computes on, primary first: what a
    // benchmark row records
    std::string identity_words() const {
        const moengine::core::Json* nm = model_file.meta().get("name");
        std::string ids;
        for (const moengine::model::GpuCards::Card& c : o.gpus.cards) {
            const int d = c.device;
            std::string bus;
            if (moengine::core::device_pci_bus_id(d, bus)) ids += (ids.empty() ? "" : ",") + bus;
        }
        std::string quant = pack_quant_label(nm != nullptr && nm->is_string() ? nm->s : std::string());
        if (quant == "unknown" && !o.community_quant.empty()) quant = o.community_quant;   // the model names it when the pack's name does not
        return "quant=" + quant + " gpus=" + ids + " ";
    }
    /// `--steering-profile NAME=PATH[:project|add]`: the profiles this start serves, read into the bank before any request
    /// names one.  A file that does not fit the model (another model's width or layer count, a truncated table) fails the
    /// start: a request that names it would otherwise be answered by the stock weights.
    int load_steering_profiles() {
        for (const std::string& entry : o.steering_profiles) {
            std::vector<moengine::core::SteeringProfileSpec> specs;
            std::string e;
            if (!moengine::core::parse_steering_profile_specs(entry, specs, e)) {
                moengine::log::error("moengine serve", "%s", e.c_str());
                return 1;
            }
            for (const moengine::core::SteeringProfileSpec& spec : specs) {
                moengine::core::SteeringVectorSet set;
                if (!moengine::core::load_steering_profile_file(spec.path, spec.name, spec.mode, (int32_t) model_.desc().n_layers,
                                                              (int32_t) model_.desc().n_embd, set, e)) {
                    moengine::log::error("moengine serve", "steering profile '%s': %s", spec.name.c_str(), e.c_str());
                    return 1;
                }
                const int32_t layers = set.n_layers, streams = set.n_streams, points = set.n_points, hidden = set.hidden_size;
                const size_t bytes = set.bf16_vram_bytes();
                const uint32_t mode = set.mode;
                std::string err;
                if (steering.register_set(std::move(set), err) < 0) {
                    moengine::log::error("moengine serve", "steering profile '%s': %s", spec.name.c_str(), err.c_str());
                    return 1;
                }
                moengine::log::info("moengine serve", "steering profile '%s' (%d): %s, %s, %d layers x %d streams x %d points x %d, %.1f KiB",
                                  spec.name.c_str(), steering.find_id(spec.name), spec.path.c_str(),
                                  (mode & moengine::core::kSteerAdditive) ? "add" : "project", layers, streams, points, hidden,
                                  (double) bytes / 1024.0);
            }
        }
        return 0;
    }
    /// `--lora-adapter NAME=DIR|FILE.moenglor`: the Multi-LoRA adapters this start serves, read into the LoraPool before any
    /// request names one.  A malformed adapter or one with out-of-scope targets fails the start rather than answering a
    /// request with the stock weights.
    int load_lora_adapters() {
        for (const std::string& entry : o.lora_adapters) {
            std::vector<moengine::core::LoraAdapterSpec> specs;
            std::string e;
            if (!moengine::core::parse_lora_adapter_specs(entry, specs, e)) {
                moengine::log::error("moengine serve", "%s", e.c_str());
                return 1;
            }
            for (const moengine::core::LoraAdapterSpec& spec : specs) {
                if (!moengine::core::lora_pool_load_file(spec.path, spec.name, loras, e)) {
                    moengine::log::error("moengine serve", "lora adapter '%s': %s", spec.name.c_str(), e.c_str());
                    return 1;
                }
                const int32_t id = loras.find_id(spec.name);
                const moengine::core::LoraAdapterMeta* meta = loras.meta(id);
                if (id < 0 || meta == nullptr) {
                    moengine::log::error("moengine serve", "lora adapter '%s' did not register", spec.name.c_str());
                    return 1;
                }
                moengine::log::info("moengine serve", "lora adapter '%s' (%d): %s, rank %d, alpha %.3g, %zu modules, %.1f MiB",
                                  spec.name.c_str(), id, spec.path.c_str(), meta->rank, (double) meta->alpha,
                                  meta->target_modules.size(), (double) meta->vram_bytes / 1048576.0);
            }
        }
        return 0;
    }
    int init_after_input() override {
        if (!reserve_checkpoints()) return 1;
        for (auto& s : sessions_)
            if (const moengine::model::Result r = s->prepare(); !r.ok()) {
                moengine::log::error("moengine serve", "%s", r.message.c_str());
                return 1;
            }
        start_guard();
        // Bind the unified host-KV ledger to live available RAM headroom above --ram-utilization reserve so
        // multi-model parking never over-commits at boot while solo runs unlock the full usable RAM envelope.
        if (!o.conversation_cache_mib_given && unified_host_kv_budget_bytes_ > 0) {
            const uint64_t avail_ram = moengine::platform::available_memory();
            const uint64_t os_reserve = moengine::platform::ram_reserve();
            const uint64_t live_headroom = avail_ram > os_reserve ? (avail_ram - os_reserve) : 0;
            if (live_headroom > 0) {
                const uint64_t cur_host = active_host_kv_bytes();
                const uint64_t bound = live_headroom <= UINT64_MAX - cur_host ? (live_headroom + cur_host) : UINT64_MAX;
                unified_host_kv_budget_bytes_ = std::min<uint64_t>(unified_host_kv_budget_bytes_, bound);
                rebalance_unified_ram_ledger();
            }
        } else if (unified_host_kv_budget_bytes_ > 0) {
            rebalance_unified_ram_ledger();
        }
        // whether the in-engine encoder reads video: FFmpeg found, for a model that reads the shared patches
        if (o.vision_in_engine && sessions_[0]->reads_patches()) std::printf("%s\n", moengine::vision::video_line().c_str());
        std::printf("INFO %s%s\n", (identity_words() + sessions_[0]->info_words()).c_str(),
                    sessions_[0]->prefill_yieldable() ? " prefill_yield_media=1" : "");
        ram_ledger_note();
        kv_ceiling_note();
        std::printf("READY %lld stop\n", (long long) o.max_context);
        std::fflush(stdout);
        return 0;
    }
    uint64_t active_host_kv_bytes() const override {
        uint64_t total = 0;
        for (const auto& s : sessions_) total += s->host_kv_bytes();
        return total;
    }
    void sync_host_kv_budget(uint64_t budget_bytes) override {
        if (!sessions_.empty()) sessions_[0]->set_host_kv_budget(budget_bytes);
    }
    void ram_ledger_note() {
        if (sessions_.empty()) return;
        const auto info = sessions_[0]->kv_admission_info();
        const uint64_t total_ram = moengine::platform::effective_total_memory();
        const uint64_t os_reserve = moengine::platform::ram_reserve();
        const uint64_t usable_ram = total_ram > os_reserve ? (total_ram - os_reserve) : 0;
        const uint64_t host_used = active_host_kv_bytes();
        const uint64_t host_budget = info.host_offload ? info.host_budget_bytes : unified_host_kv_budget_bytes_;
        const uint64_t swap_b = swap_preempt_bytes();
        const int64_t kv_free = info.vram_total_tokens > 0
            ? info.vram_free_tokens
            : (info.host_offload ? info.host_free_tokens : 0);
        const int64_t kv_total = info.vram_total_tokens > 0
            ? info.vram_total_tokens
            : (info.host_offload ? info.host_total_tokens : 0);
        std::printf("INFO ram_ledger_usable_mib=%llu host_kv_used_mib=%llu host_kv_budget_mib=%llu "
                    "swap_preempt_mib=%llu kv_free_tokens=%lld kv_total_tokens=%lld\n",
                    (unsigned long long) (usable_ram >> 20), (unsigned long long) (host_used >> 20),
                    (unsigned long long) (host_budget >> 20), (unsigned long long) (swap_b >> 20),
                    (long long) kv_free, (long long) kv_total);
        std::fflush(stdout);
    }
    void print_info() override {
        // continuous: the slots are state slots over a KV pool; every request runs in a slot, a lone one too (its window is
        // the solo window), so no request moves between the solo session and a slot
        const bool continuous = o.batch > 0 && !sessions_[0]->kv_pool_line().empty();
        const std::string slots = o.batch > 0 ? " batch_slots=" + std::to_string(o.batch) + " slot_cache=" +
                                                    std::to_string(o.prompt_cache > 0 ? 1 : 0) + " slot0_solo=1 solo_any_slot=1" +
                                                    (continuous ? " continuous=1" : "") + (slot_logit_bias() ? " slot_bias=1" : "")
                                              : std::string();
        std::printf("INFO logit_bias=%lld context=%lld spec=%d mtp_max=0 lookup=0%s engine=" MOENGINE_VERSION "\n",
                    (long long) n_vocab, (long long) o.max_context, o.spec, slots.c_str());
    }
    bool prompt_window_ready() {
        if (halted() || !batch_on()) return false;
        std::lock_guard<std::mutex> lk(in_mu);
        return prompt_window_queue(in_lines, bs);
    }
    /// The windows beside a prompt read go on whatever waits behind the read (the next request's command is taken once
    /// the read is done either way); the stops at the front of the queue apply first.
    bool beside_window_ready() {
        if (halted() || !batch_on()) return false;
        std::lock_guard<std::mutex> lk(in_mu);
        prompt_window_queue(in_lines, bs);
        return true;
    }
    bool next_batch_window() override;
    bool swap_out(int b);
    bool swap_in(int b);
    void sched_note();
    int sched_running_ = -1, sched_swapped_ = -1;
    int64_t preempted_total_ = 0;
    bool slot_ready(int b) override { return (size_t) b >= pool_ready_.size() || pool_ready_[(size_t) b]; }
    moengine::model::ModelSession& slot_session(int b) override { return *sessions_[(size_t) b]; }
    void probe_command(const std::string& line, std::string& e) override {
        moengine::program::ProbeEnv env;
        if (const moengine::model::Result r = session().probe_env(env); !r.ok()) { e = "PROBE: " + r.message; return; }
        if (line.rfind("PROBE set ", 0) == 0) {   // PROBE set workers=K: a live value for the next requests
            std::istringstream kvs(line.substr(10));
            for (std::string kv; kvs >> kv;) {
                const int v = kv.rfind("workers=", 0) == 0 ? std::atoi(kv.c_str() + 8) : -1;
                if (v >= 1) env.pool->set_active_workers(v);
                else if (const moengine::model::Result r = session().probe_command("PROBE set " + kv); !r.ok()) e = r.message;
            }
            if (e.empty()) std::printf("PROBE end workers=%d\n", env.pool->active_workers());
        } else if (line == "PROBE rates") {
            moengine::program::probe_rates(env, stdout, e);
        } else if (const moengine::model::Result r = session().probe_command(line); !r.ok()) {
            e = r.message;
        } else if (line == "PROBE adapt" || line.rfind("PROBE adapt ", 0) == 0) {
            // the experts sit as at READY again: a request after this reads its whole prompt, as after a load (the
            // slots are idle: the command is refused while any decodes)
            ckd_finish();
            live.clear();
            live_imgs.clear();
            live_ok = false;
            checks.clear();
            for (BSlot& sl : bs)
                if (!sl.active) sl.cached = false;
            (void) conversations->take_reuse(&session());
            while (conversations->size() > 0) (void) conversations->take(0);
        }
    }
    // VRAM <mib>: the session leaves that much free from now on; VRAM alone: the start's reserve.  One reply line.
    bool vram_command(const std::string& cmd, std::string& e, bool, std::string* reply) override {
        char* end = nullptr;
        const long long reserve = cmd.size() > 4 ? std::strtoll(cmd.c_str() + 4, &end, 10) : -1;
        if (cmd.size() > 4 && (end == cmd.c_str() + 4 || reserve < 0)) { e = "expected: VRAM [reserve_mib]"; return false; }
        if (reserve >= 0) {
            const int floor = vram_floor_mib();
            if (reserve < floor) {
                e = "VRAM reserve is below " + std::to_string(floor) + " MiB";
                return false;
            }
            if ((uint64_t) reserve > (UINT64_MAX >> 20)) {
                e = "VRAM reserve is too large";
                return false;
            }
        }
        int64_t slots = 0;
        if (const moengine::model::Result r = session().set_vram_reserve(reserve, slots); !r.ok()) {
            e = r.message;
            return false;
        }
        reserve_mib_ = reserve >= 0 ? (long long) reserve : (long long) o.vram_reserve_mib;
        ladder_.reset();   // the expert cache was resized: the ladder's classes are read again on its next command
        return memory_reply(reserve, slots, reply);
    }
    void sleep_command(bool down, std::string& e) override { sleep_command_ram(down, -1, e); }
    void sleep_command_ram(bool down, int64_t ram_keep_mib, std::string& e) override {
        std::string reply;
        int64_t slots = -1;
        if (const moengine::model::Result r = session().set_low_memory_ram(down, slots, ram_keep_mib); !r.ok()) {
            e = r.message;
            return;
        }
        ladder_.reset();   // the cache went whole: the residency ladder starts again after the wake
        memory_reply(-1, slots, &reply);
        std::fputs(reply.c_str(), stdout);
    }
    bool switch_transform_command(const std::string& payload_json, std::string& reply, std::string& e) override {
        moengine::Json root;
        std::string jerr;
        if (!moengine::parse_json(payload_json, root, jerr) || !root.is_object()) {
            e = "SWITCH_TRANSFORM: invalid JSON payload: " + jerr;
            return false;
        }
        std::vector<std::pair<std::string, std::string>> transforms;
        if (const auto* arr = root.get("transforms"); arr != nullptr) {
            if (!arr->is_array()) {
                e = "SWITCH_TRANSFORM: 'transforms' must be an array";
                return false;
            }
            for (const auto& item : arr->items) {
                if (!item.is_object()) continue;
                const auto* nm = item.get("name");
                if (!nm || !nm->is_string() || nm->s.empty()) continue;
                std::string cfg = "{}";
                if (const auto* cf = item.get("config"); cf != nullptr) {
                    if (cf->is_string()) cfg = cf->s;
                    else if (cf->is_object()) cfg = cf->dump();
                }
                transforms.emplace_back(nm->s, std::move(cfg));
            }
        }
        uint64_t new_hash = 0;
        if (const auto* h = root.get("transform_hash"); h != nullptr) {
            if (h->is_int()) new_hash = static_cast<uint64_t>(h->i64());
            else if (h->is_string() && !h->s.empty()) {
                new_hash = std::strtoull(h->s.c_str(), nullptr, 10);
            }
        }
        int new_spec = -1;
        if (const auto* sp = root.get("spec"); sp != nullptr && sp->is_int()) {
            new_spec = static_cast<int>(sp->i64());
        }

        moengine::model::TransformSwitchResult res;
        if (const moengine::model::Result r = model_.switch_transform(transforms, res); !r.ok()) {
            e = "SWITCH_TRANSFORM: " + r.message;
            return false;
        }

        if (res.kv_stride_changed) {
            if (conversations) conversations->clear();
            if (radix) radix.emplace(radix_geometry);
            for (auto& s : sessions_) {
                if (s) s->kv_trim(0);
            }
        }

        o.resolved_transforms = transforms;
        o.transform_hash = new_hash;
        o.effect_summary = res.effect_summary;
        o.lossy.clear();
        if (res.lossy && !transforms.empty()) {
            for (const auto& [tn, tc] : transforms) {
                (void) tc;
                o.lossy.push_back(decltype(o.lossy)::value_type{"--transform " + tn, res.effect_summary});
            }
        }
        if (new_spec >= 0) {
            const int max_w = std::max(1, session().max_window());
            o.spec = std::clamp(new_spec, 0, max_w);
            const double off_card = session().off_card_expert_share();
            const int win = o.spec > 0 ? std::min(o.spec, max_w) : max_w;
            policy.emplace(win, 0.03, true, off_card);
            bpolicy.emplace(win, 0.03, true, off_card);
        }

        const int64_t slots = res.expert_slots;
        const int64_t w_mib = res.gpu_weight_bytes >= 0 ? (res.gpu_weight_bytes >> 20) : -1;
        std::ostringstream oss;
        oss << "SWITCH_TRANSFORM ok=1"
            << " lossy=" << (res.lossy ? "1" : "0")
            << " transform_hash=" << static_cast<unsigned long long>(o.transform_hash)
            << " expert_slots=" << static_cast<long long>(slots)
            << " gpu_weight_mib=" << static_cast<long long>(w_mib)
            << " spec=" << o.spec;
        if (!res.effect_summary.empty()) {
            oss << " effect_summary=" << moengine::program::info_encode(res.effect_summary);
        }
        oss << "\n";
        reply = oss.str();
        return true;
    }
    // LEND_VRAM <mib>, RECLAIM_VRAM [mib], CACHE_INVENTORY, TRIM_CACHE <mib>: progressive shedding in 128 MiB granules
    // (moengine/core/residency_ladder.hpp).  One CACHE line per command.
    bool residency_command(const std::string& cmd, std::string& e, std::string* reply) override {
        enum class Verb { lend, reclaim, inventory, trim };
        Verb verb = Verb::inventory;
        const char* arg = nullptr;
        if (cmd.rfind("LEND_VRAM", 0) == 0) {
            verb = Verb::lend;
            arg = cmd.c_str() + 9;
        } else if (cmd.rfind("RECLAIM_VRAM", 0) == 0) {
            verb = Verb::reclaim;
            arg = cmd.c_str() + 12;
        } else if (cmd.rfind("CACHE_INVENTORY", 0) == 0) {
            arg = cmd.c_str() + 15;
        } else if (cmd.rfind("TRIM_CACHE", 0) == 0) {
            verb = Verb::trim;
            arg = cmd.c_str() + 10;
        } else {
            e = "expected: LEND_VRAM <mib>, RECLAIM_VRAM [mib], CACHE_INVENTORY or TRIM_CACHE <mib>";
            return false;
        }
        uint64_t mib = 0;
        bool has_mib = false;
        if (arg != nullptr) {
            while (*arg == ' ') ++arg;
            if (*arg != '\0') {
                char* end = nullptr;
                const long long v = std::strtoll(arg, &end, 10);
                if (end == arg || *end != '\0' || v < 0) { e = "expected a whole number of MiB"; return false; }
                if ((uint64_t) v > (UINT64_MAX >> 20)) { e = "the request is too large"; return false; }
                mib = (uint64_t) v;
                has_mib = true;
            }
        }
        if (verb != Verb::reclaim && verb != Verb::inventory && !has_mib) {
            e = "expected: LEND_VRAM <mib> / TRIM_CACHE <mib>";
            return false;
        }
        if (verb == Verb::inventory && has_mib) { e = "expected: CACHE_INVENTORY"; return false; }
        if (!ladder_) ladder_ = make_ladder();
        moengine::core::ResidencyMove move;
        switch (verb) {
            case Verb::lend: move = ladder_->lend(mib << 20); break;
            case Verb::reclaim: move = ladder_->reclaim(has_mib ? mib << 20 : UINT64_MAX); break;
            case Verb::trim: move = ladder_->trim_cache(mib << 20); break;
            case Verb::inventory: break;
        }
        // A model with no dense-weight slab (a mixture-of-experts model whose dense seam is not installed) stops at L1;
        // say once that the lend fell short rather than reporting room it did not free.  Models that report a dense slab
        // are wired through shed_dense/map_dense and reach L2/L3 without a warning.
        if (verb == Verb::lend && move.bytes() < move.requested && !lend_short_noted_ &&
            ladder_->regions().weights == 0) {
            lend_short_noted_ = true;
            moengine::log::warn("moengine serve", "LEND_VRAM gave back %llu of %llu MiB: this model has no dense weight slab "
                              "(L1 expert tier only)",
                              (unsigned long long) (move.bytes() >> 20), (unsigned long long) (move.requested >> 20));
        }
        if (reply != nullptr) *reply = residency_line(move);
        return true;
    }
    void between_requests(const std::string&) override {}
    Flow run_request() override;
    void enc_command(const std::string& cmd) override;
    // The conversations the engine holds go to the disk tier when no stored copy reaches them: the RAM tier's at exit,
    // the solo session's and every idle slot's.
    int64_t disk_min_tokens() const override { return sessions_[0]->disk_min_tokens(); }
    size_t spill_to_disk(bool at_exit, size_t limit) override {
        ckd_finish();   // a turn checkpoint's state may still be on its way to the host
        size_t written = 0;
        if (at_exit)
            while (conversations->size() > 0) {
                moengine::core::SavedConversation s = conversations->take(conversations->size() - 1);
                if (!disk_has(s.live.ids, s.live.imgs, s.checkpoints, s.model_state) && disk.put(std::move(s), kDiskQueueCap)) ++written;
            }
        const uint64_t floor = std::max<uint64_t>((uint64_t) o.conversation_cache_min_free_mib << 20, disk_floor);
        const auto spill = [&](const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs, const std::vector<ConvCheckpoint>& cks, const moengine::core::ConversationStateKey& state) {
            if (at_exit) disk.flush();   // one image in RAM at a time
            const int64_t positions = (int64_t) ids.size();
            if (!disk.fits(session().running_bytes() + session().cells_bytes(positions))) return;   // no copy the writer drops
            const uint64_t snapshot = session().running_bytes() + session().cells_bytes(positions);
            if (!admit_parking(snapshot, floor, "disk write", ids.size(), snapshot)) return;
            moengine::core::SavedConversation image;
            std::string se;
            if (!capture(image, ids, imgs, cks, state, se)) {
                moengine::log::warn("moengine serve", "conversation cache: not written to disk (%s)", se.c_str());
                return;
            }
            if (disk.put(std::move(image), kDiskQueueCap)) ++written;
        };
        const int active = active_;
        const bool slot0_cached = o.batch > 0 && !bs.empty() && bs[0].cached;
        if (live_ok && !live.empty() && !slot0_cached && !disk_has(live, live_imgs, checks, live_state)) {
            set_active(0);
            spill(live, live_imgs, checks, live_state);
        }
        for (int b = 0; b < (int) bs.size() && written < limit; ++b) {
            BSlot& sl = bs[(size_t) b];
            if (!sl.cached || sl.active || sl.partial || disk_has(sl.ids, sl.imgs, sl.checks, sl.state)) continue;
            set_active(b);
            spill(sl.ids, sl.imgs, sl.checks, sl.state);
        }
        set_active(active);
        if (at_exit) disk.flush();
        return written;
    }

    // Idle sessions holding elastic KV past their start base, oldest-idle first (batch slot >= 0, or -1 for solo).
    std::vector<std::pair<double, int>> idle_slots(int exclude_session, bool any) const {
        std::vector<std::pair<double, int>> idle;
        const double now = busy_now();
        auto holds = [&](int idx, double since) {
            return idx != exclude_session && (any || now - since >= kParkAfterBusy) &&
                   sessions_[(size_t) idx]->kv_above_base();
        };
        const bool solo = solo_out != nullptr ? solo_out->live_ok && !solo_out->live.empty()
                                              : !solo_busy && live_ok && !live.empty();
        for (int b = 0; b < (int) bs.size(); ++b) {
            const BSlot& sl = bs[(size_t) b];
            if (b == 0 && slot0_solo() && !sl.cached && (solo || solo_busy)) continue;
            if (!sl.active && !sl.partial && b != park_keep && holds(b, sl.idle_busy))
                idle.emplace_back(sl.idle_busy, b);
        }
        if (solo && !(slot0_solo() && !bs.empty() && (bs[0].cached || bs[0].active || park_keep == 0)) &&
            holds(0, solo_idle_busy))
            idle.emplace_back(solo_idle_busy, -1);
        std::sort(idle.begin(), idle.end());
        return idle;
    }

    // Move an idle elastic-KV session's conversation out of VRAM (to RAM, or disk if already stored) and trim its KV to base.
    bool park_idle_slot(int b) {
        ckd_finish();
        const int idx = b >= 0 ? b : 0;
        const int prev_active = active_;
        struct RestoreActive {
            SessionRuntime* rt;
            int prev;
            ~RestoreActive() { rt->set_active(prev); }
        } guard{this, prev_active};
        set_active(idx);

        std::vector<int32_t>& ids = b >= 0 ? bs[(size_t) b].ids : solo_out != nullptr ? solo_out->live : live;
        std::vector<ImgKey>& imgs = b >= 0 ? bs[(size_t) b].imgs : solo_out != nullptr ? solo_out->live_imgs : live_imgs;
        std::vector<ConvCheckpoint>& cks = b >= 0 ? bs[(size_t) b].checks : solo_out != nullptr ? solo_out->checks : checks;
        const moengine::core::ConversationStateKey state =
            b >= 0 ? bs[(size_t) b].state : solo_out != nullptr ? solo_out->state : live_state;
        const std::string who = b >= 0 ? "slot " + std::to_string(b) : std::string("the solo session");
        const auto t0 = Clock::now();

        const bool has_conv = b >= 0 ? (bs[(size_t) b].cached && !ids.empty()) : !ids.empty();
        const int64_t positions = has_conv ? (int64_t) ids.size() : 0;
        const size_t cell_est = has_conv ? (session().running_bytes() + session().cells_bytes(positions) +
                                ids.size() * sizeof(int32_t) + imgs.size() * sizeof(ImgKey)) : 0;
        const uint64_t floor = std::max({(uint64_t) o.conversation_cache_min_free_mib << 20,
                                         disk.enabled() ? disk_floor : 0, moengine::platform::ram_reserve()});
        const bool keep = has_conv && (o.conversation_cache_min_tokens <= 0 || positions >= o.conversation_cache_min_tokens);
        const bool to_ram = keep && conversations->enabled() && capture_admit_shedding(cell_est, floor);
        const bool on_disk = keep && !to_ram && disk.enabled() && positions >= disk_min_tokens() &&
                             disk_has(ids, imgs, cks, state);
        if (!to_ram && !on_disk && keep) {
            double& noted = b >= 0 ? bs[(size_t) b].park_noted : solo_park_noted;
            const double since = b >= 0 ? bs[(size_t) b].idle_busy : solo_idle_busy;
            if (noted != since)
                moengine::log::info("moengine serve", "%s's idle conversation stays in VRAM: %zu MiB do not fit in RAM above "
                                  "the %llu MiB floor", who.c_str(), cell_est >> 20, (unsigned long long) (floor >> 20));
            noted = since;
            return false;
        }

        size_t bytes = 0;
        if (to_ram) {
            try {
                moengine::core::SavedConversation image;
                const std::vector<ConvCheckpoint> none;
                std::string se;
                if (!capture(image, ids, imgs, none, state, se)) {
                    moengine::log::warn("moengine serve", "%s's idle conversation stays in VRAM (%s)", who.c_str(), se.c_str());
                    return false;
                }
                if (!moengine::core::conversation_memory_admit(moengine::core::conversation_available_memory(), 0, floor)) {
                    moengine::log::info("moengine serve", "%s's idle conversation stays in VRAM: RAM below the %llu MiB floor "
                                      "after its capture", who.c_str(), (unsigned long long) (floor >> 20));
                    return false;
                }
                image.checkpoints = std::move(cks);
                if (b == 0 && slot0_solo() && solo_state() == state) {
                    merge_prefix_checkpoints(
                        solo_checks(), image.checkpoints, ids, imgs,
                        [this](const std::vector<ImgKey>& m, int64_t l) { return imgs_below(m, l); },
                        [](const int32_t* a, size_t n_ids, const int32_t* d) {
                            return moengine::core::conversation_ids_equal(a, n_ids, d);
                        });
                }
                bytes = image.bytes();
                conversations->put_slot(std::move(image), std::max<size_t>(bs.size(), 1));
                for (auto& sc : conversations->take_spilled())
                    if (!disk_has(sc.live.ids, sc.live.imgs, sc.checkpoints, sc.model_state)) disk.put(std::move(sc), kDiskQueueCap);
            } catch (const std::bad_alloc&) {
                moengine::log::warn("moengine serve", "%s's idle conversation stays in VRAM: allocation failed", who.c_str());
                return false;
            }
        }

        if (b >= 0) bs[(size_t) b].cached = false;
        else if (solo_out != nullptr) solo_out->live_ok = false;
        else live_ok = false;
        ids.clear();
        imgs.clear();
        cks.clear();
        if (b == 0 && slot0_solo()) clear_solo_book();

        const int64_t freed = session().trim_kv(0);
        char where[64];
        if (!has_conv) std::snprintf(where, sizeof where, "uncached");
        else if (to_ram) std::snprintf(where, sizeof where, "to RAM (%.0f MiB)", (double) bytes / 1048576.0);
        else if (on_disk) std::snprintf(where, sizeof where, "kept on disk only");
        else std::snprintf(where, sizeof where, "dropped, below the %d token minimum", o.conversation_cache_min_tokens);
        moengine::log::info("moengine serve", "%s's idle conversation, %lld tokens, %s in %.0f ms: %lld KV cells back",
                          who.c_str(), (long long) positions, where,
                          std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), (long long) freed);
        return freed > 0;
    }

    void park_idle_for(int exclude_session, int64_t kv_need) {
        if (kv_need <= 0) return;
        while (true) {
            const int64_t ceil = sessions_[(size_t) exclude_session]->kv_ceiling();
            if (ceil < 0 || kv_need <= ceil) break;
            const auto cand = idle_slots(exclude_session, /*any=*/true);
            bool parked = false;
            for (const auto& it : cand) {
                if (park_idle_slot(it.second)) {
                    kv_ceiling_note();
                    parked = true;
                    break;
                }
            }
            if (!parked) break;
        }
    }

    bool vision_idle_pending() const override {
        return o.vision_ssd && o.vision_idle_s > 0 && !sessions_.empty() && sessions_[0]->vision_host_resident();
    }

    bool park_idle_engine(std::string&) override {
        if (o.vision_ssd && !sessions_.empty())
            (void) sessions_[0]->shed_vision_idle(o.vision_idle_s);
        const auto cand = idle_slots(-1, /*any=*/false);
        if (cand.empty()) return false;
        const auto slots_now = [&]() -> int64_t {
            const auto cards = sessions_[0]->experts_by_card();
            return cards.empty() ? -1 : cards[0].slots;
        };
        const int64_t before = slots_now();
        for (const auto& it : cand) {
            if (park_idle_slot(it.second)) {
                const int64_t after = slots_now();
                if (before >= 0 && after >= 0)
                    moengine::log::info("moengine serve", "idle: the expert cache %lld -> %lld slots",
                                      (long long) before, (long long) after);
                kv_ceiling_note();
                return true;
            }
        }
        return false;
    }
    // a model with an elastic KV: its ceiling as an INFO line whenever it moves (the server reports it in /v1/status)
    int64_t kv_ceiling_sent_ = -1;
    void kv_ceiling_note() override {
        const int64_t n = sessions_[0]->kv_ceiling();
        if (n < 0 || n == kv_ceiling_sent_) return;
        kv_ceiling_sent_ = n;
        std::printf("INFO elastic_kv_ceiling=%lld\n", (long long) n);
        std::fflush(stdout);
    }
    bool slot_logit_bias() override { return sessions_[0]->slot_logit_bias(); }
    LookupCounts lookup_counts() override {
        const moengine::model::ModelSession::ExpertCounts c = sessions_[0]->expert_counts();
        return {c.hits, c.lookups, c.offloaded, c.files};
    }
    bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override {
        return sessions_[0]->expert_map(total, homes, routed);
    }
    std::vector<CardFacts> card_facts() override {
        std::vector<CardFacts> out;
        for (const moengine::model::ModelSession::CardExperts& c : sessions_[0]->experts_by_card())
            out.push_back({c.device, c.slots, 0.0, c.bytes, out.empty() ? -1 : 0});
        // every session's KV is on the main card; a second card holds experts only
        int64_t kv = 0;
        for (const auto& s : sessions_) kv = kv < 0 || s->kv_bytes() < 0 ? -1 : kv + s->kv_bytes();
        if (!out.empty()) out[0].kv_bytes = kv;
        return out;
    }
    /// The session's conversation as an image: its running state and its positional state by layer.
    bool capture(moengine::core::SavedConversation& image, const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs,
                 const std::vector<ConvCheckpoint>& cks, const moengine::core::ConversationStateKey& state,
                 std::string& e) {
        const int64_t positions = (int64_t) ids.size();
        image.live.ids = ids;
        image.live.imgs = imgs;
        state_refused = false;
        moengine::model::Result r = save_running_now(image.live.state_a, positions);
        if (!r.ok()) state_refused = true;   // a model that keeps no running state, or none at this position
        if (r.ok()) r = session().save_cells(image.kv, positions);
        if (!r.ok() && r.status == moengine::model::Status::NotImplemented) state_refused = true;
        if (!r.ok()) { e = r.message; return false; }
        image.checkpoints = cks;
        image.model_state = state;
        return true;
    }
    // The outgoing conversation leaves the session for the RAM tier, or the disk tier when there is no RAM tier or
    // no room in it.
    bool park_current(size_t held, int64_t kept) override {
        ckd_finish();   // a turn checkpoint's state may still be on its way to the host
        if ((!conversations->enabled() && !disk.enabled()) || !live_ok || live.empty()) return true;
        if (o.conversation_cache_min_tokens > 0 && (int64_t) live.size() < o.conversation_cache_min_tokens) return true;
        int64_t deepest = 0;
        for (const ConvCheckpoint& c : checks) deepest = std::max<int64_t>(deepest, (int64_t) c.ids.size());
        const bool disk_wants = disk.enabled() && !(kept > 0 && kept >= deepest) && !disk_has(live, live_imgs, checks, live_state);
        bool to_disk = !conversations->enabled();
        if (to_disk && !disk_wants) return true;
        if (!to_disk)
            if (const size_t dropped = conversations->drop_superseded(live, live_imgs, checks, live_state))
                moengine::log::info("moengine serve", "conversation cache: dropped %zu superseded cop%s of this "
                                  "conversation; parked=%zu", dropped, dropped == 1 ? "y" : "ies", conversations->size());
        const int64_t positions = (int64_t) live.size();
        if (ram_kv_pool && !to_disk && radix) {
            const int32_t B = (int32_t) radix->tokens_per_block();
            const int32_t full_blocks = B > 0 ? (int32_t) (positions / B) : 0;
            const std::vector<moengine::core::TokenBlockHash> hashes =
                full_blocks > 0 ? hash_blocks(live, live_imgs) : std::vector<moengine::core::TokenBlockHash>{};
            // Pin matched prefix BEFORE evicting anything so we never self-evict our own shared prefix.
            moengine::core::RadixFork fork{};
            if (full_blocks > 0) fork = radix->fork_prefix(hashes.data(), full_blocks, live_state.mod);
            struct PinGuard {
                Runtime* rt;
                moengine::core::RadixPin p;
                ~PinGuard() {
                    if (p != moengine::core::RadixKvTree::kNoPin) rt->radix_unpin(p);
                }
            } pin_guard{this, fork.pin};

            const int32_t reused = fork.shared.blocks;
            const int32_t need_blocks = std::max<int32_t>(0, full_blocks - reused);
            size_t meta_est = session().running_bytes() + live.size() * sizeof(int32_t) +
                              live_imgs.size() * sizeof(ImgKey) + session().cells_bytes(positions % B);
            for (const ConvCheckpoint& c : checks) meta_est += c.bytes();
            if (!conversations->make_room(meta_est, held)) {
                moengine::log::warn("moengine serve",
                                    "conversation cache: skipped parking (paged) %zu tokens (need %zu MiB > budget %zu MiB)",
                                    live.size(), (meta_est + (size_t(1) << 20) - 1) >> 20, conversations->budget() >> 20);
                return true;
            }

            const uint64_t floor = std::max<uint64_t>((uint64_t) o.conversation_cache_min_free_mib << 20,
                                                      disk.enabled() ? disk_floor : 0);
            const size_t new_pool_bytes = (size_t) need_blocks * ram_kv_pool->page_bytes();
            if (!admit_parking(meta_est + new_pool_bytes, floor, "parking (paged)", live.size(),
                               meta_est + new_pool_bytes))
                return true;

            std::vector<moengine::core::RamKvPage> allocd;
            if (need_blocks > 0) {
                if (!ram_kv_pool->alloc_pages((size_t) need_blocks, allocd)) {
                    const moengine::core::RadixReclaim gone =
                        radix->evict((uint64_t) need_blocks * ram_kv_pool->page_bytes());
                    ram_kv_pool->free_pages(gone.kv_pages);
                    (void) ram_kv_pool->alloc_pages((size_t) need_blocks, allocd);
                }
                if ((int32_t) allocd.size() != need_blocks) return true;
            }
            struct PageGuard {
                moengine::core::RamKvPagePool* pool;
                std::vector<int32_t> ids;
                ~PageGuard() {
                    if (!ids.empty()) {
                        pool->free_pages(ids);
                        (void) pool->shrink_empty_slabs();
                    }
                }
            } page_guard{ram_kv_pool.get(), {}};
            std::vector<uint8_t*> ptrs;
            ptrs.reserve(allocd.size());
            page_guard.ids.reserve(allocd.size());
            for (const auto& pg : allocd) {
                ptrs.push_back(pg.ptr);
                page_guard.ids.push_back(pg.id);
            }

            moengine::core::SavedConversation image;
            image.live.ids = live;
            image.live.imgs = live_imgs;
            image.checkpoints = checks;
            image.model_state = live_state;
            image.paged_kv = true;
            state_refused = false;
            moengine::model::Result r = save_running_now(image.live.state_a, positions);
            if (!r.ok()) state_refused = true;
            if (r.ok()) r = session().save_kv_blocks(B, reused, full_blocks, ptrs, &image.tail_kv, positions);
            if (!r.ok() && r.status == moengine::model::Status::NotImplemented) state_refused = true;
            if (!r.ok()) {
                if (!state_refused) {
                    err = r.message;
                    return false;
                }
                note_state_refused("parking a paged conversation", r.message);
                return true;
            }
            if (full_blocks > 0) {
                std::vector<moengine::core::RadixPages> rpages((size_t) full_blocks);
                for (int32_t i = reused; i < full_blocks; ++i) {
                    rpages[(size_t) i].kv = {allocd[(size_t) (i - reused)].id};
                    rpages[(size_t) i].kv_bytes = ram_kv_pool->page_bytes();
                }
                const moengine::core::RadixInsert ins =
                    radix->insert(hashes.data(), full_blocks, live_state.mod, rpages.data());
                const int32_t adopt_lo = std::max<int32_t>(0, ins.reused - reused);
                const int32_t adopt_hi = adopt_lo + ins.added;
                std::vector<int32_t> unadopted;
                for (int32_t k = 0; k < need_blocks; ++k) {
                    if (k < adopt_lo || k >= adopt_hi) unadopted.push_back(allocd[(size_t) k].id);
                }
                page_guard.ids = std::move(unadopted);
                paged_ram_shared_hits += reused;
                image.radix_block_hashes = hashes;
            }
            (void) conversations->put(std::move(image), held);
            report_conversations();
            return true;
        }
        size_t estimate = session().running_bytes() + session().cells_bytes(positions) +
                          live.size() * sizeof(int32_t) + live_imgs.size() * sizeof(ImgKey);
        for (const ConvCheckpoint& c : checks) estimate += c.bytes();
        const bool ram_room = !to_disk && conversations->make_room(estimate, held);
        if (!to_disk && !ram_room && disk_wants) to_disk = true;
        if (to_disk && !disk.fits(estimate)) return true;   // a full disk: no copy off the card that the writer drops
        if (to_disk ? disk.queued_bytes() + estimate > kDiskQueueCap : !ram_room) {
            if (!to_disk && !ram_room) {
                moengine::log::warn("moengine serve",
                                    "conversation cache: skipped parking %zu tokens (need %zu MiB > budget %zu MiB)",
                                    live.size(), (estimate + (size_t(1) << 20) - 1) >> 20, conversations->budget() >> 20);
            }
            return true;
        }
        const uint64_t floor = std::max<uint64_t>((uint64_t) o.conversation_cache_min_free_mib << 20, disk.enabled() ? disk_floor : 0);
        if (!admit_parking(estimate, floor, "parking", live.size(), estimate)) return true;
        moengine::core::SavedConversation image;
        if (!capture(image, live, live_imgs, checks, live_state, err)) {
            if (!state_refused) return false;
            // not a failure of the request: the conversation is read again if it comes back
            note_state_refused("parking a conversation", err);
            err.clear();
            return true;
        }
        (void) (to_disk ? disk.put(std::move(image), kDiskQueueCap) : conversations->put(std::move(image), held));
        report_conversations();
        for (auto& s : conversations->take_spilled())
            if (!disk_has(s.live.ids, s.live.imgs, s.checkpoints, s.model_state)) disk.put(std::move(s), kDiskQueueCap);
        return true;
    }
    bool copy_from_slot(int, const ConvCheckpoint*, std::string& e) override { e = "this model's slots copy no cells"; return false; }
    // slot 0 is the solo session, the only way a request reaches this with its state elsewhere
    bool copy_to_slot(int b, const std::vector<int32_t>&, std::string& e) override {
        if (b == 0) return true;
        e = "this model's slots copy no cells";
        return false;
    }
    bool slots_share_cells() const override { return false; }
    int64_t slot_context(int) const override { return o.max_context; }
    bool slot0_solo() const override { return o.batch > 0; }

    /// The running state at `to`, kept in the chain; the oldest goes first past --prompt-cache.
    bool checkpoint_at(int64_t to, ConvCheckpoint::Source source, const std::vector<int64_t>& prompt) {
        // a session with no running state (running_bytes() == 0, adapter.hpp) has nothing to checkpoint;
        // skip it the way reserve_checkpoints() already does, instead of failing the request with the
        // adapter's "this model keeps no checkpoint"
        if (o.prompt_cache <= 0 || to < 1 || session().running_bytes() == 0) return true;
        ckd_finish();   // the save before this one lands first; one that failed has left the chain
        if (touch_check(to, source)) return true;
        const std::vector<int32_t> ids(prompt.begin(), prompt.begin() + to);
        ConvCheckpoint c;
        if (!capture_check(session(), to, source, ids.data(), imgs_below(req_imgs, to), c)) {
            if (!state_refused) return false;
            note_state_refused("a prompt-cache checkpoint", err);
            err.clear();
            return true;
        }
        keep_check(std::move(c));
        // and the prefix tree files the blocks this checkpoint completes, under the modifier they were read with
        radix_record(ids, checks, live_state);   // the conversation was read under this request's state
        return true;
    }

    /// The running state as it is now, into `to`: when this returns it has landed.
    moengine::model::Result save_running_now(moengine::core::CheckpointBytes& to, int64_t pos) {
        moengine::core::RunningState rs;
        if (const moengine::model::Result r = session().running_state(pos, true, rs); !r.ok()) return r;
        to.resize(rs.bytes());
        std::memcpy(to.data(), rs.head.data(), rs.head.size());
        std::string e;
        if (!moengine::core::running_copy_out(rs, to.data(), e)) return {moengine::model::Status::Error, e};
        return {};
    }
    /// A checkpoint's or a parked conversation's running state back into the session.
    moengine::model::Result restore_running_from(const moengine::core::CheckpointBytes& from, int64_t pos) {
        moengine::core::RunningState rs;
        if (const moengine::model::Result r = session().running_state(pos, false, rs); !r.ok()) return r;
        if (from.size() != rs.bytes()) return {moengine::model::Status::Error, "a checkpoint's running state has the wrong size"};
        std::string e;
        const uint8_t* at = from.data() + rs.head.size();
        if (!ckd.restore({{at, rs.regions}}, (cudaStream_t) rs.stream, e)) return {moengine::model::Status::Error, e};
        if (!rs.peer_regions.empty()) {
            const moengine::core::OnDevice on(rs.peer_device);
            if (!ckd_peer.restore({{at + rs.regions_bytes(), rs.peer_regions}}, (cudaStream_t) rs.peer_stream, e))
                return {moengine::model::Status::Error, e};
        }
        size_t skip = rs.head.size() + rs.regions_bytes() + moengine::core::RunningState::sum(rs.peer_regions);
        int fi = 0;
        for (const moengine::core::RunningState::LaterCard& later : rs.further) {
            if (later.regions.empty()) continue;
            if (fi >= kFurtherCkpt) return {moengine::model::Status::Error, "a layer split runs on at most 8 cards"};
            const moengine::core::OnDevice on(later.device);
            const std::vector<moengine::core::RestoreSegment> later_seg{{from.data() + skip, later.regions}};
            if (!ckd_further[fi].restore(later_seg, (cudaStream_t) later.stream, e))
                return {moengine::model::Status::Error, e};
            skip += moengine::core::RunningState::sum(later.regions);
            ++fi;
        }
        return session().running_restored(pos, from.data());
    }

    /// The pool every chain's checkpoints share (page-locked host blocks, their pages written: what --checkpoint-pool-mib
    /// fits and the RAM left for the load) and the device buffer a save is snapshotted into, held before the models' RAM
    /// and VRAM tiers are sized so they plan beside them.  False when the device or the asked pool fails the load.
    bool reserve_checkpoints() {
        if (o.prompt_cache <= 0) return true;
        const size_t bytes = session().running_bytes();
        check_bytes = bytes;
        if (bytes == 0) return true;
        const size_t asked = moengine::program::conv_cache::pool_checkpoints((uint64_t) o.checkpoint_pool_mib << 20, bytes,
                                                                           o.prompt_cache, o.batch);
        check_pool = asked;
        if (asked == 0) {
            moengine::log::error("moengine serve", "--checkpoint-pool-mib %lld fits fewer than two checkpoints of this model "
                               "(%zu MiB each): raise it, or turn checkpoints off with --prompt-cache 0",
                               (long long) o.checkpoint_pool_mib, (bytes + (1u << 20) - 1) >> 20);
            return false;
        }
        // The pool is pinned before the models' tiers are sized: cap it by the host RAM that exists, less what a request
        // and a deferred save still need after it.
        bool known = false;
        const uint64_t budget = moengine::platform::ram_budget(&known);
        const uint64_t reserve_ram = moengine::platform::ram_reserve();
        const uint64_t free_ram = known ? budget + reserve_ram : 0;
        const uint64_t headroom = moengine::platform::kRamHardFloor + moengine::core::CheckpointDeferral::kBounceBytes;
        size_t pool = asked;
        if (known) {
            const uint64_t allowed = budget > headroom ? budget - headroom : 0;
            const uint64_t fit = allowed / bytes;   // one block stays for the save in flight
            pool = fit > 1 ? (size_t) std::min<uint64_t>(asked, fit - 1) : 0;
        }
        size_t pinned = 0;
        if (pool < 2) {
            moengine::log::warn("moengine serve", "checkpoint pool off: %llu MiB of host RAM free, %.1f MiB per "
                               "checkpoint, %llu MiB kept by --ram-reserve-mib, --checkpoint-pool-mib %lld fits "
                               "fewer than two with the load's headroom",
                               (unsigned long long) (free_ram >> 20), (double) bytes / 1048576.0,
                               (unsigned long long) (reserve_ram >> 20), (long long) o.checkpoint_pool_mib);
            check_pool = 0;
            check_bytes = 0;
        } else if (!moengine::core::CheckpointBytes::allocator_type::reserve(bytes, pool + 1, &moengine::core::kCheckpointPin)) {
            moengine::log::warn("moengine serve", "checkpoint blocks not reserved: out of host memory");
        } else {
            check_pool = pool;
            pinned = bytes * (pool + 1);
            moengine::log::info("moengine serve", "checkpoint pool: %zu checkpoints of %.1f MiB and one for a save, %.0f MiB page-locked",
                              check_pool, (double) bytes / 1048576.0, (double) pinned / 1048576.0);
        }
        if (std::string e; !ckd.reserve(bytes, e)) moengine::log::warn("moengine serve", "deferred checkpoint copy off: %s", e.c_str());
        moengine::core::RunningState rs;   // a split model's second card keeps a spare of its own part
        if (session().running_state(0, false, rs).ok() && !rs.peer_regions.empty()) {
            const moengine::core::OnDevice on(rs.peer_device);
            ckd_peer_dev = rs.peer_device;
            if (std::string e; !ckd_peer.reserve(moengine::core::RunningState::sum(rs.peer_regions), e))
                moengine::log::warn("moengine serve", "deferred checkpoint copy off on the second card: %s", e.c_str());
        }
        int fi = 0;
        for (const moengine::core::RunningState::LaterCard& later : rs.further) {
            if (later.regions.empty()) continue;
            if (fi >= kFurtherCkpt) break;
            const moengine::core::OnDevice on(later.device);
            ckd_further_dev[fi] = later.device;
            if (std::string e; !ckd_further[fi].reserve(moengine::core::RunningState::sum(later.regions), e))
                moengine::log::warn("moengine serve", "deferred checkpoint copy off on CUDA%d: %s", later.device, e.c_str());
            ++fi;
        }
        ckd_further_n = fi;
        // A reserve failure above is handled by its own path; this stops the load only for a fault still pending on the device.
        if (const cudaError_t e = cudaDeviceSynchronize(); e != cudaSuccess) {
            moengine::log::error("moengine serve", "startup: the GPU reported %s after the checkpoint pool "
                               "(%llu MiB page-locked, %llu MiB of host RAM free)",
                               cudaGetErrorString(e), (unsigned long long) (pinned >> 20),
                               (unsigned long long) (free_ram >> 20));
            return false;
        }
        return true;
    }

    // ---- the KV pool (model/adapter.hpp kv_back): a session backs its cells from one pool as its conversation grows, so
    // every slot reaches the whole context while the pool has room. When it is short, idle conversations leave VRAM, the
    // longest idle first: a cached batch slot's, or the solo session's (-1) while no request works in slot 0.
    std::vector<std::pair<double, int>> pool_idle(int keep, bool solo) const {
        std::vector<std::pair<double, int>> idle;
        for (int b = 0; b < (int) bs.size(); ++b) {
            const BSlot& sl = bs[(size_t) b];
            if (b != keep && sl.cached && !sl.active && !sl.partial) idle.emplace_back(sl.idle_busy, b);
        }
        if (solo && keep != 0 && !solo_busy && solo_out == nullptr && live_ok && !live.empty() &&
            (bs.empty() || (!bs[0].cached && !bs[0].active)))
            idle.emplace_back(solo_idle_busy, -1);
        std::sort(idle.begin(), idle.end());
        return idle;
    }
    /// Idle conversation `b` (a batch slot, -1: the solo session's) out of VRAM and its cells back to the pool: into the RAM
    /// tier outside its budget when RAM admits its capture (ConversationCache::put_slot), else kept only where the disk tier
    /// holds it, else dropped (a running request needs the room more than an idle one).
    void pool_park(int b) {
        ckd_finish();   // a turn checkpoint's state may still be on its way to the host
        const auto t0 = Clock::now();
        std::vector<int32_t>& ids = b >= 0 ? bs[(size_t) b].ids : live;
        std::vector<ImgKey>& imgs = b >= 0 ? bs[(size_t) b].imgs : live_imgs;
        std::vector<ConvCheckpoint>& cks = b >= 0 ? bs[(size_t) b].checks : checks;
        const moengine::core::ConversationStateKey state = b >= 0 ? bs[(size_t) b].state : live_state;
        const std::string who = b >= 0 ? "slot " + std::to_string(b) : std::string("the solo session");
        const int active = active_;
        set_active(b >= 0 ? b : 0);
        const int64_t tokens = (int64_t) ids.size();
        const size_t est = session().running_bytes() + session().cells_bytes(tokens) + ids.size() * sizeof(int32_t) +
                           imgs.size() * sizeof(ImgKey);
        const uint64_t floor = std::max({(uint64_t) o.conversation_cache_min_free_mib << 20, disk.enabled() ? disk_floor : 0,
                                         moengine::platform::ram_reserve()});
        const bool keep = o.conversation_cache_min_tokens <= 0 || tokens >= o.conversation_cache_min_tokens;
        bool to_ram = keep && capture_admit_shedding(est, floor);
        size_t bytes = 0;
        if (to_ram) {
            moengine::core::SavedConversation image;
            std::string e;
            if (capture(image, ids, imgs, {}, state, e)) {
                image.checkpoints = std::move(cks);
                if (b == 0 && slot0_solo() && solo_state() == state) {
                    merge_prefix_checkpoints(
                        solo_checks(), image.checkpoints, ids, imgs,
                        [this](const std::vector<ImgKey>& m, int64_t l) { return imgs_below(m, l); },
                        [](const int32_t* a, size_t n_ids, const int32_t* d) {
                            return moengine::core::conversation_ids_equal(a, n_ids, d);
                        });
                }
                bytes = image.bytes();
                conversations->put_slot(std::move(image), bs.size());
                for (auto& sc : conversations->take_spilled())
                    if (!disk_has(sc.live.ids, sc.live.imgs, sc.checkpoints, sc.model_state)) disk.put(std::move(sc), kDiskQueueCap);
            } else {
                moengine::log::warn("moengine serve", "KV pool: %s's idle conversation could not be captured (%s)", who.c_str(), e.c_str());
                to_ram = false;
            }
        }
        const bool on_disk = !to_ram && keep && disk.enabled() && disk_has(ids, imgs, cks, state);
        session().kv_trim(0);
        set_active(active);
        if (b >= 0) bs[(size_t) b].cached = false;
        else live_ok = false;
        ids.clear();
        imgs.clear();
        cks.clear();
        if (b == 0 && slot0_solo()) clear_solo_book();
        char where[64];
        if (to_ram) std::snprintf(where, sizeof where, "to RAM (%.0f MiB)", (double) bytes / 1048576.0);
        else std::snprintf(where, sizeof where, "%s", on_disk ? "kept on disk only" : keep ? "dropped (RAM below its floor)" : "dropped (below the token minimum)");
        moengine::log::info("moengine serve", "KV pool: %s's idle conversation of %lld tokens left VRAM %s in %.0f ms; %s", who.c_str(),
                          (long long) tokens, where, std::chrono::duration<double, std::milli>(Clock::now() - t0).count(),
                          sessions_[0]->kv_pool_line().c_str());
        if (to_ram) report_conversations();
    }
    /// Slot `b`'s session backs `positions` positions; while the experts want room back (pool_yield) or the pool is short,
    /// idle conversations (other than b's, the solo one only with `solo`) leave VRAM and cold cached RAM KV gives way
    /// to active off-resident KV. Refused when none is left to go.
    moengine::model::Result pool_back(int b, int64_t positions, bool solo) {
        moengine::model::ModelSession& s = *sessions_[(size_t) b];
        const bool yielded = pool_yield(b, positions, solo);
        moengine::model::Result r = s.kv_back(positions);
        if (r.ok() && yielded) s.kv_room_take();
        if (r.status != moengine::model::Status::Refused) return r;
        // Active off-resident host KV takes priority over cold cached conversations & unpinned Radix prefix blocks.
        const auto info = s.kv_admission_info();
        if (info.host_offload && info.host_bytes_per_token > 0 && cached_ram_kv_bytes() > 0) {
            const int64_t extra_tok = std::max<int64_t>(0, positions - info.slot_host_backed_tokens);
            const uint64_t need_b = std::max<uint64_t>(
                (uint64_t) extra_tok * info.host_bytes_per_token, 256ull << 20);
            if (reclaim_cold_ram_kv(need_b) > 0) {
                rebalance_unified_ram_ledger();
                r = s.kv_back(positions);
                if (r.status != moengine::model::Status::Refused) return r;
            }
        }
        bool noted = false;
        for (const auto& idle : pool_idle(b, solo)) {
            if (!noted)
                moengine::log::info("moengine serve", "KV pool short: slot %d needs %lld positions; idle conversations leave VRAM (%s)", b,
                                  (long long) positions, s.kv_pool_line().c_str());
            noted = true;
            pool_park(idle.second);
            r = s.kv_back(positions);
            if (r.status != moengine::model::Status::Refused) return r;
        }
        return r;
    }
    /// Before slot `b` backs `positions` positions: while the model's experts want room back (kv_room_wanted), idle
    /// conversations other than b's leave VRAM, the longest idle first, so that cached KV never holds the card that the
    /// experts give up to running conversations. True when one left: the experts then take the room the back leaves.
    bool pool_yield(int b, int64_t positions, bool solo) {
        const auto idle = pool_idle(b, solo);
        if (idle.empty()) return false;
        moengine::model::ModelSession& s = *sessions_[(size_t) b];
        int parked = 0;
        for (const auto& it : idle) {
            if (s.kv_room_wanted(positions) == 0) break;
            pool_park(it.second);
            ++parked;
        }
        if (parked > 0)
            moengine::log::info("moengine serve", "KV pool: %d idle conversations left VRAM for the experts (%s)", parked,
                              s.kv_pool_line().c_str());
        return parked > 0;
    }
    /// The active slots that sat out the last round for want of room (none: a new batch request is admitted).
    int pool_waiting() const {
        int n = 0;
        for (size_t b = 0; b < pool_ready_.size() && b < bs.size(); ++b) n += bs[b].active && !pool_ready_[b];
        return n;
    }

    /// Whether any batch slot runs a request (one that may yet give its room back).
    bool batch_running() const {
        for (const BSlot& sl : bs)
            if (sl.active) return true;
        return false;
    }

    moengine::model::ModelSession& session() { return *sessions_[(size_t) active_]; }
    int active_slot() const { return active_; }
    void set_active(int slot) { active_ = slot; }
    void set_slot_sampling(int slot, const moengine::kernels::SamplerParams& sp) { slot_sampling[(size_t) slot] = sp; }
    const moengine::model::ModelDesc& desc() const { return model_.desc(); }
    /// The solo windows' policy (moengine/spec/draft_policy.hpp; the batch windows' is bpolicy): learns this machine's round
    /// times and the drafter's acceptance across requests.
    std::optional<moengine::spec::DraftPolicy> policy;
    /// Prompt lookup (--suffix-draft) for a model whose sessions take copied drafts: the solo request's history.
    bool lookup_on() const { return o.suffix_draft > 0 && sessions_[0]->copy_drafts(); }
    std::optional<moengine::spec::SuffixDrafter> sfx;
    /// --draft-log FILE, opened once.
    FILE* draft_log() {
        static FILE* const f = moengine::platform::open_file_utf8(moengine::core::diagnostics().draft_log, "a");
        return f;
    }

private:
    /// The ladder over what this engine holds now: the routed expert slabs (L1), the model's dense-weight slab when it
    /// reports one (L2/L3) and the sessions' live KV (never shed).  The warm cache is the model's to trim (TRIM_CACHE
    /// reports what moved).
    std::unique_ptr<moengine::core::ResidencyLadder> make_ladder() {
        moengine::core::ResidencyRegions regions;
        regions.weights = session().dense_slab_bytes();
        for (const moengine::model::ModelSession::CardExperts& card : session().experts_by_card())
            regions.experts += card.bytes;
        for (const auto& slot : sessions_) {
            const int64_t kv = slot->kv_bytes();
            if (kv > 0) regions.kv += (uint64_t) kv;
        }
        reserve_floor_mib_ = reserve_mib_;
        moengine::core::ResidencySink sink;
        sink.drop_experts = [this](uint64_t bytes) -> uint64_t {
            const long long mib = (long long) (bytes >> 20);
            if (mib <= 0 || reserve_mib_ > std::numeric_limits<long long>::max() - mib) return 0;
            return set_reserve_mib(reserve_mib_ + mib) ? bytes : 0;
        };
        sink.map_experts = [this](uint64_t bytes) -> uint64_t {
            const long long mib = (long long) (bytes >> 20);
            if (mib <= 0 || reserve_mib_ - mib < reserve_floor_mib_) return 0;
            return set_reserve_mib(reserve_mib_ - mib) ? bytes : 0;
        };
        sink.drop_weights = [this](uint64_t bytes) -> uint64_t {
            std::string err;
            const uint64_t moved = session().shed_dense(bytes, err);
            if (moved == 0 && !err.empty())
                moengine::log::warn("moengine serve", "LEND_VRAM: dense weights not shed: %s", err.c_str());
            return moved;
        };
        sink.map_weights = [this](uint64_t bytes) -> uint64_t {
            std::string err;
            const uint64_t moved = session().map_dense(bytes, err);
            if (moved == 0 && !err.empty())
                moengine::log::warn("moengine serve", "RECLAIM_VRAM: dense weights not mapped back: %s", err.c_str());
            return moved;
        };
        return std::make_unique<moengine::core::ResidencyLadder>(regions, std::move(sink));
    }
    /// A new --vram-reserve value applied through the session (the expert cache resizes to leave it free).
    bool set_reserve_mib(long long mib) {
        int64_t slots = 0;
        if (mib < 0 || !session().set_vram_reserve(mib, slots).ok()) return false;
        reserve_mib_ = mib;
        return true;
    }
    std::string residency_line(const moengine::core::ResidencyMove& move) {
        const moengine::core::ResidencyInventory inv = ladder_->inventory();
        char line[384];
        std::snprintf(line, sizeof line,
                      "CACHE level=%s resident_mib=%llu weights_mib=%llu weights_shed_mib=%llu experts_mib=%llu "
                      "experts_shed_mib=%llu kv_mib=%llu cache_mib=%llu shed_mib=%llu granule_mib=%llu "
                      "ssd_writes=%llu moved_mib=%llu requested_mib=%llu\n",
                      moengine::core::residency_level_name(inv.level),
                      (unsigned long long) (inv.resident_bytes() >> 20),
                      (unsigned long long) (inv.weights >> 20),
                      (unsigned long long) (inv.weights_shed >> 20),
                      (unsigned long long) (inv.experts >> 20),
                      (unsigned long long) (inv.experts_shed >> 20),
                      (unsigned long long) (inv.kv >> 20),
                      (unsigned long long) (inv.cache >> 20),
                      (unsigned long long) (inv.shed_bytes() >> 20),
                      (unsigned long long) (inv.granule_bytes >> 20),
                      (unsigned long long) inv.ssd_writes(),
                      (unsigned long long) (move.bytes() >> 20),
                      (unsigned long long) (move.requested >> 20));
        return line;
    }
    bool memory_reply(long long reserve, int64_t slots, std::string* reply) {
        size_t free_b = 0, total_b = 0;
        moengine::core::gpu_mem_info(&free_b, &total_b);
        char line[160];
        char held[48] = "";   // a session with no cache names no slots
        if (slots >= 0) std::snprintf(held, sizeof held, " expert_slots=%lld", (long long) slots);
        std::snprintf(line, sizeof line, "VRAM reserve_mib=%lld%s vram_free_mib=%lld\n", reserve, held,
                      (long long) (free_b >> 20));
        if (reply != nullptr) *reply = line;
        else std::fputs(line, stdout);
        return true;
    }

    std::optional<moengine::program::grammar::PackVocab> vocab_;
    std::vector<uint8_t> pool_ready_;   // per slot: whether it runs in this round (0: it waits for the KV pool)
    moengine::model::LoadedModel& model_;
    std::vector<std::unique_ptr<moengine::model::ModelSession>> sessions_;
    long long reserve_mib_ = 0;          ///< the VRAM reserve last applied (the start's until VRAM changes it)
    long long reserve_floor_mib_ = 0;    ///< the reserve a ladder was built at: a reclaim never maps below it
    std::unique_ptr<moengine::core::ResidencyLadder> ladder_;   ///< built on the first residency command
    bool lend_short_noted_ = false;   ///< a lend past the experts' class was reported once
    int active_ = 0;
};

class SessionRequest final : public Request {
public:
    explicit SessionRequest(SessionRuntime& runtime) : Request(runtime), rt_(runtime) {}

    static constexpr bool kSpeculates = true;
    /// No adaptive step: the model's tiers move by themselves.
    struct TierStep {
        explicit TierStep(SessionRequest&) {}
        void before_window(int, int, bool) {}
        void after_commit() {}
        void finish() {}
        bool ok() const { return true; }
    };
    Flow decode_begin() { return Flow::proceed; }
    void seed_tiers() {}
    void decode_state_begin() {
        draws_ = (uint64_t) reply_drawn();
        n_draft_ = 0;
        hybrid_drafts_ = false;
        drafts_.assign((size_t) max_window(), 0);
        conf_.assign((size_t) max_window(), 0.0f);
        sbuf_.assign((size_t) max_window(), 0);
        if (rt_.sfx && (!in_slot || solo_req))
            rt_.sfx->sync(ids32.data(), ids32.size());
    }
    void decode_stats_begin() {
        // the request begins: the baseline its expert counts are read against
        counts0_ = rt_.session().expert_counts();
        draft_log_ = moengine::core::diagnostics().draft_log.empty() ? nullptr : rt_.draft_log();
        if (draft_log_ != nullptr) {
            std::fprintf(draft_log_, "R temp=%g S=%d\n", (double) req_temperature, max_window());
            std::fflush(draft_log_);
        }
    }
    int max_window() const { return rt_.session().max_window(); }
    int max_verify_window() const { return std::max({1, rt_.session().max_window(), rt_.session().max_verify_window()}); }
    int draft_window() {
        if (n_draft_ > 0 && conf_[0] > 1.5f)
            return (int) std::max<int64_t>(1, std::min<int64_t>(n_draft_ + 1, most_rows()));
        const int T = rt_.policy->window(conf_.data(), n_draft_);
        return (int) std::max<int64_t>(1, std::min<int64_t>(T, most_rows()));
    }
    // the context's end, or a position the session changes state at (window_limit)
    int64_t most_rows() const {
        const int limit = rt_.session().window_limit(p);
        const int64_t room = runtime_.o.max_context - p;
        return limit > 0 ? std::min<int64_t>(room, limit) : room;
    }
    // a lookup proposal takes the window when its first token is the drafter's (or the drafter has none) and the policy
    // expects more tokens per ms from it
    void lookup_window(int& T, bool& from_sfx, int& sfx_match) {
        if (!rt_.sfx || first_window || ppl != nullptr) return;
        const int most = (int) std::min<int64_t>(max_window(), most_rows());
        if (most < 2) return;
        const int k = rt_.sfx->propose(most - 1, sbuf_.data());
        sfx_match = rt_.sfx->last_match();
        const bool is_tree = n_draft_ > 0 && conf_[0] > 1.5f;
        const bool allow_override = sfx_match >= moengine::spec::SuffixDrafter::LONG_ORDER && (is_tree || n_draft_ == 0 || conf_[0] < 0.85f);
        if (k <= 0 || (n_draft_ > 0 && sbuf_[0] != drafts_[0] && !allow_override)) return;
        const moengine::spec::DraftPolicy::Pick pk = is_tree ? rt_.policy->choose(T, k, sfx_match)
                                                        : rt_.policy->choose_window(conf_.data(), n_draft_, k, sfx_match);
        if (pk.lookup) {
            T = std::min(pk.t, most);
            from_sfx = true;
        }
    }
    void fill_drafts(int T, bool from_sfx) {
        for (int i = 1; i < T; ++i) window[(size_t) i] = from_sfx ? sbuf_[(size_t) i - 1] : drafts_[(size_t) i - 1];
        own_drafts_ = !from_sfx;
    }
    // the window's positions backed from the KV pool; a pool that stays short ends the reply on kv_stop
    int before_window(int T, int64_t at) {
        const int b = rt_.active_slot();
        const int64_t want = std::min<int64_t>(at + T, runtime_.o.max_context);
        const moengine::model::Result r = rt_.pool_back(b, want, b != 0);
        if (r.ok()) return 0;
        if (r.status != moengine::model::Status::Refused) {
            runtime_.err = r.message;
            return 2;
        }
        kv_stop = "the KV pool has no room for this conversation to reach " + std::to_string(want) + " positions (" + r.message + ")";
        return 1;
    }
    int32_t* history_stage() {
        history_.resize((size_t) std::max<int64_t>({(int64_t) max_verify_window(), (int64_t) rt_.session().prompt_fold_window(), n - fold_p0}) * hist_n);
        return history_.data();
    }
    void upload_history(int) {}
    void mark_before_run() {}
    bool run_window(int T, int e0, int&) {
        moengine::model::DecodeRequest d;
        d.tokens = window.data();
        d.n_tokens = T;
        d.pos = p;
        const bool tail_only = e0 == T - 1 && T > 1 && req_logprobs < 0 && (gguard == nullptr || !gguard->on()) && ppl == nullptr;
        d.drawn_drafts = own_drafts_ && e0 == 0 && ppl == nullptr && T > 1;
        if (tail_only) d.next_token = &outv[(size_t) e0];
        else (T > 1 ? d.row_tokens : d.next_token) = outv.data();
        d.sampling = &req_sp;
        d.history = hist_n > 0 ? history_.data() + (tail_only ? (size_t) e0 * hist_n : 0) : nullptr;
        d.history_len = hist_n;
        req_sp.counter = draws_;
        tree_acc_ = -1;
        if (T > 1 && !tail_only && own_drafts_ && ppl == nullptr) d.tree_accepted = &tree_acc_;
        const moengine::model::Result r = rt_.session().decode_window(d);
        if (r.ok() && tree_acc_ >= 0)
            for (int i = 1; i <= tree_acc_; ++i) window[(size_t) i] = outv[(size_t) i - 1];
        refused_ = r.status == moengine::model::Status::Refused;
        if (refused_) moengine::log::warn("moengine serve", "%s", r.message.c_str());
        if (!r.ok()) error_ = r.message;
        return r.ok();
    }
    bool take_held(int) { return false; }
    bool window_failed() const { return false; }
    bool window_refused() const { return refused_; }
    const char* window_error() const { return error_.c_str(); }
    void relax_note_forced(int) {}
    // Accepted drafts: row a's pick is a draw from the target row's distribution p.  The drafter's proposal is the
    // one-hot token q(d)=1, so speculative rejection min(1, p(d)/q(d)) = p(d) accepts exactly when that draw is the
    // draft; otherwise the emitted draw is from the residual max(p - q, 0) conditioned on rejecting d.  Greedy
    // (temperature == 0) keeps the exact-equality path; sampled (temperature > 0) is this same exact test because
    // the session's row draws use the window's per-row Philox counters, so the reply matches plain decode.
    int accept_drafts(int T) {
        if (tree_acc_ >= 0) return tree_acc_;
        int a = 0;
        if (req_temperature > 0.0f) {
            while (a < T - 1 && window[(size_t) a + 1] == outv[(size_t) a]) ++a;
            return a;
        }
        while (a < T - 1 && window[(size_t) a + 1] == outv[(size_t) a]) ++a;
        return a;
    }
    int tree_acc_ = -1;
    bool resample_row(int row, int64_t, const std::vector<float>& bias, int32_t& tok, std::string& e) {
        const moengine::model::Result r = rt_.session().resample_row(row, bias.data(), tok);
        if (!r.ok()) e = r.message;
        return r.ok();
    }
    bool copy_logits(int row, float* out) { return rt_.session().copy_logits(row, out).ok(); }
    bool row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
        return rt_.session().row_logprobs(row0, n, picks, top, out).ok();
    }
    bool after_accept(int, int&, int, bool, bool, bool, bool& hold) {
        hold = false;
        return true;
    }
    void note_draft_probs(bool from_sfx) {
        if (from_sfx) window_conf_.clear();
        else window_conf_.assign(conf_.begin(), conf_.begin() + n_draft_);
    }
    void stamp_before_commit() {}
    // each row's pick is the draw of its own index, whatever the width of the window
    bool commit(int keep, std::string& e, int phase) {
        if (phase != 2) return true;
        draws_ += (uint64_t) keep;
        moengine::model::ModelSession* s = &rt_.session();
        const moengine::model::Result r = s->decode_kept(&s, &keep, 1);
        if (!r.ok()) e = r.message;
        return r.ok();
    }
    void on_token(int32_t tok) {
        if (rt_.sfx) rt_.sfx->append(tok);
    }
    void count_round() {}
    // The next window's drafts start before this window's tokens go out, which run in their shadow.
    template <class After>
    bool draft_next(int T, int a, int e0, int, bool, bool, bool will_draft, After& after_launch) {
        n_draft_ = 0;
        hybrid_drafts_ = false;
        if (!will_draft || max_window() < 2 || ppl != nullptr) return true;
        // Skip launching the GPU drafter when prompt lookup already has a long high-confidence exact match at the new tail.
        if (rt_.sfx && ppl == nullptr && a >= e0) {
            int pre_match = 0;
            const int pre_k = rt_.sfx->propose_after(outv.data() + e0, (size_t) (a - e0 + 1), max_window() - 1, sbuf_.data(), &pre_match);
            if (pre_match >= 2 * moengine::spec::SuffixDrafter::LONG_ORDER && pre_k >= moengine::spec::SuffixDrafter::LONG_ORDER &&
                rt_.policy->lookup_rate(pre_match) >= 0.90) {
                after_launch();
                return true;
            }
        }
        const int n = drafts_ahead(T, max_window());
        bool hooked = false;
        const std::function<void()> hook = [&] { hooked = true; after_launch(); };
        rt_.session().set_draft_launch_hook(&hook);
        const moengine::model::Result dr = rt_.session().draft_begin(outv[(size_t) a], p + a + 1, n);
        rt_.session().set_draft_launch_hook(nullptr);
        if (!dr.ok()) {
            if (dr.status == moengine::model::Status::NotImplemented) return true;
            runtime_.err = dr.message;
            return false;
        }
        if (!hooked) after_launch();
        // room for every draft the session makes (a block drafter may make more than asked, the policy picks); a draft
        // no window can hold need not be made, but a lookup proposal is matched against the first
        const auto need = [this](const float* c, int j, int m) { return (j == 0 && rt_.sfx) || rt_.policy->may_verify(c, j, m); };
        if (moengine::model::Result r = rt_.session().draft_end(drafts_.data(), conf_.data(), max_window() - 1, n_draft_, need); !r.ok()) {
            runtime_.err = r.message;
            return false;
        }
        // Hybrid drafter -> suffix continuation: when confident drafts re-enter verbatim prompt text after an edit,
        // extend the window up to max_window() - 1 using the suffix index.
        if (rt_.sfx && ppl == nullptr && n_draft_ >= 3 && n_draft_ < max_window() - 1) {
            double joint = 1.0;
            for (int i = 0; i < n_draft_; ++i) joint *= (double) conf_[(size_t) i];
            if (joint >= 0.60) {
                int tail_match = 0;
                const int ext = rt_.sfx->propose_after(drafts_.data(), (size_t) n_draft_, max_window() - 1 - n_draft_,
                                                       drafts_.data() + n_draft_, &tail_match);
                if (ext > 0 && tail_match >= 6) {
                    const float q = (float) rt_.policy->lookup_rate(tail_match);
                    for (int j = 0; j < ext; ++j) conf_[(size_t) (n_draft_ + j)] = q;
                    n_draft_ += ext;
                    hybrid_drafts_ = true;
                }
            }
        }
        return true;
    }
    bool draft_fatal() const { return false; }
    void window_timing(int T, int a, bool from_sfx, Clock::time_point round0, Clock::time_point tw0, Clock::time_point tw1, Clock::time_point) {
        if (draft_log_ == nullptr) return;
        const auto msd = [](Clock::time_point x, Clock::time_point y) { return std::chrono::duration<double, std::milli>(y - x).count(); };
        std::fprintf(draft_log_, "W %d %d %d %.3f %.3f %.3f", T, a, from_sfx ? 1 : 0, msd(round0, tw0), msd(tw0, tw1), msd(tw1, Clock::now()));
        for (float c : window_conf_) std::fprintf(draft_log_, " %.4f", (double) c);
        std::fputc('\n', draft_log_);
    }
    bool window_parts(moengine::core::WindowParts& p) const { return rt_.session().window_parts(p); }
    bool window_cold() const { return rt_.session().window_cold(); }
    void observe_policy(bool from_sfx, int T, int a, int sfx_match, Clock::time_point round0) {
        if (ppl != nullptr) return;   // a quality gate's windows are forced, not drafted
        const moengine::model::ModelSession& s = rt_.session();
        const double ms = s.window_cold() ? 0.0 : std::chrono::duration<double, std::milli>(Clock::now() - round0).count() - s.window_capture_ms();
        if (from_sfx) rt_.policy->observe(true, T, a, sfx_match, ms);
        else rt_.policy->observe_window(window_conf_.data(), T, a, ms);
    }
    void mark_after_window() {}
    void mark_loop_end() {}
    void shed_low() { rt_.shed_if_low(); }
    void stamp_loop_end() {}
    void decode_end() {}

private:
    Flow prepare_image() override;
    Flow admit_room() override;
    Flow decode() override { return decode_loop(*this); }
    Flow make_room() override {
        const int64_t kv_need = std::max<int64_t>(n, incoming ? (int64_t) incoming->live.ids.size() : 0);
        runtime_.park_keep = slot_source;
        rt_.park_idle_for(rt_.active_slot(), kv_need);
        return Flow::proceed;
    }
    bool release_room() override {
        if (rt_.session().trim_kv(n + 4096) > 0) rt_.kv_ceiling_note();
        // a pooled session's cells past this request's prompt and first window go back to the pool, and the experts
        // take the room they leave
        rt_.session().kv_trim(std::min<int64_t>(n + max_window(), runtime_.o.max_context));
        rt_.session().kv_room_take();
        return true;
    }
    bool checkpoint_mount(const ConvCheckpoint& c) override {
        const moengine::model::Result r = rt_.restore_running_from(c.state_a, (int64_t) c.ids.size());
        if (!r.ok()) runtime_.err = r.message;
        return r.ok();
    }
    Flow set_sampling() override {
        hist_n = req_sp.penalty_last_n;
        const moengine::model::Result r = rt_.session().set_logit_bias(req_bias_present ? req_bias.data() : nullptr);
        if (!r.ok()) {
            std::printf("ERR %s\n", r.message.c_str());
            return Flow::next;
        }
        return Flow::proceed;
    }
    Flow read_to(int64_t to) override;
    Flow read_windows(int64_t to, int fw);
    moengine::model::Result read_beside(moengine::model::PrefillRequest& pr, bool& failed);
    bool yield_admission(int64_t chunk_rows = 0);
    Flow slot_bind() override { rt_.set_active(slot_b); return Flow::proceed; }
    // a slot's prompt lookup history: the conversation, then the token its first window feeds
    void slot_init(BSlot& sl) override {
        if (!rt_.lookup_on()) return;
        if (!sl.sfx)
            sl.sfx = std::make_unique<moengine::spec::SuffixDrafter>(std::max(1, runtime_.o.suffix_draft), 64,
                                                                   (size_t) runtime_.o.max_context + 4096);
        sl.sfx->sync(runtime_.live.data(), runtime_.live.size());
        sl.sfx->append(x);
    }
    Flow restore_image() override {
        const int64_t positions = (int64_t) incoming->live.ids.size();
        // a conversation stored by a build whose running state had another layout is read again, not mounted
        bool sized = incoming->live.state_a.size() == rt_.session().running_bytes();
        for (const ConvCheckpoint& c : incoming->checkpoints) sized = sized && c.state_a.size() == rt_.session().running_bytes();
        moengine::model::Result r =
            sized ? moengine::model::Result{}
                  : moengine::model::Result{moengine::model::Status::Error, "its running state has another size"};
        if (r.ok() && incoming->paged_kv) {
            if (!runtime_.ram_kv_pool || !runtime_.radix) {
                r = {moengine::model::Status::Error, "paged RAM KV pool unavailable"};
            } else {
                const int32_t B = (int32_t) runtime_.radix->tokens_per_block();
                const int32_t full_blocks = B > 0 ? (int32_t) (positions / B) : 0;
                if (full_blocks == 0) {
                    r = rt_.session().restore_kv_blocks(B, {}, incoming->tail_kv, positions);
                } else if ((int32_t) incoming->radix_block_hashes.size() != full_blocks) {
                    r = {moengine::model::Status::Error, "paged conversation missing block hashes"};
                } else {
                    const moengine::core::RadixFork fork = runtime_.radix->fork_prefix(
                        incoming->radix_block_hashes.data(), full_blocks, incoming->model_state.mod);
                    struct RestorePinGuard {
                        Runtime* rt;
                        moengine::core::RadixPin p;
                        ~RestorePinGuard() {
                            if (p != moengine::core::RadixKvTree::kNoPin) rt->radix_unpin(p);
                        }
                    } rpin{&runtime_, fork.pin};
                    std::vector<int32_t> pids;
                    if (fork.shared.blocks != full_blocks ||
                        !runtime_.radix->collect_pages(incoming->radix_block_hashes.data(), full_blocks,
                                                       incoming->model_state.mod, pids)) {
                        r = {moengine::model::Status::Error, "paged KV prefix was evicted from RAM pool"};
                    } else {
                        std::vector<const uint8_t*> ptrs;
                        ptrs.reserve(pids.size());
                        bool ok_ptrs = true;
                        for (int32_t id : pids) {
                            const uint8_t* ptr = runtime_.ram_kv_pool->page_ptr(id);
                            if (ptr == nullptr) {
                                ok_ptrs = false;
                                break;
                            }
                            ptrs.push_back(ptr);
                        }
                        if (!ok_ptrs) {
                            r = {moengine::model::Status::Error, "paged KV block pointer invalid"};
                        } else {
                            r = rt_.session().restore_kv_blocks(B, ptrs, incoming->tail_kv, positions);
                        }
                    }
                }
            }
        } else if (r.ok()) {
            r = rt_.session().restore_cells(incoming->kv, positions);
        }
        if (r.ok()) r = rt_.restore_running_from(incoming->live.state_a, positions);
        if (r.ok()) r = rt_.session().set_history(incoming->live.ids.data(), positions);
        if (!r.ok()) {
            moengine::log::warn("moengine serve", "conversation cache: restoring a parked conversation failed (%s); reading the prompt from the start", r.message.c_str());
            incoming.reset();
            runtime_.live.clear();
            runtime_.live_imgs.clear();
            runtime_.checks.clear();
            resume = 0;
            from_live = false;
        }
        return Flow::proceed;
    }
    void adopt_checkpoints() override { runtime_.checks = std::move(incoming->checkpoints); }
    bool slot_leave() override { rt_.set_active(0); return true; }
    void slot_set_sampling(int slot) override { rt_.set_slot_sampling(slot, req_sp); }
    Flow prompt_end() override {
        rt_.session().end_prompt();
        return Flow::proceed;
    }
    bool turn_checkpoint_at_last_token() const override { return true; }
    DoneCounts done_counts() override {
        const moengine::model::ModelSession::ExpertCounts c = rt_.session().expert_counts();
        DoneCounts dc;
        dc.hits = c.hits - counts0_.hits;
        dc.lookups = c.lookups - counts0_.lookups;
        dc.offloaded = c.offloaded - counts0_.offloaded;
        dc.file_blobs = c.files - counts0_.files;
        return dc;
    }
    void report_request(const DoneCounts& dc) override { report_expert_counts(dc); }

    void progress_line(const char* tag, int64_t at_pos) {
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - r0).count();
        moengine::protocol::emit("%s %lld %lld %.0f %.1f\n", tag, (long long) at_pos, (long long) n, ms,
                               ms > 0.0 ? 1000.0 * (double) (at_pos - resume) / ms : 0.0);
    }

    SessionRuntime& rt_;
    std::vector<Block> blocks_;
    std::vector<int32_t> history_;
    uint64_t draws_ = 0;
    bool own_drafts_ = false;
    bool hybrid_drafts_ = false;   // the window's drafts are the drafter's (fill_drafts), not a lookup proposal
    std::vector<int32_t> drafts_, sbuf_;
    std::vector<float> conf_, window_conf_;
    int n_draft_ = 0;
    FILE* draft_log_ = nullptr;
    moengine::model::ModelSession::ExpertCounts counts0_;
    std::string error_;
    bool refused_ = false;   // the last window was refused (Status::Refused): the request ends, the engine serves on
    size_t next_block_ = 0;
    double live_ms_ = -1e9;
};

Flow SessionRuntime::run_request() {
    SessionRequest request(*this);
    return request.execute();
}

// Slot `b` preempted: saves ONLY VRAM-resident layers + running state into the unified host RAM ledger (leaving
// already-host-resident ElasticHostArray planes untouched in place with 0 bytes copied) and returns VRAM pool pages.
bool SessionRuntime::swap_out(int b) {
    BSlot& sl = bs[(size_t) b];
    moengine::model::ModelSession& s = *sessions_[(size_t) b];
    const auto t0 = Clock::now();
    const bool vram_only = s.supports_vram_only_swap();
    const uint64_t need_bytes = (uint64_t) s.vram_swap_bytes(sl.p) + (uint64_t) s.running_bytes();
    // Enforce unified --ram-utilization ledger before allocating swap buffers: reclaim cold cached KV first so
    // preemption can never silently breach --ram-utilization.
    if (unified_host_kv_budget_bytes_ > 0) {
        const uint64_t used_now = active_host_kv_bytes() + cached_ram_kv_bytes() + swap_preempt_bytes();
        if (used_now + need_bytes > unified_host_kv_budget_bytes_) {
            const uint64_t excess = (used_now + need_bytes) - unified_host_kv_budget_bytes_;
            (void) reclaim_cold_ram_kv(excess);
        }
    }
    const uint64_t os_reserve = moengine::platform::ram_reserve();
    if (os_reserve > 0) {
        const uint64_t avail = moengine::platform::available_memory();
        if (avail < os_reserve + need_bytes) {
            (void) reclaim_cold_ram_kv((os_reserve + need_bytes) - avail);
            if (moengine::platform::available_memory() < os_reserve + need_bytes) {
                moengine::log::warn("moengine serve",
                                    "KV pool: slot %d swap preemption refused (RAM budget would breach %llu MiB OS floor; need %llu MiB)",
                                    b, (unsigned long long) (os_reserve >> 20), (unsigned long long) (need_bytes >> 20));
                return false;
            }
        }
    }
    // Capture running state BEFORE swap_out_vram_only trims VRAM pool pages (fixed arena holds recurrent/drafter state).
    moengine::core::RunningState rs;
    moengine::model::Result r = s.running_state(sl.p, true, rs);
    if (r.ok()) {
        sl.swap_state.resize(rs.bytes());
        std::copy(rs.head.begin(), rs.head.end(), sl.swap_state.begin());
        if (std::string e; !moengine::core::running_copy_out(rs, sl.swap_state.data(), e)) r = {moengine::model::Status::Error, e};
    }
    if (r.ok()) r = s.swap_out_vram_only(sl.swap, sl.p);
    if (!r.ok()) {
        moengine::log::warn("moengine serve", "KV pool: slot %d could not be preempted (%s)", b, r.message.c_str());
        sl.swap.clear();
        sl.swap_state.clear();
        return false;
    }
    sl.swapped = true;
    ++preempted_total_;
    rebalance_unified_ram_ledger();
    uint64_t copied_bytes = sl.swap_state.size();
    for (const auto& kv : sl.swap) copied_bytes += kv.bytes();
    const double swap_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    moengine::log::info("moengine serve",
                        "KV pool: slot %d preempted at %lld positions (%s, %.1f MiB copied in %.1f ms, %s)",
                        b, (long long) sl.p, vram_only ? "VRAM-only, host KV kept in place" : "all-VRAM",
                        (double) copied_bytes / 1048576.0, swap_ms, s.kv_pool_line().c_str());
    return true;
}

// A preempted slot back on the card when the pool backs its cells and its next window; false while it cannot.
bool SessionRuntime::swap_in(int b) {
    BSlot& sl = bs[(size_t) b];
    moengine::model::ModelSession& s = *sessions_[(size_t) b];
    const auto t0 = Clock::now();
    const bool vram_only = s.supports_vram_only_swap();
    const int64_t want = std::min<int64_t>(sl.p + s.max_window(), o.max_context);
    // idle conversations leave VRAM for it first (pool_back), as for any running slot
    if (pool_back(b, want, true).status == moengine::model::Status::Refused) return false;
    moengine::model::Result r = s.swap_in_vram_only(sl.swap, sl.p);
    if (r.status == moengine::model::Status::Refused) {
        moengine::log::info("moengine serve", "KV pool: slot %d swap_in deferred (%s)", b, r.message.c_str());
        return false;
    }
    moengine::core::RunningState rs;
    if (r.ok()) r = s.running_state(sl.p, false, rs);
    if (r.ok() && rs.bytes() != sl.swap_state.size()) r = {moengine::model::Status::Error, "the running state's size"};
    if (std::string e; r.ok() && !moengine::core::running_copy_in(rs, sl.swap_state.data(), e)) r = {moengine::model::Status::Error, e};
    if (r.ok()) r = s.running_restored(sl.p, sl.swap_state.data());
    if (r.ok() && (int64_t) sl.ids.size() >= sl.p) r = s.set_history(sl.ids.data(), sl.p);
    if (!r.ok()) {
        if (r.status == moengine::model::Status::Refused) {
            moengine::log::info("moengine serve", "KV pool: slot %d swap_in deferred (%s)", b, r.message.c_str());
            return false;
        }
        moengine::log::warn("moengine serve", "KV pool: slot %d could not resume (%s); ending slot", b, r.message.c_str());
        s.end_prompt();
        sl.swap.clear();
        sl.swap_state.clear();
        sl.swapped = false;
        end_slot(b, "error");
        return false;
    }
    sl.swap.clear();
    sl.swap_state.clear();
    sl.swapped = false;
    rebalance_unified_ram_ledger();
    const double swap_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    moengine::log::info("moengine serve", "KV pool: slot %d resumes at %lld positions (%s in %.1f ms, %s)", b,
                        (long long) sl.p, vram_only ? "VRAM-only" : "all-VRAM", swap_ms, s.kv_pool_line().c_str());
    return true;
}
void SessionRuntime::sched_note() {
    int running = 0, swapped = 0;
    std::string which;
    for (size_t b = 0; b < bs.size(); ++b) {
        const BSlot& sl = bs[b];
        running += sl.active && !sl.swapped;
        if (sl.active && sl.swapped) {
            ++swapped;
            which += (which.empty() ? "" : ",") + std::to_string(b);
        }
    }
    if (running == sched_running_ && swapped == sched_swapped_) return;
    sched_running_ = running;
    sched_swapped_ = swapped;
    const auto info = !sessions_.empty() ? sessions_[0]->kv_admission_info() : moengine::model::ModelSession::KvAdmissionInfo{};
    const int64_t kv_free = info.vram_total_tokens > 0
        ? info.vram_free_tokens
        : (info.host_offload ? info.host_free_tokens : 0);
    const int64_t kv_total = info.vram_total_tokens > 0
        ? info.vram_total_tokens
        : (info.host_offload ? info.host_total_tokens : 0);
    std::printf("INFO running=%d preempted=%d preemptions=%lld preempted_slots=%s "
                "kv_free_tokens=%lld kv_total_tokens=%lld host_kv_used_mib=%llu swap_preempt_mib=%llu\n",
                running, swapped, (long long) preempted_total_, which.empty() ? "-" : which.c_str(),
                (long long) kv_free, (long long) kv_total,
                (unsigned long long) (active_host_kv_bytes() >> 20),
                (unsigned long long) (swap_preempt_bytes() >> 20));
    std::fflush(stdout);
}

// Every active slot's next window backed from the KV pool, the longest running first. Preempted slots resume first, oldest
// first, as the pool has room. A slot the pool cannot back preempts the newest running slot (its cells to RAM) and asks
// again; when nothing newer is left to preempt it sits out the round. When none can run, the newest such request ends
// (finish `room`): its conversation stays cached, so the next round's room comes from it.
bool SessionRuntime::next_batch_window() {
    std::vector<int> order;
    for (int b = 0; b < (int) bs.size(); ++b)
        if (bs[(size_t) b].active) order.push_back(b);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return bs[(size_t) a].t0 < bs[(size_t) b].t0; });
    for (const int b : order) {   // preempted slots resume oldest first; a younger one waits behind an older one
        BSlot& sl = bs[(size_t) b];
        if (!sl.swapped) continue;
        if (sl.stop) {   // a stopped request ends without coming back (end_slot drops its swapped state and cache)
            end_slot(b, "cancel");
            continue;
        }
        if (!swap_in(b) && sl.active && sl.swapped) break;
    }
    std::vector<uint8_t> was = std::move(pool_ready_);
    pool_ready_.assign(bs.size(), 1);
    int ready = 0, newest = -1;
    for (const int b : order) {
        if (pipeline_slot_inflight(b)) {   // already backed before stage 0 and currently running on card 1
            ++ready;
            continue;
        }
        const BSlot& sl = bs[(size_t) b];
        if (!sl.active) continue;
        if (sl.swapped) {
            pool_ready_[(size_t) b] = 0;
            continue;
        }
        const int64_t want = std::min<int64_t>(sl.p + sessions_[(size_t) b]->max_window(), o.max_context);
        moengine::model::Result r = pool_back(b, want, true);
        // swap preemption: the newest running slot (younger than this one) gives its pages back, until this one fits
        for (auto it = order.rbegin(); r.status == moengine::model::Status::Refused && it != order.rend() && *it != b; ++it) {
            const BSlot& y = bs[(size_t) *it];
            if (!y.active || y.swapped || !swap_out(*it)) continue;
            r = pool_back(b, want, true);
        }
        const bool waited = (size_t) b < was.size() && !was[(size_t) b];
        if (r.ok()) {
            if (waited) moengine::log::info("moengine serve", "KV pool: slot %d goes on at %lld positions", b, (long long) sl.p);
            ++ready;
            continue;
        }
        if (r.status != moengine::model::Status::Refused) {
            std::printf("ERR %s\n", r.message.c_str());
            return false;
        }
        if (sl.stop) {   // a stopped request that cannot run its window ends here
            end_slot(b, "cancel");
            continue;
        }
        pool_ready_[(size_t) b] = 0;
        newest = b;
        if (!waited) moengine::log::info("moengine serve", "KV pool: slot %d waits at %lld positions for room (%s)", b, (long long) sl.p,
                                       r.message.c_str());
    }
    if (ready == 0 && newest >= 0) {
        moengine::log::warn("moengine serve", "KV pool: every running slot waits for room; slot %d's request ends at %lld positions",
                          newest, (long long) bs[(size_t) newest].p);
        end_slot(newest, "room");
        pool_ready_[(size_t) newest] = 1;
        std::fflush(stdout);
        sched_note();
        return true;
    }
    const bool ok = batch_round();
    sched_note();
    return ok;
}

// A request's prompt and first window backed from the KV pool before anything moves for it.
// Strict vLLM-style FCFS + dual-guard admission (Issue #241):
//   - Running slots are NEVER preempted by newly arriving requests (no newcomer preemption).
//   - When running >= 1, both the 90% utilization watermark and min(max_new, 8192) decode cushion must pass
//     for both VRAM KV and unified host KV (bypassed at running == 0 so a lone max-context request always runs).
//   - Refused batch admissions emit `BWAIT <slot> free_kv=<admittable> total_kv=<total>` for bounded backfilling.
Flow SessionRequest::admit_room() {
    const int b = runtime_.solo_slot >= 0 ? runtime_.solo_slot : runtime_.admit_slot >= 0 ? runtime_.admit_slot : 0;
    const int cap = ppl != nullptr ? max_verify_window() : max_window();
    const int64_t want = std::min<int64_t>(n + cap, runtime_.o.max_context);
    const bool batch = runtime_.admit_slot >= 0;
    const int64_t req_max_new = batch ? (int64_t) runtime_.admit_max_new : (int64_t) max_new;

    int running = 0;
    for (const BSlot& sl : rt_.bs) {
        if (sl.active) ++running;
    }

    int64_t bwait_free_kv = 0;
    int64_t bwait_total_kv = 0;
    moengine::model::Result r;
    if (batch && rt_.pool_waiting() > 0) {
        r = {moengine::model::Status::Refused, "running slots wait for room"};
    } else if (batch && running >= 1) {
        const moengine::model::ModelSession& s = rt_.slot_session(b);
        const auto info = s.kv_admission_info();
        // Account for prefix reuse already backed in slot `b` AND reclaimable idle cached slots so idle
        // conversations never falsely trigger BWAIT.
        int64_t reused_in_b = 0;
        if (b >= 0 && b < (int) rt_.bs.size() && rt_.bs[(size_t) b].cached && !rt_.bs[(size_t) b].active &&
            !rt_.bs[(size_t) b].ids.empty()) {
            const auto& held = rt_.bs[(size_t) b].ids;
            const int64_t lim = std::min<int64_t>((int64_t) held.size(), n - 1);
            int64_t k = 0;
            while (k < lim && held[(size_t) k] == (int32_t) ids[(size_t) k]) ++k;
            reused_in_b = k;
        }
        int64_t reclaim_vram_tok = 0;
        uint64_t reclaim_host_bytes = 0;
        for (int i = 0; i < (int) rt_.bs.size(); ++i) {
            const BSlot& sl = rt_.bs[(size_t) i];
            if (sl.active || sl.partial || !sl.cached) continue;
            if (i == b && reused_in_b > 0) continue;   // slot b's prefix is reused, not evicted
            const auto si = rt_.slot_session(i).kv_admission_info();
            reclaim_vram_tok += si.slot_vram_backed_tokens;
            reclaim_host_bytes += rt_.slot_session(i).host_kv_bytes();
        }
        const int64_t already_vram = std::min<int64_t>(reused_in_b, info.slot_vram_backed_tokens);
        const int64_t uncached_vram = std::max<int64_t>(0, n - already_vram);

        moengine::program::KvAdmissionQuery q{};
        q.running_slots = running;
        q.uncached_prompt_tokens = uncached_vram;
        q.max_new = req_max_new;
        q.verify_window = cap;
        q.max_context = runtime_.o.max_context;
        q.vram_pooled = info.pooled && info.vram_total_tokens > 0;
        q.vram_total_tokens = info.vram_total_tokens;
        q.vram_free_tokens = std::min<int64_t>(info.vram_total_tokens, info.vram_free_tokens + reclaim_vram_tok);

        if (info.host_offload && info.host_bytes_per_token > 0) {
            const uint64_t swap_b = runtime_.swap_preempt_bytes();
            const uint64_t unified_cap = runtime_.unified_host_kv_budget_bytes_ > swap_b
                ? (runtime_.unified_host_kv_budget_bytes_ - swap_b)
                : 0;
            const uint64_t host_budget_b = std::max<uint64_t>(info.host_budget_bytes, unified_cap);
            const uint64_t active_host_b = rt_.active_host_kv_bytes();
            const uint64_t eff_host_used_b = active_host_b > reclaim_host_bytes ? (active_host_b - reclaim_host_bytes) : 0;
            const uint64_t eff_host_free_b = host_budget_b > eff_host_used_b ? (host_budget_b - eff_host_used_b) : 0;
            q.host_offload = true;
            q.host_total_tokens = (int64_t) (host_budget_b / info.host_bytes_per_token);
            q.host_free_tokens = (int64_t) (eff_host_free_b / info.host_bytes_per_token);
        }

        const moengine::program::KvAdmissionVerdict verdict = moengine::program::evaluate_kv_admission(q);
        bwait_free_kv = verdict.effective_free_tokens;
        bwait_total_kv = q.vram_pooled && q.host_offload
            ? std::min(q.vram_total_tokens, q.host_total_tokens)
            : (q.vram_pooled ? q.vram_total_tokens : q.host_total_tokens);

        if (!verdict.admit) {
            r = {moengine::model::Status::Refused, verdict.reason};
        } else {
            r = rt_.pool_back(b, want, b != 0);
        }
    } else {
        r = rt_.pool_back(b, want, b != 0);
    }

    if (r.ok()) return Flow::proceed;
    if (r.status != moengine::model::Status::Refused) {
        std::printf("ERR %s\n", r.message.c_str());
        return Flow::error;
    }
    if (batch && rt_.batch_running()) {
        if (bwait_total_kv == 0) {
            const auto info = rt_.slot_session(b).kv_admission_info();
            bwait_total_kv = info.vram_total_tokens;
            bwait_free_kv = moengine::program::watermark_admittable_tokens(info.vram_total_tokens, info.vram_free_tokens);
        }
        moengine::log::info("moengine serve", "KV pool: a request of %lld tokens waits for slot %d (%s; free_kv=%lld)",
                            (long long) n, b, r.message.c_str(), (long long) bwait_free_kv);
        std::printf("BWAIT %d free_kv=%lld total_kv=%lld\n", b, (long long) bwait_free_kv, (long long) bwait_total_kv);
        runtime_.admit_slot = -1;
    } else {
        std::printf("ERR the KV pool has no room for this prompt (%s)\n", r.message.c_str());
    }
    return Flow::next;
}

// Each run of pad tokens takes the next picture's rows from the request's embeddings file.
Flow SessionRequest::prepare_image() {
    if (const Flow flow = begin_quality_gate(runtime_.o.ppl_base, runtime_.o.ppl_out, max_verify_window()); flow != Flow::proceed) return flow;
    if (!geni) return Flow::proceed;
    std::string bad;
    if (n <= 0) bad = "empty prompt";
    std::FILE* ef = bad.empty() ? moengine::platform::open_file_utf8(emb_path, "rb") : nullptr;
    if (bad.empty() && ef == nullptr) bad = "cannot open " + emb_path;
    if (bad.empty()) {
        bad = parse_image_blocks(ids.data(), n, runtime_.o.image_pad_id, runtime_.o.video_pad_id,
                                 rt_.desc().n_embd, ef, blocks_, runtime_.req_imgs,
                                 [](const void* data, size_t bytes, uint64_t seed) { return fnv1a(data, bytes, seed); });
    }
    if (ef != nullptr) std::fclose(ef);
    if (!bad.empty()) {
        std::printf("ERR %s\n", bad.c_str());
        std::fflush(stdout);
        return Flow::next;
    }
    return Flow::proceed;
}

// Positions at..to: text through the model's prompt path, or a short part before the last token as decode windows,
// pictures as rows, then the checkpoint of a turn or root part.
Flow SessionRequest::read_to(int64_t to) {
    // A shorter admitted request can still owe its first windows. Give it a bounded turn before the parked read.
    if (at == read_from && resumed_partial && rt_.session().prefill_yieldable()) {
        if (!prompt_first_windows(rt_.bs, [&] { return runtime_.halted(); },
                                  [&] { return rt_.prompt_window_ready(); },
                                  [&] { return rt_.next_batch_window(); })) return Flow::error;
        if (runtime_.halted()) { cancelled = true; return Flow::quit; }
    }
    if (at == read_from)
        for (next_block_ = 0; next_block_ < blocks_.size() && blocks_[next_block_].at < at;) ++next_block_;
    const int fw = rt_.session().prompt_fold_window();
    if (fw > 1 && to == n - 1 && to > at && to - at <= kWindowReadMax && next_block_ >= blocks_.size() && ppl == nullptr) {
        // the slot reads it in the batch windows, its turn checkpoint after them; slot 0 too, being the solo session
        if (batch_first || (runtime_.slot0_solo() && runtime_.admit_slot == 0)) {
            batch_first = true;
            defer_read = at;
            fold_p0 = at;
            at = to;
            return Flow::proceed;
        }
        if (const Flow flow = read_windows(to, fw); flow != Flow::proceed) return flow;
    }
    // A fresh picture may have used the first turn to encode. Its short prompt can ask again after that.
    int yield_slot = runtime_.solo_slot;
    if (yield_slot < 0 && geni && resumed_partial) yield_slot = runtime_.admit_slot;
    const bool can_yield = yield_slot >= 0 && runtime_.o.prompt_cache > 0 && ppl == nullptr &&
                           !rt_.bs[(size_t) yield_slot].active && rt_.session().prefill_yieldable();
    const auto yield_requested = [&] {
        std::lock_guard<std::mutex> lock(runtime_.in_mu);
        return prompt_yield_queue(runtime_.in_lines, yield_slot);
    };
    const auto park_prompt = [&](int64_t chunk_rows) {
        BSlot& sl = rt_.bs[(size_t) yield_slot];
        sl.ids.assign(ids32.begin(), ids32.begin() + at);
        sl.cached = true;
        sl.partial = true;
        sl.partial_from0 = read_from == 0 || resumed_from0;
        sl.partial_chunk = chunk_rows;
        sl.partial_prompt = ids32;
        sl.partial_imgs = runtime_.req_imgs;
        sl.state = runtime_.live_state;
        sl.imgs = runtime_.imgs_below(runtime_.req_imgs, at);
        sl.checks = runtime_.checks;
        runtime_.live = sl.ids;
        runtime_.live_imgs = sl.imgs;
        runtime_.live_ok = true;
        runtime_.pp_reached = at;
        yielded_at = at;
        yielded_slot = yield_slot;
        cancelled = true;
        moengine::log::info("moengine batch", "the prompt read gives way at %lld of %lld tokens; slot %d holds it",
                          (long long) at, (long long) n, yielded_slot);
        return Flow::quit;
    };
    bool after_image = false;
    while (at < to) {
        const bool image = next_block_ < blocks_.size() && blocks_[next_block_].at == at;
        after_image = image;
        moengine::model::Result r;
        if (image) {
            const Block& b = blocks_[next_block_++];
            r = rt_.session().prefill_embeddings(b.rows.data(), b.n_rows, at, b.grid);
            at += b.n_rows;
        } else {
            const int64_t text_end = next_block_ < blocks_.size() ? std::min(to, blocks_[next_block_].at) : to;
            // a batch admission of a model that reads beside the windows reads one chunk of the canonical grid at a time (it
            // ends at the next multiple of the chunk), also with no slot decoding: a shorter request that arrives meanwhile
            // may still have it give way (BYIELD)
            const auto idle = [&] { return !rt_.bs[(size_t) rt_.active_slot()].active; };
            const PromptGridSlice gs = plan_prompt_grid(
                at, text_end, (rt_.batch_on() || runtime_.admit_slot > 0) && idle(), rt_.batch_running(),
                rt_.session().prefill_window_rows(), rt_.session().prefill_alone_rows(),
                rt_.session().prefill_beside_rows());
            const int grid = gs.grid;
            const int64_t end = gs.end;
            moengine::model::PrefillRequest pr;
            pr.tokens = ids32.data() + at;
            pr.n_tokens = (int) (end - at);
            pr.pos = at;
            pr.total_tokens = (int) (n - 1 - at);
            pr.rows_after = to - end;
            pr.more = end < n - 1;
            if (gs.next_n > 0) {
                pr.next_tokens = ids32.data() + end;
                pr.next_n = gs.next_n;
            }
            const int64_t base = at;
            pr.progress = [this, base](int k) {
                runtime_.pp_reached = std::max(runtime_.pp_reached, base + k);
                progress_line("PP", base + k);
                moengine::core::progress_beat();
            };
            pr.live = [this, base](int k) {
                moengine::core::progress_beat();
                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - r0).count();
                if (ms - live_ms_ < 500.0 && ms >= live_ms_) return;
                live_ms_ = ms;
                progress_line("PL", base + k);
            };
            pr.stop = [this] { return runtime_.halted(); };
            moengine::model::PrefillYield give_way;
            pr.chunk_rows = (int) resumed_chunk;
            if (can_yield) {
                give_way.requested = [&](int read, int chunk_rows) {
                    return end - base - read > std::max<int64_t>(chunk_rows, kWindowReadMax) && yield_requested();
                };
                pr.yield = &give_way;
            }
            const auto start = end < text_end ? Clock::now() : Clock::time_point{};
            // beside running slots the chunk reads while their windows go on (read_beside); alone, or a chunk shorter than
            // the model reads beside, it reads at once and the windows run after it
            const bool beside = gs.beside;
            pr.between = gs.between;
            pr.others = rt_.batch_running();
            bool failed = false;
            {
                const moengine::core::trace::Scope cs(moengine::core::trace::Site::prefill_chunk);
                r = beside ? read_beside(pr, failed) : rt_.session().prefill_chunk(pr);
            }
            if (failed) return Flow::error;
            if (r.ok() && give_way.tokens > 0 && !runtime_.halted()) {
                at = base + give_way.tokens;
                return park_prompt(give_way.chunk_rows);
            }
            if (beside && r.ok()) progress_line("PP", end);
            if (!runtime_.halted()) {
                at = end;
                resumed_chunk = 0;
                // a shorter request waits (BYIELD): the read gives way at this chunk's end, its part kept in its slot
                if (r.ok() && grid > 0 && at < text_end && yield_admission(grid)) return Flow::quit;
                if (r.ok() && at < text_end && !beside) {
                    int active_decode = 0;
                    for (const auto& s : rt_.bs)
                        if (s.active) ++active_decode;
                    if (!prompt_decode_windows(start, [&] { return rt_.prompt_window_ready(); },
                                               [&] { return rt_.next_batch_window(); }, active_decode)) return Flow::error;
                    if (!rt_.drain_split_pipeline()) return Flow::error;
                    if (runtime_.halted()) { cancelled = true; return Flow::quit; }
                    continue;   // the synchronized chunk already reported its progress
                }
            }
        }
        if (r.status == moengine::model::Status::Refused) {   // no room for this prompt: the engine serves on
            rt_.session().end_prompt();
            // beside running slots the room comes back when one ends: the admission waits for it (BWAIT, as admit_room's)
            if (runtime_.admit_slot >= 0 && rt_.batch_running()) {
                moengine::log::info("moengine serve", "a request of %lld tokens waits for room at %lld (%s)", (long long) n,
                                  (long long) at, r.message.c_str());
                std::printf("BWAIT %d\n", runtime_.admit_slot);
                runtime_.admit_slot = -1;
                return Flow::next;
            }
            moengine::log::warn("moengine serve", "%s", r.message.c_str());
            std::printf("ERR %s\n", r.message.c_str());
            return Flow::next;
        }
        if (!r.ok()) {
            moengine::log::error("moengine serve", "%s", r.message.c_str());
            std::printf("ERR %s\n", r.message.c_str());
            return Flow::error;
        }
        if (runtime_.halted()) { cancelled = true; return Flow::quit; }
        runtime_.pp_reached = std::max(runtime_.pp_reached, at);
        progress_line("PP", at);
        // The full projected block has landed. Keep the image and its state together.
        if (image && at < to && can_yield && n - 1 - at > kWindowReadMax && yield_requested()) return park_prompt(0);
    }
    if (part_checkpoint(to) &&
        !rt_.checkpoint_at(to, to == root_at ? ConvCheckpoint::kRoot : ConvCheckpoint::kTurnEnd, ids)) {
        std::printf("ERR saving a conversation checkpoint failed: %s\n", runtime_.err.c_str());
        return Flow::error;
    }
    if (after_image && can_yield && n - 1 - at > kWindowReadMax && !runtime_.halted() && yield_requested()) return park_prompt(0);
    return Flow::proceed;
}

// One chunk of a batch admission's prompt read beside the running slots: the chunk runs on a worker thread (its kernels on
// the model's prompt stream, at the lowest priority) while this thread runs the slots' windows (at the greatest), so the
// slots go on decoding and the chunk takes what the card has left. The chunk and the windows share no scratch and no
// session, so every row's bits are those of the same work run alone. `failed`: a window failed (its ERR is out).
moengine::model::Result SessionRequest::read_beside(moengine::model::PrefillRequest& pr, bool& failed) {
    moengine::model::ModelSession& ses = rt_.session();
    moengine::model::PrefillRequest req = pr;
    std::atomic<int64_t> reached{-1};
    const int64_t base = pr.pos;
    req.progress = [&reached, base](int k) { reached.store(base + k); };
    req.live = nullptr;
    req.stop = nullptr;
    req.beside = true;
    std::atomic<bool> done{false};
    moengine::model::Result res;
    std::thread worker([&] {   // (a session makes its own card current for a prompt read, on any thread)
        res = ses.prefill_chunk(req);
        done.store(true, std::memory_order_release);
    });
    moengine::model::batch_capture_held().store(true);
    struct Release {
        ~Release() { moengine::model::batch_capture_held().store(false); }
    } release;
    // each step: the running slots' round first, then the chunk takes the step's budget (model::step_tokens)
    auto& credit = moengine::model::beside_credit();
    credit.store(moengine::model::step_tokens(rt_.last_round_rows));
    moengine::model::beside_waiting().store(false);
    while (!done.load(std::memory_order_acquire)) {
        if (!failed && rt_.batch_running() && rt_.beside_window_ready()) {
            // the next round once the chunk has spent most of this step's share (or waits for credit): its last slices
            // overlap the round
            if (!moengine::model::beside_waiting().load(std::memory_order_acquire) &&
                credit.load(std::memory_order_acquire) > moengine::model::step_tokens(rt_.last_round_rows) / 4) {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
                continue;
            }
            if (!rt_.next_batch_window()) failed = true;
            credit.fetch_add(moengine::model::step_tokens(rt_.last_round_rows));
            moengine::core::progress_beat();
        } else {
            credit.store(INT64_MAX / 2);   // nothing decodes: the chunk runs on unpaced
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
    }
    worker.join();
    credit.store(0);
    if (const int64_t k = reached.load(); k >= 0) runtime_.pp_reached = std::max(runtime_.pp_reached, k);
    return res;
}

// A batch admission's read gives way to a shorter waiting request when the server asks (BYIELD <slot>): the slot keeps the
// prompt read so far (cells and running state at `at`, a chunk boundary of the canonical grid), marked partial, and the
// same request goes on from there when it is admitted again (request_restore.cpp), reading the same chunks it would have.
bool SessionRequest::yield_admission(int64_t chunk_rows) {
    const int b = runtime_.admit_slot;
    if (b <= 0 || ppl != nullptr) return false;   // slot 0 is the solo session's
    {
        std::lock_guard<std::mutex> lk(runtime_.in_mu);
        const std::string want = "BYIELD " + std::to_string(b);
        auto it = std::find(runtime_.in_lines.begin(), runtime_.in_lines.end(), want);
        if (it == runtime_.in_lines.end()) return false;
        runtime_.in_lines.erase(it);
    }
    BSlot& sb = runtime_.bs[(size_t) b];
    if (sb.radix_pin != moengine::core::RadixKvTree::kNoPin) runtime_.radix_unpin(sb.radix_pin);
    auto sfx = std::move(sb.sfx);
    sb = BSlot{};
    sb.sfx = std::move(sfx);
    sb.ids.assign(ids32.begin(), ids32.begin() + at);
    sb.imgs = runtime_.imgs_below(runtime_.req_imgs, at);
    sb.state = runtime_.live_state;
    sb.cached = true;
    sb.partial = true;
    sb.partial_from0 = read_from == 0 || resumed_from0;
    sb.partial_chunk = chunk_rows;
    sb.partial_prompt = ids32;
    sb.partial_imgs = runtime_.req_imgs;
    sb.checks = runtime_.checks;
    sb.idle_busy = runtime_.busy_now();
    yielded_at = at;
    yielded_slot = b;
    cancelled = true;
    rt_.session().end_prompt();
    moengine::log::info("moengine serve", "slot %d's read gives way at %lld of %lld tokens", b, (long long) at, (long long) n);
    return true;
}

// Positions at..to as decode windows of up to `fw` rows, every row a prompt token: the rows a batch slot reads for the
// same prompt (BSlot::pend), so the cells are the same either way.
Flow SessionRequest::read_windows(int64_t to, int fw) {
    int32_t pick = 0;
    moengine::model::ModelSession* s = &rt_.session();
    while (at < to) {
        int keep = (int) std::min<int64_t>(fw, to - at);
        moengine::model::DecodeRequest d;
        d.tokens = ids32.data() + at;
        d.n_tokens = keep;
        d.pos = at;
        d.next_token = &pick;
        moengine::model::Result r = s->decode_window(d);
        if (r.ok()) r = s->decode_kept(&s, &keep, 1);
        if (!r.ok()) {
            moengine::log::error("moengine serve", "%s", r.message.c_str());
            std::printf("ERR %s\n", r.message.c_str());
            return Flow::error;
        }
        at += keep;
        runtime_.pp_reached = std::max(runtime_.pp_reached, at);
        progress_line("PP", at);
        if (runtime_.halted()) { cancelled = true; return Flow::quit; }
    }
    return Flow::proceed;
}

// ENC <image> <out> [<image> <out> ...]: one `ENC OK <n> <nx> <ny> <ms>` per image, or one `ENC ERR <message>`.
// ENCV <video> <out> [k=v ...] (a model that reads the shared preprocessor's patches): one `ENC OK <groups> <nx> <ny>
// <ms> <time,time,...>`, the file holding one record per two-frame group.
void SessionRuntime::enc_command(const std::string& cmd) {
    const bool video = cmd.rfind("ENCV ", 0) == 0;
    std::vector<std::string> replies;
    std::string fail;
    const auto ms_since = [](Clock::time_point t) { return (int) std::chrono::duration<double, std::milli>(Clock::now() - t).count(); };
    const auto write_record = [&](std::FILE* fo, const std::vector<float>& rows, int n, moengine::model::ImageGrid grid) {
        const int32_t width = n > 0 ? (int32_t) (rows.size() / (size_t) n) : 0;
        const int32_t hdr[5] = {kEmbeddingsMagic, n, grid.nx, grid.ny, width};
        return std::fwrite(hdr, sizeof hdr, 1, fo) == 1 && std::fwrite(rows.data(), sizeof(float), rows.size(), fo) == rows.size();
    };
    if (video) {
        std::string vpath, opath;
        moengine::vision::VideoOptions vo;
        const moengine::vision::Geometry geo;
        vo.group_tokens = geo.max_tokens;
        moengine::vision::Video v;
        const auto te = Clock::now();
        if (!session().reads_patches()) fail = "this model reads no video";
        else if (!moengine::vision::parse_encv(cmd, vpath, opath, vo, fail)) {
        } else if (!moengine::vision::read_video(vpath, vo, v, fail)) {
        } else {
            std::vector<float> patches, rows;
            moengine::vision::patchify_video(v.frames, (int) v.indices.size(), v.canvas, geo, patches);
            const int groups = v.groups(), nx = v.canvas.w / 32, ny = v.canvas.h / 32;
            if (groups <= 0) {
                fail = "video has no frames";
            } else {
                const size_t per = patches.size() / (size_t) groups;
                std::FILE* fo = moengine::platform::open_file_utf8(opath, "wb");
                const int we = errno;                       // the code from the failed open, taken at the failing call
                if (!fo) fail = "cannot write " + opath + " (errno " + std::to_string(we) + ")";
                for (int gi = 0; fail.empty() && gi < groups; ++gi) {
                    const std::vector<float> part(patches.begin() + (ptrdiff_t) (gi * per), patches.begin() + (ptrdiff_t) ((gi + 1) * per));
                    const moengine::model::Result er = session().encode_patches(part, v.canvas.w, v.canvas.h, rows);
                    if (!er.ok()) fail = er.message;
                    else if (!write_record(fo, rows, nx * ny, {nx, ny})) fail = "short write to " + opath;
                }
                if (fo) std::fclose(fo);
                if (fail.empty())
                    replies.push_back("ENC OK " + std::to_string(groups) + " " + std::to_string(nx) + " " + std::to_string(ny) + " " +
                                      std::to_string(ms_since(te)) + " " +
                                      moengine::vision::times_text(moengine::vision::group_times(v.indices, v.fps)));
            }
        }
    } else {
        std::istringstream in(cmd);
        std::string word;
        in >> word;
        std::vector<std::string> words;
        while (in >> word) words.push_back(word);
        if (words.empty() || words.size() % 2 != 0) fail = "expected: ENC <image> <out> ...";
        for (size_t i = 0; i + 1 < words.size() && fail.empty(); i += 2) {
            std::vector<uint8_t> bytes;
            if (std::FILE* fi = moengine::platform::open_file_utf8(words[i], "rb")) {
                uint8_t buf[16384];
                for (size_t got = 0; (got = std::fread(buf, 1, sizeof buf, fi)) > 0;)
                    bytes.insert(bytes.end(), buf, buf + got);
                std::fclose(fi);
            }
            std::vector<float> rows;
            int rows_n = 0;
            moengine::model::ImageGrid grid;
            const auto te = Clock::now();
            const moengine::model::Result er = bytes.empty() ? moengine::model::Result{moengine::model::Status::Error, "cannot read the image " + words[i]}
                                                           : session().encode_image(bytes.data(), bytes.size(), rows, rows_n, grid);
            if (!er.ok()) { fail = er.message; break; }
            std::FILE* fo = moengine::platform::open_file_utf8(words[i + 1], "wb");
            const int we = errno;                           // the code from the failed open, before write_record/fclose touch it
            const bool ok = fo && write_record(fo, rows, rows_n, grid);
            if (fo) std::fclose(fo);
            if (!ok) { fail = "cannot write " + words[i + 1] + (fo ? "" : " (errno " + std::to_string(we) + ")"); break; }
            replies.push_back("ENC OK " + std::to_string(rows_n) + " " + std::to_string(grid.nx) + " " + std::to_string(grid.ny) + " " +
                              std::to_string(ms_since(te)));
        }
    }
    session().images_done();
    if (!fail.empty()) std::printf("ENC ERR %s\n", fail.c_str());
    else for (const std::string& r : replies) std::printf("%s\n", r.c_str());
    std::fflush(stdout);
}

}  // namespace

int run_session(CommonOptions& o, const moengine::core::ModelFile& file, const moengine::model::ModelAdapter& adapter,
                moengine::model::Started& started) {
    std::string err;
    SessionRuntime runtime(o, file, err, started);
    const moengine::core::GpuLeftRunningExit left_running;
    runtime.pre_ = adapter.pretokenizer();
    runtime.pres_ = adapter.pretokenizers();
    return runtime.execute();
}

}  // namespace moengine::program::serve
