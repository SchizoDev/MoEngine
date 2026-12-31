#include "moengine/prefill/moe_mxfp8.hpp"
// The whole start of a Flash-Next engine, in order: its stack frames hold the resources while the server runs.
#include <cuda_runtime.h>

#include "moengine/core/diag.hpp"
#include "moengine/core/cuda_cc.hpp"
#include "moengine/core/device.hpp"
#include "moengine/core/prompt_stage.hpp"
#include "moengine/core/shipped_profiles.hpp"
#if defined(MOENGINE_PLUGIN_GGUF)
#include "moengine/artifact/model_file_gguf_view.hpp"
#endif
#include "moengine/core/quant_types.hpp"
#if defined(MOENGINE_PLUGIN_EXL3)
#include "moengine/kernels/exl3_kernels.hpp"
#endif
#include "moengine/safetensors/virtual_pack.hpp"
#include "moengine/models/qwen4exp/shared_names.hpp"
#include "moengine/models/qwen4exp/load/safetensors_source.hpp"
#include "moengine/safetensors/checkpoint_probe.hpp"
#include "moengine/platform/compiler.hpp"
#include "moengine/platform/file.hpp"
#include "moengine/program/context.hpp"
#include "moengine/program/qwen_forms.hpp"
#include "context.hpp"
#include "../../../program/generate/run.hpp"
#include "models/qwen4exp/adapter.hpp"
#include "models/qwen4exp/meta.hpp"

#include <exception>

namespace moengine::models::qwen4exp {

int run_engine(Options& o, std::vector<program::GpuCard>& chosen_cards) {
    using namespace moengine::models::qwen4exp::generate;
    Context context;
    std::string& ppl_base = o.ppl_base;
    std::string& ppl_out = o.ppl_out;
    moengine::core::ModelSources srcs;
    moengine::core::ModelFile model_file;
    bool dense_pack = false;   // no routed experts: none of the expert tiers, cache, pool or peers exist
    // A Hugging Face checkpoint directory is not a model pack.  The pack reader would only say "no such file", so the
    // checkpoint is opened by the direct loader instead: its shards are read into the sections a pack holds (the dense
    // pool, the expert arena, the served payload, the tokenizer), with no conversion and nothing written to disk, and
    // every loader below reads them unchanged.  (A file-backed model container never takes this path.)
    std::unique_ptr<load::DirectCheckpoint> direct;
    std::unique_ptr<moengine::core::PinnedArena> direct_arena;
    if (moengine::safetensors::is_safetensors_checkpoint(o.model)) {
        // the arena first: its size is the packed layout's, which the config alone fixes
        std::string err;
        load::DirectMeta probe;
        if (!probe.load(o.model, err)) return fatal_start_error(o.model + ": " + err);
        if (const std::string bad = probe.validate(); !bad.empty())
            return fatal_start_error(o.model + ": config.json: " + bad);
        if (const auto resolution = moengine::program::apply_max_context(o, probe.context, "moengine generate");
            !resolution.error.empty()) {
            moengine::log::error("moengine generate", "%s", resolution.error.c_str());
            return 2;
        }
        load::DirectOptions dopts;
        if (!probe.dense()) {
            const int exp_type = load::direct_expert_type_for_dir(o.model);
            direct_arena = std::make_unique<moengine::core::PinnedArena>(load::direct_expert_arena_bytes(probe, exp_type),
                                                                       load::direct_expert_layer_bounds(probe, exp_type));
            if (!direct_arena->valid())
                return fatal_start_error("the expert arena could not be reserved (" +
                                         std::to_string(load::direct_expert_arena_bytes(probe, exp_type)) + " B): " +
                                         direct_arena->note);
            dopts.expert_arena = (uint8_t*) direct_arena->data();
            dopts.expert_arena_bytes = direct_arena->capacity;
        } else {
            dopts.read_experts = false;
        }
        dopts.threads = 6;
        if (o.ple_row_cache > 0) dopts.ple_cache_rows = (uint64_t) o.ple_row_cache;
        else dopts.ple_cache_rows = 0;   // --ple-row-cache 0 disables the decoded-row cache
        dopts.dflash2_dir = o.dflash2_dir;
        direct = std::make_unique<load::DirectCheckpoint>();
        // --resident-experts (frequently set globally in multi-model configs) requests RAM-resident pinned experts,
        // which is already what the direct checkpoint arena provides; only reject an explicit bare --mmap-experts.
        if (o.mmap_experts && o.resident_cpu_experts && o.resident_pin) o.mmap_experts = false;
        o.mtp.clear();
        o.dflash2.clear();
        if (!direct->open(o.model, dopts, o.mmap_experts, err)) return fatal_start_error(o.model + ": " + err);
        moengine::log::info("moengine generate", "%s: %s", o.model.c_str(), direct->summary().c_str());
        if (!model_file.open_memory(o.model, direct->sections(), direct->file_sections(), direct->meta_json(), err))
            return fatal_start_error(err);
        moengine::core::model_sources(model_file, srcs);
        o.native_shards = {o.model};
        // the special ids the flags did not set come from the checkpoint's own tokenizer (mirroring startup.cpp's pack_tokens)
        const moengine::safetensors::TokenizerSections& dt = direct->tokenizer();
        const moengine::model::TokenNames names = moengine::program::qwen_token_names();
        if (o.eos_ids.empty()) {
            for (const std::string& name : names.eos)
                if (const int64_t id = dt.find(name); id >= 0) o.eos_ids.push_back(id);
            if (o.eos_ids.empty() && dt.eos >= 0) o.eos_ids.push_back(dt.eos);
        }
        if (!o.turn_token_given) {
            const int64_t id = dt.find(names.turn);
            o.turn_token = id >= 0 ? id : dt.eos;
        }
        if (!names.reply_role.empty() && o.reply_role_token < 0) o.reply_role_token = dt.find(names.reply_role);
        if (!names.system_role.empty() && o.system_role_token < 0) o.system_role_token = dt.find(names.system_role);
        if (!o.image_pad_given && !names.image_pad.empty()) {
            const int64_t id = dt.find(names.image_pad);
            o.image_pad_id = id >= 0 ? id : direct->meta().image_token_id;
        }
        if (o.video_pad_id < 0 && !names.video_pad.empty()) o.video_pad_id = dt.find(names.video_pad);
    } else if (!o.dflash2_dir.empty()) {
        moengine::log::error("moengine generate", "--dflash2-dir attaches a DFlash 2 drafter to a direct Hugging Face qwen4exp "
                           "checkpoint directory; a model pack carries its own dflash2 section");
        return 2;
    }
    {
        std::string merr;
        if (direct != nullptr) {
            // the sections and the meta were built in memory: bind them as the view GgufFile reads
            if (!moengine::safetensors::register_model_view(model_file, merr))
                return fatal_start_error("--model: " + merr);
        } else {
            if (!model_file.open(o.model, merr) || !model_file.load_meta(merr))
                return fatal_start_error("--model: " + merr);
#if defined(MOENGINE_PLUGIN_GGUF)
            if (!moengine::core::register_gguf_view(model_file, merr))
                return fatal_start_error("--model: " + merr);
#endif
        }
        if (direct == nullptr) {
            moengine::core::model_sources(model_file, srcs);
            // the source tensors (embedding, PLE table, native projections, head) are served through the GGUF view of the file
            o.native_shards = {o.model};
        }
        // a dense model (no qwen4exp.expert_count) has no experts section; the pack's metadata says which it is
        {
            moengine::core::ModelGeometry gm;
            try {
                const moengine::GgufFile pack_meta(o.native_shards.front());
                if (const std::string refused = geometry_from_meta(pack_meta, gm); !refused.empty())
                    return fatal_start_error(o.model + ": " + refused);
            } catch (const std::exception& e) {
                return fatal_start_error(o.model + ": " + e.what());
            }
            dense_pack = gm.dense();
            // --kv-hybrid resolves here, where the pack's own layer count is known: the spec names attention-layer
            // ordinals, so a spec reaching past this model is a refusal (exit 2), never a silently shrunken plan.
            {
                std::string herr;
                KvHybridPolicy plan;
                KvPrecision base_prec = KvPrecision::Bf16;
                const bool hybrid_on = !o.kv_hybrid.empty() && o.kv_hybrid != "off";
                if (hybrid_on && (!parse_kv_precision_flag(o.kv, base_prec, herr) ||
                                  !parse_kv_hybrid(o.kv_hybrid, gm.n_qsa_layers(), base_prec, plan, herr))) {
                    moengine::log::error("moengine generate", "%s", herr.c_str());
                    return 2;
                }
                o.kv_hybrid_plan = plan;
                if (!plan.off())
                    moengine::log::info("moengine generate", "kv-hybrid %s",
                                      kv_hybrid_summary(moengine::core::qsa_shapes(gm), plan).c_str());
            }
            if (dense_pack) {   // nothing of the expert machinery exists: its options mean nothing
                o.expert_cache = 0;
                o.no_pool = true;
                o.resident_cpu_experts = false;
                o.mmap_experts = false;
                o.adapt_every = 0;
                o.expert_profile_save.clear();
            }
        }
        if (srcs.dense.empty() || srcs.dense_index.empty() ||
            (!dense_pack && srcs.experts_layout.empty()) || (direct == nullptr && !dense_pack && srcs.experts.empty())) {
            return fatal_start_error(o.model + (dense_pack ? " lacks the dense or dense.index section"
                                                           : " lacks the dense, dense.index, experts or experts.layout section"));
        }
        if (dense_pack && !srcs.experts.empty())
            return fatal_start_error(o.model + " is a dense model (no expert_count) and has an experts section");
        const bool has_mtp = !srcs.mtp_dense.empty() && !srcs.mtp_dense_index.empty() && !srcs.mtp_experts.empty();
        // the pack's block drafter on one card (its taps are read on the card that runs the whole stack), the MTP with
        // several cards or when --drafter mtp asks for it; --drafter dflash2 also takes the block drafter beside a peer
        const bool one_card = o.gpus.mode == moengine::program::GpuMode::One;
        const bool block = !srcs.dflash2.empty() && o.gpus.mode != moengine::program::GpuMode::Split &&
                           (o.drafter == "dflash2" || (o.drafter.empty() && (one_card || !has_mtp)));
        if (o.drafter == "dflash2" && !block)
            return fatal_start_error(o.model + (srcs.dflash2.empty() ? " has no dflash2 section" : ": --drafter dflash2 runs without a layer split"));
        if (o.drafter == "mtp" && !has_mtp) return fatal_start_error(o.model + " has no MTP drafter");
        if (o.disable_mtp) {   // --disable-mtp / the 16g profile: the pack's drafter is not selected at all
            o.mtp.clear();
            o.dflash2.clear();
        } else if (block) o.dflash2 = o.model;
        else if (has_mtp) o.mtp = o.model;
        // the expert profile: the one --expert-profile names, else the engine's for this model when it has one
        uint64_t prof_bytes = 0;
        if (dense_pack) {
            o.expert_profile.clear();
        } else if (!o.expert_profile.empty()) {
            if (!moengine::platform::file_size(o.expert_profile, prof_bytes) || prof_bytes == 0) {
                return fatal_start_error("--expert-profile " + o.expert_profile + ": no such file, or it is empty");
            }
        } else {
            if (direct != nullptr) {
                // every routed expert is already resident in the pinned direct arena; still resolve the shipped expert
                // profile below so the GPU VRAM expert cache (--expert-cache auto) and verify windows populate normally.
                o.resident_cpu_experts = false;
            }
            if (const std::string key = cli::profile_key(model_file.meta()); true) {
            const std::string miss = moengine::core::missing_shipped_profile(moengine::platform::install_root() + "/data/profiles", cli::shipped_profiles(key));
            if (!miss.empty()) return fatal_start_error(miss);
            const std::string prof = moengine::platform::install_root() + "/data/profiles/" + key + ".prof";
            if (!key.empty() && moengine::platform::file_size(prof, prof_bytes) && prof_bytes > 0) o.expert_profile = prof;
            else {
                moengine::log::info("moengine generate", "no expert profile for %s", key.empty() ? "this model" : key.c_str());
                if (o.resident_cpu_experts) {
                    moengine::log::error("moengine generate", "expert profile not found: %s; ship data/profiles with the engine "
                                       "(or pass --mmap-experts without --resident-experts)",
                                       key.empty() ? "the model names no architecture or layer and expert counts" : prof.c_str());
                    return 2;
                }
            }
            }
        }
        // the 8-bit hyper-connection copies (absent on a native BF16 dense load: resident BF16 is used instead)
        std::map<std::string, moengine::core::Hc8Copy> table;
        if (!srcs.hc8.empty() && !moengine::core::hc8_read(srcs.hc8, table, merr)) {
            return fatal_start_error(o.model + ": " + merr);
        }
        moengine::core::hc8_set_table(std::move(table));
    }
    if (!o.max_context_resolved) {
        int64_t checkpoint = 0;
        if (direct != nullptr) checkpoint = direct->meta().context;
        else {
            try {
                const moengine::GgufFile pack_meta(o.model);
                checkpoint = describe_meta(pack_meta).context_length;
            } catch (const std::exception& e) {
                return fatal_start_error(o.model + ": " + e.what());
            }
        }
        if (const auto resolution = moengine::program::apply_max_context(o, checkpoint, "moengine generate");
            !resolution.error.empty()) {
            moengine::log::error("moengine generate", "%s", resolution.error.c_str());
            return 2;
        }
    }
    const moengine::core::PackFiles pack_files = moengine::core::PackFiles::from(srcs);
    const moengine::core::ExpertFiles expert_files = moengine::core::ExpertFiles::from(srcs);
    // ---- two or more cards: what they do together is the user's gpu-mode (one card: nothing to choose, and no other card is
    // touched). Peer: the cards after the main one hold the expert tier and read prompt stages; split: they run the later
    // layers, cut by the shares once the weights' sizes are known (layer_plan).
    const bool split_mode = o.gpus.mode == moengine::program::GpuMode::Split;
    if (dense_pack && o.gpus.mode != moengine::program::GpuMode::One)
        return fatal_start_error(o.model + " is a dense model: it runs on one GPU (--gpu-mode peer places experts, and layer split is not built for it yet)");
    // --diag-main-card-bits (the bitwise A/B against one card): a split card divides its kernels' work as the main card
    // (CUDA0) does, so a stage on a smaller card computes its bits. Otherwise every card plans by its own SM count
    if (split_mode && moengine::core::diagnostics().main_card_bits) moengine::core::plan_sms_device(0);
    if (o.gpus.mode == moengine::program::GpuMode::Peer) {
        o.peer_devices = o.gpus.peers();
        o.peer_device = o.peer_devices.front();
    }
    // the prompt-time layer split over the expert tier cards (PromptStage), every card a stage; with slots a read splits
    // only while no slot decodes
    bool split_want = o.serve && o.peer_device >= 1;
    // a stage reads its layers with the prompt kernels of the main card: a PEER_ADA build has an older card's kernels only for
    // the expert tier, so such a peer holds experts and no prompt layers
    for (const int d : o.peer_devices) {
        int major = 0, minor = 0;
        if (split_want && cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess &&
            !moengine::core::cuda_cc_is_ours(major, minor)) {
            moengine::core::log_prompt_split_off("moengine generate", "CUDA" + std::to_string(d) + " is sm_" +
                                                                      std::to_string(major * 10 + minor) +
                                                                      ", the prompt layers' kernels are " +
                                                                      moengine::core::cuda_cc_name() + " only");
            split_want = false;
        }
    }
    moengine::core::PeerExperts::set_min_scratch((size_t) moengine::kernels::moe_hit_grouped_scratch_bytes(moengine::kernels::cpu::MAXT * 10, moengine::kernels::cpu::H, moengine::kernels::cpu::FF));
    moengine::core::PeerExperts::set_capacity(64 * 10);   // a wide window's peer entries (QFN: 64 rows of 10 routed experts)
    moengine::core::set_peer_portable(o.peer_device >= 1 || split_mode);   // multi-GPU: the Portable flag on mapped host buffers only with a peer device (before any allocation)
    if (o.serve && o.conversation_cache_disk_mib > 0 && o.conversation_cache_dir.empty()) {
        moengine::log::error("moengine", "--conversation-cache-disk-mib needs --conversation-cache-dir");
        return 2;
    }
    if (o.serve && o.conversation_cache_mib > 0 && (o.prompt_cache == 0 || o.conversation_cache_slots == 0))
        moengine::log::warn("moengine serve", "conversation caching is disabled by %s",
                     o.prompt_cache == 0 ? "--prompt-cache 0" : "--conversation-cache-slots 0");
    // Layer split (gpu-mode split): the later stages run layers [K_i, K_i+1) on the cards after the main one, cut by the shared
    // driver (LayerSplit, model::SplitHooks) once the weights are sized (layer_plan), which also gives their devices.  KV
    // streaming and images (the server's GPU encoder) run across a split, also with parking and slots.  Across GPUs, not supported: lending cache slots to the prompt path (each stage's prompt
    // path has its own buffers).  Parking saves every stage (SavedConversation::stage_images).
    std::vector<int64_t> split_at;
    std::vector<int> split_devs;
    LayerSplit split;
    bool split_same = false;   // both stages on one GPU, sharing everything: the hand-off's bit-exact A/B (--diag-gpu-same)
    if (o.gpus.diag_same && !split_mode) {
        moengine::log::error("moengine generate", "--diag-gpu-same needs gpu-mode split (and --diag-gpu-cut L, the layer the second stage starts at)");
        return 2;
    }
    if (split_mode) {
        if (!o.serve) {
            moengine::log::error("moengine generate", "gpu-mode split runs Qwen3.8-Flash-Next with --serve");
            return 2;
        }
        if (o.gpus.diag_same) {   // the split's reference: the same cut, the second stage on CUDA0 too, the second card untouched
            if (o.gpus.diag_cut < 2) {
                moengine::log::error("moengine generate", "--diag-gpu-same takes its cut from --diag-gpu-cut L, a layer from 2");
                return 2;
            }
            if (o.conversation_cache_mib > 0 && o.conversation_cache_slots > 0 && o.prompt_cache > 0) {
                moengine::log::error("moengine serve", "conversation parking does not support a layer split on one GPU (--diag-gpu-same); "
                                   "disable parking with --conversation-cache-mib 0");
                return 2;
            }
            split_same = true;
        }
    }
    bool multi_gpu = split_mode && !split_same;
    // two stages with the drafter and one conversation at a time pipeline their windows: a second chain of verifiers over
    // the same sessions (a window's buffers on each card) and, on the first card, the snapshot a rolled-back guess needs
    const bool pipe_want = multi_gpu && o.gpus.cards.size() == 2 && !o.mtp.empty() && o.serve && o.batch <= 0;
    constexpr int kPairMib0 = 280, kPairMibLater = 160;
    if (pipe_want) o.vram_reserve_mib += kPairMib0;
    if (const auto code = cli::resolve_model_options(o, multi_gpu)) return *code;
    if (direct != nullptr) {
        // Every routed expert is already packed in direct_arena (user-passed --mmap-experts was already rejected in direct->open).
        o.mmap_experts = false;
        o.resident_cpu_experts = false;
    }
    if (o.serve) moengine::platform::watch_resident_ram(o.resident_cpu_experts, 0);
    if (multi_gpu) {
        if (o.expert_profile.empty()) {
            moengine::log::error("moengine generate", "a layer split across GPUs needs a model with an expert profile");
            return 2;
        }
        // A stage's prompt path borrows from that stage's own expert cache: the loan is the tail of the stage's own
        // cache (see `PfPart` in the serve block), and outside the prompt that tail is expert cache, so a large chunk
        // costs a stage nothing permanent.
    }
    if (const auto code = cli::prepare_input_options(o)) return *code;
    moengine::core::qsa_set_kv_bf16(o.kv == "bf16");
    moengine::core::qsa_set_kv_int8(o.kv == "int8");
    moengine::core::qsa_set_kv_q4(o.kv == "q4_0" || o.kv == "nvfp4");   // 4-bit codes after a Hadamard rotation (kv_q4.hpp)
    moengine::core::qsa_set_kv_fp4(o.kv == "nvfp4");
    moengine::core::qsa_set_kv_hybrid(o.kv == "k8v4");   // K8V4: INT8 K + rotated Q4_0 V, 816 B/cell
    moengine::core::qsa_set_kv_k8v5(o.kv == "k8v5");     // K8V5: rotated Q8_0 K + rotated Q5_1 V, 928 B/cell
    // --kv-hybrid: one format per attention layer (`--kv`'s on the layers the spec does not name), applied to every
    // state's pools, so session_kv_bytes_for - and with it the elastic KV's ceiling - is exact per layer
    moengine::core::qsa_set_kv_layer_precisions(o.kv_hybrid_plan.layers);
    if (const auto code = cli::validate_kv_streaming(o)) return *code;
    moengine::core::qsa_set_kv_resident(o.kv_resident);
    const bool no_spec = cli::normalize_speculation_options(o);
    moengine::core::layer_set_shared_early(true);
    {
        // the source tensors hold the PLE table (a pack without per-layer embeddings has neither it nor the layer's weights)
        try {
            const moengine::GgufModel model(o.native_shards);
            if (direct == nullptr && model.find("per_layer_token_embd.weight") == nullptr &&
                model.find("blk.1.ple_key.weight") != nullptr) {
                moengine::log::error("moengine generate", "%s has no per_layer_token_embd.weight", o.model.c_str());
                return 2;
            }
        } catch (const std::exception& e) {
            moengine::log::error("moengine generate", "%s: %s", o.model.c_str(), e.what());
            return 2;
        }
    }
    moengine::kernels::RopeScaling rope_cfg;
    if (const auto code = cli::validate_generation_options(o, multi_gpu, vram_floor_mib())) return *code;

    // **BEFORE ANYTHING ELSE.**  The CPU expert kernel is AVX-512 (VNNI + VBMI), so on a CPU without those features it
    // does not fail - it executes an illegal instruction at some unpredictable token.  Refusing at second zero is the
    // whole point of this check.
    // ... and nothing runs on a CPU without AVX2: every CPU expert kernel is AVX2 at least (the AVX-512 ones are
    // chosen above it), and so is ggml-cpu, which the native pack's layout load initializes next.  Refused here, by name, rather than an illegal instruction in the first expert.
    if (!moengine::kernels::cpu::cpu_kernels_ok()) {
        moengine::log::error("moengine generate", "this CPU (%s) does not support %s, which this engine's "
                             "CPU expert kernels need",
                     moengine::kernels::cpu::cpu_name().c_str(),
                     moengine::platform::kArm64 ? "NEON with the Armv8.2 dot product" : "AVX2 with FMA and F16C");
        return 2;
    }

    std::string err;
    // Where the experts live.  The model keeps every quantized tensor in its GGUF form, so its experts run in verify
    // windows only (--spec) and its dense projections, head and embedding come from the source tensors.
    {
        moengine::core::ModelGeometry g0;
        try {
            const moengine::GgufFile pack_meta(o.native_shards.front());
            const std::string refused = geometry_from_meta(pack_meta, g0);
            if (!refused.empty()) return fatal_start_error(o.model + ": " + refused);
            select_shape(g0);
        } catch (const std::exception& e) {
            return fatal_start_error(o.model + ": " + e.what());
        }
        if (g0.dense()) {   // no experts: an empty layout, and none of the checks and the report below
            moengine::kernels::cpu::expert_layout_none(g0.n_layers);
            moengine::log::info("moengine generate", "dense model: %lld layers, feed-forward width %lld, no experts", (long long) g0.n_layers,
                              (long long) g0.n_ff);
        }
        std::vector<uint8_t> text;
        bool layout_ok = g0.dense() || (moengine::core::read_range(srcs.experts_layout, text, err) &&
                         moengine::kernels::cpu::expert_layout_load_text(std::string(text.begin(), text.end()), g0.n_layers,
                                                                       g0.n_expert, err, g0.n_embd, g0.n_ff));
        if (!layout_ok) {
            return fatal_start_error(err);
        }
        // Every layer's formats must have GPU expert kernels and a prompt-path dequantizer, checked here, before
        // anything is allocated: an unsupported type would otherwise fail from inside the first verify window or leave
        // the prompt path's fp16 buffer unwritten.
        const auto& lay = moengine::kernels::cpu::expert_layout();
        for (int64_t l = 0; lay.native && l < (int64_t) lay.fmt.size(); ++l) {
            const auto& f = lay.fmt[(size_t) l];
            // the EXL3 types are covered by exl3_expert_supported only: the other models' checks must not accept them
            // (native_fmt: gate, up and down are all EXL3 or none)
            const bool exl3 = moengine::core::exl3_supported(f.gu_type);
#if defined(MOENGINE_PLUGIN_EXL3)
            const bool formatted = exl3 ? moengine::kernels::exl3_expert_supported(f.gu_type, f.d_type, f.n_embd, f.n_ff)
                                        : moengine::kernels::native_expert_supported(f.gu_type, f.d_type, f.n_embd, f.n_ff,
                                                                                      f.up_type);
#else
            if (exl3) {
                return fatal_start_error(o.model + ": layer " + std::to_string(l) +
                                         "'s experts are EXL3, which this build does not include: build with "
                                         "-DMOENGINE_PLUGINS=exl3");
            }
            const bool formatted = moengine::kernels::native_expert_supported(f.gu_type, f.d_type, f.n_embd, f.n_ff, f.up_type);
#endif
            if (!formatted) {
                char msg[224];
                std::snprintf(msg, sizeof msg, "layer %lld's experts are %s%s%s/%s (ggml types %d/%d/%d), which "
                                               "this engine has no GPU kernels for: format not supported for decode",
                              (long long) l, moengine::core::quant_type_name((uint32_t) f.gu_type),
                              f.up_type != f.gu_type ? "+" : "",
                              f.up_type != f.gu_type ? moengine::core::quant_type_name((uint32_t) f.up_type) : "",
                              moengine::core::quant_type_name((uint32_t) f.d_type), f.gu_type, f.up_type, f.d_type);
                return fatal_start_error(msg);
            }
            if ((o.peer_device >= 1 || split_mode) && exl3) {   // peer or split
                char msg[224];
                std::snprintf(msg, sizeof msg, "layer %lld's experts are %s/%s: EXL3 experts run on one GPU only "
                                               "(not with peer or split)",
                              (long long) l, moengine::core::quant_type_name((uint32_t) f.gu_type),
                              moengine::core::quant_type_name((uint32_t) f.d_type));
                return fatal_start_error(msg);
            }
            // Q6_K experts run on the fast kernels only (decode-once grouped / device-planned tail, MMQ prefill, CPU
            // dot): a pair or shape outside them is refused rather than routed to a general path.
#ifdef MOENGINE_LEGACY_MMQ
            if ((f.gu_type == 14 || f.d_type == 14) &&
                (!moengine::kernels::dec_moe_formats_ok(f.gu_type, f.d_type, f.n_embd, f.n_ff, f.up_type) ||
                 !moengine::prefill::mmq::fits(f.gu_type, 2 * f.n_ff) || !moengine::prefill::mmq::fits(f.d_type, f.n_embd))) {
#else
            if (f.gu_type == 14 || f.d_type == 14) {
#endif
                char msg[224];
                std::snprintf(msg, sizeof msg, "layer %lld's experts are %s/%s: Q6_K experts have fast kernels only "
                                               "for the covered pairs and shapes",
                              (long long) l, moengine::core::quant_type_name((uint32_t) f.gu_type),
                              moengine::core::quant_type_name((uint32_t) f.d_type));
                return fatal_start_error(msg);
            }
        }
        // one line per run of layers with the same formats: the kernels each decode and prefill path uses
        for (int64_t l = 0; lay.native && l < (int64_t) lay.fmt.size();) {
            const auto& f = lay.fmt[(size_t) l];
            int64_t e = l;
            while (e + 1 < (int64_t) lay.fmt.size() && lay.fmt[(size_t) e + 1].gu_type == f.gu_type &&
                   lay.fmt[(size_t) e + 1].up_type == f.up_type && lay.fmt[(size_t) e + 1].d_type == f.d_type)
                ++e;
            // a layer whose up rows have their own type shows both: gate+up/down
            const bool mixed = f.up_type != f.gu_type;
            moengine::log::info("moengine generate", "experts %s%s%s/%s, layers %lld-%lld: decode %s, prefill %s, CPU tier dot",
                         moengine::core::quant_type_name((uint32_t) f.gu_type), mixed ? "+" : "",
                         mixed ? moengine::core::quant_type_name((uint32_t) f.up_type) : "",
                         moengine::core::quant_type_name((uint32_t) f.d_type), (long long) l, (long long) e,
                         moengine::kernels::dec_moe_layer_ok(f, o.peer_device >= 1 || split_mode)
                             ? "device-planned tail + grouped kernels" : "grouped kernels",
                         (f.gu_type == 46 && f.up_type == 46 && f.d_type == 46 && moengine::prefill::mxfp8::built())
                             ? "MXFP8 tensor cores"
                             : (f.gu_type == 47 && f.up_type == 47 && f.d_type == 47 && moengine::prefill::mxfp8::built())
                                   ? "FP8_B128 tensor cores"
                                   : (f.gu_type == 30 && f.up_type == 30 && f.d_type == 30)
                                         ? "BF16 tensor cores"
                                         : (f.gu_type == 40 && f.up_type == 40 && f.d_type == 40)
                                               ? "NVFP4 tensor cores"
#ifdef MOENGINE_LEGACY_MMQ
                                               : (moengine::prefill::mmq::fits(f.gu_type, 2 * f.n_ff) &&  // qquant-ok: MOENGINE_LEGACY_MMQ plugins only
                                                          moengine::prefill::mmq::fits(f.up_type, 2 * f.n_ff) &&  // qquant-ok: MOENGINE_LEGACY_MMQ plugins only
                                                          moengine::prefill::mmq::fits(f.d_type, f.n_embd)  // qquant-ok: MOENGINE_LEGACY_MMQ plugins only
                                                      ? "MMQ" : "dequant GEMM"));
#else
                                               : "dequant GEMM");
#endif
            l = e + 1;
        }
    }
    // The PCIe share of the missed experts.  The GPU's SMs read that share over the link (the copy kernel), so on a
    // slower link it must shrink or the window waits for it.  The real H2D bandwidth is probed once; at x16 rates
    // the default stays.
    double main_link_gbps = 0;   // the probed host->device bandwidth
    if (o.diag_fixed_experts) {   // a prompt's missed experts over PCIe on the GPU, no CPU rows (the windows: serve/verify)
        o.pcie_frac = 1.0;
        o.prefill_cpu_share = 0.0;
    }
    if (dense_pack) o.pcie_frac = 0.0;   // no experts to share over the link
    if (o.pcie_frac < 0.0) {
        const double base = 0.55;
        std::string bursts;
        const double bw = moengine::core::probe_h2d_gbps(&bursts);
        main_link_gbps = bw;
        if (bw > 0.0) {
            o.pcie_frac = pcie_frac_for_gbps(bw, base);
            moengine::log::info("moengine generate", "PCIe probe: %.1f GB/s host->device (best of %s) -> pcie_frac %.2f "
                                 "(default %.2f)", bw, bursts.c_str(), o.pcie_frac, base);
        } else {
            o.pcie_frac = base;
            moengine::log::warn("moengine generate", "PCIe probe failed -> pcie_frac default %.2f", base);
        }
    }
    if (!dense_pack && moengine::platform::kX86 && !moengine::kernels::cpu::cpu_avx512_ok())
        moengine::log::warn("moengine generate", "this CPU has no AVX-512: the expert kernels run on %s "
                             "(multi-token for the i-quant gate/up rows)",
                     !moengine::kernels::cpu::cpu_avx2_ok() ? "ggml-cpu vec_dot (no AVX2)" : "AVX-2");

    context.o = &o;
    context.ppl_base = &ppl_base;
    context.ppl_out = &ppl_out;
    context.chosen_cards = &chosen_cards;
    context.srcs = &srcs;
    context.model_file = &model_file;
    context.direct = direct.get();
    context.direct_arena = &direct_arena;
    context.pack_files = &pack_files;
    context.expert_files = &expert_files;
    context.split_want = &split_want;
    context.split_at = &split_at;
    context.split_devs = &split_devs;
    context.split_same = &split_same;
    context.split = &split;
    context.multi_gpu = &multi_gpu;
    context.pipe_want = &pipe_want;
    context.kPairMibLater = &kPairMibLater;
    context.no_spec = &no_spec;
    context.rope_cfg = &rope_cfg;
    context.err = &err;
    context.main_link_gbps = &main_link_gbps;
    return moengine::models::qwen4exp::generate::model(context);
}

}  // namespace moengine::models::qwen4exp
