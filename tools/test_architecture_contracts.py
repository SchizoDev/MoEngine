"""Permanent repo-wide architectural & historical-trap regression tests.

Each test encodes a concrete failure mode discovered across MoEngine PRs #24-#220
(from NemoChonk Nano through Muse Glimmer, Qwen4, Hy4.1-flash, and the native server) so
future models and refactors fail fast in CI instead of repeating the same bugs.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _strip_cpp_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return text


def _builtin_arches() -> list[str]:
    cmake = (ROOT / "cmake/models.cmake").read_text(encoding="utf-8")
    m = re.search(r"set\(MOENGINE_BUILTIN_MODELS\s+([^)]+)\)", cmake)
    assert m, "cmake/models.cmake: missing MOENGINE_BUILTIN_MODELS"
    return m.group(1).split()


class ModelContractTests(unittest.TestCase):
    """Prevents silent per-model contract omissions (PRs #57, #81, #110, #112, #193, #209, #219)."""

    def test_all_builtin_models_implement_core_session_and_adapter_hooks(self):
        models_json = json.loads((ROOT / "docs/models/catalog.json").read_text(encoding="utf-8"))["models"]
        moe_guides = {m["guide"] for m in models_json if m["type"] == "moe"}
        arch_to_guide = {
            "nemochonk": "nemochonk.md",
            "muse_glimmer": "muse-glimmer.md",
            "hy4flash": "hy4-flash.md",
            "qwen4exp": "qwen4-35b-a3b.md",
            "inkling2": "inkling2.md",
        }
        for arch in _builtin_arches():
            mdir = ROOT / "src/models" / arch
            self.assertTrue(mdir.is_dir(), f"missing model directory {mdir}")
            code = "\n".join(
                _strip_cpp_comments(p.read_text(encoding="utf-8", errors="replace"))
                for p in list(mdir.rglob("*.cpp")) + list(mdir.rglob("*.hpp"))
            )
            if "model::ForwardingSession" not in code:
                for hook in ("row_logprobs(", "info_words(", "batch_rows(", "tool_form("):
                    self.assertIn(hook, code, f"{arch}: missing required ModelSession/Adapter hook {hook}")
            else:
                for hook in ("info_words(", "tool_form("):
                    self.assertIn(hook, code, f"{arch}: missing required ModelSession/Adapter hook {hook}")
            guide = arch_to_guide.get(arch)
            if guide and guide in moe_guides:
                for moe_hook in ("experts_by_card(", "expert_map(", "kv_ceiling("):
                    self.assertIn(
                        moe_hook,
                        code,
                        f"{arch}: MoE model missing required WebUI/elastic telemetry hook {moe_hook}",
                    )

    def test_muse_session_uses_forwarding_session(self):
        """PR #191/#193/#222: MuseSession must derive from model::ForwardingSession so no hook is ever missed."""
        src = _strip_cpp_comments((ROOT / "src/models/muse_glimmer/model.cpp").read_text(encoding="utf-8"))
        self.assertRegex(src, r"class\s+MuseSession\b[^{]*:\s*public\s+model::ForwardingSession\b")

    def test_forwarding_session_covers_every_model_session_virtual(self):
        """Every virtual method on ModelSession must be overridden by model::ForwardingSession."""
        adapter_src = _strip_cpp_comments((ROOT / "include/moengine/model/adapter.hpp").read_text(encoding="utf-8"))
        m = re.search(r"class\s+ModelSession\s*\{(.*?)\n\};", adapter_src, flags=re.S)
        self.assertIsNotNone(m, "ModelSession class not found")
        ms_body = m.group(1)
        virtual_methods = re.findall(r"\bvirtual\s+[^;{\n]+\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", ms_body)
        virtual_methods = [name for name in virtual_methods if name != "ModelSession"]
        self.assertGreater(len(virtual_methods), 40, "expected >40 virtual methods on ModelSession")

        fwd_src = _strip_cpp_comments(
            (ROOT / "include/moengine/model/forwarding_session.hpp").read_text(encoding="utf-8")
        )
        missing = [
            name for name in virtual_methods if not re.search(rf"\b{re.escape(name)}\s*\([^;{{]*\boverride\b", fwd_src)
        ]
        self.assertEqual(missing, [], f"ForwardingSession is missing overrides for ModelSession virtuals: {missing}")

    def test_builtin_plugins_uses_generated_inc_not_hardcoded_ifdefs(self):
        """Phase 1 (#222): builtin_plugins.cpp must expand builtin_plugins.inc with zero hardcoded plugin names."""
        src = _strip_cpp_comments((ROOT / "src/plugins/builtin_plugins.cpp").read_text(encoding="utf-8"))
        self.assertIn("builtin_plugins.inc", src)
        for legacy in ("MOENGINE_PLUGIN_GGUF", "MOENGINE_PLUGIN_BASALT", "MOENGINE_PLUGIN_EXL3"):
            self.assertNotIn(legacy, src, f"builtin_plugins.cpp should not hardcode {legacy}")


class CudaAndConcurrencyTrapTests(unittest.TestCase):
    """Locks out recurring CUDA stream, ISA, CUB, VMM, and sleep-lock regressions."""

    def test_no_stream_swap_pointer_comparison_race(self):
        """PR #97/#122: stream_ == side_stream_ is always false after std::swap(stream_, side_stream_)."""
        bad = []
        pat = re.compile(r"\b(stream_\s*==\s*side_stream_|side_stream_\s*==\s*stream_)\b")
        for p in sorted((ROOT / "src/models").rglob("*.cpp")):
            clean = _strip_cpp_comments(p.read_text(encoding="utf-8", errors="replace"))
            if pat.search(clean):
                bad.append(str(p.relative_to(ROOT)))
        self.assertEqual(bad, [], f"Use an explicit boolean (e.g. on_side_stream_), not stream_ == side_stream_: {bad}")

    def test_no_dead_avx2_ifdefs_in_scalar_engine_tus(self):
        """PR #94: #ifdef __AVX2__ in scalar-compiled TUs is dead code; put AVX2 in _isa_avx2_flags TUs."""
        pat = re.compile(r"^\s*#\s*(?:ifdef\s+__AVX2__|if\b[^\n]*\b__AVX2__\b)", flags=re.M)
        bad = []
        for base in (ROOT / "src", ROOT / "include"):
            for p in sorted(base.rglob("*")):
                if p.suffix not in (".cpp", ".hpp", ".c", ".h"):
                    continue
                rel = p.relative_to(ROOT).as_posix()
                if any(seg in rel for seg in ("kernels/cpu/", "/platform/", "/ggml/")):
                    continue
                if pat.search(p.read_text(encoding="utf-8", errors="replace")):
                    bad.append(rel)
        self.assertEqual(bad, [], f"Dead #ifdef __AVX2__ found outside ISA-dispatched CPU kernel TUs: {bad}")

    def test_no_cub_device_radix_sort_in_engine(self):
        """PR #116: cub::DeviceRadixSort triggers CUDA 13 invalid device ordinal crashes after VMM reclaim."""
        pat = re.compile(r"cub::DeviceRadixSort|#\s*include\s*[<\"](?:cub/cub\.cuh)[>\"]")
        bad = []
        for base in (ROOT / "src", ROOT / "include"):
            for p in sorted(base.rglob("*")):
                if p.suffix not in (".cu", ".cuh", ".cpp", ".hpp"):
                    continue
                clean = _strip_cpp_comments(p.read_text(encoding="utf-8", errors="replace"))
                if pat.search(clean):
                    bad.append(p.relative_to(ROOT).as_posix())
        self.assertEqual(bad, [], f"CUB DeviceRadixSort must not be used in engine CUDA code: {bad}")

    def test_no_positional_host_memory_init_in_tests(self):
        """PR #206: HostMemory{...} must use C++20 designated initializers so struct evolution never shifts fields."""
        pat = re.compile(r"\bHostMemory\s*\{\s*[^.\s}]")
        bad = []
        for p in sorted((ROOT / "tests").rglob("*.cpp")):
            for idx, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if pat.search(line):
                    bad.append(f"{p.relative_to(ROOT)}:{idx}")
        self.assertEqual(bad, [], f"Use C++20 designated initializers (.field = val) for HostMemory: {bad}")

    def test_sleep_checkpoint_lock_guards_idle_loop(self):
        """PR #174: CUDA context is locked while checkpoint-asleep; idle loop must check !asleep_."""
        cmd_cpp = _strip_cpp_comments((ROOT / "src/program/serve/commands.cpp").read_text(encoding="utf-8"))
        self.assertIn("asleep_ = true;", cmd_cpp)
        self.assertIn("asleep_ = false;", cmd_cpp)
        self.assertRegex(cmd_cpp, r"if\s*\(\s*!asleep_\s*\)\s*kv_ceiling_note\s*\(")
        self.assertRegex(cmd_cpp, r"while\s*\([^\n]*!asleep_[^\n]*vision_idle_pending")

    def test_device_copy_synchronizes_all_gpus_and_nemochonk_avoids_default_stream_memcpy(self):
        """PR #118: discrete Blackwell GPUs also require default-stream sync on pageable H2D copies."""
        dc = _strip_cpp_comments((ROOT / "include/moengine/core/device_copy.hpp").read_text(encoding="utf-8"))
        m = re.search(r"device_copy\s*\([^)]*\)\s*\{(.*?)\n\}", dc, flags=re.S)
        self.assertIsNotNone(m, "device_copy() body not found")
        body = m.group(1)
        self.assertIn("cudaStreamSynchronize(nullptr)", body)
        self.assertNotIn("any_integrated_device", body, "device_copy must not bypass sync on discrete GPUs")

        nc = _strip_cpp_comments(
            "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / "src/models/nemochonk").glob("session_*.cpp")))
        )
        for fn in ("save_cells(", "restore_cells("):
            pos = nc.find(fn)
            self.assertNotEqual(pos, -1, f"nemochonk/session_*.cpp missing {fn}")
            snippet = nc[pos : pos + 2500]
            self.assertNotRegex(
                snippet,
                r"\bcudaMemcpy\s*\(",
                f"nemochonk {fn} must use cudaMemcpyAsync(..., stream_) rather than default-stream cudaMemcpy",
            )

    def test_cli_adapter_generate_calls_decode_kept(self):
        """PR #55: CLI speculative decode must call decode_kept() so recurrent GDP/conv states advance."""
        src = _strip_cpp_comments((ROOT / "src/program/generate/adapter.cpp").read_text(encoding="utf-8"))
        self.assertIn("->decode_kept(", src)

    def test_vision_decode_image_composites_alpha_over_white_by_default(self):
        """PR #85/#139 + Hy4.1 audit: decode_image() must composite RGBA/grey+alpha over white when alpha==nullptr."""
        src = _strip_cpp_comments((ROOT / "src/vision/preprocess.cpp").read_text(encoding="utf-8"))
        m = re.search(r"bool\s+decode_image\b(.*?)\n\}", src, flags=re.S)
        self.assertIsNotNone(m, "decode_image() not found")
        body = m.group(1)
        self.assertIn("255 - a", body, "decode_image() must composite transparent alpha pixels over white by default")

    def test_elastic_expert_cache_regrow_uses_chunked_vmm_and_shared_in_models(self):
        """PR #219 + #224: shared core::ElasticExpertCache::regrow() must grow VMM backing in chunks,
        and both hy4flash and nemochonk must use core::ElasticExpertCache rather than bespoke caches."""
        src = _strip_cpp_comments((ROOT / "src/core/elastic_expert_cache.cpp").read_text(encoding="utf-8"))
        m = re.search(r"void\s+ElasticExpertCache::regrow\b(.*?)\n\}", src, flags=re.S)
        self.assertIsNotNone(m, "ElasticExpertCache::regrow not found")
        body = m.group(1)
        self.assertIn("ensure_chunked_vram", body)
        self.assertNotIn("backing.ensure(", body)
        for model in ("hy4flash", "nemochonk"):
            hdr = _strip_cpp_comments((ROOT / f"src/models/{model}/model.hpp").read_text(encoding="utf-8"))
            self.assertIn("core::ElasticExpertCache", hdr, f"{model} must use core::ElasticExpertCache")
            self.assertNotRegex(hdr, r"\bstruct\s+(Hy4)?ExpertVramCache\b")

    def test_every_builtin_model_has_per_model_cmake(self):
        """#224: every model in MOENGINE_BUILTIN_MODELS owns its own src/models/<arch>/model.cmake."""
        cmake = (ROOT / "cmake/models.cmake").read_text(encoding="utf-8")
        m = re.search(r"set\(MOENGINE_BUILTIN_MODELS\s+([^)]+)\)", cmake)
        self.assertIsNotNone(m, "MOENGINE_BUILTIN_MODELS not found in cmake/models.cmake")
        for arch in m.group(1).split():
            self.assertTrue(
                (ROOT / f"src/models/{arch}/model.cmake").is_file(),
                f"missing src/models/{arch}/model.cmake",
            )


class DocumentationHygieneTests(unittest.TestCase):
    """Enforces CONTRIBUTING.md 300-line doc cap and zero broken internal links."""

    def test_markdown_files_under_300_lines_with_valid_internal_links(self):
        link_re = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
        broken = []
        over_limit = []
        for p in sorted(ROOT.rglob("*.md")):
            if ".git" in p.parts or "build" in p.parts:
                continue
            if p.is_symlink() and not p.exists():
                continue
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
            if len(lines) > 300:
                over_limit.append(f"{p.relative_to(ROOT)} ({len(lines)} lines)")
            for idx, line in enumerate(lines, 1):
                for m in link_re.finditer(line):
                    target = m.group(1).strip()
                    if target.startswith(("http://", "https://", "mailto:", "#")):
                        continue
                    path_part = target.split("#", 1)[0]
                    if not path_part:
                        continue
                    if not (p.parent / path_part).resolve().exists():
                        broken.append(f"{p.relative_to(ROOT)}:{idx} -> {target}")
        self.assertEqual(over_limit, [], f"Docs over CONTRIBUTING.md 300-line cap: {over_limit}")
        self.assertEqual(broken, [], f"Broken internal markdown links: {broken}")



class PillarGateContractTests(unittest.TestCase):
    """Verifies tools/check_pillars.mjs blocks legacy Q-quant, DirectForm PTQ, and kernel/stream sync regressions."""

    def _scan_js(self, file_path: str, line_text: str) -> str:
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        js = (
            "import { scanAddedLines } from './tools/check_pillars.mjs'; "
            f"const res = scanAddedLines([{{ file: {json.dumps(file_path)}, lineNo: 1, text: {json.dumps(line_text)} }}]); "
            "console.log(res.map(r => `${r.rule}:${r.severity}`).join(','));"
        )
        proc = subprocess.run([node, "--input-type=module", "-e", js], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, f"node failed: {proc.stderr}")
        return proc.stdout.strip()

    def test_blocks_legacy_qquant_in_models_and_dense(self):
        out = self._scan_js("src/models/hy4flash/model.cpp", "native_quantize_q8_1(x, xq, dim, T, s);")
        self.assertIn("no-legacy-qquant-in-models:BLOCK", out)
        out_compound = self._scan_js("src/models/nemochonk/session.hpp", "void* d_x_q8_1_ = nullptr;")
        self.assertIn("no-legacy-qquant-in-models:BLOCK", out_compound)
        out_dp4a_compound = self._scan_js("src/models/hy4flash/model.cpp", "bool use_dp4a = true;")
        self.assertIn("no-legacy-qquant-in-models:BLOCK", out_dp4a_compound)
        out_hdr = self._scan_js("include/moengine/models/hy4flash/meta.hpp", "void* d_x_q8_1 = nullptr;")
        self.assertIn("no-legacy-qquant-in-models:BLOCK", out_hdr)
        out_mmq = self._scan_js("src/dense/forward.cpp", "prefill::mmq::run(ctx, s);")
        self.assertIn("no-legacy-qquant-in-models:BLOCK", out_mmq)
        out_dp4a_macro = self._scan_js("src/models/hy4flash/model.cpp", "int v = DP4A(a, b, c);")
        self.assertIn("no-legacy-qquant-in-models:BLOCK", out_dp4a_macro)
        out_kdp4a = self._scan_js("src/models/nemochonk/session.hpp", "static constexpr int kDp4aMaxChunk = 64;")
        self.assertIn("no-legacy-qquant-in-models:BLOCK", out_kdp4a)
        out_kq8 = self._scan_js("src/models/nemochonk/session.hpp", "constexpr int kQ8_1 = 1;")
        self.assertIn("no-legacy-qquant-in-models:BLOCK", out_kq8)
        out_ok = self._scan_js("src/models/hy4flash/model.cpp", "native_quantize_q8_1(x, xq, dim, T, s); // qquant-ok: test")
        self.assertNotIn("no-legacy-qquant-in-models", out_ok)

    def test_blocks_directform_q8_0_and_q6_k_without_parens(self):
        out_q8 = self._scan_js("src/models/qwen4exp/load/direct_dense.cpp", "case DirectForm::Q8_0: break;")
        self.assertIn("no-silent-onload-ptq:BLOCK", out_q8)
        out_q6 = self._scan_js("src/models/qwen4exp/load/direct_dense.cpp", "if (f == DirectForm::Q6_K) return;")
        self.assertIn("no-silent-onload-ptq:BLOCK", out_q6)
        out_hdr = self._scan_js("include/moengine/models/hy4flash/direct_checkpoint.hpp", "case DirectForm::Q8_0: break;")
        self.assertIn("no-silent-onload-ptq:BLOCK", out_hdr)
        out_dense_q4 = self._scan_js("include/moengine/dense/foo.hpp", "case DirectForm::Q4_0: break;")
        self.assertIn("no-silent-onload-ptq:BLOCK", out_dense_q4)
        out_dense_q5 = self._scan_js("include/moengine/dense/foo.hpp", "case DirectForm::Q5_K: break;")
        self.assertIn("no-silent-onload-ptq:BLOCK", out_dense_q5)

    def test_quality_gate_wires_core_symbols_check(self):
        src = (ROOT / "tools/run_quality_gate.py").read_text(encoding="utf-8")
        self.assertIn("tools/check_core_symbols.sh", src)

    def test_blocks_device_sync_in_per_model_kernels(self):
        out = self._scan_js("src/models/hy4flash/kernels/foo.cu", "cudaDeviceSynchronize();")
        self.assertIn("no-kernel-device-sync:BLOCK", out)

    def test_warns_on_stream_sync_in_model_hotpath(self):
        out = self._scan_js("src/models/hy4flash/session.cpp", "cudaStreamSynchronize(stream_);")
        self.assertIn("no-hotpath-device-sync:WARN", out)


if __name__ == "__main__":
    unittest.main()
