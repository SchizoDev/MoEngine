#!/usr/bin/env node
/**
 * Shared 7-Pillar static quality & performance gate CLI for MoEngine.
 * Runs in continuous integration and local pre-commit hooks.
 *
 * Usage:
 *   node tools/check_pillars.mjs --staged
 *   node tools/check_pillars.mjs --diff origin/main...HEAD
 *   node tools/check_pillars.mjs --full-tree
 *   node tools/check_pillars.mjs --files src/foo.cu src/bar.cpp
 */
import { execFileSync } from "node:child_process";
import { existsSync, readdirSync, readFileSync, realpathSync } from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const GIT_EXEC_OPTS = { encoding: "utf8", maxBuffer: 64 * 1024 * 1024 };

export const EXTRA_RULES = [
  {
    id: "no-unconditional-fast-math-extended",
    severity: "BLOCK",
    filePattern: /^(?!tests\/|.*\/tests\/).*(\.(cu|cuh|inc|hpp|cpp)|CMakeLists\.txt|\.cmake)$/,
    excludeFilePattern: /_test\.(cu|cuh|inc|hpp|cpp)$/,
    linePattern: /(--?use_fast_math|\b__(expf|logf|powf|sinf|cosf|fdividef)\s*\()/,
    reason: "Fast-math intrinsic or --use_fast_math violates Pillar 3 (Quality First) unless allowlisted in tools/fast_math.allow.",
  },
  {
    id: "no-silent-onload-ptq",
    severity: "BLOCK",
    filePattern: /^(?:src|include\/moengine\/(?:models|dense))\/(?!.*(?:^|\/)tests?\/).*\.(cpp|hpp|cu|cuh)$/,
    linePattern: /(\b(encode_q6_k|q8_0_encode|Conv::Bf16ToQ8_0|Conv::Bf16ToQ4_0|nvfp4_quantize)\s*\(|\bDirectForm::(?:Q(?:8_0|6_K|5_K|4_K|4_0|2_0)|IQ\w*)\b)/,
    reason: "On-load weight requantization violates Pillar 4 (Provider-Faithful).",
  },
  {
    id: "no-hardcoded-concurrency-cap-extended",
    severity: "BLOCK",
    filePattern: /^src\/(?!.*(?:^|\/)tests?\/).*\.(cpp|hpp)$/,
    linePattern: /(pool_slots\s*\([^)]*\)\s*const\s*override\s*\{\s*return\s+1\s*;|\bo\.kv_pool\s*=\s*false\b|batch_rows\s*\(\s*\)\s*const\s*override\s*\{\s*return\s+0\s*;)/,
    reason: "Hardcoded single-slot or disabled KV-pool cap violates Pillar 5 (Concurrency First).",
  },
  {
    id: "no-default-disk-kv",
    severity: "BLOCK",
    filePattern: /^(serve|src)\/(?!.*(?:^|\/)tests?\/).*\.(py|cpp|hpp)$/,
    linePattern: /(conversation_cache_disk_mib\s*=\s*[1-9]|"--conversation-cache-dir",\s*str\(cdir)/,
    reason: "Disk KV cache must remain OFF by default (Zero-Disk Policy, Pillar 4).",
  },
  {
    id: "no-library-exit-abort",
    severity: "BLOCK",
    filePattern: /^(?:src|plugins)\/(?!.*(?:^|\/)(?:tests?|cli|program)(?:\/|_|\.)).*\.(cpp|hpp|cu|cuh)$/,
    excludeFilePattern: /_test\.(cpp|hpp|cu|cuh)$/,
    linePattern: /\b(std::)?(exit|abort|quick_exit)\s*\(/,
    reason: "Library code in src/ or plugins/ must return errors instead of calling exit/abort.",
  },
  {
    id: "no-kernel-device-sync",
    severity: "BLOCK",
    filePattern: /^(?:src\/(?:kernels|models\/[^/]+\/kernels)|plugins\/[^/]+\/kernels)\/(?!.*(?:^|\/)tests?\/).*\.(cu|cuh|cpp|hpp)$/,
    excludeFilePattern: /_test\.(cu|cuh|cpp|hpp)$/,
    linePattern: /\bcudaDeviceSynchronize\s*\(/,
    allowLinePattern: /\/\/\s*sync-ok:/i,
    reason: "cudaDeviceSynchronize() inside src/kernels/, src/models/*/kernels/, or plugins/*/kernels/ stalls all streams and violates Pillar 7 (Hardware-Roofline Speed).",
  },
  {
    id: "no-hotpath-device-sync",
    severity: "WARN",
    filePattern: /^src\/(models|dense|prefill)\/(?!.*(?:^|\/)tests?\/).*\.(cu|cuh|cpp|hpp)$/,
    linePattern: /\b(cudaDeviceSynchronize|cudaStreamSynchronize|cudaMemcpy)\s*\(/,
    allowLinePattern: /\/\/\s*sync-ok:/i,
    reason: "Synchronous cudaDeviceSynchronize()/cudaStreamSynchronize()/cudaMemcpy() on model/prefill paths risks stalling decode/CUDA graphs (Pillar 7); use async stream ops or annotate '// sync-ok: <reason>' for init/teardown.",
  },
  {
    id: "no-engine-env-knobs",
    severity: "BLOCK",
    filePattern: /^(src|include|plugins)\/(?!.*(?:^|\/)tests?\/).*\.(cu|cuh|cpp|hpp|c|h)$/,
    excludeFilePattern: /_test\.(cu|cuh|cpp|hpp|c|h)$/,
    linePattern: /\b(std::)?getenv\s*\(/,
    allowLinePattern: /"(CUDA_VISIBLE_DEVICES|CUDA_MODULE_LOADING|MOENGINE_API_KEY)"|\/\/\s*env-ok:/i,
    reason: "Environment-variable knobs in engine code violate CONTRIBUTING.md ('No environment-variable knobs'); expose a CLI/diagnostic flag (--diag-*) instead.",
  },
  {
    id: "no-bare-lossless-claim",
    severity: "WARN",
    filePattern: /\.(md|cpp|hpp|cu|cuh|py)$/i,
    excludeFilePattern: /(GOALS-AND-PR-GATES|moengine-dev|moengine-parity-kld|moengine-memory-parking|direct-safetensors-gotchas|nemochonk-perf|moengine-pillar-guard|check_pillars)/i,
    linePattern: /\blossless\b/i,
    allowLinePattern: /(Bit-exact repack|Speculative-only|distribution-lossless|Lossy|no bare "?lossless"?|never call .*lossless)/i,
    reason: 'Replace bare "lossless" with an explicit 3-tier tag: Bit-exact repack, Speculative-only, or Lossy / approximate.',
  },
  {
    id: "no-shell-true-subprocess",
    severity: "BLOCK",
    filePattern: /^(?:serve|tools)\/(?!tests\/).*\.py$/,
    excludeFilePattern: /(^|\/)tests?\/|(^|\/)test_[^\/]*\.py$/,
    linePattern: /subprocess\.\w+\([^)]*shell\s*=\s*(True|isinstance\()/,
    reason: "Use argv lists with shell=False (e.g. shlex.split) to prevent command injection in serve/ or tools/.",
  },
  {
    id: "no-stream-swap-pointer-eq",
    severity: "BLOCK",
    filePattern: /^src\/(?!.*(?:^|\/)tests?\/).*\.(cpp|hpp|cu|cuh)$/,
    linePattern: /\b(stream_\s*==\s*side_stream_|side_stream_\s*==\s*stream_)\b/,
    reason: "Never compare stream_ == side_stream_ after std::swap(stream_, side_stream_) (PR #122 fork_moe data race); track side-stream state with an explicit boolean.",
  },
  {
    id: "no-cub-device-radix-sort",
    severity: "BLOCK",
    filePattern: /^(src|include|plugins)\/(?!.*(?:^|\/)tests?\/).*\.(cpp|hpp|cu|cuh)$/,
    excludeFilePattern: /_test\.(cpp|hpp|cu|cuh)$/,
    linePattern: /cub::DeviceRadixSort|#\s*include\s*[<"]cub\/cub\.cuh[">]/,
    reason: "Do not use cub::DeviceRadixSort (triggers CUDA 13 invalid device ordinal crashes after VMM reclaim, PR #116); use sort-free kernels.",
  },
  {
    id: "no-inline-fast-math-ptx",
    severity: "WARN",
    filePattern: /^(src|include|plugins)\/(?!.*(?:^|\/)(?:tests?|ggml)\/).*\.(cu|cuh|inc)$/,
    excludeFilePattern: /_test\.(cu|cuh|inc)$/,
    linePattern: /\b(ex2|rcp|div|lg2|sin|cos|sqrt|tanh)\.approx(\.ftz)?\b/,
    allowLinePattern: /\/\/\s*ptx-ok:/i,
    reason: "Inline fast-math PTX (*.approx.ftz) bypasses --use_fast_math removal (PR #86); use IEEE math or annotate '// ptx-ok: <reason>' with KLD proof.",
  },
  {
    id: "no-legacy-qquant-in-models",
    severity: "BLOCK",
    filePattern: /^(?:src|include\/moengine)\/(?:models|dense)\/(?!.*(?:^|\/)tests?\/).*\.(cu|cuh|cpp|hpp|cmake)$/,
    linePattern: /(?:^|[^A-Za-z0-9])(?:q8_1|block_q8_1|native_q8_1_bytes|native_quantize_q8_1|dp4a|__dp4a|iq_kernels|moe_fused_iq|s2_gemv_q8|q80_screen\w*)(?:[^A-Za-z0-9]|$)|\bk(?:Dp4a|Q8_1)\w*\b|\bmmq::/i,
    allowLinePattern: /\/\/\s*qquant-ok:/i,
    reason: "Legacy GGML Q-quant / q8_1 / dp4a / mmq references in models/ or dense/ violate Pillar 4 (Provider-Faithful) & Pillar 7 (Hardware-Roofline Speed); use native BF16/FP8/MXFP8/NVFP4/MXFP4 kernels or annotate '// qquant-ok: <reason>' only for tracked legacy bridges.",
  },
];

function loadAllowlist(repoRoot) {
  const p = path.join(repoRoot, "tools", "fast_math.allow");
  if (!existsSync(p)) return new Set();
  return new Set(
    readFileSync(p, "utf8")
      .split(/\r?\n/)
      .map((l) => l.replace(/#.*$/, "").trim())
      .filter(Boolean)
  );
}

export function loadBaselineAllowlist(repoRoot) {
  const p = path.join(repoRoot, "tools", "pillar_baseline.allow");
  if (!existsSync(p)) return [];
  const out = [];
  for (const raw of readFileSync(p, "utf8").split(/\r?\n/)) {
    const clean = raw.replace(/#.*$/, "").trim();
    if (!clean) continue;
    const parts = clean.split(/\s+/);
    if (parts.length >= 2) out.push({ rule: parts[0], target: parts[1] });
  }
  return out;
}

function matchesBaseline(baseline, ruleId, file) {
  for (const entry of baseline) {
    if (entry.rule !== "*" && entry.rule !== ruleId) continue;
    if (entry.target.endsWith("/") ? file.startsWith(entry.target) : file === entry.target) {
      return true;
    }
  }
  return false;
}

function walkProductionFiles(repoRoot) {
  const exts = new Set([".cu", ".cuh", ".cpp", ".hpp", ".c", ".h", ".inc", ".cmake", ".py", ".md"]);
  const out = [];
  if (existsSync(path.join(repoRoot, "CMakeLists.txt"))) out.push("CMakeLists.txt");
  function walk(relDir) {
    const abs = path.join(repoRoot, relDir);
    if (!existsSync(abs)) return;
    for (const ent of readdirSync(abs, { withFileTypes: true })) {
      const rel = `${relDir}/${ent.name}`;
      if (ent.isDirectory()) {
        if (ent.name === "tests" || ent.name === "test" || ent.name === "ggml") continue;
        walk(rel);
      } else if (ent.isFile() && (ent.name === "CMakeLists.txt" || exts.has(path.extname(ent.name)))) {
        out.push(rel);
      }
    }
  }
  walk("src");
  walk("include");
  walk("cmake");
  walk("tools");
  walk("serve");
  walk("plugins");
  out.sort();
  return out;
}

function stripInlineComment(file, line) {
  if (file.endsWith(".py") || file.endsWith(".cmake") || file.endsWith("CMakeLists.txt")) {
    return line;
  }
  const idx = line.indexOf("//");
  return idx >= 0 ? line.slice(0, idx) : line;
}

function isCommentLine(file, trimmed) {
  if (!trimmed) return true;
  if (trimmed.startsWith("//") || trimmed.startsWith("/*") || trimmed.startsWith("*")) return true;
  if ((file.endsWith(".py") || file.endsWith(".cmake") || file.endsWith("CMakeLists.txt")) && trimmed.startsWith("#")) {
    return true;
  }
  return false;
}

export function scanAddedLines(addedEntries, allowlist = new Set(), baseline = []) {
  const findings = [];
  for (const { file, lineNo, text } of addedEntries) {
    const trimmed = text.trim();
    if (isCommentLine(file, trimmed)) continue;
    const codePart = stripInlineComment(file, text);
    for (const rule of EXTRA_RULES) {
      if (!rule.filePattern.test(file)) continue;
      if (rule.excludeFilePattern && rule.excludeFilePattern.test(file)) continue;
      if (rule.id === "no-unconditional-fast-math-extended" && allowlist.has(file)) continue;
      if (baseline.length > 0 && matchesBaseline(baseline, rule.id, file)) continue;
      if (rule.allowLinePattern && rule.allowLinePattern.test(text)) continue;
      if (rule.linePattern.test(codePart)) {
        findings.push({
          rule: rule.id,
          severity: rule.severity,
          file,
          lineNo,
          text: trimmed.slice(0, 140),
          reason: rule.reason,
        });
      }
    }
  }
  return findings;
}

export function parseUnifiedDiff(diffText) {
  const entries = [];
  let currentFile = "";
  let lineNo = 0;
  for (const raw of diffText.split(/\r?\n/)) {
    if (raw.startsWith("+++ b/")) {
      currentFile = raw.slice(6).trim();
    } else if (raw.startsWith("@@ ")) {
      const m = raw.match(/\+(\d+)/);
      lineNo = m ? Number(m[1]) : 0;
    } else if (raw.startsWith("+") && !raw.startsWith("+++")) {
      entries.push({ file: currentFile, lineNo, text: raw.slice(1) });
      lineNo += 1;
    } else if (!raw.startsWith("-")) {
      lineNo += 1;
    }
  }
  return entries;
}

function main() {
  const args = process.argv.slice(2);
  const repoRoot = process.cwd();
  const allowlist = loadAllowlist(repoRoot);
  const fullTree = args.includes("--full-tree");
  const baseline = fullTree ? loadBaselineAllowlist(repoRoot) : [];
  let entries = [];
  let modeLabel = "added lines";

  if (fullTree) {
    modeLabel = "full-tree production lines";
    for (const f of walkProductionFiles(repoRoot)) {
      const lines = readFileSync(path.join(repoRoot, f), "utf8").split(/\r?\n/);
      lines.forEach((text, i) => entries.push({ file: f, lineNo: i + 1, text }));
    }
  } else if (args.includes("--staged")) {
    const diff = execFileSync("git", ["diff", "--cached", "-U0", "--no-color"], GIT_EXEC_OPTS);
    entries = parseUnifiedDiff(diff);
  } else if (args.includes("--diff")) {
    const idx = args.indexOf("--diff");
    const range = args[idx + 1] || "HEAD~1...HEAD";
    const diff = execFileSync("git", ["diff", "-U0", "--no-color", range], GIT_EXEC_OPTS);
    entries = parseUnifiedDiff(diff);
  } else if (args.includes("--files")) {
    modeLabel = "file lines";
    const idx = args.indexOf("--files");
    for (const f of args.slice(idx + 1)) {
      if (!existsSync(f)) continue;
      const lines = readFileSync(f, "utf8").split(/\r?\n/);
      lines.forEach((text, i) => entries.push({ file: f, lineNo: i + 1, text }));
    }
  } else {
    const diff = execFileSync("git", ["diff", "-U0", "--no-color"], GIT_EXEC_OPTS);
    entries = parseUnifiedDiff(diff);
  }

  const findings = scanAddedLines(entries, allowlist, baseline);
  const blockers = findings.filter((f) => f.severity === "BLOCK");
  for (const f of findings) {
    console.error(`[${f.severity}] ${f.rule} (${f.file}:${f.lineNo}): ${f.reason}\n    ${f.text}`);
  }
  if (blockers.length > 0) {
    console.error(`MoEngine 7-Pillar Gate FAILED (${blockers.length} blocker(s)).`);
    process.exit(1);
  }
  console.log(`MoEngine 7-Pillar Gate PASSED (${entries.length} ${modeLabel} checked).`);
}

if (process.argv[1] && import.meta.url === pathToFileURL(realpathSync(process.argv[1])).href) {
  main();
}
