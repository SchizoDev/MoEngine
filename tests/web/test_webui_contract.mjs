// tests/web/test_webui_contract.mjs
// End-to-end WebUI DOM contract test: runs the real web/index.html, web/app.css, web/logs.js, and web/app.js
// in a Node vm harness against C++ server payloads so colored VRAM/RAM/Expert bars, .safetensors metadata,
// modals, SSE logs, and control endpoints can never silently regress.
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "../..");
const INDEX_HTML = fs.readFileSync(path.join(ROOT, "web/index.html"), "utf8");
const APP_CSS = fs.readFileSync(path.join(ROOT, "web/app.css"), "utf8");
const LOGS_JS = fs.readFileSync(path.join(ROOT, "web/logs.js"), "utf8");
const APP_JS = fs.readFileSync(path.join(ROOT, "web/app.js"), "utf8");

// 1. Static HTML/CSS/JS integrity checks
{
  assert.ok(INDEX_HTML.includes('href="web/favicon.svg?v=2"'), "favicon.svg cache-buster missing");
  const htmlIds = new Set([...INDEX_HTML.matchAll(/\bid="([^"]+)"/g)].map(m => m[1]));
  const jsIds = [...new Set([...APP_JS.matchAll(/\$\("#([a-z0-9-]+)"\)/g)].map(m => m[1]))]
    .filter(id => !/^(s|q|m|d|v|r|p|req)-live-/.test(id));
  const missingIds = jsIds.filter(id => !htmlIds.has(id));
  assert.deepEqual(missingIds, [], `Static DOM IDs referenced by app.js missing from index.html: ${missingIds.join(", ")}`);

  for (const cls of ["g", "c", "m", "f2", "a", "p", "pk", "stripe"]) {
    assert.ok(APP_CSS.includes(`.led-blocks i.${cls}`), `Missing LED bar CSS class .led-blocks i.${cls} in web/app.css`);
  }
}

// 2. Minimal in-memory DOM harness for executing web/app.js + web/logs.js directly
function createHarness({ monitorDetail = null, slotTail = null } = {}) {
  const nodes = new Map();
  const fetchCalls = [];
  function makeClassList(el) {
    const set = new Set();
    return {
      add(...cs) { cs.forEach(c => c && set.add(c)); el._className = [...set].join(" "); },
      remove(...cs) { cs.forEach(c => set.delete(c)); el._className = [...set].join(" "); },
      toggle(c, force) {
        const on = force === undefined ? !set.has(c) : !!force;
        if (on) set.add(c); else set.delete(c);
        el._className = [...set].join(" ");
        return on;
      },
      contains(c) { return set.has(c); },
      _sync(str) { set.clear(); String(str || "").split(/\s+/).filter(Boolean).forEach(c => set.add(c)); },
    };
  }
  function makeEl(id = "") {
    const listeners = new Map();
    const el = {
      id,
      _className: "",
      get className() { return this._className; },
      set className(v) { this._className = String(v || ""); this.classList._sync(this._className); },
      textContent: "",
      innerHTML: "",
      value: "",
      title: "",
      hidden: false,
      disabled: false,
      scrollTop: 0,
      scrollHeight: 0,
      clientHeight: 0,
      isConnected: true,
      dataset: {},
      style: { cssText: "" },
      attributes: {},
      previousElementSibling: { textContent: "" },
      setAttribute(k, v) { this.attributes[k] = String(v); },
      removeAttribute(k) { delete this.attributes[k]; },
      getAttribute(k) { return this.attributes[k] ?? null; },
      addEventListener(ev, fn) {
        if (!listeners.has(ev)) listeners.set(ev, []);
        listeners.get(ev).push(fn);
      },
      click(extra = {}) {
        const ev = { target: el, preventDefault() {}, stopPropagation() {}, ...extra };
        for (const fn of (listeners.get("click") || [])) fn(ev);
      },
      closest() { return null; },
      querySelector(s) { return getEl(s); },
      querySelectorAll() { return []; },
      appendChild() {},
      select() {},
      remove() {},
    };
    el.classList = makeClassList(el);
    return el;
  }
  const getEl = sel => {
    if (!nodes.has(sel)) nodes.set(sel, makeEl(sel));
    return nodes.get(sel);
  };
  const ctx = {
    document: {
      body: makeEl("body"),
      hidden: false,
      querySelector: getEl,
      querySelectorAll: () => [],
      createElement: tag => makeEl(tag),
      addEventListener() {},
      execCommand() {},
    },
    CSS: { escape: s => String(s) },
    navigator: {},
    sessionStorage: {
      _m: new Map(),
      getItem(k) { return this._m.has(k) ? this._m.get(k) : null; },
      setItem(k, v) { this._m.set(k, String(v)); },
    },
    location: { hash: "", host: "localhost:8080" },
    AbortController: globalThis.AbortController,
    TextDecoder,
    fetch(url, opts = {}) {
      const u = String(url);
      fetchCalls.push({ url: u, method: opts.method || "GET", body: opts.body || null, headers: opts.headers || {} });
      if (u.startsWith("api/state/stream") || u.startsWith("api/logs/stream")) {
        return new Promise(() => {});
      }
      if (u.startsWith("api/monitor?id=") && monitorDetail) {
        return Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve(monitorDetail) });
      }
      if (u.startsWith("api/slots/tail?id=") && slotTail) {
        return Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve(slotTail) });
      }
      return Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve({ status: "ok" }) });
    },
    ResizeObserver: class { observe() {} },
    matchMedia: () => ({ matches: false }),
    requestAnimationFrame: fn => fn(),
    setTimeout: () => 1,
    clearTimeout() {},
    performance: { now: () => 0 },
    devicePixelRatio: 1,
    window: { addEventListener() {} },
    console,
    createLogParser: null,
  };
  ctx.self = ctx;
  vm.createContext(ctx);
  vm.runInContext(LOGS_JS, ctx);
  const patchedApp = APP_JS.replace(
    "connectState();\n  connectLogs();",
    "globalThis.__test = { setState(m) { M = m; draw(); }, setLogs(ls) { UI.logs = ls; drawLogs(); }, setLogFilter(f) { UI.logFilter = f; drawLogs(); }, openDialog, closeDialog, renderDialog, UI, getVramBreakdown, getRamBreakdown, getLeaderboard };"
  );
  vm.runInContext(patchedApp, ctx);
  return { ctx, getEl, fetchCalls };
}

const GiB = 1024 ** 3;
const SAMPLE_SAFETENSORS = {
  arch: "MistralMoE",
  params: "95.0B",
  layers: 72,
  shards: 4,
  dtype: "MXFP4",
  disk_bytes: 54 * GiB,
  layer_quants: [
    { family: "MXFP4", dtype: "MXFP4", bytes: 46 * GiB },
    { family: "BF16", dtype: "BF16", bytes: 7 * GiB },
    { family: "F32", dtype: "F32", bytes: 1 * GiB },
  ],
};

const LIVE_STATE = {
  status: "ok",
  frontend: "cpp",
  loaded: true,
  asleep: false,
  model: "nemochonk-nano-95b",
  models: [
    { id: "nemochonk-nano-95b", status: { value: "loaded" }, asleep: false, loaded: true, max_context: 1048576, safetensors: SAMPLE_SAFETENSORS },
    { id: "muse-glimmer-1.5-30b-nvfp4", status: { value: "unloaded" }, asleep: false, loaded: false, max_context: 524288, safetensors: { arch: "MuseGlimmerForConditionalGeneration", params: "30.0B", layers: 52, shards: 5, dtype: "NVFP4", disk_bytes: 19 * GiB, layer_quants: [{ family: "NVFP4", dtype: "NVFP4", bytes: 18 * GiB }] } },
  ],
  leaderboard: [
    { id: "nemochonk-nano-95b", requests: 2, prompt: 594, reused: 285, written: 156, avgDec: 93.4, peakDec: 97.0, peakPre: 556.4, promptS: 1, decodeS: 2, safetensors: SAMPLE_SAFETENSORS },
    { id: "muse-glimmer-1.5-30b-nvfp4", requests: 0, prompt: 0, reused: 0, written: 0, avgDec: 0, peakDec: 0, peakPre: 0, promptS: 0, decodeS: 0, safetensors: null },
  ],
  engine: {
    model: "nemochonk-nano-95b",
    max_context: 1048576,
    kv: "fp8_ds_mla",
    kv_dtype: "fp8_ds_mla",
    expert_slots: 3995,
    expert_total: 14848,
    gpu_weight_bytes: 7 * GiB,
    vram_experts_bytes: 12 * GiB,
    vram_kv_bytes: 3 * GiB,
    host_weight_bytes: 40 * GiB,
    host_embedding_bytes: 1 * GiB,
    host_vision_bytes: 3 * GiB,
  },
  live: {
    state: "generating",
    queued: 1,
    queue: [{ id: "chatcmpl-9", endpoint: "/v1/chat/completions", prompt_tokens: 4096, waited_s: 5 }],
    tok_s: 97.0,
    prefill_tok_s_mean: 0.0,
  },
  speed: { decode_tok_s: 97.0, prefill_tok_s: 0.0 },
  history: {
    tok_s: [...Array(55).fill(0), 90.2, 94.5, 97.0, 0, 0],
    decode: [...Array(55).fill(0), 90.2, 94.5, 97.0, 0, 0],
    prefill: [...Array(54).fill(0), 556.4, 242.9, 0, 0, 0, 0],
    prefill_tok_s_mean: [...Array(54).fill(0), 556.4, 242.9, 0, 0, 0, 0],
  },
  conversation: { parked: 2, bytes: 2 * GiB, evictions: 0 },
  best: { decode: { tok_s: 97.0, id: "chatcmpl-2", time: 1798311838, output_tokens: 77 }, prefill: { tok_s: 556.4, id: "chatcmpl-1", time: 1798311837 } },
  hardware_static: { gpus: [{ index: 0, name: "NVIDIA GeForce RTX 5090 Laptop GPU", bus: "0000:01:00.0" }] },
  hardware: {
    cpu: 42.0,
    ram_total: 94 * GiB,
    ram_used: 60 * GiB,
    ram_cached: 24 * GiB,
    ram_parts: {
      experts: 40 * GiB,
      embeddings: 1 * GiB,
      vision: 3 * GiB,
      conversation: 2 * GiB,
      page_cache: 24 * GiB,
      other: 14 * GiB,
      pinned: true,
    },
    gpus: [{
      index: 0,
      name: "NVIDIA GeForce RTX 5090 Laptop GPU",
      mem_total: 24 * GiB,
      mem_used: 23 * GiB,
      util: 88,
      temp: 64,
      power: 120.5,
      power_limit: 150.0,
      vram_parts: { dense_weights: 7 * GiB, experts: 12 * GiB, kv: 3 * GiB, other: 1 * GiB },
    }],
  },
  slots: [
    { id: 0, is_processing: true, state: "decoding", n_ctx: 1048576, req_id: "chatcmpl-2", endpoint: "/v1/chat/completions", prompt_tokens: 308, reused: 285, generated: 77, ctx_used: 385, tok_s: 97.0, hit: 0.797, draft_len: 2.3, drafts_accepted: 39, drafts_offered: 64 },
    { id: 1, is_processing: false, state: "idle", n_ctx: 1048576 },
  ],
  requests: [
    { id: "chatcmpl-2", monitor_id: "chatcmpl-2", time: 1798311838, endpoint: "/v1/chat/completions", prompt_tokens: 308, reused: 285, output_tokens: 77, prompt_ms: 95.0, decode_ms: 794.0, decode_tok_s: 97.0, finish: "stop", http_status: 200 },
  ],
  totals: { requests: 2, prompt: 594, reused: 285, written: 156, prompt_ms: 609.0, decode_ms: 1670.0 },
};

// 3. Verify main dashboard + colored VRAM/Experts/RAM LED bars + CPU/GPU/Scope rendering
{
  const { ctx, getEl, fetchCalls } = createHarness({
    monitorDetail: {
      id: "chatcmpl-2",
      endpoint: "/v1/chat/completions",
      state: "done",
      input: JSON.stringify({ messages: [{ role: "user", content: "Echo UTF-8" }] }),
      reasoning: "Need exact echo.",
      output: "OK—confirmed…",
      tool_calls: [{ id: "call_1", name: "read_file", arguments: "{\"path\":\"README.md\"}" }],
      tools: ["read_file"],
      http_status: 200,
    },
    slotTail: { id: 0, tail: "OK—confirmed…", state: "decoding", phase: "decode", generated: 77 },
  });

  ctx.__test.setState(LIVE_STATE);

  // Active model & desktop visibility
  assert.equal(getEl("#empty-win").hidden, true, "empty-win must stay hidden when model is loaded");
  assert.equal(getEl("#active-desktop").hidden, false, "active-desktop must be visible when model is loaded");
  assert.equal(getEl("#model-combo-val").textContent, "nemochonk-nano-95b");
  assert.equal(getEl("#status-text").textContent, "GENERATING");
  assert.equal(getEl("#gpu-name-hdr").textContent, "RTX 5090 Laptop GPU");
  assert.equal(getEl("#cpu-lbl").textContent, "CPU 42%");
  assert.equal(getEl("#hw-pow").textContent, "121W");
  assert.ok(getEl("#g-pow").style.cssText.includes("width:81%"), `power gauge must use real 150W limit, got: ${getEl("#g-pow").style.cssText}`);

  // VRAM bar MUST be color-coded (green weights + cyan KV + gray overhead), never SPLIT N/A
  const vramHtml = getEl("#vram-blocks").innerHTML;
  const vramLeg = getEl("#vram-leg").innerHTML;
  assert.ok(vramHtml.includes('<i class="g"></i>'), `VRAM bar missing green weights blocks: ${vramHtml}`);
  assert.ok(vramHtml.includes('<i class="c"></i>'), `VRAM bar missing cyan KV blocks: ${vramHtml}`);
  assert.ok(!vramLeg.includes("SPLIT N/A"), `VRAM legend must not show SPLIT N/A: ${vramLeg}`);
  assert.ok(vramLeg.includes("W 19.0") && vramLeg.includes("KV 3.0"), `VRAM legend mismatch: ${vramLeg}`);

  // EXPERTS bar MUST be color-coded (green resident + amber offloaded) with real percentage
  const expHtml = getEl("#exp-bar").innerHTML;
  assert.equal(getEl("#exp-lbl").textContent, "27%");
  assert.ok(expHtml.includes('<i class="g"></i>') && expHtml.includes('<i class="a"></i>'), `Experts bar missing g/a segments: ${expHtml}`);

  // RAM bar MUST be color-coded (amber host experts + fg2 emb/vis + cyan conv KV + gray other)
  const ramHtml = getEl("#ram-blocks").innerHTML;
  assert.ok(ramHtml.includes('<i class="a"></i>'), `RAM bar missing amber host-experts blocks: ${ramHtml}`);
  assert.ok(ramHtml.includes('<i class="c"></i>'), `RAM bar missing cyan conversation-KV blocks: ${ramHtml}`);
  assert.ok(ramHtml.includes('<i class="m"></i>'), `RAM bar missing gray OS blocks: ${ramHtml}`);

  // Oscilloscope scopes rendered as 28 narrow 1 Hz columns (never fat 2-bar blocks)
  const decSvg = getEl("#chart-dec").innerHTML;
  const preSvg = getEl("#chart-pre").innerHTML;
  assert.ok(decSvg.includes("<svg") && decSvg.includes("97"), "Decode scope missing");
  assert.ok(preSvg.includes("<svg") && preSvg.includes("556"), "Prefill scope missing");
  const decCols = new Set([...decSvg.matchAll(/<rect x="([^"]+)"/g)].map(m => m[1]));
  const preCols = new Set([...preSvg.matchAll(/<rect x="([^"]+)"/g)].map(m => m[1]));
  assert.equal(decCols.size, 28, `Decode scope must render 28 1-second columns, got ${decCols.size}`);
  assert.equal(preCols.size, 28, `Prefill scope must render 28 1-second columns, got ${preCols.size}`);
  assert.ok(decSvg.includes('width="5.8"') && preSvg.includes('width="5.8"'), "Oscilloscope bars must be narrow 1 Hz columns (5.8px), not wide per-request blocks");
  assert.ok(decSvg.includes('fill="var(--unlit)"') && preSvg.includes('fill="var(--unlit)"'), "Idle seconds must render unlit baseline ticks");

  // 4. Verify EVERY modal renders complete data (no unavailable placeholders)
  ctx.__test.openDialog({ type: "vram" });
  const vramDlg = getEl("#dlg-body").innerHTML;
  assert.ok(!vramDlg.includes("VRAM split unavailable"), "VRAM modal showed split unavailable");
  assert.ok(!vramDlg.includes("KV cache size unavailable"), "VRAM modal showed KV unavailable");
  assert.ok(vramDlg.includes("3,995 / 14,848 experts resident"), "VRAM modal missing resident expert count");
  assert.ok(vramDlg.includes("fp8_ds_mla"), "VRAM modal missing KV format");

  ctx.__test.openDialog({ type: "ram" });
  const ramDlg = getEl("#dlg-body").innerHTML;
  assert.ok(ramDlg.includes("44.0G"), "RAM modal missing PINNED total (40+1+3=44.0G)");
  assert.ok(ramDlg.includes("Offloaded Experts"), "RAM modal missing Offloaded Experts row");
  assert.ok(ramDlg.includes("OS Page Cache"), "RAM modal missing OS Page Cache row");

  ctx.__test.openDialog({ type: "model", id: "nemochonk-nano-95b" });
  const modelDlg = getEl("#dlg-body").innerHTML;
  assert.ok(!modelDlg.includes("No .safetensors metadata available"), "Model modal showed missing safetensors metadata");
  assert.ok(modelDlg.includes("MistralMoE") && modelDlg.includes("95.0B") && modelDlg.includes("72L") && modelDlg.includes("4 .safetensors") && modelDlg.includes("DTYPE MXFP4"),
    `Model modal missing safetensors header fields: ${modelDlg}`);
  assert.ok(modelDlg.includes("SAFETENSORS LAYER QUANTS"), "Model modal missing layer quants table");

  ctx.__test.openDialog({ type: "slot", id: 0 });
  await new Promise(r => setImmediate(r));
  const slotDlg = getEl("#dlg-body").innerHTML;
  assert.ok(slotDlg.includes("80%") && slotDlg.includes("39/64") && slotDlg.includes("draft_len=2.3"),
    `Slot modal missing live expert hit/draft stats: ${slotDlg}`);
  assert.ok(fetchCalls.some(c => c.url === "api/slots/tail?id=0"), "Slot modal did not fetch api/slots/tail?id=0");

  ctx.__test.openDialog({ type: "req", id: "chatcmpl-2", monId: "chatcmpl-2", tab: "read" });
  await new Promise(r => setImmediate(r));
  const reqDlg = getEl("#dlg-body").innerHTML;
  assert.ok(fetchCalls.some(c => c.url === "api/monitor?id=chatcmpl-2"), "Request modal did not fetch api/monitor?id=chatcmpl-2");
  assert.ok(reqDlg.includes("Echo UTF-8") && reqDlg.includes("Need exact echo.") && reqDlg.includes("OK—confirmed…") && reqDlg.includes("Tools (1)"),
    `Request modal missing transcript sections: ${reqDlg}`);

  ctx.__test.openDialog({ type: "queue" });
  assert.ok(getEl("#dlg-body").innerHTML.includes("chatcmpl-9"), "Queue modal missing queued request");

  ctx.__test.openDialog({ type: "decode" });
  assert.ok(getEl("#dlg-body").innerHTML.includes("97.0"), "Decode modal missing rate");

  ctx.__test.openDialog({ type: "prefill" });
  assert.ok(getEl("#dlg-body").innerHTML.includes("556"), "Prefill modal missing peak prefill");

  // 5. Verify Logs rendering + Warn filter
  ctx.__test.setLogs([
    { id: 1, t: 1798311819, src: "srv", lvl: "info", msg: "moengine serve started" },
    { id: 2, t: 1798311825, src: "req", lvl: "warn", msg: "kv headroom low" },
  ]);
  assert.equal(getEl("#btn-warn-filter").textContent, "Warn (1)");
  assert.ok(getEl("#log-well").innerHTML.includes("moengine serve started") && getEl("#log-well").innerHTML.includes("kv headroom low"));
  ctx.__test.setLogFilter("warn");
  assert.ok(!getEl("#log-well").innerHTML.includes("moengine serve started") && getEl("#log-well").innerHTML.includes("kv headroom low"));

  // 6. Verify Unload / Wake controls POST to the exact server routes
  getEl("#btn-unload").click();
  await new Promise(r => setImmediate(r));
  const unloadPost = fetchCalls.find(c => c.method === "POST" && c.url === "v1/unload");
  assert.ok(unloadPost && unloadPost.body === JSON.stringify({ model: "nemochonk-nano-95b" }), "Unload button did not POST v1/unload");

  ctx.__test.setState({
    ...LIVE_STATE,
    live: { ...LIVE_STATE.live, state: "reading", tok_s: null, prefill_tok_s_mean: 8192.0 },
    speed: { decode_tok_s: 0.0, prefill_tok_s: 8192.0 },
    slots: [
      { id: 0, is_processing: true, state: "prefill", n_ctx: 1048576, req_id: "chatcmpl-3", endpoint: "/v1/chat/completions", prompt_tokens: 2048, reused: 512, generated: 0, ctx_used: 2048, prefill_done: 1024, progress: 0.5 },
      { id: 1, is_processing: false, state: "idle", n_ctx: 1048576 },
    ],
  });
  assert.ok(getEl("#kpi-pre").innerHTML.includes("8,192"), `Prefill KPI missing live PP rate: ${getEl("#kpi-pre").innerHTML}`);
  assert.ok(getEl("#slot-list").innerHTML.includes("50%") && getEl("#slot-list").innerHTML.includes('<i class="stripe"></i>'),
    `Prefill slot row missing 50% striped progress: ${getEl("#slot-list").innerHTML}`);

  ctx.__test.setState({
    ...LIVE_STATE,
    asleep: true,
    live: { ...LIVE_STATE.live, state: "asleep" },
    models: [{ ...LIVE_STATE.models[0], asleep: true, status: { value: "asleep" } }],
  });
  assert.equal(getEl("#btn-unload").textContent, "Wake");
  getEl("#btn-unload").click();
  await new Promise(r => setImmediate(r));
  const wakePost = fetchCalls.find(c => c.method === "POST" && c.url === "wake");
  assert.ok(wakePost && wakePost.body === JSON.stringify({ model: "nemochonk-nano-95b" }), "Wake button did not POST wake");
}

console.log("test_webui_contract.mjs: ALL PASSED");
