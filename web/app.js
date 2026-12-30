"use strict";
(function () {
  const $ = s => document.querySelector(s);
  const num = v => typeof v === "number" && Number.isFinite(v);
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const fmt = (v, d = 0) => num(v) ? v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d }) : "—";
  const kt = n => !num(n) ? "0" : n >= 1e9 ? `${(n / 1e9).toFixed(2)}B` : n >= 1e6 ? `${(n / 1e6).toFixed(2)}M` : n >= 1e3 ? `${(n / 1e3).toFixed(1)}k` : String(Math.round(n));
  const gib = n => num(n) ? (n / 1024 ** 3) : 0;
  const kb = str => { const b = String(str ?? "").length; return b >= 1024 ? `${(b / 1024).toFixed(1)} KB` : `${b} B`; };
  const p2 = n => String(n).padStart(2, "0");
  const clock = ts => {
    const ms = ts > 1e12 ? ts : ts * 1000;
    const d = new Date(ms);
    return `${p2(d.getHours())}:${p2(d.getMinutes())}:${p2(d.getSeconds())}`;
  };
  const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const shortEp = p => String(p || "—").replace(/^\/?v1\//, "").replace("chat/completions", "chat");
  const shortGpu = s => String(s || "—").replace(/^NVIDIA\s+/i, "").replace(/^GeForce\s+/i, "");
  const storeGet = k => { try { return sessionStorage.getItem(k); } catch (_) { return null; } };
  const storeSet = (k, v) => { try { sessionStorage.setItem(k, v); } catch (_) {} };
  const ahead = (o, k) => o == null ? undefined : o[k];

  let apiKey = storeGet("moengine.key") || "";
  let M = null;
  let pendingAct = null;
  let lastLog = null;
  let logInstance = null;

  const UI = {
    theme95: storeGet("moengine.theme95") === "1",
    logFilter: "all",
    showIdleSlots: false,
    showAllModels: false,
    mobTab: "req",
    activeWin: "telemetry",
    dialog: null,
    comboIdx: 0,
    logs: [],
    reqCache: new Map(),
  };

  if (UI.theme95) {
    document.body.classList.add("theme-95");
    $("#btn-theme").classList.add("pressed");
  }

  function authHeaders(json = true) {
    return {
      ...(json ? { "Content-Type": "application/json" } : {}),
      ...(apiKey ? { Authorization: `Bearer ${apiKey}` } : {}),
    };
  }

  function copyText(text, btn) {
    const done = () => {
      if (!btn) return;
      const prev = btn.textContent;
      btn.textContent = "Copied";
      setTimeout(() => { if (btn.isConnected) btn.textContent = prev; }, 1200);
    };
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(done).catch(() => fallbackCopy(text, done));
    } else {
      fallbackCopy(text, done);
    }
  }
  function fallbackCopy(text, done) {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.cssText = "position:fixed;left:-9999px;top:0;";
    document.body.appendChild(ta);
    ta.select();
    try { document.execCommand("copy"); } catch (_) {}
    ta.remove();
    done();
  }

  /* ---- Discrete equal-width LED bars (zero half-bars) ---- */
  function renderLedBlocks(total, segments) {
    const out = [];
    let filled = 0;
    for (const [count, cls] of segments) {
      for (let i = 0; i < count && filled < total; i++, filled++) out.push(`<i class="${cls}"></i>`);
    }
    while (filled < total) { out.push("<i></i>"); filled++; }
    return out.join("");
  }

  function quantizeSegments(total, parts) {
    const out = [];
    let used = 0;
    for (const [frac, cls] of parts) {
      if (!num(frac) || frac <= 0 || used >= total) continue;
      let n = Math.round(frac * total);
      if (n === 0 && frac > 0.0005 && used < total) n = 1;
      n = Math.min(n, total - used);
      if (n > 0) { out.push([n, cls]); used += n; }
    }
    return out;
  }

  function gaugeColor(pct) {
    return pct >= 90 ? "var(--crimson)" : pct >= 75 ? "var(--amber)" : "var(--phosphor)";
  }

  function renderScope(values, color, segmented, peakVal) {
    const arr = (values && values.length ? values : Array(28).fill(0)).slice(-28);
    const W = 240, H = 38;
    const windowMax = Math.max(...arr.filter(num), 0);
    const peak = Math.max(windowMax, num(peakVal) ? peakVal : 0);
    const maxVal = Math.max(10, peak);
    const step = W / arr.length;
    const bw = Math.max(3, step * 0.68);
    let body = "";
    arr.forEach((raw, i) => {
      const v = num(raw) ? raw : 0;
      const x = i * step + (step - bw) / 2;
      if (v <= 0) {
        body += `<rect x="${x.toFixed(1)}" y="${H - 2}" width="${bw.toFixed(1)}" height="2" fill="var(--unlit)"/>`;
        return;
      }
      const h = Math.max(3, (v / maxVal) * H);
      if (segmented) {
        const segH = 3, gap = 1.5;
        const count = Math.max(1, Math.floor(h / (segH + gap)));
        for (let k = 0; k < count; k++) {
          const y = H - (k + 1) * (segH + gap) + gap;
          body += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${bw.toFixed(1)}" height="${segH}" fill="${color}" fill-opacity="${k === count - 1 ? 1 : 0.78}"/>`;
        }
      } else {
        body += `<rect x="${x.toFixed(1)}" y="${(H - h).toFixed(1)}" width="${bw.toFixed(1)}" height="${h.toFixed(1)}" fill="${color}" fill-opacity="0.88"/>`;
      }
    });
    const maxLbl = peak > 0 ? (maxVal >= 1000 ? kt(maxVal) : Math.round(maxVal)) : "";
    return `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" aria-hidden="true">${body}</svg>${maxLbl !== "" ? `<span class="scope-tick top">${maxLbl}</span>` : ""}`;
  }

  /* ---- Derived live telemetry helpers (wired to real /api/state/stream schema + additive fallbacks) ---- */
  const ALLOWED_STATES = new Set(["loaded", "asleep", "loading", "failed", "unloaded"]);
  const modelState = m => {
    const raw = (m && m.status && typeof m.status === "object" ? m.status.value : m?.state);
    const s = typeof raw === "string" ? raw.trim().toLowerCase() : "";
    return ALLOWED_STATES.has(s) ? s : (s === "sleeping" ? "asleep" : "unloaded");
  };
  const effectiveState = m => {
    if (!m) return "unloaded";
    const st = modelState(m);
    if (st === "loading" || st === "failed") return st;
    if (m.asleep) return "asleep";
    return st;
  };
  function activeModel() {
    const models = M?.models || [];
    const engName = M?.engine?.model;
    const byEng = engName ? models.find(m => m.id === engName) : null;
    const isAct = m => { const st = effectiveState(m); return st === "loaded" || st === "loading"; };
    const found = (byEng && isAct(byEng) ? byEng : null)
      || models.find(isAct)
      || byEng
      || models.find(m => effectiveState(m) === "asleep");
    if (found) return found;
    // Single-model mode: M.models may be omitted while M.engine.model + M.live.state describe the loaded model.
    const liveSt = M?.live?.state;
    if (M?.engine?.model && liveSt && liveSt !== "unloaded") {
      return {
        id: M.engine.model,
        status: { value: liveSt === "loading" ? "loading" : "loaded" },
        asleep: liveSt === "asleep",
        max_context: M.engine.max_context || 0,
      };
    }
    return null;
  }

  function gpuName(gpu0) {
    const stGpus = M?.hardware_static?.gpus || [];
    const match = num(gpu0?.index) ? stGpus.find(g => g.index === gpu0.index) : stGpus[0];
    return shortGpu(match?.name || gpu0?.name);
  }

  function getVramBreakdown() {
    const gpus = M?.hardware?.gpus || [];
    const gpu0 = gpus[0] || {};
    const total = num(gpu0.mem_total) ? gib(gpu0.mem_total) : 0;
    const used = num(gpu0.mem_used) ? gib(gpu0.mem_used) : 0;
    const free = Math.max(0, total - used);
    const eng = M?.engine || {};
    const vp = gpu0.vram_parts || null;
    const live = ahead(M, "vram_breakdown");
    const slots = M?.slots || [];

    if (live && Array.isArray(live.weights)) {
      return {
        hasSplit: true, kvKnown: num(live.kv_bytes),
        total, used, free,
        vExp: gib(live.weights_bytes),
        vKv: gib(live.kv_bytes),
        vOth: gib(live.overhead_bytes),
        kvFmt: live.kv_dtype || eng.kv || "—",
        weights: live.weights.map(w => ({ name: w.name, detail: w.detail || "", gb: gib(w.bytes), color: "var(--phosphor)" })),
        kvSlots: (live.kv_slots || []).map(sl => ({ id: sl.slot, name: `s${sl.slot + 1} · ${shortEp(sl.endpoint)}`, detail: `${kt(sl.tokens)} tok · ${live.kv_dtype || ""}`, gb: gib(sl.bytes), color: "var(--cyan)" })),
        kvIdle: gib(live.kv_idle_bytes || 0),
        overhead: (live.overhead || []).map(o => ({ name: o.name, detail: o.detail || "", gb: gib(o.bytes), color: "var(--fg-3)" })),
      };
    }

    const hasSplit = !!(
      (vp && (num(vp.experts) || num(vp.dense_weights) || num(vp.kv)))
      || (num(eng.gpu_weight_bytes) && eng.gpu_weight_bytes > 0)
      || (num(eng.vram_experts_bytes) && eng.vram_experts_bytes > 0)
    );
    if (!hasSplit) {
      return {
        hasSplit: false, kvKnown: false,
        total, used, free,
        vExp: null, vKv: null, vOth: used,
        kvFmt: eng.kv_dtype || eng.kv || "—",
        weights: [],
        kvSlots: [],
        kvIdle: 0,
        overhead: used > 0.05 ? [{
          name: "Total GPU Memory In Use (unsplit)",
          detail: "engine did not report per-component VRAM breakdown",
          gb: used, color: "var(--fg-3)",
        }] : [],
      };
    }

    const vDense = num(vp?.dense_weights) ? gib(vp.dense_weights) : (num(eng.gpu_weight_bytes) ? gib(eng.gpu_weight_bytes) : 0);
    const vExperts = num(vp?.experts) ? gib(vp.experts) : (num(eng.vram_experts_bytes) ? gib(eng.vram_experts_bytes) : 0);
    const vExp = vDense + vExperts;
    const kvKnown = num(vp?.kv) || num(eng.vram_kv_bytes);
    const vKv = num(vp?.kv) ? gib(vp.kv) : (num(eng.vram_kv_bytes) ? gib(eng.vram_kv_bytes) : 0);
    const vOth = num(vp?.other) ? gib(vp.other) : Math.max(0, used - vExp - vKv);
    const activeSlots = slots.filter(s => s.is_processing || (s.state && s.state !== "idle"));
    const sumTok = activeSlots.reduce((a, s) => a + (s.ctx_used || 0), 0);
    const kvSlots = kvKnown ? activeSlots.map(s => ({
      id: s.id,
      name: `s${(s.id ?? 0) + 1} · ${shortEp(s.endpoint || s.path || s.api)}`,
      detail: `${kt(s.ctx_used || 0)} tok${s.state === "prefill" ? " (prefill)" : ""}`,
      gb: sumTok > 0 ? ((s.ctx_used || 0) / sumTok) * vKv : 0,
      color: "var(--cyan)",
    })) : [];
    const weights = [];
    if (vDense > 0) {
      weights.push({ name: "Dense & Fixed Weights (VRAM)", detail: "attention, routers, norms & output head", gb: vDense, color: "var(--phosphor)" });
    }
    if (vExperts > 0) {
      weights.push({
        name: eng.expert_total ? "Routed Experts (VRAM Cache)" : "Model Weights (VRAM)",
        detail: eng.expert_total ? `${fmt(eng.expert_slots)} / ${fmt(eng.expert_total)} experts resident` : "GPU resident weights",
        gb: vExperts, color: "var(--phosphor)",
      });
    }
    const overhead = vOth > 0.05 ? [{
      name: vDense > 0 ? "Workspaces & CUDA Runtime" : "Dense Weights / Workspaces / Runtime",
      detail: vDense > 0 ? "activations, scratch & CUDA context" : "non-expert weights, activations & CUDA context",
      gb: vOth, color: "var(--fg-3)",
    }] : [];
    return { hasSplit: true, kvKnown, total, used, free, vExp, vKv, vOth, kvFmt: eng.kv_dtype || eng.kv || "KV", weights, kvSlots, kvIdle: kvKnown && !activeSlots.length ? vKv : 0, overhead };
  }

  function getRamBreakdown() {
    const hw = M?.hardware || {};
    const total = num(hw.ram_total) ? gib(hw.ram_total) : 0;
    const used = num(hw.ram_used) ? gib(hw.ram_used) : 0;
    const avail = Math.max(0, total - used);
    const bw = ahead(hw, "ram_bw_gbs");
    const eng = M?.engine || {};
    const conv = M?.conversation || {};
    const rp = hw.ram_parts || null;
    const live = ahead(M, "ram_breakdown");

    if (live && Array.isArray(live.items)) {
      return {
        total, used, avail, bw,
        pinnedKnown: num(live.pinned_bytes),
        pinned: num(live.pinned_bytes) ? gib(live.pinned_bytes) : null,
        items: live.items.map(it => ({ name: it.name, detail: it.detail || "", gb: gib(it.bytes), color: safeCssColor(it.color), cls: it.cls || "m", pinned: !!it.pinned })),
        parked: (live.parked || []).map(p => ({ id: p.id, tok: p.tokens || 0, gb: gib(p.bytes), age: p.age || "—" })),
      };
    }

    const hostExp = num(rp?.experts) ? gib(rp.experts) : gib(eng.host_weight_bytes || 0);
    const hostEmb = num(rp?.embeddings) ? gib(rp.embeddings) : gib(eng.host_embedding_bytes || 0);
    const hostVis = num(rp?.vision) ? gib(rp.vision) : gib(eng.host_vision_bytes || 0);
    const convGb = num(rp?.conversation) ? gib(rp.conversation) : gib(conv.bytes || 0);
    const sleepModGb = num(rp?.sleeping_models) ? gib(rp.sleeping_models) : 0;
    const sleepKvGb = num(rp?.sleeping_kv) ? gib(rp.sleeping_kv) : 0;
    const pageCacheGb = num(rp?.page_cache) ? gib(rp.page_cache) : gib(hw.ram_cached || 0);
    // Invariant: when rp.other is present from router.cpp, sleeping_models and sleeping_kv are already deducted.
    const otherGb = num(rp?.other)
      ? (num(rp.conversation) ? gib(rp.other) : Math.max(0, gib(rp.other) - convGb))
      : Math.max(0, used - hostExp - hostEmb - hostVis - convGb - sleepModGb - sleepKvGb);
    const pinnedKnown = rp?.pinned === true || rp?.pinned === false;
    const isPinned = rp?.pinned === true;
    const items = [
      hostExp > 0 ? { name: "Offloaded Experts / Host Weights", detail: isPinned ? "pinned host slabs" : "host expert arena", gb: hostExp, color: "var(--amber)", cls: "a", pinned: isPinned, inUsed: true } : null,
      hostEmb > 0 ? { name: "Host-Resident Token Embeddings", detail: isPinned ? "mapped pinned host RAM" : "host RAM", gb: hostEmb, color: "var(--fg-2)", cls: "f2", pinned: isPinned, inUsed: true } : null,
      hostVis > 0 ? { name: "Host-Staged Vision Encoder", detail: isPinned ? "page-locked host RAM" : "RAM-staged encoder", gb: hostVis, color: "var(--fg-2)", cls: "f2", pinned: isPinned, inUsed: true } : null,
      convGb > 0 ? { name: "Conversation Cache (Active KV)", detail: `${conv.parked || 0} chats · ${conv.evictions || 0} evict`, gb: convGb, color: "var(--cyan)", cls: "c", pinned: false, inUsed: true } : null,
      sleepModGb > 0 ? { name: "Sleeping Models (RAM Weights)", detail: "inactive model state in RAM", gb: sleepModGb, color: "var(--sleep)", cls: "p", pinned: false, inUsed: true } : null,
      sleepKvGb > 0 ? { name: "Sleeping Models KV Cache", detail: "inactive KV state in RAM", gb: sleepKvGb, color: "var(--sleep-kv)", cls: "pk", pinned: false, inUsed: true } : null,
      otherGb > 0 ? { name: "OS / Other Processes", detail: "non-reclaimable system & runtime", gb: otherGb, color: "var(--fg-3)", cls: "m", pinned: false, inUsed: true } : null,
      pageCacheGb > 0 ? { name: "OS Page Cache (reclaimable)", detail: "file-backed mmap cache (not in USED)", gb: pageCacheGb, color: "var(--fg-3)", cls: "m", pinned: false, inUsed: false } : null,
    ].filter(Boolean);
    const pinned = pinnedKnown ? (isPinned ? (hostExp + hostEmb + hostVis) : 0) : null;
    return { total, used, avail, bw, pinnedKnown, pinned, items, parked: [] };
  }

  function getLeaderboard() {
    const liveLb = ahead(M, "leaderboard");
    if (Array.isArray(liveLb) && liveLb.length) {
      return liveLb.map(m => ({
        ...m,
        input: Math.max(0, (m.prompt || 0) - Math.min(m.reused || 0, m.prompt || 0)),
        cached: Math.min(m.reused || 0, m.prompt || 0),
        output: m.written || 0,
        total: (m.prompt || 0) + (m.written || 0),
      }));
    }
    const t = M?.totals || {};
    const cur = activeModel();
    const models = M?.models || [];
    const prompt = t.prompt || 0;
    const cached = Math.min(t.reused || 0, prompt);
    const input = Math.max(0, prompt - cached);
    const output = t.written || 0;
    if (!cur && models.length === 0) return [];
    const primaryId = cur ? cur.id : models[0].id;
    const rows = [{
      id: primaryId,
      requests: t.requests || 0,
      input, cached, output,
      total: input + cached + output,
      avgDec: t.decode_ms > 0 ? (output / (t.decode_ms / 1000)) : 0,
      peakDec: M?.best?.decode?.tok_s || 0,
      peakPre: M?.best?.prefill?.tok_s || 0,
      promptS: Math.round((t.prompt_ms || 0) / 1000),
      decodeS: Math.round((t.decode_ms || 0) / 1000),
      safetensors: cur?.safetensors || null,
    }];
    models.forEach(m => {
      if (m.id !== primaryId) {
        rows.push({ id: m.id, requests: 0, input: 0, cached: 0, output: 0, total: 0, avgDec: 0, peakDec: 0, peakPre: 0, promptS: 0, decodeS: 0, safetensors: m.safetensors || null });
      }
    });
    return rows;
  }

  /* ---- Server Controls ---- */
  async function control(path, modelId) {
    pendingAct = { path, modelId };
    draw();
    try {
      const r = await fetch(path, {
        method: "POST",
        headers: authHeaders(true),
        body: JSON.stringify(modelId ? { model: modelId } : {}),
      });
      if (!r.ok) {
        let msg = `HTTP ${r.status}`;
        try { const b = await r.json(); msg = b?.error?.message || b?.detail || b?.status || msg; } catch {}
        throw new Error(msg);
      }
    } catch (e) {
      UI.logs.push({ t: Date.now() / 1000, src: "ui", lvl: "err", msg: `${path} failed: ${e.message}` });
      pendingAct = null;
      draw();
    }
  }

  /* ---- Main Render ---- */
  function dedupeLogs(list) {
    const out = [];
    for (const l of list) {
      const prev = out[out.length - 1];
      if (prev && prev.src === l.src && prev.lvl === l.lvl && prev.msg === l.msg) {
        prev.count = (prev.count || 1) + 1;
        prev.t = l.t;
      } else {
        out.push({ ...l, count: 1 });
      }
    }
    return out;
  }

  function syncActiveWin() {
    document.querySelectorAll("[data-win]").forEach(el => el.classList.toggle("active", el.dataset.win === UI.activeWin));
  }
  function syncMobTabs() {
    document.querySelectorAll("[data-mtab]").forEach(b => b.classList.toggle("pressed", b.dataset.mtab === UI.mobTab));
    $("#win-req").classList.toggle("mob-hide", UI.mobTab !== "req");
    $("#win-log").classList.toggle("mob-hide", UI.mobTab !== "log");
  }

  function draw() {
    const models = M?.models || [];
    const cur = activeModel();
    const curSt = cur ? effectiveState(cur) : null;
    const isLoaded = curSt === "loaded";
    const isLoad = !!cur && (curSt === "loading" || M?.live?.state === "loading");
    const isAsleep = !!cur && (curSt === "asleep" || M?.live?.state === "asleep");
    const isNone = !M || (!cur && !pendingAct);

    if (pendingAct && (
      (pendingAct.path === "v1/unload" && (!isLoaded || (pendingAct.modelId && cur?.id !== pendingAct.modelId))) ||
      ((pendingAct.path === "v1/load" || pendingAct.path === "wake") &&
        (isLoaded || curSt === "failed" || curSt === "error" || (pendingAct.path === "v1/load" && isAsleep)) &&
        (!pendingAct.modelId || cur?.id === pendingAct.modelId))
    )) {
      pendingAct = null;
    }

    // Combo-box options
    $("#model-combo-val").textContent = cur ? cur.id : (M ? "— No model loaded —" : "— Offline —");
    $("#model-combo-val").title = cur ? cur.id : "";
    const menu = $("#model-combo-menu");
    const badgeFor = m => {
      const st = effectiveState(m);
      const lbl = st === "asleep" ? "SLEEPING" : st.toUpperCase();
      return `<span class="m-state ${esc(st)}">${esc(lbl)}</span>`;
    };
    const menuHtml = models.map((m, i) => {
      const sel = cur && m.id === cur.id;
      const spec = m.max_context ? kt(m.max_context) : "";
      return `<button type="button" class="combo90-opt${sel ? " selected" : ""}" id="mopt-${i}" role="option" aria-selected="${sel}" data-model="${esc(m.id)}"><span class="m-label"><span class="m-name-txt">${esc(m.id)}</span>${badgeFor(m)}</span><span class="spec">${esc(spec)}</span></button>`;
    }).join("");
    if (menu.dataset.h !== menuHtml) { menu.innerHTML = menuHtml; menu.dataset.h = menuHtml; }

    $("#btn-unload").hidden = !cur || isLoad;
    $("#btn-unload").disabled = !!pendingAct;
    $("#btn-unload").textContent = pendingAct ? (pendingAct.path === "v1/unload" ? "Unloading…" : "Loading…") : (isAsleep ? "Wake" : "Unload");
    $(".taskbar").classList.toggle("no-unload", !cur || isLoad);

    const slots = M?.slots || [];
    const activeSlots = slots.filter(s => s.is_processing || (s.state && s.state !== "idle"));
    const led = $("#status-led");
    if (!M) {
      led.className = "led";
      $("#status-text").textContent = "OFFLINE";
    } else if (isLoad) {
      led.className = "led load";
      const loadPct = num(M.live?.load?.percent) ? Math.round(M.live.load.percent)
        : num(cur?.progress) ? Math.round(cur.progress * 100) : null;
      $("#status-text").textContent = loadPct != null ? `LOADING ${loadPct}%` : "LOADING";
    } else if (isAsleep) {
      led.className = "led warn";
      $("#status-text").textContent = "ASLEEP";
    } else if (activeSlots.length > 0 || M.live?.state === "generating") {
      led.className = "led on";
      $("#status-text").textContent = "GENERATING";
    } else if (isLoaded) {
      led.className = "led on";
      $("#status-text").textContent = "READY";
    } else {
      led.className = "led";
      $("#status-text").textContent = "IDLE";
    }

    $("#empty-win").hidden = !isNone;
    $("#active-desktop").hidden = isNone;
    if (isNone) {
      const authEl = $("#auth");
      const locked = !M && !!authEl && !authEl.hidden;
      $("#empty-title").textContent = locked ? "LOCKED" : (M ? "NO MODEL LOADED" : "OFFLINE");
      const qm = $("#quick-models");
      if (qm) {
        qm.innerHTML = (locked || !M) ? "" : models.slice(0, 6).map(m =>
          `<button type="button" class="btn90" data-quick="${esc(m.id)}">${esc(m.id)}</button>`
        ).join("");
      }
      return;
    }

    // Telemetry Faceplate
    const gpu0 = (M.hardware?.gpus || [])[0] || {};
    $("#gpu-name-hdr").textContent = gpuName(gpu0);


    const decHist = (M.history?.tok_s || M.history?.decode || []).map(v => num(v) ? v : 0);
    const decSlots = activeSlots.filter(s => s.state === "decoding" || s.state === "decode");
    const isDecoding = decSlots.length > 0 || (M.live?.state === "generating" && M.live?.phase !== "prefill");
    const decNow = isDecoding
      ? (num(M.speed?.decode_tok_s) && M.speed.decode_tok_s > 0 ? M.speed.decode_tok_s : (num(M.live?.tok_s) ? M.live.tok_s : 0))
      : 0;
    $("#kpi-dec").innerHTML = `${decNow.toFixed(1)}<small>tok/s</small>`;
    $("#kpi-dec").classList.toggle("idle", decNow <= 0);
    $("#dec-status").textContent = decSlots.length > 0 ? `${decSlots.length} ACTIVE` : (isDecoding ? "ACTIVE" : "IDLE");
    $("#chart-dec").innerHTML = renderScope(decHist, "var(--phosphor)", true, M.best?.decode?.tok_s);

    const r0 = (M.requests || [])[0];
    const preSeries = M.history?.prefill || M.history?.prefill_tok_s_mean;
    const preHist = Array.isArray(preSeries) ? preSeries.map(v => (num(v) && v > 0) ? v : 0) : Array(28).fill(0);
    const isPrefilling = activeSlots.some(s => s.state === "prefill") || M.live?.state === "reading" || M.live?.phase === "prefill";
    const preNow = isPrefilling
      ? (num(M.speed?.prefill_tok_s) && M.speed.prefill_tok_s > 0 ? M.speed.prefill_tok_s
        : (num(M.live?.prefill_tok_s_mean) ? M.live.prefill_tok_s_mean
          : (M.live?.phase === "prefill" && num(M.live?.tok_s) ? M.live.tok_s : 0)))
      : 0;
    const hitPct = r0 && r0.prompt_tokens > 0 && num(r0.reused) ? Math.round(clamp((r0.reused / r0.prompt_tokens) * 100, 0, 100)) : null;
    $("#kpi-pre").innerHTML = `${fmt(preNow)}<small>tok/s</small>`;
    $("#kpi-pre").classList.toggle("idle", preNow <= 0);
    $("#cache-badge").textContent = hitPct != null ? `${hitPct}% HIT` : "—";
    $("#chart-pre").innerHTML = renderScope(preHist, "var(--cyan)", false, M.best?.prefill?.tok_s);

    // VRAM & Experts
    const vb = getVramBreakdown();
    $("#vram-lbl").textContent = vb.total > 0 ? `${vb.used.toFixed(1)} / ${Math.round(vb.total)}G` : "—";
    const vramScale = vb.total > 0 ? 32 / vb.total : 0;
    if (vb.hasSplit) {
      $("#vram-blocks").innerHTML = renderLedBlocks(32, [
        [Math.round(vb.vExp * vramScale), "g"],
        [Math.round((vb.kvKnown ? vb.vKv : 0) * vramScale), "c"],
        [Math.round(vb.vOth * vramScale), "m"],
      ]);
      $("#vram-leg").innerHTML = `<span><i style="background:var(--phosphor)"></i>W ${vb.vExp.toFixed(1)}</span><span><i style="background:var(--cyan)"></i>KV ${vb.kvKnown ? vb.vKv.toFixed(1) : "—"}</span><span><i style="background:var(--fg-3)"></i>OH ${vb.vOth.toFixed(1)}</span>`;
    } else {
      $("#vram-blocks").innerHTML = renderLedBlocks(32, [[Math.round(vb.used * vramScale), "m"]]);
      $("#vram-leg").innerHTML = `<span><i style="background:var(--fg-3)"></i>USED ${vb.used.toFixed(1)}G</span><span style="color:var(--fg-3)">SPLIT N/A</span>`;
    }

    const eng = M.engine || {};
    const hasExp = eng.expert_total > 0;
    const expHead = $("#exp-lbl")?.previousElementSibling;
    if (isAsleep) {
      if (expHead) expHead.textContent = hasExp ? "EXPERTS" : "IN VRAM";
      $("#exp-lbl").textContent = "RAM";
      $("#exp-bar").innerHTML = renderLedBlocks(32, [[32, "p"]]);
    } else if (hasExp) {
      if (expHead) expHead.textContent = "EXPERTS";
      const expPct = clamp(Math.round(((eng.expert_slots || 0) / eng.expert_total) * 100), 0, 100);
      const expBlocks = Math.round((expPct / 100) * 32);
      $("#exp-lbl").textContent = `${expPct}%`;
      $("#exp-bar").innerHTML = renderLedBlocks(32, [[expBlocks, "g"], [32 - expBlocks, "a"]]);
    } else {
      if (expHead) expHead.textContent = "IN VRAM";
      const rp = M.hardware?.ram_parts || {};
      const gpusAll = M.hardware?.gpus || [];
      const sumDense = gpusAll.reduce((acc, g) => acc + (num(g?.vram_parts?.dense_weights) ? Math.max(0, g.vram_parts.dense_weights) : 0), 0);
      const vramWeightBytes = sumDense > 0 ? sumDense : (vb.hasSplit ? Math.max(0, vb.vExp * 1073741824) : 0);
      const hwEmb = num(rp.embeddings) ? Math.max(0, rp.embeddings) : (num(eng.host_embedding_bytes) ? Math.max(0, eng.host_embedding_bytes) : 0);
      const hwVis = num(rp.vision) ? Math.max(0, rp.vision) : (num(eng.host_vision_bytes) ? Math.max(0, eng.host_vision_bytes) : 0);
      const hwWt = num(eng.host_weight_bytes) ? Math.max(0, eng.host_weight_bytes) : 0;
      const hostWeightBytes = hwWt + hwEmb + hwVis;
      const totalModelBytes = vramWeightBytes + hostWeightBytes;
      const hasKnownSplit = isLoaded && totalModelBytes > 0 && vramWeightBytes > 0;
      if (hasKnownSplit) {
        const vramPct = clamp(Math.round((vramWeightBytes / totalModelBytes) * 100), 0, 100);
        const vramBlocks = Math.round((vramPct / 100) * 32);
        $("#exp-lbl").textContent = `${vramPct}% VRAM`;
        $("#exp-bar").innerHTML = renderLedBlocks(32, [[vramBlocks, "g"], [32 - vramBlocks, "a"]]);
      } else {
        $("#exp-lbl").textContent = "—";
        $("#exp-bar").innerHTML = renderLedBlocks(32, []);
      }
    }

    // GPU & Host RAM
    const util = num(gpu0.util) ? Math.round(gpu0.util) : 0;
    const pow = num(gpu0.power) ? Math.round(gpu0.power) : 0;
    const powLim = num(gpu0.power_limit) && gpu0.power_limit > 0 ? gpu0.power_limit : 575;
    const temp = num(gpu0.temp) ? Math.round(gpu0.temp) : 0;
    const cpuVal = num(M.hardware?.cpu) ? M.hardware.cpu : M.hardware?.cpu_util;
    $("#hw-util").textContent = num(gpu0.util) ? `${util}%` : "—";
    $("#hw-pow").textContent = num(gpu0.power) ? `${pow}W` : "—";
    $("#hw-temp").textContent = num(gpu0.temp) ? `${temp}°C` : "—";
    $("#g-util").style.cssText = `width:${clamp(util, 0, 100)}%; background:${gaugeColor(util)}`;
    $("#g-pow").style.cssText = `width:${clamp(Math.round(pow / powLim * 100), 0, 100)}%; background:${gaugeColor(pow / powLim * 100)}`;
    $("#g-temp").style.cssText = `width:${clamp(Math.round(temp / 90 * 100), 0, 100)}%; background:${gaugeColor(temp / 90 * 100)}`;
    $("#cpu-lbl").textContent = num(cpuVal) ? `CPU ${Math.round(cpuVal)}%` : "HOST";

    const rb = getRamBreakdown();
    $("#ram-lbl").textContent = rb.total > 0 ? `${rb.used.toFixed(1)} / ${Math.round(rb.total)}G` : "—";
    $("#ram-blocks").innerHTML = renderLedBlocks(24, rb.total > 0 ? quantizeSegments(24, rb.items.filter(it => it.inUsed !== false).map(it => [it.gb / rb.total, it.cls])) : []);

    // Queue (Strictly 1 line; server sends M.live.queue)
    const queue = M.live?.queue || M.queue || [];
    const qBar = $("#queue-bar");
    qBar.hidden = queue.length === 0;
    if (queue.length > 0) {
      const qTok = queue.reduce((a, b) => a + (b.prompt_tokens || b.prompt || 0), 0);
      const hol = queue[0];
      const holTok = hol.prompt_tokens || hol.prompt || 0;
      const holWait = Math.round(hol.waited_s ?? hol.wait_s ?? hol.wait ?? 0);
      const maxWait = Math.max(...queue.map(q => Math.round(q.waited_s ?? q.wait_s ?? q.wait ?? 0)));
      const hot = queue.length >= 10 || maxWait >= 30;
      qBar.classList.toggle("hot", hot);
      $("#queue-led").className = "led " + (hot ? "err" : "warn");
      $("#queue-lbl").textContent = `QUEUE · ${queue.length} · ${kt(qTok)}`;
      $("#queue-items").textContent = queue.length === 1
        ? `HOL ${kt(holTok)} (${holWait}s)`
        : `HOL ${kt(holTok)} (${holWait}s) · +${queue.length - 1}`;
    }

    // Slots (24 discrete LED blocks, bounded scroll, scrollTop preserved)
    const ctxMax = slots[0]?.n_ctx || cur?.max_context || eng.max_context || 0;
    $("#slot-count-hdr").textContent = slots.length ? `${activeSlots.length}/${slots.length}${ctxMax ? ` · CTX ${kt(ctxMax)}` : ""}` : (isAsleep ? "RAM" : "—");
    const slEl = $("#slot-list");
    const slScroll = slEl.scrollTop;
    if (!slots.length) {
      slEl.innerHTML = `<div style="padding:14px; text-align:center; color:var(--fg-2);" class="mono">${isLoad ? "LOADING" : isAsleep ? "ASLEEP" : "NO SLOTS"}</div>`;
    } else {
      const idle = slots.filter(s => !(s.is_processing || (s.state && s.state !== "idle")));
      const visible = UI.showIdleSlots || activeSlots.length === 0 ? slots : activeSlots;
      const hdr = `<div class="slot-hdr"><span>ID</span><span>EP</span><span>TOK/S</span><span>CTX</span><span>USED</span><span>HIT</span></div>`;
      const rows = visible.map(s => {
        const isIdle = !(s.is_processing || (s.state && s.state !== "idle"));
        const isPre = s.state === "prefill";
        const nCtx = s.n_ctx || ctxMax || 1;
        const used = s.ctx_used || 0;
        const cached = Math.min(s.reused || 0, used);
        const gen = s.generated || 0;
        const read = Math.max(0, used - cached - gen);
        const hit = num(s.hit) ? `${Math.round(clamp(s.hit * 100, 0, 100))}%` : "—";
        const preProg = num(s.progress) ? s.progress : (s.prompt_tokens > 0 && num(s.prefill_done) ? s.prefill_done / s.prompt_tokens : null);
        const segs = isPre
          ? quantizeSegments(24, [[clamp(preProg != null ? preProg : 0, 0, 1), "stripe"]])
          : quantizeSegments(24, [[cached / nCtx, "c"], [read / nCtx, "m"], [gen / nCtx, "g"]]);
        const slotRate = num(s.tok_s) ? s.tok_s : (num(s.decode_tok_s) ? s.decode_tok_s : null);
        const rateStr = isPre ? (preProg != null ? `${Math.round(clamp(preProg, 0, 1) * 100)}%` : "PRE") : isIdle ? "—" : (slotRate != null ? slotRate.toFixed(1) : "—");
        return `<button type="button" class="slot-row ${isIdle ? "idle-row" : isPre ? "pre" : "dec"}" data-slot="${s.id}">
          <span class="slot-id"><span class="led ${isIdle ? "" : isPre ? "load" : "on"}"></span>s${(s.id ?? 0) + 1}</span>
          <span class="slot-ep">${isIdle ? "—" : esc(shortEp(s.endpoint || s.path || s.api))}</span>
          <span class="slot-rate ${isIdle ? "idle" : isPre ? "pre" : ""}">${rateStr}</span>
          <span class="led-blocks slot-bar" style="grid-template-columns:repeat(24,1fr);">${renderLedBlocks(24, segs)}</span>
          <span class="slot-stat-grp">
            <span class="slot-ctx">${isIdle ? "0" : kt(used)}</span>
            <span class="slot-hit">${isIdle ? "—" : hit}</span>
          </span>
        </button>`;
      }).join("");
      const idleBar = idle.length && activeSlots.length > 0
        ? `<button type="button" class="idle-summary" id="btn-toggle-idle" aria-expanded="${UI.showIdleSlots}"><span>${idle.length} idle</span><span>${UI.showIdleSlots ? "▲" : "▼"}</span></button>`
        : "";
      slEl.innerHTML = hdr + rows + idleBar;
      slEl.scrollTop = slScroll;
    }

    // Tokens & Top-3 Expandable Leaderboard
    const t = M.totals || {};
    const tPrompt = t.prompt || 0;
    const tCached = Math.min(t.reused || 0, tPrompt);
    const tInput = Math.max(0, tPrompt - tCached);
    const tOut = t.written || 0;
    const tTotal = tInput + tCached + tOut;
    $("#token-grid").innerHTML = `
      <div class="tok-cell"><div class="k">TOTAL</div><div class="v hi">${kt(tTotal)}</div></div>
      <div class="tok-cell"><div class="k"><i style="background:var(--fg-2)"></i>INPUT</div><div class="v">${kt(tInput)}</div></div>
      <div class="tok-cell"><div class="k"><i style="background:var(--cyan)"></i>CACHED</div><div class="v cy">${kt(tCached)}</div></div>
      <div class="tok-cell"><div class="k"><i style="background:var(--amber)"></i>OUTPUT</div><div class="v am">${kt(tOut)}</div></div>
    `;
    $("#lb-reqs-tot").textContent = `${fmt(t.requests || 0)} REQS`;

    const lbEl = $("#lb-list");
    const lbScroll = lbEl.scrollTop;
    const lb = getLeaderboard().sort((a, b) => b.total - a.total || a.id.localeCompare(b.id));
    if (!lb.length || lb[0].total === 0) {
      lbEl.classList.remove("expanded");
      lbEl.innerHTML = `<div class="lb-empty">NO TOKEN ACTIVITY</div>`;
    } else {
      const maxTot = Math.max(1, lb[0].total);
      const extra = Math.max(0, lb.length - 3);
      const vis = UI.showAllModels ? lb : lb.slice(0, 3);
      lbEl.classList.toggle("expanded", UI.showAllModels && extra > 0);
      const rowsHtml = vis.map((m, idx) => {
        const segs = quantizeSegments(40, [[m.cached / maxTot, "c"], [m.input / maxTot, "f2"], [m.output / maxTot, "a"]]);
        return `<button type="button" class="lb-row is-btn" data-lb-model="${esc(m.id)}">
          <div class="lb-top">
            <div class="lb-name" title="${esc(m.id)}"><span class="rank-stamp ${idx === 0 ? "r1" : ""}">#${idx + 1}</span><span class="lb-name-txt">${esc(m.id)}</span></div>
            <div class="lb-nums">
              <span class="c-in" data-lbl="IN">${kt(m.input)}</span>
              <span class="c-ca" data-lbl="CACHE">${kt(m.cached)}</span>
              <span class="c-out" data-lbl="OUT">${kt(m.output)}</span>
              <span class="tot" data-lbl="TOTAL">${kt(m.total)}</span>
            </div>
          </div>
          <div class="well led-blocks lb-bar" style="grid-template-columns:repeat(40,1fr);">${renderLedBlocks(40, segs)}</div>
        </button>`;
      }).join("");
      const toggleBar = extra > 0
        ? `<button type="button" class="idle-summary" id="btn-toggle-models" aria-expanded="${UI.showAllModels}"><span>${UI.showAllModels ? `Showing all ${lb.length} models` : `+${extra} more models`}</span><span>${UI.showAllModels ? "▲" : "▼"}</span></button>`
        : "";
      lbEl.innerHTML = rowsHtml + toggleBar;
      lbEl.scrollTop = lbScroll;
    }

    // Requests
    const reqs = (M.requests || []).slice(0, 8);
    $("#req-list").innerHTML = reqs.length ? reqs.map(r => {
      const stCode = r.http_status ?? r.status;
      const err = (stCode && stCode >= 400) || r.finish === "error";
      const hit = r.prompt_tokens > 0 && num(r.reused) ? Math.round(clamp((r.reused / r.prompt_tokens) * 100, 0, 100)) : null;
      const rid = r.id || "req";
      const monId = r.monitor_id || rid;
      return `<button type="button" class="req-row ${err ? "err" : ""}" data-req="${esc(rid)}" data-req-mon="${esc(monId)}">
        <div class="req-r1">
          <span class="${err ? "req-err" : ""}" title="${esc(rid)}">${esc(rid)}</span>
          <span style="color:${err ? "var(--crimson)" : "var(--phosphor)"}">${err ? esc(String(stCode || "ERR")) : (num(r.decode_tok_s) ? r.decode_tok_s.toFixed(1) : "—")}</span>
        </div>
        <div class="req-r2">
          <span>${r.time ? clock(r.time) : "—"} · /${esc(shortEp(r.endpoint || r.path))}</span>
          <span>${kt(r.prompt_tokens || 0)} (${hit != null ? `${hit}%` : "—"}) → ${fmt(r.output_tokens || 0)}</span>
        </div>
      </button>`;
    }).join("") : `<div class="lb-empty">NO REQUESTS YET</div>`;

    drawLogs();
    syncActiveWin();
    syncMobTabs();
    if (UI.dialog) patchDialogLive();
  }

  function drawLogs() {
    const warns = UI.logs.filter(l => l.lvl === "warn" || l.lvl === "err");
    const errs = UI.logs.filter(l => l.lvl === "err");
    if (UI.seenWarnCount == null) UI.seenWarnCount = 0;
    if (UI.seenErrCount == null) UI.seenErrCount = 0;
    if (UI.mobTab === "log") {
      UI.seenWarnCount = warns.length;
      UI.seenErrCount = errs.length;
    }
    const logTab = document.querySelector('[data-mtab="log"]');
    if (logTab) {
      const hasUnreadErr = errs.length > UI.seenErrCount;
      const hasUnreadWarn = warns.length > UI.seenWarnCount;
      logTab.classList.toggle("has-err", hasUnreadErr);
      logTab.classList.toggle("has-warn", !hasUnreadErr && hasUnreadWarn);
    }
    $("#btn-warn-filter").textContent = `Warn (${warns.length})`;
    const shown = dedupeLogs(UI.logFilter === "warn" ? warns : UI.logs);
    const lw = $("#log-well");
    const wasTop = lw.scrollTop < 20;
    lw.innerHTML = shown.slice(-40).reverse().map(l =>
      `<div class="log-row ${esc(l.lvl || "info")}"><span class="t">${l.t ? clock(l.t) : "—"}</span><span class="s">${esc(l.src || "srv")}</span><span class="m">${esc(l.msg)}${l.count > 1 ? `<span class="dup">×${l.count}</span>` : ""}</span></div>`
    ).join("");
    if (wasTop) lw.scrollTop = 0;
  }

  /* ---- Modals (Built Once on Open; Patched In-Place on Ticks for Smooth Mobile Scroll) ---- */
  function fetchSlotTail(d) {
    if (!d || d.type !== "slot" || d.tailBusy || d.tailBlockedMsg) return;
    d.tailBusy = true;
    fetch(`api/slots/tail?id=${encodeURIComponent(d.id)}`, { headers: authHeaders(false) })
      .then(async r => {
        if (r.status === 403) {
          let msg = "Content inspection disabled by server policy";
          try { const b = await r.json(); msg = b?.error?.message || msg; } catch {}
          d.tailBlockedMsg = msg;
          if (UI.dialog !== d) return null;
          const stEl = $("#s-live-stream");
          if (stEl) stEl.textContent = msg;
          return null;
        }
        return r.ok ? r.json() : null;
      })
      .then(data => {
        if (UI.dialog !== d) return;
        if (data && typeof data.tail === "string") {
          d.tailText = data.tail;
          d.tailGen = data.generated;
          d.tailState = data.state;
          d.tailPhase = data.phase;
          const stEl = $("#s-live-stream");
          const s = (M?.slots || []).find(x => x.id === d.id);
          const isIdle = !s || !(s.is_processing || (s.state && s.state !== "idle"));
          if (stEl && !isIdle && data.tail) {
            const atBottom = (stEl.scrollHeight - stEl.scrollTop - stEl.clientHeight) < 24;
            stEl.innerHTML = `${esc(data.tail)}<span class="tok-cursor"></span>`;
            if (atBottom) stEl.scrollTop = stEl.scrollHeight;
          }
        }
      })
      .catch(() => {})
      .finally(() => { d.tailBusy = false; });
  }

  function fetchReqDetail(spec, initial = false) {
    if (!spec || spec.type !== "req" || spec.reqBusy) return;
    const cached = UI.reqCache.get(spec.id);
    const stale = !cached || cached.state === "queued" || cached.state === "generating";
    if (!stale) return;
    if (spec.policyBlocked) { spec.loading = false; return; }
    spec.reqBusy = true;
    spec.loading = !cached;
    if (initial && !cached) renderDialog(false);
    const qid = spec.monId || spec.id;
    fetch(`api/monitor?id=${encodeURIComponent(qid)}`, { headers: authHeaders(false) })
      .then(async r => {
        if (r.status === 403) {
          let msg = "Content inspection disabled by server policy";
          try { const b = await r.json(); msg = b?.error?.message || msg; } catch {}
          spec.policyBlocked = true;
          throw new Error(msg);
        }
        if (!r.ok) {
          let msg = `HTTP ${r.status}`;
          try { const b = await r.json(); msg = b?.error?.message || msg; } catch {}
          throw new Error(msg);
        }
        return r.json();
      })
      .then(data => {
        if (data) {
          const hadCache = UI.reqCache.has(spec.id);
          putReqCache(spec.id, data);
          spec.loading = false;
          spec.fetchErr = null;
          if (UI.dialog?.type === "req" && UI.dialog.id === spec.id) {
            if (!hadCache) {
              spec.openSecs = null; // recompute auto-collapse thresholds against real fetched payload
              renderDialog(false);
            } else {
              // In-flight live refresh: patch leaf text nodes without touching scroll or openSecs
              const outEl = $("#req-live-out");
              if (outEl && typeof data.output === "string") {
                const isCapped = data.output.length > 4096 && !spec.fullSecs?.has("out");
                const shown = isCapped ? data.output.slice(0, 4096) + "\n…" : data.output;
                const atBottom = (outEl.scrollHeight - outEl.scrollTop - outEl.clientHeight) < 24;
                outEl.textContent = shown;
                if (atBottom) outEl.scrollTop = outEl.scrollHeight;
                if (spec.copyMap) spec.copyMap.out = data.output;
                const szEl = $("#req-live-out-sz");
                if (szEl) szEl.textContent = kb(data.output);
              }
            }
          }
        }
      })
      .catch(e => {
        spec.loading = false;
        if (UI.dialog?.type === "req" && UI.dialog.id === spec.id) {
          UI.dialog.fetchErr = e.message;
          renderDialog(false);
        }
      })
      .finally(() => { spec.reqBusy = false; });
  }

  function openDialog(spec) {
    UI.dialog = spec;
    $("#dlg-backdrop").hidden = false;
    renderDialog(true);
    if (spec.type === "slot") {
      const s = (M?.slots || []).find(x => x.id === spec.id);
      if (s && (s.is_processing || (s.state && s.state !== "idle"))) fetchSlotTail(spec);
    }
    if (spec.type === "req") {
      fetchReqDetail(spec, true);
    }
  }
  function closeDialog() {
    UI.dialog = null;
    $("#dlg-backdrop").hidden = true;
  }

  function renderDialog(resetScroll = false) {
    const d = UI.dialog;
    if (!d) return;
    const body = $("#dlg-body");
    const savedBody = resetScroll ? 0 : body.scrollTop;
    const savedInner = resetScroll ? [] : Array.from(body.querySelectorAll(".mem-tbl, .q-tbl")).map(el => el.scrollTop);

    if (d.type === "vram") {
      const vb = getVramBreakdown();
      const cur = activeModel();
      const curSt = cur ? modelState(cur) : null;
      const isLoaded = !!cur && curSt === "loaded" && !cur.asleep;
      $("#dlg-title").textContent = `VRAM · ${vb.used.toFixed(1)} / ${vb.total.toFixed(1)}G`;
      const pct = g => vb.total > 0 ? `${Math.round((g / vb.total) * 100)}%` : "0%";
      const row = (it, btnAttr = "") => {
        const tag = btnAttr ? `button type="button" class="mem-row is-btn" ${btnAttr}` : `div class="mem-row${it.muted ? " muted" : ""}"`;
        return `<${tag}><span class="m-name"><i class="m-dot" style="background:${it.color}"></i>${esc(it.name)}</span><span class="m-det">${esc(it.detail)}</span><span class="m-sz">${it.gb != null ? `${it.gb.toFixed(2)}G` : "—"}</span><span class="m-pct">${it.gb != null ? pct(it.gb) : "—"}</span>${btnAttr ? "</button>" : "</div>"}`;
      };
      const blocks = vb.total > 0
        ? (vb.hasSplit
          ? renderLedBlocks(32, quantizeSegments(32, [[vb.vExp / vb.total, "g"], [(vb.kvKnown ? vb.vKv : 0) / vb.total, "c"], [vb.vOth / vb.total, "m"]]))
          : renderLedBlocks(32, quantizeSegments(32, [[vb.used / vb.total, "m"]])))
        : renderLedBlocks(32, []);
      const weightsEmpty = vb.hasSplit
        ? row({ name: "No weights resident", detail: "idle or asleep", gb: 0, color: "var(--unlit)", muted: true })
        : row({ name: isLoaded ? "VRAM split unavailable" : "No weights resident", detail: isLoaded ? "engine did not report component breakdown" : "idle or asleep", gb: null, color: "var(--unlit)", muted: true });
      body.innerHTML = `
        <div class="token-strip" style="grid-template-columns:repeat(4,1fr);">
          <div class="tok-cell"><div class="k">USED</div><div class="v hi" id="v-live-used">${vb.used.toFixed(1)}G</div></div>
          <div class="tok-cell"><div class="k">FREE</div><div class="v" id="v-live-free">${vb.free.toFixed(1)}G</div></div>
          <div class="tok-cell"><div class="k"><i style="background:var(--phosphor)"></i>WEIGHTS</div><div class="v" id="v-live-wt">${vb.hasSplit ? `${vb.vExp.toFixed(1)}G` : "—"}</div></div>
          <div class="tok-cell"><div class="k"><i style="background:var(--cyan)"></i>KV (${esc(vb.kvFmt)})</div><div class="v cy" id="v-live-kv">${vb.kvKnown ? `${vb.vKv.toFixed(1)}G` : "—"}</div></div>
        </div>
        <div class="well led-blocks" id="v-live-bar" style="grid-template-columns:repeat(32,1fr);">${blocks}</div>
        <div class="mem-tbl">
          <div class="mem-sec"><span>MODEL WEIGHTS</span><b>${vb.hasSplit ? `${vb.vExp.toFixed(1)}G` : "—"}</b></div>
          ${vb.weights.length ? vb.weights.map(w => row(w)).join("") : weightsEmpty}
          <div class="mem-sec"><span>KV CACHE &amp; STATE (CLICK SLOT)</span><b>${vb.kvKnown ? `${vb.vKv.toFixed(1)}G` : "—"}</b></div>
          ${vb.kvSlots.map(sl => row(sl, `data-open-slot="${sl.id}"`)).join("")}
          ${vb.kvIdle > 0.01 ? row({ name: "Idle / Reserved KV Pages", detail: vb.kvFmt, gb: vb.kvIdle, color: "var(--cyan)", muted: true }) : (!vb.kvKnown ? row({ name: "KV cache size unavailable", detail: "engine did not report KV allocation", gb: null, color: "var(--unlit)", muted: true }) : "")}
          <div class="mem-sec"><span>RUNTIME &amp; OVERHEAD</span><b>${vb.vOth.toFixed(1)}G</b></div>
          ${vb.overhead.map(o => row(o)).join("")}
          ${row({ name: "Free VRAM Headroom", detail: "available", gb: vb.free, color: "var(--unlit)", muted: true })}
        </div>`;
    } else if (d.type === "ram") {
      const rb = getRamBreakdown();
      $("#dlg-title").textContent = `RAM · ${rb.used.toFixed(1)} / ${rb.total.toFixed(1)}G`;
      const pct = g => rb.total > 0 ? `${Math.round((g / rb.total) * 100)}%` : "0%";
      body.innerHTML = `
        <div class="token-strip" style="grid-template-columns:repeat(4,1fr);">
          <div class="tok-cell"><div class="k">USED</div><div class="v cy" id="r-live-used">${rb.used.toFixed(1)}G</div></div>
          <div class="tok-cell"><div class="k">AVAIL</div><div class="v" id="r-live-avail">${rb.avail.toFixed(1)}G</div></div>
          <div class="tok-cell"><div class="k"><i style="background:var(--amber)"></i>PINNED</div><div class="v am" id="r-live-pin">${rb.pinnedKnown ? `${rb.pinned.toFixed(1)}G` : "—"}</div></div>
          <div class="tok-cell"><div class="k">RAM BW</div><div class="v hi" id="r-live-bw">${num(rb.bw) ? `${Math.round(rb.bw)} GB/s` : "—"}</div></div>
        </div>
        <div class="well led-blocks" id="r-live-bar" style="grid-template-columns:repeat(24,1fr);">${renderLedBlocks(24, rb.total > 0 ? quantizeSegments(24, rb.items.filter(it => it.inUsed !== false).map(it => [it.gb / rb.total, it.cls])) : [])}</div>
        <div class="mem-tbl">
          <div class="mem-sec"><span>HOST MEMORY ALLOCATIONS</span><b>${rb.used.toFixed(1)} / ${Math.round(rb.total)}G</b></div>
          ${rb.items.map(it => `<div class="mem-row"><span class="m-name"><i class="m-dot" style="background:${safeCssColor(it.color)}"></i>${esc(it.name)}</span><span class="m-det">${esc(it.detail)}</span><span class="m-sz">${it.gb.toFixed(1)}G</span><span class="m-pct">${pct(it.gb)}</span></div>`).join("")}
          <div class="mem-row muted"><span class="m-name"><i class="m-dot" style="background:var(--unlit)"></i>Available Host RAM</span><span class="m-det">free + reclaimable</span><span class="m-sz">${rb.avail.toFixed(1)}G</span><span class="m-pct">${pct(rb.avail)}</span></div>
        </div>
        ${rb.parked.length ? `<div class="q-tbl" style="max-height:150px;"><div class="q-hdr" style="grid-template-columns:minmax(0,1fr) 76px 64px 52px;"><span>PARKED CONVERSATION CACHE</span><span style="text-align:right">TOKENS</span><span style="text-align:right">SIZE</span><span style="text-align:right">AGE</span></div>${rb.parked.map(p => `<div class="q-row" style="grid-template-columns:minmax(0,1fr) 76px 64px 52px;"><span>${esc(p.id)}</span><span style="text-align:right; color:var(--fg-2)">${kt(p.tok)}</span><span style="text-align:right; color:var(--cyan)">${p.gb.toFixed(2)}G</span><span style="text-align:right; color:var(--fg-3)">${esc(p.age)}</span></div>`).join("")}</div>` : ""}`;
    } else if (d.type === "queue") {
      const queue = M?.live?.queue || M?.queue || [];
      $("#dlg-title").textContent = `QUEUE · ${queue.length}`;
      if (!queue.length) {
        body.innerHTML = `<div class="well msg-well"><div class="msg-v">QUEUE EMPTY — 0 PENDING</div></div>`;
      } else {
        const totalTok = queue.reduce((a, b) => a + (b.prompt_tokens || b.prompt || 0), 0);
        const waits = queue.map(q => Math.round(q.waited_s ?? q.wait_s ?? q.wait ?? 0));
        const maxW = Math.max(...waits);
        const avgW = Math.round(waits.reduce((a, b) => a + b, 0) / waits.length);
        body.innerHTML = `
          <div class="token-strip" style="grid-template-columns:repeat(4,1fr);">
            <div class="tok-cell"><div class="k">DEPTH</div><div class="v am">${queue.length}</div></div>
            <div class="tok-cell"><div class="k">TOKENS</div><div class="v">${kt(totalTok)}</div></div>
            <div class="tok-cell"><div class="k">OLDEST</div><div class="v ${maxW >= 30 ? "req-err" : ""}" id="q-live-oldest">${maxW}s</div></div>
            <div class="tok-cell"><div class="k">AVG</div><div class="v" id="q-live-avg">${avgW}s</div></div>
          </div>
          <div class="q-tbl">
            <div class="q-hdr"><span>#</span><span>ID</span><span>EP</span><span>PROMPT</span><span>WAIT</span></div>
            ${queue.map((q, idx) => {
              const w = Math.round(q.waited_s ?? q.wait_s ?? q.wait ?? 0);
              const qid = q.id || `q_${idx + 1}`;
              return `<div class="q-row"><span style="color:var(--fg-3)">#${idx + 1}</span><span>${esc(qid)}</span><span style="color:var(--fg-2)">/${esc(shortEp(q.endpoint || q.ep || q.api))}</span><span>${kt(q.prompt_tokens || q.prompt || 0)}</span><span class="${w >= 30 ? "q-wait-hot" : w >= 10 ? "q-wait-warn" : ""}" data-q-wait="${esc(qid)}">${w}s</span></div>`;
            }).join("")}
          </div>`;
      }
    } else if (d.type === "slot") {
      const s = (M?.slots || []).find(x => x.id === d.id);
      if (!s) return closeDialog();
      const isIdle = !(s.is_processing || (s.state && s.state !== "idle"));
      const isPre = s.state === "prefill";
      const nCtx = s.n_ctx || 1;
      const used = s.ctx_used || 0;
      const cached = Math.min(s.reused || 0, used);
      const gen = s.generated || 0;
      const read = Math.max(0, used - cached - gen);
      const hit = num(s.hit) ? `${Math.round(clamp(s.hit * 100, 0, 100))}%` : "—";
      const cacheHit = s.prompt_tokens > 0 && num(s.reused) ? `${Math.round(clamp((s.reused / s.prompt_tokens) * 100, 0, 100))}%` : "—";
      const preProg = num(s.progress) ? s.progress : (s.prompt_tokens > 0 && num(s.prefill_done) ? s.prefill_done / s.prompt_tokens : null);
      const segs = isPre
        ? quantizeSegments(24, [[clamp(preProg != null ? preProg : 0, 0, 1), "stripe"]])
        : quantizeSegments(24, [[cached / nCtx, "c"], [read / nCtx, "m"], [gen / nCtx, "g"]]);
      const slotRate = num(s.tok_s) ? s.tok_s : (num(s.decode_tok_s) ? s.decode_tok_s : null);
      const phaseLbl = isIdle ? "IDLE" : isPre ? "PREFILL" : (s.phase ? String(s.phase).toUpperCase() : "DECODE");
      const streamHtml = isIdle
        ? `<span style="color:var(--fg-3)">IDLE — NO ACTIVE STREAM</span>`
        : d.tailText
          ? `${esc(d.tailText)}<span class="tok-cursor"></span>`
          : `<span style="color:var(--fg-2)">${isPre ? `Prefilling prompt (${kt(used)} tok · ${cacheHit} cached)…` : `Decoding (${fmt(gen)} tokens generated)…`}</span><span class="tok-cursor"></span>`;
      $("#dlg-title").textContent = `s${(s.id ?? 0) + 1} · ${shortEp(s.endpoint || s.path || s.api).toUpperCase()}`;
      body.innerHTML = `
        <div class="well msg-well">
          <div class="tok-stream-head"><span class="msg-k" style="margin:0;">LIVE TOKEN TAIL</span><span class="phase-tag ${isIdle ? "idle" : isPre ? "pre" : ""}" id="s-live-phase">${esc(phaseLbl)}</span></div>
          <div class="tok-stream" id="s-live-stream">${streamHtml}</div>
        </div>
        <div class="token-strip" style="grid-template-columns:repeat(4,1fr);">
          <div class="tok-cell"><div class="k">DECODE</div><div class="v hi" id="s-live-dec">${slotRate != null ? slotRate.toFixed(1) : "—"}</div></div>
          <div class="tok-cell"><div class="k">CTX USED</div><div class="v" id="s-live-ctx">${kt(used)}</div></div>
          <div class="tok-cell"><div class="k">EXPERT HIT</div><div class="v cy" id="s-live-hit">${hit}</div></div>
          <div class="tok-cell"><div class="k">GENERATED</div><div class="v" id="s-live-gen">${fmt(gen)}</div></div>
        </div>
        <div class="meter-wrap">
          <div class="meter-head"><span id="s-live-ctx-head">CONTEXT (${kt(cached)} cached · ${kt(read)} new · ${fmt(gen)} gen)</span><b id="s-live-ctx-max">${kt(nCtx)} MAX</b></div>
          <div class="well led-blocks compact" id="s-live-ctx-bar" style="grid-template-columns:repeat(24,1fr);">${renderLedBlocks(24, segs)}</div>
        </div>
        <div class="param-strip">
          <span id="s-live-req">${esc(s.req_id || "—")}</span>
          <span id="s-live-ep">/${esc(shortEp(s.endpoint || s.path || s.api))}</span>
          <span id="s-live-draft">draft_len=${num(s.draft_len) ? s.draft_len.toFixed(1) : "—"}</span>
          <span id="s-live-acc">accepted=${num(s.drafts_offered) ? `${fmt(s.drafts_accepted)}/${fmt(s.drafts_offered)}` : "—"}</span>
        </div>`;
    } else if (d.type === "model") {
      const m = getLeaderboard().find(x => x.id === d.id);
      if (!m) return closeDialog();
      const total = m.total || 0;
      const promptTot = m.input + m.cached;
      const hitPct = promptTot > 0 ? `${Math.round(clamp((m.cached / promptTot) * 100, 0, 100))}%` : "—";
      const pCa = total > 0 ? Math.round((m.cached / total) * 100) : 0;
      const pIn = total > 0 ? Math.round((m.input / total) * 100) : 0;
      const pOut = total > 0 ? Math.max(0, 100 - pCa - pIn) : 0;
      const segs = total > 0 ? quantizeSegments(40, [[m.cached / total, "c"], [m.input / total, "f2"], [m.output / total, "a"]]) : [];
      const cur = activeModel();
      const entry = (M?.models || []).find(x => x.id === m.id) || null;
      const mSt = entry ? effectiveState(entry) : (cur && cur.id === m.id ? effectiveState(cur) : "unloaded");
      const isLoaded = mSt === "loaded";
      const stateLabel = mSt === "loaded" ? "Loaded on GPU" : (mSt === "asleep" ? "Sleeping in RAM" : (mSt === "loading" ? "Loading…" : (mSt === "failed" ? "Load failed" : "Not currently loaded")));
      const st = m.safetensors;
      const stHtml = st ? `
        <div class="param-strip">
          <span>${esc(st.arch || "—")}</span>
          <span>${esc(st.params || "—")}</span>
          <span>${st.layers ? `${st.layers}L` : "—"}</span>
          <span>${st.shards ? `${st.shards} .safetensors` : "—"}</span>
          <span>DTYPE ${esc(st.dtype || "—")}</span>
        </div>
        ${Array.isArray(st.layer_quants) ? (() => { const qTot = st.layer_quants.reduce((a, q) => a + (num(q.bytes) ? q.bytes : 0), 0) || (num(st.disk_bytes) ? st.disk_bytes : 0); return `<div class="mem-tbl" style="max-height:190px;"><div class="mem-sec"><span>SAFETENSORS LAYER QUANTS</span><b>${num(st.disk_bytes) ? `${gib(st.disk_bytes).toFixed(1)}G` : "—"}</b></div>${st.layer_quants.map(q => `<div class="mem-row"><span class="m-name">${esc(q.family)}</span><span class="m-det">${esc(q.dtype)}</span><span class="m-sz">${gib(q.bytes).toFixed(2)}G</span><span class="m-pct">${qTot > 0 ? Math.round((q.bytes / qTot) * 100) + "%" : "—"}</span></div>`).join("")}</div>`; })() : ""}`
        : `<div class="param-strip"><span>No .safetensors metadata available</span></div>`;
      $("#dlg-title").textContent = m.id;
      body.innerHTML = `
        <div class="token-strip" style="grid-template-columns:repeat(4,1fr);">
          <div class="tok-cell"><div class="k">TOTAL</div><div class="v hi" id="m-live-tot">${kt(total)}</div></div>
          <div class="tok-cell"><div class="k">REQUESTS</div><div class="v" id="m-live-req">${fmt(m.requests)}</div></div>
          <div class="tok-cell"><div class="k">CACHE HIT</div><div class="v cy" id="m-live-hit">${hitPct}</div></div>
          <div class="tok-cell"><div class="k">AVG DECODE</div><div class="v" id="m-live-dec">${m.avgDec ? m.avgDec.toFixed(1) : "—"}</div></div>
        </div>
        <div class="meter-wrap">
          <div class="meter-head"><span>TOKEN SPLIT</span></div>
          <div class="well led-blocks" id="m-live-bar" style="grid-template-columns:repeat(40,1fr);">${renderLedBlocks(40, segs)}</div>
          <div class="swatch-row">
            <span id="m-live-ca"><i style="background:var(--cyan)"></i>CACHED ${kt(m.cached)} (${pCa}%)</span>
            <span id="m-live-in"><i style="background:var(--fg-2)"></i>INPUT ${kt(m.input)} (${pIn}%)</span>
            <span id="m-live-out"><i style="background:var(--amber)"></i>OUTPUT ${kt(m.output)} (${pOut}%)</span>
          </div>
        </div>
        ${stHtml}
        <div class="dlg-footer">
          <span class="mono" style="font-size:11px; color:var(--fg-3);">${esc(stateLabel)}${num(entry?.parked_mib) && entry.parked_mib > 0 ? ` · ${(entry.parked_mib / 1024).toFixed(1)}G parked` : ""}</span>
          <div class="tb-grp">${!isLoaded && mSt !== "loading" ? `<button type="button" class="btn90" data-model-act="load" data-model-id="${esc(m.id)}">${mSt === "asleep" ? "Wake Model" : "Load Model"}</button>` : ""}</div>
        </div>`;
    } else if (d.type === "req") {
      const rSummary = (M?.requests || []).find(x => x.id === d.id) || { id: d.id };
      const r = UI.reqCache.get(d.id) || rSummary;
      const tab = d.tab || "read";
      const CAP = 4096;
      const toText = v => v == null ? "" : typeof v === "string" ? v : JSON.stringify(v, null, 2);
      const extractPrompt = raw => {
        if (raw == null) return "";
        if (typeof raw !== "string") return toText(raw);
        try {
          const obj = JSON.parse(raw);
          if (typeof obj?.prompt === "string") return obj.prompt;
          const msgs = Array.isArray(obj?.messages) ? obj.messages : (Array.isArray(obj?.input) ? obj.input : null);
          if (msgs && msgs.length) {
            return msgs.map(m => {
              const role = String(m.role || m.type || "user").toUpperCase();
              const c = m.content;
              const txt = typeof c === "string" ? c : Array.isArray(c) ? c.map(p => typeof p === "string" ? p : (p?.text ?? p?.input_text ?? "")).filter(Boolean).join("\n") : toText(c);
              return `[${role}]\n${txt}`;
            }).join("\n\n");
          }
        } catch {}
        return raw;
      };
      const userTxt = r.user_prompt != null ? toText(r.user_prompt) : (r.prompt != null ? toText(r.prompt) : extractPrompt(r.input));
      const thinkTxt = toText(r.reasoning ?? r.thinking);
      const outTxt = toText(r.answer ?? r.output ?? r.error);
      const invokedTools = Array.isArray(r.tool_calls) ? r.tool_calls : [];
      const offeredTools = Array.isArray(r.tools) ? r.tools : [];
      const tools = invokedTools;
      const isErr = ((r.http_status ?? r.status) >= 400) || r.finish === "error" || !!r.error;
      const isFetching = !!d.loading && !UI.reqCache.has(d.id);
      if (!d.openSecs) {
        d.openSecs = { user: userTxt.length <= 1200, think: thinkTxt.length <= 1200, out: true, json: true };
        tools.forEach((_, i) => { d.openSecs[`tool_${i}`] = tools.length <= 2 || i === 0; });
      }
      if (!d.fullSecs) d.fullSecs = new Set();
      d.copyMap = {};
      const renderBlock = (secKey, title, kCls, rawText) => {
        const txt = String(rawText ?? "");
        d.copyMap[secKey] = txt;
        const isOpen = !!d.openSecs[secKey];
        const isCapped = txt.length > CAP && !d.fullSecs.has(secKey);
        const shown = isCapped ? txt.slice(0, CAP) : txt;
        const szId = secKey === "out" ? ` id="req-live-out-sz"` : "";
        const bodyId = secKey === "out" ? ` id="req-live-out"` : "";
        return `<div class="well msg-well">
          <div class="msg-hdr">
            <button type="button" class="msg-toggle" data-sec-toggle="${secKey}" aria-expanded="${isOpen}">
              <span class="msg-k ${kCls}">${esc(title)}</span>
              <span class="msg-sz"${szId}>${kb(txt)}</span>
              <span class="msg-sz">${isOpen ? "▲" : "▼"}</span>
            </button>
            <button type="button" class="btn90 ghost" data-copy-sec="${secKey}">Copy</button>
          </div>
          ${isOpen ? `<div class="msg-v${txt.length > 800 ? " capped" : ""}"${bodyId}>${esc(shown)}${isCapped ? "\n…" : ""}</div>${isCapped ? `<div class="msg-cap-bar"><span>Showing ${(CAP / 1024).toFixed(1)} KB of ${kb(txt)}</span><button type="button" class="btn90 ghost" data-sec-full="${secKey}">Load Full</button></div>` : ""}` : ""}
        </div>`;
      };
      const shortId = String(r.id || "req").length > 18 ? String(r.id).slice(0, 16) + "…" : String(r.id || "req");
      $("#dlg-title").textContent = `${shortId} · /${shortEp(r.endpoint || r.path)}`;
      const tabs = [["read", "Transcript"], ["tools", `Tools (${tools.length})`], ["raw", "JSON"]].map(([k, lbl]) =>
        `<button type="button" class="btn90 ${tab === k ? "pressed" : ""}" data-dtab="${k}">${lbl}</button>`
      ).join("");
      const errNotice = d.fetchErr
        ? `<div class="well msg-well"><div class="msg-v req-err">Monitor detail unavailable: ${esc(d.fetchErr)}</div></div>`
        : isFetching
          ? `<div class="well msg-well"><div class="msg-v" style="color:var(--fg-2)">Loading transcript from /api/monitor…</div></div>`
          : "";
      const pane = tab === "read"
        ? errNotice + renderBlock("user", "USER", "", userTxt) + (thinkTxt ? renderBlock("think", "THINK", "think", thinkTxt) : "") + renderBlock("out", isErr ? "ERROR" : "OUTPUT", isErr ? "req-err" : "ans", outTxt)
        : tab === "tools"
          ? ((invokedTools.length ? invokedTools.map((t, i) => renderBlock(`tool_${i}`, `CALL #${i + 1} · ${t.name || "tool"}`, "", typeof (t.arguments ?? t.args) === "string" ? (t.arguments ?? t.args) : JSON.stringify(t.arguments ?? t.args ?? t, null, 2))).join("") : `<div class="well msg-well"><div class="msg-v">No tool calls invoked</div></div>`)
             + (offeredTools.length ? renderBlock("offered_tools", `OFFERED TOOLS (${offeredTools.length})`, "", offeredTools.map(t => typeof t === "string" ? t : (t?.name || t?.function?.name || JSON.stringify(t))).join("\n")) : ""))
          : renderBlock("json", "RAW PAYLOAD", "", JSON.stringify(r, null, 2));
      body.innerHTML = `<div class="dlg-tabs">${tabs}</div>${pane}`;
    } else if (d.type === "decode") {
      const decHist = (M?.history?.tok_s || M?.history?.decode || []).map(v => num(v) ? v : 0);
      const active = (M?.slots || []).filter(s => s.state === "decoding" || s.state === "decode");
      const isDecoding = active.length > 0 || (M?.live?.state === "generating" && M?.live?.phase !== "prefill");
      const nowVal = isDecoding
        ? (num(M?.speed?.decode_tok_s) && M.speed.decode_tok_s > 0 ? M.speed.decode_tok_s : (num(M?.live?.tok_s) ? M.live.tok_s : 0))
        : 0;
      const winMax = Math.max(...decHist, 0);
      const avgSlot = active.length ? (active.reduce((a, b) => a + (num(b.tok_s) ? b.tok_s : (b.decode_tok_s || 0)), 0) / active.length).toFixed(1) : "0.0";
      $("#dlg-title").textContent = "DECODE";
      body.innerHTML = `
        <div class="token-strip" style="grid-template-columns:repeat(3,1fr);">
          <div class="tok-cell"><div class="k">AGGREGATE</div><div class="v hi" id="d-live-now">${nowVal.toFixed(1)}</div></div>
          <div class="tok-cell"><div class="k">PEAK</div><div class="v" id="d-live-max">${Math.max(winMax, num(M?.best?.decode?.tok_s) ? M.best.decode.tok_s : 0).toFixed(1)}</div></div>
          <div class="tok-cell"><div class="k">PER SLOT</div><div class="v" id="d-live-avg">${avgSlot}</div></div>
        </div>
        <div class="well scope" id="d-live-scope" style="height:110px;">${renderScope(decHist, "var(--phosphor)", true, M?.best?.decode?.tok_s)}</div>`;
    } else if (d.type === "prefill") {
      const preSeries = M?.history?.prefill || M?.history?.prefill_tok_s_mean;
      const preHist = Array.isArray(preSeries) ? preSeries.map(v => (num(v) && v > 0) ? v : 0) : Array(28).fill(0);
      const peakPre = Math.max(...preHist, num(M?.best?.prefill?.tok_s) ? M.best.prefill.tok_s : 0);
      const r0 = (M?.requests || [])[0];
      const hitPct = r0 && r0.prompt_tokens > 0 && num(r0.reused) ? `${Math.round(clamp((r0.reused / r0.prompt_tokens) * 100, 0, 100))}%` : "—";
      $("#dlg-title").textContent = "PREFILL";
      body.innerHTML = `
        <div class="token-strip" style="grid-template-columns:repeat(3,1fr);">
          <div class="tok-cell"><div class="k">PEAK</div><div class="v cy" id="p-live-max">${peakPre > 0 ? fmt(peakPre) : "—"}</div></div>
          <div class="tok-cell"><div class="k">CACHE HIT</div><div class="v hi" id="p-live-hit">${hitPct}</div></div>
          <div class="tok-cell"><div class="k">LAST PROMPT</div><div class="v" id="p-live-last">${r0 ? kt(r0.prompt_tokens || 0) : "—"}</div></div>
        </div>
        <div class="well scope cy" id="p-live-scope" style="height:110px;">${renderScope(preHist, "var(--cyan)", false, M?.best?.prefill?.tok_s)}</div>`;
    } else if (d.type === "reset-tok") {
      const t = M?.totals || {};
      const tot = (t.prompt || 0) + (t.written || 0);
      $("#dlg-title").textContent = "RESET TOKENS";
      body.innerHTML = `
        <div class="well msg-well"><div class="msg-v">Zero all token totals (${kt(tot)})? Prior totals are preserved in .prev.json on the server.</div></div>
        <div class="dlg-actions">
          <button type="button" class="btn90" data-dlg-act="cancel">Cancel</button>
          <button type="button" class="btn90 danger" data-dlg-act="confirm-reset">Reset</button>
        </div>`;
    }

    body.scrollTop = savedBody;
    body.querySelectorAll(".mem-tbl, .q-tbl").forEach((el, i) => { if (savedInner[i] != null) el.scrollTop = savedInner[i]; });
  }

  function patchDialogLive() {
    const d = UI.dialog;
    if (!d) return;
    if (d.type === "slot") {
      const s = (M?.slots || []).find(x => x.id === d.id);
      if (!s) return;
      const isIdle = !(s.is_processing || (s.state && s.state !== "idle"));
      const isPre = s.state === "prefill";
      const nCtx = s.n_ctx || 1;
      const used = s.ctx_used || 0;
      const cached = Math.min(s.reused || 0, used);
      const gen = s.generated || 0;
      const read = Math.max(0, used - cached - gen);
      const hit = num(s.hit) ? `${Math.round(clamp(s.hit * 100, 0, 100))}%` : "—";
      const cacheHit = s.prompt_tokens > 0 && num(s.reused) ? `${Math.round(clamp((s.reused / s.prompt_tokens) * 100, 0, 100))}%` : "—";
      const preProg = num(s.progress) ? s.progress : (s.prompt_tokens > 0 && num(s.prefill_done) ? s.prefill_done / s.prompt_tokens : null);
      const segs = isPre
        ? quantizeSegments(24, [[clamp(preProg != null ? preProg : 0, 0, 1), "stripe"]])
        : quantizeSegments(24, [[cached / nCtx, "c"], [read / nCtx, "m"], [gen / nCtx, "g"]]);
      const slotRate = num(s.tok_s) ? s.tok_s : (num(s.decode_tok_s) ? s.decode_tok_s : null);
      const phaseLbl = isIdle ? "IDLE" : isPre ? "PREFILL" : (s.phase ? String(s.phase).toUpperCase() : "DECODE");
      $("#dlg-title").textContent = `s${(s.id ?? 0) + 1} · ${shortEp(s.endpoint || s.path || s.api).toUpperCase()}`;
      const phEl = $("#s-live-phase"), decEl = $("#s-live-dec"), ctxEl = $("#s-live-ctx");
      const hitEl = $("#s-live-hit"), genEl = $("#s-live-gen"), stEl = $("#s-live-stream");
      const ctxHeadEl = $("#s-live-ctx-head"), ctxMaxEl = $("#s-live-ctx-max"), ctxBarEl = $("#s-live-ctx-bar");
      const reqEl = $("#s-live-req"), epEl = $("#s-live-ep"), draftEl = $("#s-live-draft"), accEl = $("#s-live-acc");
      if (phEl) { phEl.textContent = phaseLbl; phEl.className = `phase-tag ${isIdle ? "idle" : isPre ? "pre" : ""}`; }
      if (decEl) decEl.textContent = slotRate != null ? slotRate.toFixed(1) : "—";
      if (ctxEl) ctxEl.textContent = kt(used);
      if (hitEl) hitEl.textContent = hit;
      if (genEl) genEl.textContent = fmt(gen);
      if (ctxHeadEl) ctxHeadEl.textContent = `CONTEXT (${kt(cached)} cached · ${kt(read)} new · ${fmt(gen)} gen)`;
      if (ctxMaxEl) ctxMaxEl.textContent = `${kt(nCtx)} MAX`;
      if (ctxBarEl) ctxBarEl.innerHTML = renderLedBlocks(24, segs);
      if (reqEl) reqEl.textContent = s.req_id || "—";
      if (epEl) epEl.textContent = `/${shortEp(s.endpoint || s.path || s.api)}`;
      if (draftEl) draftEl.textContent = `draft_len=${num(s.draft_len) ? s.draft_len.toFixed(1) : "—"}`;
      if (accEl) accEl.textContent = `accepted=${num(s.drafts_offered) ? `${fmt(s.drafts_accepted)}/${fmt(s.drafts_offered)}` : "—"}`;
      if (isIdle) {
        d.tailText = "";
        d.tailGen = 0;
        if (stEl) stEl.innerHTML = `<span style="color:var(--fg-3)">IDLE — NO ACTIVE STREAM</span>`;
      } else {
        if (!d.tailText && stEl) {
          stEl.innerHTML = `<span style="color:var(--fg-2)">${isPre ? `Prefilling prompt (${kt(used)} tok · ${cacheHit} cached)…` : `Decoding (${fmt(gen)} tokens generated)…`}</span><span class="tok-cursor"></span>`;
        }
        if (gen !== d.tailGen || s.state !== d.tailState || s.phase !== d.tailPhase) {
          fetchSlotTail(d);
        }
      }
    } else if (d.type === "queue") {
      const queue = M?.live?.queue || M?.queue || [];
      if (!queue.length) return;
      const waits = queue.map(q => Math.round(q.waited_s ?? q.wait_s ?? q.wait ?? 0));
      const maxW = Math.max(...waits);
      const avgW = Math.round(waits.reduce((a, b) => a + b, 0) / waits.length);
      const oEl = $("#q-live-oldest"), aEl = $("#q-live-avg");
      if (oEl) { oEl.textContent = `${maxW}s`; oEl.classList.toggle("req-err", maxW >= 30); }
      if (aEl) aEl.textContent = `${avgW}s`;
      queue.forEach((q, idx) => {
        const qid = q.id || `q_${idx + 1}`;
        const cell = document.querySelector(`[data-q-wait="${CSS.escape(qid)}"]`);
        if (cell) {
          const w = Math.round(q.waited_s ?? q.wait_s ?? q.wait ?? 0);
          cell.textContent = `${w}s`;
          cell.className = w >= 30 ? "q-wait-hot" : w >= 10 ? "q-wait-warn" : "";
        }
      });
    } else if (d.type === "model") {
      const m = getLeaderboard().find(x => x.id === d.id);
      if (!m) return;
      const total = m.total || 0;
      const promptTot = m.input + m.cached;
      const hitPct = promptTot > 0 ? `${Math.round(clamp((m.cached / promptTot) * 100, 0, 100))}%` : "—";
      const pCa = total > 0 ? Math.round((m.cached / total) * 100) : 0;
      const pIn = total > 0 ? Math.round((m.input / total) * 100) : 0;
      const pOut = total > 0 ? Math.max(0, 100 - pCa - pIn) : 0;
      const segs = total > 0 ? quantizeSegments(40, [[m.cached / total, "c"], [m.input / total, "f2"], [m.output / total, "a"]]) : [];
      const set = (sel, txt) => { const el = $(sel); if (el) el.textContent = txt; };
      set("#m-live-tot", kt(total));
      set("#m-live-req", fmt(m.requests));
      set("#m-live-hit", hitPct);
      set("#m-live-dec", m.avgDec ? m.avgDec.toFixed(1) : "—");
      const barEl = $("#m-live-bar");
      if (barEl) barEl.innerHTML = renderLedBlocks(40, segs);
      const caEl = $("#m-live-ca"), inEl = $("#m-live-in"), outEl = $("#m-live-out");
      if (caEl) caEl.innerHTML = `<i style="background:var(--cyan)"></i>CACHED ${kt(m.cached)} (${pCa}%)`;
      if (inEl) inEl.innerHTML = `<i style="background:var(--fg-2)"></i>INPUT ${kt(m.input)} (${pIn}%)`;
      if (outEl) outEl.innerHTML = `<i style="background:var(--amber)"></i>OUTPUT ${kt(m.output)} (${pOut}%)`;
    } else if (d.type === "vram") {
      const vb = getVramBreakdown();
      $("#dlg-title").textContent = `VRAM · ${vb.used.toFixed(1)} / ${vb.total.toFixed(1)}G`;
      const set = (sel, txt) => { const el = $(sel); if (el) el.textContent = txt; };
      set("#v-live-used", `${vb.used.toFixed(1)}G`);
      set("#v-live-free", `${vb.free.toFixed(1)}G`);
      set("#v-live-wt", vb.hasSplit ? `${vb.vExp.toFixed(1)}G` : "—");
      set("#v-live-kv", vb.kvKnown ? `${vb.vKv.toFixed(1)}G` : "—");
      const barEl = $("#v-live-bar");
      if (barEl) {
        barEl.innerHTML = vb.total > 0
          ? (vb.hasSplit
            ? renderLedBlocks(32, quantizeSegments(32, [[vb.vExp / vb.total, "g"], [(vb.kvKnown ? vb.vKv : 0) / vb.total, "c"], [vb.vOth / vb.total, "m"]]))
            : renderLedBlocks(32, quantizeSegments(32, [[vb.used / vb.total, "m"]])))
          : renderLedBlocks(32, []);
      }
    } else if (d.type === "ram") {
      const rb = getRamBreakdown();
      $("#dlg-title").textContent = `RAM · ${rb.used.toFixed(1)} / ${rb.total.toFixed(1)}G`;
      const set = (sel, txt) => { const el = $(sel); if (el) el.textContent = txt; };
      set("#r-live-used", `${rb.used.toFixed(1)}G`);
      set("#r-live-avail", `${rb.avail.toFixed(1)}G`);
      set("#r-live-pin", rb.pinnedKnown ? `${rb.pinned.toFixed(1)}G` : "—");
      set("#r-live-bw", num(rb.bw) ? `${Math.round(rb.bw)} GB/s` : "—");
      const barEl = $("#r-live-bar");
      if (barEl) barEl.innerHTML = renderLedBlocks(24, rb.total > 0 ? quantizeSegments(24, rb.items.filter(it => it.inUsed !== false).map(it => [it.gb / rb.total, it.cls])) : []);
    } else if (d.type === "prefill") {
      const preSeries = M?.history?.prefill || M?.history?.prefill_tok_s_mean;
      const preHist = Array.isArray(preSeries) ? preSeries.map(v => (num(v) && v > 0) ? v : 0) : Array(28).fill(0);
      const peakPre = Math.max(...preHist, num(M?.best?.prefill?.tok_s) ? M.best.prefill.tok_s : 0);
      const r0 = (M?.requests || [])[0];
      const hitPct = r0 && r0.prompt_tokens > 0 && num(r0.reused) ? `${Math.round(clamp((r0.reused / r0.prompt_tokens) * 100, 0, 100))}%` : "—";
      const set = (sel, txt) => { const el = $(sel); if (el) el.textContent = txt; };
      set("#p-live-max", peakPre > 0 ? fmt(peakPre) : "—");
      set("#p-live-hit", hitPct);
      set("#p-live-last", r0 ? kt(r0.prompt_tokens || 0) : "—");
      const scEl = $("#p-live-scope");
      if (scEl) scEl.innerHTML = renderScope(preHist, "var(--cyan)", false, M?.best?.prefill?.tok_s);
    } else if (d.type === "req") {
      const cached = UI.reqCache.get(d.id);
      if (cached && (cached.state === "queued" || cached.state === "generating")) {
        fetchReqDetail(d, false);
      }
    } else if (d.type === "decode") {
      const decHist = (M?.history?.tok_s || M?.history?.decode || []).map(v => num(v) ? v : 0);
      const active = (M?.slots || []).filter(s => s.state === "decoding" || s.state === "decode");
      const isDecoding = active.length > 0 || (M?.live?.state === "generating" && M?.live?.phase !== "prefill");
      const nowVal = isDecoding
        ? (num(M?.speed?.decode_tok_s) && M.speed.decode_tok_s > 0 ? M.speed.decode_tok_s : (num(M?.live?.tok_s) ? M.live.tok_s : 0))
        : 0;
      const winMax = Math.max(...decHist, 0);
      const avgSlot = active.length ? (active.reduce((a, b) => a + (num(b.tok_s) ? b.tok_s : (b.decode_tok_s || 0)), 0) / active.length).toFixed(1) : "0.0";
      const nEl = $("#d-live-now"), mEl = $("#d-live-max"), aEl = $("#d-live-avg"), scEl = $("#d-live-scope");
      if (nEl) nEl.textContent = nowVal.toFixed(1);
      if (mEl) mEl.textContent = Math.max(winMax, num(M?.best?.decode?.tok_s) ? M.best.decode.tok_s : 0).toFixed(1);
      if (aEl) aEl.textContent = avgSlot;
      if (scEl) scEl.innerHTML = renderScope(decHist, "var(--phosphor)", true, M?.best?.decode?.tok_s);
    }
  }

  /* ---- Event Wiring ---- */
  function setComboOpen(open) {
    const menu = $("#model-combo-menu");
    menu.hidden = !open;
    $("#model-combo-btn").setAttribute("aria-expanded", String(open));
    const opts = Array.from(menu.querySelectorAll(".combo90-opt"));
    if (open && opts.length) {
      UI.comboIdx = Math.max(0, opts.findIndex(o => o.classList.contains("selected")));
      opts.forEach((o, i) => o.classList.toggle("is-active", i === UI.comboIdx));
      $("#model-combo-btn").setAttribute("aria-activedescendant", opts[UI.comboIdx].id);
    } else {
      $("#model-combo-btn").removeAttribute("aria-activedescendant");
      opts.forEach(o => o.classList.remove("is-active"));
    }
  }
  $("#model-combo-btn").addEventListener("click", e => { e.stopPropagation(); setComboOpen($("#model-combo-menu").hidden); });
  $("#model-combo-btn").addEventListener("keydown", e => {
    const menu = $("#model-combo-menu");
    const opts = Array.from(menu.querySelectorAll(".combo90-opt"));
    if (!opts.length) return;
    const open = !menu.hidden;
    const move = idx => {
      UI.comboIdx = (idx + opts.length) % opts.length;
      opts.forEach((o, i) => o.classList.toggle("is-active", i === UI.comboIdx));
      $("#model-combo-btn").setAttribute("aria-activedescendant", opts[UI.comboIdx].id);
    };
    if (e.key === "ArrowDown") { e.preventDefault(); if (!open) setComboOpen(true); else move(UI.comboIdx + 1); }
    else if (e.key === "ArrowUp") { e.preventDefault(); if (!open) setComboOpen(true); else move(UI.comboIdx - 1); }
    else if (e.key === "Home" && open) { e.preventDefault(); move(0); }
    else if (e.key === "End" && open) { e.preventDefault(); move(opts.length - 1); }
    else if ((e.key === "Enter" || e.key === " ") && open) {
      e.preventDefault();
      const opt = opts[UI.comboIdx];
      setComboOpen(false);
      if (opt) control("v1/load", opt.dataset.model);
    } else if (e.key === "Tab" && open) { setComboOpen(false); }
  });
  $("#model-combo-menu").addEventListener("click", e => {
    const opt = e.target.closest("[data-model]");
    if (!opt) return;
    setComboOpen(false);
    control("v1/load", opt.dataset.model);
  });
  document.addEventListener("click", e => { if (!e.target.closest("#model-combo")) setComboOpen(false); });

  function bindClickable(sel, fn) {
    const el = $(sel);
    el.addEventListener("click", fn);
    el.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fn(); } });
  }
  bindClickable("#bay-dec", () => openDialog({ type: "decode" }));
  bindClickable("#bay-pre", () => openDialog({ type: "prefill" }));
  bindClickable("#btn-vram-inspect", () => openDialog({ type: "vram" }));
  bindClickable("#btn-ram-inspect", () => openDialog({ type: "ram" }));
  bindClickable("#queue-bar", () => openDialog({ type: "queue" }));

  document.querySelectorAll("[data-win]").forEach(w => w.addEventListener("pointerdown", () => { UI.activeWin = w.dataset.win; syncActiveWin(); }));
  document.querySelectorAll("[data-mtab]").forEach(b => b.addEventListener("click", () => { UI.mobTab = b.dataset.mtab; if (b.dataset.mtab === "log") { UI.seenWarnCount = UI.logs.filter(l => l.lvl === "warn" || l.lvl === "err").length; UI.seenErrCount = UI.logs.filter(l => l.lvl === "err").length; b.classList.remove("has-warn", "has-err"); } syncMobTabs(); }));
  $("#quick-models").addEventListener("click", e => { const b = e.target.closest("[data-quick]"); if (b) control("v1/load", b.dataset.quick); });
  $("#btn-unload").addEventListener("click", () => {
    const cur = activeModel();
    if (!cur) return;
    const isAsleep = effectiveState(cur) === "asleep" || M?.live?.state === "asleep";
    control(isAsleep ? "wake" : "v1/unload", cur.id);
  });
  $("#btn-theme").addEventListener("click", () => {
    UI.theme95 = !UI.theme95;
    storeSet("moengine.theme95", UI.theme95 ? "1" : "0");
    document.body.classList.toggle("theme-95", UI.theme95);
    $("#btn-theme").classList.toggle("pressed", UI.theme95);
  });
  $("#btn-reset-tok").addEventListener("click", () => openDialog({ type: "reset-tok" }));
  document.querySelectorAll("[data-lf]").forEach(b => b.addEventListener("click", () => {
    UI.logFilter = b.dataset.lf;
    document.querySelectorAll("[data-lf]").forEach(x => x.classList.toggle("pressed", x === b));
    drawLogs();
  }));
  $("#slot-list").addEventListener("click", e => {
    if (e.target.closest("#btn-toggle-idle")) { UI.showIdleSlots = !UI.showIdleSlots; draw(); return; }
    const el = e.target.closest("[data-slot]");
    if (el) openDialog({ type: "slot", id: Number(el.dataset.slot) });
  });
  $("#lb-list").addEventListener("click", e => {
    if (e.target.closest("#btn-toggle-models")) { UI.showAllModels = !UI.showAllModels; draw(); return; }
    const el = e.target.closest("[data-lb-model]");
    if (el) openDialog({ type: "model", id: el.dataset.lbModel });
  });
  $("#req-list").addEventListener("click", e => {
    const el = e.target.closest("[data-req]");
    if (el) openDialog({ type: "req", id: el.dataset.req, monId: el.dataset.reqMon || el.dataset.req, tab: "read" });
  });
  $("#dlg-close").addEventListener("click", closeDialog);
  $("#dlg-backdrop").addEventListener("click", e => { if (e.target === $("#dlg-backdrop")) closeDialog(); });
  $("#dlg-body").addEventListener("click", async e => {
    const act = e.target.closest("[data-dlg-act]");
    if (act) {
      if (act.dataset.dlgAct === "confirm-reset") {
        try {
          const r = await fetch("api/totals-reset", { method: "POST", headers: authHeaders(true), body: "{}" });
          if (!r.ok) {
            let msg = `HTTP ${r.status}`;
            try { const b = await r.json(); msg = b?.error?.message || msg; } catch {}
            UI.logs.push({ t: Date.now() / 1000, src: "ui", lvl: "err", msg: `totals-reset failed: ${msg}` });
            drawLogs();
          }
        } catch (err) {
          UI.logs.push({ t: Date.now() / 1000, src: "ui", lvl: "err", msg: `totals-reset failed: ${err.message}` });
          drawLogs();
        }
      }
      closeDialog();
      return;
    }
    const modelAct = e.target.closest("[data-model-act]");
    if (modelAct && modelAct.dataset.modelAct === "load") {
      control("v1/load", modelAct.dataset.modelId);
      closeDialog();
      return;
    }
    const slotBtn = e.target.closest("[data-open-slot]");
    if (slotBtn) { openDialog({ type: "slot", id: Number(slotBtn.dataset.openSlot) }); return; }
    const copyBtn = e.target.closest("[data-copy-sec]");
    if (copyBtn && UI.dialog?.copyMap) { copyText(UI.dialog.copyMap[copyBtn.dataset.copySec] ?? "", copyBtn); return; }
    const secToggle = e.target.closest("[data-sec-toggle]");
    if (secToggle && UI.dialog?.openSecs) { UI.dialog.openSecs[secToggle.dataset.secToggle] = !UI.dialog.openSecs[secToggle.dataset.secToggle]; renderDialog(false); return; }
    const secFull = e.target.closest("[data-sec-full]");
    if (secFull && UI.dialog?.fullSecs) { UI.dialog.fullSecs.add(secFull.dataset.secFull); renderDialog(false); return; }
    const tabBtn = e.target.closest("[data-dtab]");
    if (tabBtn && UI.dialog) { UI.dialog.tab = tabBtn.dataset.dtab; renderDialog(true); }
  });
  document.addEventListener("keydown", e => { if (e.key === "Escape") { closeDialog(); setComboOpen(false); } });

  const REQ_CACHE_MAX = 64;
  function putReqCache(id, data) {
    if (UI.reqCache.has(id)) UI.reqCache.delete(id);
    UI.reqCache.set(id, data);
    while (UI.reqCache.size > REQ_CACHE_MAX) {
      const oldest = UI.reqCache.keys().next().value;
      UI.reqCache.delete(oldest);
    }
  }

  function safeCssColor(value) {
    if (typeof value !== "string") return "var(--fg-3)";
    const s = value.trim();
    if (/^var\(--[a-zA-Z0-9_-]+\)$/.test(s) || /^#(?:[0-9a-fA-F]{3,4}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$/.test(s)) return s;
    return "var(--fg-3)";
  }

  /* ---- SSE Streams ---- */
  function stream(pathFn, receive, statusFn) {
    let controller = null, retry = null, stopped = false, attempt = 0;
    function cancel() { clearTimeout(retry); retry = null; controller?.abort(); controller = null; }
    async function connect() {
      cancel();
      if (stopped) return;
      const own = controller = new AbortController();
      let reader;
      try {
        statusFn("connecting");
        const r = await fetch(pathFn(), { signal: own.signal, cache: "no-store", headers: authHeaders(false) });
        if (own.signal.aborted) return;
        if (r.status === 401) { statusFn("locked"); return; }
        if (!r.ok || !r.body) throw new Error(`HTTP ${r.status}`);
        reader = r.body.getReader();
        const dec = new TextDecoder();
        const parse = createLogParser(data => { attempt = 0; receive(data); statusFn("live"); });
        while (!own.signal.aborted) {
          const { value, done } = await reader.read();
          if (done) throw new Error("closed");
          if (!own.signal.aborted) parse(dec.decode(value, { stream: true }));
        }
      } catch (_) {
        if (own.signal.aborted) return;
        statusFn("offline");
        const base = Math.min(30000, 2000 * Math.pow(2, Math.min(attempt, 4)));
        const jitter = base * (0.8 + Math.random() * 0.4);
        attempt += 1;
        retry = setTimeout(connect, Math.min(30000, Math.round(jitter)));
      } finally {
        if (reader) { try { await reader.cancel(); } catch (_) {} reader.releaseLock(); }
      }
    }
    window.addEventListener("pagehide", () => { stopped = true; cancel(); });
    window.addEventListener("pageshow", () => { if (stopped) { stopped = false; attempt = 0; connect(); } });
    return connect;
  }

  const connectState = stream(() => "api/state/stream", data => {
    M = data;
    $("#auth").hidden = true;
    draw();
  }, st => {
    if (st === "locked" || st === "offline") {
      $("#auth").hidden = st !== "locked";
      M = null;
      $("#status-led").className = "led" + (st === "locked" ? " warn" : "");
      $("#status-text").textContent = st === "locked" ? "LOCKED" : "OFFLINE";
      draw();
    }
  });

  const connectLogs = stream(() => "api/logs/stream" + (lastLog === null ? "" : `?after=${lastLog}&instance=${encodeURIComponent(logInstance || "")}`), data => {
    const reset = data.reset || (logInstance !== null && logInstance !== data.instance_id);
    if (reset) { UI.logs = []; lastLog = null; }
    logInstance = data.instance_id;
    const fresh = (data.lines || []).filter(line => lastLog === null || line.id > lastLog);
    if (fresh.length) {
      UI.logs.push(...fresh);
      if (UI.logs.length > 250) UI.logs.splice(0, UI.logs.length - 250);
      drawLogs();
    }
    lastLog = data.next;
  }, st => {
    $("#log-status").textContent = st === "live" ? "" : st.toUpperCase();
  });

  $("#auth").addEventListener("submit", e => {
    e.preventDefault();
    apiKey = $("#key").value.trim();
    storeSet("moengine.key", apiKey);
    connectState();
    connectLogs();
  });

  connectState();
  connectLogs();
})();
