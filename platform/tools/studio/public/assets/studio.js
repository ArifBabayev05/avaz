/* AzCall Studio — vanilla ES2020, no build step. Same-origin API (see tools/demo/server.py). */
(() => {
  "use strict";

  // ================================================================ helpers
  const NS = "http://www.w3.org/2000/svg";
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));

  function el(tag, attrs, ...kids) {
    const n = document.createElement(tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v == null || v === false) continue;
        if (k === "class") n.className = v;
        else if (k === "text") n.textContent = v;
        else if (k === "style") n.style.cssText = v;
        else if (k.startsWith("on") && typeof v === "function") n.addEventListener(k.slice(2), v);
        else n.setAttribute(k, v === true ? "" : String(v));
      }
    }
    for (const c of kids.flat()) if (c != null && c !== false) n.append(c.nodeType ? c : String(c));
    return n;
  }
  function icon(name, cls) {
    const s = document.createElementNS(NS, "svg");
    s.setAttribute("class", "ic" + (cls ? " " + cls : ""));
    s.setAttribute("aria-hidden", "true");
    const u = document.createElementNS(NS, "use");
    u.setAttribute("href", "#i-" + name);
    s.append(u);
    return s;
  }
  const mmss = (s) => { s = Math.max(0, Math.floor(s || 0)); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`; };
  const secs = (s) => {
    s = Math.max(0, Math.round(s || 0));
    if (s < 60) return `${s} san`;
    const m = Math.floor(s / 60), r = s % 60;
    return r ? `${m} dəq ${r} san` : `${m} dəq`;
  };
  const num = (n, d = 1) => (n == null || !isFinite(n) ? "–" : String(Math.round(n * 10 ** d) / 10 ** d).replace(".", ","));
  const clock = (t) => { const d = new Date(t); return `${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}`; };
  const size = (b) => (b < 1048576 ? `${Math.max(1, Math.round(b / 1024))} KB` : `${num(b / 1048576, 1)} MB`);
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const baseName = (n) => String(n || "fayl").replace(/\.[^.]+$/, "").replace(/[^\p{L}\p{N}_-]+/gu, "-").slice(0, 40) || "fayl";

  function toast(msg, kind) {
    const t = el("div", { class: "toast" + (kind === "bad" ? " bad" : ""), role: kind === "bad" ? "alert" : "status" },
      icon(kind === "bad" ? "alert" : "check"), el("span", { text: msg }));
    $("#toasts").append(t);
    setTimeout(() => { t.style.transition = "opacity .3s"; t.style.opacity = "0"; setTimeout(() => t.remove(), 320); }, kind === "bad" ? 5000 : 2600);
  }

  // localStorage only for per-viewer conveniences; it may throw (private mode, blocked storage).
  const store = {
    get(k, d) { try { const v = localStorage.getItem(k); return v == null ? d : JSON.parse(v); } catch (e) { return d; } },
    set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) { /* ignore */ } },
    del(k) { try { localStorage.removeItem(k); } catch (e) { /* ignore */ } },
  };

  function setBtnBusy(btn, on, label) {
    if (on) {
      if (!btn._orig) btn._orig = Array.from(btn.childNodes);
      btn.replaceChildren(el("span", { class: "spin", "aria-hidden": "true" }), el("span", { text: label || "Gözləyin…" }));
      btn.disabled = true;
      btn.setAttribute("aria-busy", "true");
    } else if (btn._orig) {
      btn.replaceChildren(...btn._orig);
      btn._orig = null;
      btn.removeAttribute("aria-busy");
    }
  }
  function setBtnLabel(btn, label) { const s = btn.querySelector("span:last-child"); if (s && btn._orig) s.textContent = label; }

  async function copyText(text) {
    try { await navigator.clipboard.writeText(text); return true; } catch (e) {
      const ta = el("textarea", { style: "position:fixed;left:-9999px;top:0" }); ta.value = text; document.body.append(ta); ta.select();
      let ok = false; try { ok = document.execCommand("copy"); } catch (e2) { ok = false; }
      ta.remove(); return ok;
    }
  }
  function downloadText(text, filename) {
    const url = URL.createObjectURL(new Blob(["﻿" + text], { type: "text/plain;charset=utf-8" }));
    const a = el("a", { href: url, download: filename }); document.body.append(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 4000);
  }

  // ================================================================ state
  const limits = { max_upload_mb: 50, max_audio_min: 15, max_tts_chars: 600, live_max_min: 10 };
  const speed = { tts_rtf: 2.6, tts_rtf_best: 7, sts_factor: 2, stt_factor: 0.55 };
  const STS_MAX_S = 120, STT_REC_MAX_S = 300;
  let status = null, authed = false, offlineNow = false, restored = false, currentSec = null;

  // ================================================================ API
  const OFFLINE_MSG = "Server hazırda əlçatan deyil. Bir az sonra yenidən cəhd edin.";
  const OFFLINE_CODES = new Set([502, 503, 504, 520, 521, 522, 523, 524, 530]);
  class ApiError extends Error {
    constructor(message, kind = "http", status = 0) { super(message); this.kind = kind; this.status = status; }
  }
  function interpret(code, data) {
    if (code === 401) { onUnauthorized(); throw new ApiError("Giriş tələb olunur. Yenidən daxil olun.", "auth", 401); }
    if (OFFLINE_CODES.has(code) && (!data || data.code === "backend_offline" || !data.error)) {
      setOffline(true); throw new ApiError(OFFLINE_MSG, "offline", code);
    }
    setOffline(false);
    if (code === 403) throw new ApiError("Sorğu rədd edildi. Səhifəni yeniləyin.", "http", 403);
    if (code < 200 || code >= 300) throw new ApiError((data && data.error) || `Xəta baş verdi (kod ${code}).`, "http", code);
    return data;
  }
  async function request(path, opts = {}) {
    let r;
    try { r = await fetch(path, { credentials: "same-origin", cache: "no-store", ...opts }); } catch (e) {
      setOffline(true); throw new ApiError(OFFLINE_MSG, "offline");
    }
    const ct = r.headers.get("content-type") || "";
    const data = ct.includes("json") ? await r.json().catch(() => null) : null;
    return interpret(r.status, data);
  }
  const postJSON = (path, obj) => request(path, { method: "POST", headers: { "X-Demo": "1", "Content-Type": "application/json" }, body: JSON.stringify(obj) });

  // Raw audio upload with progress (XHR gives upload progress; fetch does not).
  function uploadAudio(path, blob, name, onProgress) {
    return new Promise((resolve, reject) => {
      const x = new XMLHttpRequest();
      x.open("POST", path);
      x.withCredentials = true;
      x.setRequestHeader("X-Demo", "1");
      x.setRequestHeader("x-filename", encodeURIComponent(name));
      x.setRequestHeader("Content-Type", "application/octet-stream");
      x.upload.onprogress = (e) => { if (e.lengthComputable && onProgress) onProgress(e.loaded / e.total); };
      x.onerror = x.ontimeout = () => { setOffline(true); reject(new ApiError(OFFLINE_MSG, "offline")); };
      x.onload = () => {
        let data = null; try { data = JSON.parse(x.responseText); } catch (e) { data = null; }
        try { resolve(interpret(x.status, data)); } catch (e) { reject(e); }
      };
      x.send(blob);
    });
  }

  // ================================================================ offline banner + status
  function setOffline(on) {
    if (on === offlineNow) return;
    offlineNow = on;
    $("#offline").hidden = !on;
    if (on) renderSys(null);
    scheduleStatus(on ? 3000 : 5000);
  }
  $("#offline-retry").addEventListener("click", async () => {
    const b = $("#offline-retry"); setBtnBusy(b, true, "Yoxlanılır…");
    await refreshStatus(); setBtnBusy(b, false);
    if (offlineNow) toast("Server hələ də cavab vermir.", "bad");
  });

  let statusTimer = 0;
  function scheduleStatus(ms) {
    clearTimeout(statusTimer);
    statusTimer = setTimeout(async () => {
      if ((authed || offlineNow) && $("#login").hidden) await refreshStatus();
      scheduleStatus();
    }, ms || (offlineNow ? 3000 : document.hidden ? 20000 : 5000));
  }
  async function refreshStatus() {
    try { const s = await request("/api/status"); authed = true; applyStatus(s); return s; } catch (e) { return null; }
  }

  const SERVICES = [["tts", "Mətndən səsə"], ["stt", "Səsdən mətnə"], ["live", "Canlı agent"], ["llm", "Söhbət modeli"]];
  function renderSys(s) {
    const dot = $("#sys-dot"), title = $("#sys-title"), queue = $("#sys-queue"), list = $("#sys-list"), pill = $("#sys-pill");
    let cls = "", text = "Əlaqə yoxdur", short = "Əlaqə yox", q = "Server cavab vermir";
    if (s) {
      const on = SERVICES.filter(([k]) => s[k]).length;
      cls = on === SERVICES.length ? "ok" : on ? "part" : "bad";
      text = on === SERVICES.length ? "Sistem hazırdır" : on ? "Qismən hazırdır" : "Sistem işləmir";
      short = on === SERVICES.length ? "Hazır" : on ? "Qismən" : "İşləmir";
      const qq = s.queue || {};
      q = qq.live_active ? "Canlı zəng gedir" : qq.running ? `1 iş gedir · növbədə ${qq.queued || 0}` : qq.queued ? `Növbədə ${qq.queued} iş` : "Növbə boşdur";
      list.replaceChildren(...SERVICES.map(([k, name]) => el("li", {}, el("i", { class: "sys-dot " + (s[k] ? "ok" : "bad") }), el("span", { text: `${name}: ${s[k] ? "hazırdır" : "işləmir"}` }))));
    } else {
      list.replaceChildren(el("li", {}, el("i", { class: "sys-dot bad" }), el("span", { text: "Serverə qoşulmaq olmur" })));
    }
    dot.className = "sys-dot " + cls;
    title.textContent = text;
    queue.textContent = q;
    pill.querySelector(".sys-dot").className = "sys-dot " + cls;
    pill.querySelector("span").textContent = short;
    pill.title = `${text} · ${q}`;
  }

  function applyStatus(s) {
    status = s;
    Object.assign(limits, s.limits || {});
    Object.assign(speed, s.speed || {});
    renderSys(s);
    TTS.onStatus();
    Agent.onStatus();
    [STS, STT, CALL].forEach((x) => x.onStatus());
  }

  // ================================================================ theme
  const mq = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;
  const effectiveTheme = () => document.documentElement.getAttribute("data-theme") || (mq && mq.matches ? "dark" : "light");
  function syncThemeButtons() {
    const dark = effectiveTheme() === "dark";
    $$("[data-theme-toggle]").forEach((b) => {
      b.setAttribute("aria-label", dark ? "Açıq rejimə keç" : "Tünd rejimə keç");
      b.title = dark ? "Açıq rejimə keç" : "Tünd rejimə keç";
      const l = b.querySelector(".theme-label"); if (l) l.textContent = dark ? "Açıq rejim" : "Tünd rejim";
    });
  }
  function toggleTheme() {
    const next = effectiveTheme() === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    try { localStorage.setItem("azs-theme", next); } catch (e) { /* ignore */ }
    syncThemeButtons();
    redrawAll();
  }
  $$("[data-theme-toggle]").forEach((b) => b.addEventListener("click", toggleTheme));
  if (mq) {
    const onMq = () => { syncThemeButtons(); redrawAll(); };
    if (mq.addEventListener) mq.addEventListener("change", onMq); else if (mq.addListener) mq.addListener(onMq);
  }
  syncThemeButtons();

  // ================================================================ navigation
  const SECTIONS = { tts: "Mətndən səsə", sts: "Səsdən səsə", stt: "Səsdən mətnə", call: "Zəng analizi", agent: "Canlı agent" };
  const busy = { tts: 0, sts: 0, stt: 0, call: 0, agent: 0 };
  const fresh = new Set();
  function updateDots() {
    $$("[data-sec]").forEach((a) => {
      if (a.tagName !== "A") return;
      const k = a.dataset.sec;
      a.classList.toggle("busy", busy[k] > 0);
      a.classList.toggle("fresh", !(busy[k] > 0) && fresh.has(k));
    });
  }
  function setBusy(sec, d) { busy[sec] = Math.max(0, busy[sec] + d); updateDots(); }
  function markFresh(sec) { if (currentSec !== sec) fresh.add(sec); updateDots(); }

  function route(focus) {
    let id = location.hash.replace(/^#/, "");
    if (!SECTIONS[id]) id = "tts";
    const changed = currentSec !== id;
    currentSec = id;
    $$(".sec").forEach((s) => { s.hidden = s.dataset.sec !== id; });
    $$("a[data-sec]").forEach((a) => {
      const on = a.dataset.sec === id;
      a.classList.toggle("active", on);
      if (on) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
    });
    fresh.delete(id); updateDots();
    document.title = `${SECTIONS[id]} · AzCall Studio`;
    if (changed) {
      window.scrollTo(0, 0);
      requestAnimationFrame(redrawAll);
      if (focus) { const h = $(`#sec-${id} h1`); if (h) { h.setAttribute("tabindex", "-1"); h.focus({ preventScroll: true }); } }
    }
  }
  window.addEventListener("hashchange", () => route(true));

  // Do not let a file dropped outside a drop zone replace the page.
  window.addEventListener("dragover", (e) => e.preventDefault());
  window.addEventListener("drop", (e) => e.preventDefault());

  // ================================================================ job tracking + persistence
  const JOBS_KEY = "azs-jobs-v1", JOB_TTL = 60 * 60 * 1000;
  const savedJobs = () => { const now = Date.now(); const l = store.get(JOBS_KEY, []); return Array.isArray(l) ? l.filter((j) => j && j.id && now - j.t < JOB_TTL - 30000) : []; };
  const saveJob = (j) => store.set(JOBS_KEY, savedJobs().filter((x) => x.id !== j.id).concat([j]).slice(-40));
  const dropJob = (id) => store.set(JOBS_KEY, savedJobs().filter((x) => x.id !== id));

  const trackers = new Set();
  function trackJob(id, onView, delayFirst) {
    let stopped = false, timer = 0, failures = 0, rejectFn;
    const tr = {};
    tr.promise = new Promise((resolve, reject) => {
      rejectFn = reject;
      const finish = () => { stopped = true; clearTimeout(timer); trackers.delete(tr); };
      const tick = async () => {
        if (stopped) return;
        try {
          const v = await request(`/api/jobs/${encodeURIComponent(id)}`);
          if (stopped) return;
          failures = 0;
          if (v.state === "done") { finish(); resolve(v); return; }
          if (v.state === "error") { finish(); reject(new ApiError(v.error || "İş alınmadı.", "job")); return; }
          onView(v);
          timer = setTimeout(tick, 1500);
        } catch (e) {
          if (stopped) return;
          if (e.kind === "auth") { finish(); reject(new ApiError(e.message, "stopped")); return; }
          if (e.status === 404) { finish(); reject(new ApiError("Nəticə tapılmadı — nəticələr serverdə 1 saat saxlanılır.", "gone", 404)); return; }
          failures++;
          if (e.kind === "offline") { onView(null); timer = setTimeout(tick, Math.min(10000, 1500 + failures * 1500)); return; }
          if (failures > 6) { finish(); reject(e); return; }
          timer = setTimeout(tick, 3000);
        }
      };
      timer = setTimeout(tick, delayFirst ? 1200 : 0);
    });
    tr.cancel = () => { if (stopped) return; stopped = true; clearTimeout(timer); trackers.delete(tr); rejectFn(new ApiError("stopped", "stopped")); };
    tr.promise.catch(() => {});
    trackers.add(tr);
    return tr;
  }

  function progressView() {
    const stage = el("span", { class: "prog-stage", text: "Hazırlanır…" });
    const fill = el("i");
    const bar = el("div", { class: "bar indet", role: "progressbar", "aria-valuemin": "0", "aria-valuemax": "100", "aria-label": "Gediş" }, fill);
    const left = el("span"), right = el("span");
    const root = el("div", { class: "prog" }, el("div", { class: "prog-top" }, el("span", { class: "spin", "aria-hidden": "true" }), stage), bar, el("div", { class: "prog-meta" }, left, right));
    return {
      root,
      update(v) {
        if (!v) { stage.textContent = "Serverlə əlaqə gözlənilir…"; bar.classList.add("indet"); left.textContent = ""; right.textContent = ""; return; }
        if (v.state === "queued") {
          stage.textContent = v.paused_for_live ? "Canlı zəng gedir — o bitəndən sonra başlayacaq" : "Növbədə gözləyir";
          bar.classList.add("indet");
          left.textContent = v.position ? `Növbədəki yeri: ${v.position}` : "";
          right.textContent = v.remaining_s ? `Təxminən ${secs(v.remaining_s)}` : "";
        } else {
          const p = clamp(v.progress || 0, 0.03, 1);
          stage.textContent = v.stage || "İşlənir…";
          bar.classList.remove("indet");
          fill.style.width = `${(p * 100).toFixed(1)}%`;
          bar.setAttribute("aria-valuenow", String(Math.round(p * 100)));
          left.textContent = `${Math.round(p * 100)}% · ${secs(v.elapsed_s || 0)} keçib`;
          const over = v.estimate_s && v.elapsed_s > v.estimate_s && v.remaining_s <= 5;
          right.textContent = over ? "gözləniləndən bir az uzun çəkir…" : v.remaining_s > 0 ? `təxminən ${secs(v.remaining_s)} qalıb` : "az qalıb…";
        }
      },
      checking() { stage.textContent = "Vəziyyət yoxlanılır…"; bar.classList.add("indet"); },
      uploading(p) {
        stage.textContent = "Fayl göndərilir…";
        bar.classList.remove("indet"); fill.style.width = `${Math.round(p * 100)}%`;
        left.textContent = `${Math.round(p * 100)}%`; right.textContent = "";
      },
    };
  }
  function errorBox(msg, retry) {
    return el("div", { class: "err-box", role: "alert" }, icon("alert"), el("div", { class: "grow", text: msg }),
      retry ? el("button", { type: "button", class: "btn btn-sm btn-outline", onclick: retry }, icon("refresh"), "Yenidən cəhd et") : null);
  }

  // Runs a job's progress inside `body`; resolves to the done view (or null when it failed/was cancelled).
  function runJob(sec, entry, view, body, onFail) {
    setBusy(sec, 1);
    const pv = progressView();
    body.replaceChildren(pv.root);
    if (view) pv.update(view); else pv.checking();
    const tr = trackJob(entry.id, (v) => pv.update(v), !!view);
    return tr.promise.then((v) => { setBusy(sec, -1); if (view) markFresh(sec); return v; }, (e) => {
      setBusy(sec, -1);
      if (e.kind === "stopped") return null;
      if (e.kind === "gone") { dropJob(entry.id); if (onFail && onFail.gone) { onFail.gone(); return null; } }
      body.replaceChildren(errorBox(e.message, onFail ? onFail.retry : null));
      if (onFail && onFail.after) onFail.after(e);
      return null;
    });
  }

  // ================================================================ waveform player
  const players = new Set();
  const ro = window.ResizeObserver ? new ResizeObserver((ents) => ents.forEach((e) => e.target._player && e.target._player.draw())) : null;
  function redrawAll() { players.forEach((p) => p.draw()); }
  window.addEventListener("resize", () => { if (!ro) redrawAll(); });

  function decodeAudio(buf) {
    return new Promise((resolve, reject) => {
      const OAC = window.OfflineAudioContext || window.webkitOfflineAudioContext;
      if (!OAC) { reject(new Error("no webaudio")); return; }
      let ctx;
      try { ctx = new OAC(1, 1, 8000); } catch (e) { try { ctx = new OAC(1, 1, 44100); } catch (e2) { reject(e2); return; } }
      try {
        const p = ctx.decodeAudioData(buf, resolve, reject);
        if (p && typeof p.then === "function") p.then(resolve, reject);
      } catch (e) { reject(e); }
    });
  }
  function computePeaks(buffer, n = 1200) {
    const chs = []; for (let c = 0; c < buffer.numberOfChannels; c++) chs.push(buffer.getChannelData(c));
    const len = buffer.length, out = new Float32Array(n), step = len / n;
    let max = 0;
    for (let i = 0; i < n; i++) {
      const a = Math.floor(i * step), b = Math.min(len, Math.max(a + 1, Math.floor((i + 1) * step)));
      let s = 0, cnt = 0;
      for (const d of chs) for (let j = a; j < b; j++) { s += d[j] * d[j]; cnt++; }
      const v = cnt ? Math.sqrt(s / cnt) : 0;
      out[i] = v; if (v > max) max = v;
    }
    if (max > 0) for (let i = 0; i < n; i++) out[i] = Math.pow(out[i] / max, 0.75);
    return out;
  }

  function createPlayer({ src, blob, label = "Səs", compact = false }) {
    const audio = new Audio();
    audio.preload = "auto";
    const btn = el("button", { class: "p-btn", type: "button", "aria-label": `${label}: oynat`, disabled: true }, icon("play"));
    const canvas = el("canvas", { "aria-hidden": "true" });
    const wave = el("div", { class: "p-wave loading", role: "slider", tabindex: "0", "aria-label": `${label}: mövqe`, "aria-valuemin": "0", "aria-valuemax": "0", "aria-valuenow": "0", "aria-valuetext": "0:00" }, canvas);
    const time = el("span", { class: "p-time", text: "0:00" });
    const root = el("div", { class: "player" + (compact ? " compact" : "") }, btn, wave, time);
    let peaks = null, dur = 0, hover = -1, raf = 0, url = null, dragging = false;
    const P = { root, audio, blob: null, onTime: null };
    wave._player = P;

    function updTime() {
      const cur = audio.currentTime || 0;
      time.textContent = dur ? `${mmss(cur)} / ${mmss(dur)}` : mmss(cur);
      wave.setAttribute("aria-valuemax", String(Math.round(dur)));
      wave.setAttribute("aria-valuenow", String(Math.round(cur)));
      wave.setAttribute("aria-valuetext", `${mmss(cur)} / ${mmss(dur)}`);
      if (P.onTime) P.onTime(cur);
    }
    P.draw = function draw() {
      const w = wave.clientWidth, h = wave.clientHeight;
      if (!w || !h) return;
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); }
      const ctx = canvas.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
      if (wave.classList.contains("loading")) return;
      const cs = getComputedStyle(root);
      const cPlayed = cs.getPropertyValue("--wave-played").trim() || "#111";
      const cRest = cs.getPropertyValue("--wave").trim() || "#ccc";
      const stepX = 3, barW = 2, n = Math.max(1, Math.floor(w / stepX));
      const prog = dur ? clamp((audio.currentTime || 0) / dur, 0, 1) : 0;
      for (let i = 0; i < n; i++) {
        let v = 0.06;
        if (peaks) {
          const a = Math.floor((i * peaks.length) / n), b = Math.max(a + 1, Math.floor(((i + 1) * peaks.length) / n));
          let m = 0; for (let j = a; j < b && j < peaks.length; j++) if (peaks[j] > m) m = peaks[j];
          v = Math.max(0.06, m);
        }
        const bh = Math.max(2, v * (h - 6)), x = i * stepX, y = (h - bh) / 2, f = (i + 0.5) / n;
        ctx.globalAlpha = 1;
        if (f <= prog) ctx.fillStyle = cPlayed;
        else if (hover >= 0 && f <= hover) { ctx.fillStyle = cPlayed; ctx.globalAlpha = 0.35; } else ctx.fillStyle = cRest;
        ctx.beginPath();
        if (ctx.roundRect) ctx.roundRect(x, y, barW, bh, 1); else ctx.rect(x, y, barW, bh);
        ctx.fill();
      }
      ctx.globalAlpha = 1;
    };
    const loop = () => { P.draw(); updTime(); raf = audio.paused ? 0 : requestAnimationFrame(loop); };

    P.seek = (t) => {
      if (!dur) return;
      try { audio.currentTime = clamp(t, 0, Math.max(0, dur - 0.01)); } catch (e) { /* not seekable yet */ }
      P.draw(); updTime();
    };
    P.play = () => { players.forEach((p) => { if (p !== P) p.pause(); }); const pr = audio.play(); if (pr && pr.catch) pr.catch(() => {}); };
    P.pause = () => { if (!audio.paused) audio.pause(); };
    P.toggle = () => (audio.paused ? P.play() : P.pause());
    P.destroy = () => { P.pause(); players.delete(P); if (ro) ro.unobserve(wave); if (url) URL.revokeObjectURL(url); };
    Object.defineProperty(P, "duration", { get: () => dur });

    audio.addEventListener("loadedmetadata", () => { if (isFinite(audio.duration) && audio.duration > 0) dur = audio.duration; updTime(); P.draw(); });
    audio.addEventListener("play", () => {
      btn.replaceChildren(icon("pause")); btn.setAttribute("aria-label", `${label}: dayandır`);
      if (!raf) raf = requestAnimationFrame(loop);
    });
    audio.addEventListener("pause", () => { btn.replaceChildren(icon("play")); btn.setAttribute("aria-label", `${label}: oynat`); P.draw(); updTime(); });
    audio.addEventListener("ended", () => { audio.currentTime = 0; P.draw(); updTime(); });
    audio.addEventListener("seeked", () => { P.draw(); updTime(); });
    btn.addEventListener("click", P.toggle);

    const frac = (e) => { const r = wave.getBoundingClientRect(); return clamp((e.clientX - r.left) / r.width, 0, 1); };
    wave.addEventListener("pointerdown", (e) => {
      if (!dur || e.button > 0) return;
      dragging = true; try { wave.setPointerCapture(e.pointerId); } catch (er) { /* ignore */ }
      P.seek(frac(e) * dur);
    });
    wave.addEventListener("pointermove", (e) => {
      if (!dur) return;
      if (dragging) P.seek(frac(e) * dur);
      else if (e.pointerType === "mouse") { hover = frac(e); P.draw(); }
    });
    const endDrag = () => { dragging = false; };
    wave.addEventListener("pointerup", endDrag);
    wave.addEventListener("pointercancel", endDrag);
    wave.addEventListener("pointerleave", () => { hover = -1; P.draw(); });
    wave.addEventListener("keydown", (e) => {
      if (!dur) return;
      const big = e.shiftKey ? 10 : 2;
      const k = e.key;
      if (k === "ArrowRight" || k === "ArrowUp") P.seek(audio.currentTime + big);
      else if (k === "ArrowLeft" || k === "ArrowDown") P.seek(audio.currentTime - big);
      else if (k === "Home") P.seek(0);
      else if (k === "End") P.seek(dur);
      else if (k === " " || k === "Enter") P.toggle();
      else return;
      e.preventDefault();
    });

    async function load() {
      wave.classList.add("loading");
      root.querySelector(".player-err") && root.querySelector(".player-err").remove();
      wave.hidden = false;
      try {
        let b = blob;
        if (!b) {
          let r;
          try { r = await fetch(src, { credentials: "same-origin", cache: "no-store" }); } catch (e) { setOffline(true); throw new Error("Səs yüklənmədi — serverlə əlaqə yoxdur."); }
          if (r.status === 401) { onUnauthorized(); throw new Error("Giriş tələb olunur."); }
          if (r.status === 404) throw new Error("Bu səsin vaxtı bitib (nəticələr 1 saat saxlanılır).");
          if (!r.ok) throw new Error("Səs yüklənmədi.");
          b = await r.blob();
        }
        P.blob = b;
        url = URL.createObjectURL(b);
        audio.src = url;
        btn.disabled = false;
        if (b.size < 60 * 1048576) {
          try { const buf = await decodeAudio(await b.arrayBuffer()); peaks = computePeaks(buf); if (!dur && buf.duration) dur = buf.duration; } catch (e) { peaks = null; }
        }
        wave.classList.remove("loading");
        P.draw(); updTime();
        if (P.onReady) P.onReady(P);
      } catch (e) {
        wave.classList.remove("loading");
        wave.hidden = true;
        time.textContent = "";
        root.insertBefore(el("span", { class: "player-err" }, e.message, " ",
          src ? el("button", { type: "button", class: "link-btn", onclick: load }, "Yenidən yüklə") : null), time);
      }
    }
    players.add(P);
    if (ro) ro.observe(wave);
    load();
    return P;
  }

  // ================================================================ recorder (AudioWorklet -> 16 kHz mono 16-bit WAV)
  function encodeWav(f32, sr) {
    const buf = new ArrayBuffer(44 + f32.length * 2), dv = new DataView(buf);
    const w = (o, s) => { for (let i = 0; i < s.length; i++) dv.setUint8(o + i, s.charCodeAt(i)); };
    w(0, "RIFF"); dv.setUint32(4, 36 + f32.length * 2, true); w(8, "WAVE"); w(12, "fmt "); dv.setUint32(16, 16, true);
    dv.setUint16(20, 1, true); dv.setUint16(22, 1, true); dv.setUint32(24, sr, true); dv.setUint32(28, sr * 2, true);
    dv.setUint16(32, 2, true); dv.setUint16(34, 16, true); w(36, "data"); dv.setUint32(40, f32.length * 2, true);
    for (let i = 0; i < f32.length; i++) { const v = Math.max(-1, Math.min(1, f32[i])); dv.setInt16(44 + i * 2, v < 0 ? v * 32768 : v * 32767, true); }
    return new Blob([buf], { type: "audio/wav" });
  }
  // Concatenate chunks and resample; downsampling averages each output window (a cheap anti-alias box filter).
  function resample(chunks, from, to) {
    const n = chunks.reduce((a, c) => a + c.length, 0), x = new Float32Array(n);
    let o = 0; chunks.forEach((c) => { x.set(c, o); o += c.length; });
    if (from === to) return x;
    const r = from / to, m = Math.floor(n / r), y = new Float32Array(m);
    if (r > 1) {
      for (let i = 0; i < m; i++) {
        const a = Math.floor(i * r), b = Math.min(n, Math.max(a + 1, Math.floor((i + 1) * r)));
        let s = 0; for (let j = a; j < b; j++) s += x[j];
        y[i] = s / (b - a);
      }
    } else {
      for (let i = 0; i < m; i++) { const p = i * r, k = Math.floor(p), f = p - k; y[i] = (x[k] || 0) * (1 - f) + (x[k + 1] || 0) * f; }
    }
    return y;
  }
  window.__azsTest = { encodeWav, resample };

  async function startRecording({ maxSec, onLevel, onTick, onLimit }) {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error("Bu brauzerdə mikrofon işləmir (səhifə HTTPS ilə açılmalıdır).");
    }
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
    } catch (e) {
      const n = e && e.name;
      throw new Error(n === "NotAllowedError" || n === "SecurityError" ? "Mikrofona icazə verilmədi. Ünvan sətrindəki kilid işarəsindən icazə verin."
        : n === "NotFoundError" ? "Mikrofon tapılmadı." : "Mikrofonu açmaq olmadı.");
    }
    const AC = window.AudioContext || window.webkitAudioContext;
    const ctx = new AC();
    try { if (ctx.state === "suspended") await ctx.resume(); } catch (e) { /* ignore */ }
    const chunks = [];
    const src = ctx.createMediaStreamSource(stream);
    const sink = ctx.createGain(); sink.gain.value = 0; sink.connect(ctx.destination);
    const onData = (d) => {
      chunks.push(d);
      if (onLevel) { let s = 0; for (let i = 0; i < d.length; i++) s += d[i] * d[i]; onLevel(Math.sqrt(s / d.length)); }
    };
    let node;
    try {
      if (!ctx.audioWorklet || !window.AudioWorkletNode) throw new Error("no worklet");
      const code = 'class T extends AudioWorkletProcessor{process(i){const c=i[0]&&i[0][0];if(c)this.port.postMessage(c.slice(0));return true}}registerProcessor("azs-tap",T);';
      const u = URL.createObjectURL(new Blob([code], { type: "application/javascript" }));
      try { await ctx.audioWorklet.addModule(u); } finally { URL.revokeObjectURL(u); }
      node = new AudioWorkletNode(ctx, "azs-tap");
      node.port.onmessage = (e) => onData(e.data);
    } catch (e) {
      node = ctx.createScriptProcessor(4096, 1, 1);
      node.onaudioprocess = (ev) => onData(new Float32Array(ev.inputBuffer.getChannelData(0)));
    }
    src.connect(node); node.connect(sink);
    const t0 = performance.now();
    let done = false, limitHit = false;
    const timer = setInterval(() => {
      const s = (performance.now() - t0) / 1000;
      if (onTick) onTick(s);
      if (s >= maxSec && !limitHit) { limitHit = true; if (onLimit) onLimit(); }
    }, 200);
    const cleanup = async () => {
      clearInterval(timer);
      stream.getTracks().forEach((t) => t.stop());
      try { src.disconnect(); node.disconnect(); } catch (e) { /* ignore */ }
      const sr = ctx.sampleRate;
      try { await ctx.close(); } catch (e) { /* ignore */ }
      return sr;
    };
    return {
      async stop() {
        if (done) return null;
        done = true;
        const sr = await cleanup();
        let pcm = resample(chunks, sr, 16000);
        const max = Math.floor(maxSec * 16000);
        if (pcm.length > max) pcm = pcm.subarray(0, max);
        return { blob: encodeWav(pcm, 16000), duration: pcm.length / 16000 };
      },
      async cancel() { if (done) return; done = true; await cleanup(); },
    };
  }

  function probeDuration(blob) {
    return new Promise((res) => {
      const a = document.createElement("audio");
      const u = URL.createObjectURL(blob);
      let fin = false;
      const done = (d) => { if (fin) return; fin = true; URL.revokeObjectURL(u); res(d); };
      a.preload = "metadata";
      a.onloadedmetadata = () => done(isFinite(a.duration) && a.duration > 0 ? a.duration : null);
      a.onerror = () => done(null);
      setTimeout(() => done(null), 6000);
      a.src = u;
    });
  }

  const AUDIO_EXT = /\.(wav|mp3|m4a|mp4|aac|ogg|oga|opus|webm|flac|amr|wma|3gp|caf|aif|aiff)$/i;

  // Record-or-upload widget. value = {blob, name, duration, recorded}
  function createAudioInput(host, { maxSec, recMaxSec, allowRecord, onChange, uploadTitle, uploadHint }) {
    let value = null, rec = null, preview = null, level = 0, levels = [], raf = 0, errMsg = "", limitsKey = `${limits.max_upload_mb}/${limits.max_audio_min}`;
    const fileInput = el("input", { type: "file", accept: "audio/*,video/mp4,video/webm,.wav,.mp3,.m4a,.ogg,.oga,.opus,.webm,.flac,.aac,.amr", hidden: true });
    const errBox = el("div", { class: "ai-error", role: "alert", hidden: true });
    const body = el("div");
    host.append(body, errBox, fileInput);

    const limitText = () => (maxSec() >= 60 ? `${Math.round(maxSec() / 60)} dəqiqə` : `${maxSec()} saniyə`);
    function setError(msg) { errMsg = msg || ""; errBox.hidden = !errMsg; errBox.replaceChildren(icon("alert"), el("span", { text: errMsg })); }

    function renderChoose() {
      stopPreview();
      const tiles = [];
      if (allowRecord) {
        tiles.push(el("button", { type: "button", class: "ai-tile rec-tile", onclick: startRec },
          el("span", { class: "ai-tile-ic" }, icon("mic")),
          el("span", {}, el("b", { text: "Mikrofonla yaz" }), el("small", { text: `Düyməni basın və danışın · ən çoxu ${mmss(Math.min(maxSec(), recMaxSec))}` }))));
      }
      const up = el("button", { type: "button", class: "ai-tile", onclick: () => fileInput.click() },
        el("span", { class: "ai-tile-ic" }, icon("upload")),
        el("span", {}, el("b", { text: uploadTitle || "Fayl yüklə" }), el("small", { text: uploadHint ? uploadHint() : `Faylı bura atın və ya seçin · ən çoxu ${limitText()}, ${limits.max_upload_mb} MB` })));
      up.dataset.drop = "1";
      tiles.push(up);
      body.replaceChildren(el("div", { class: "ai-choose" + (allowRecord ? "" : " single") }, tiles));
    }

    function renderReady() {
      stopPreview();
      const v = value;
      const meta = [v.recorded ? "Mikrofon yazısı" : size(v.blob.size), v.duration ? mmss(v.duration) : null].filter(Boolean).join(" · ");
      preview = createPlayer({ blob: v.blob, label: "Seçilmiş səs", compact: true });
      body.replaceChildren(el("div", { class: "ai-ready" },
        el("div", { class: "ai-file" },
          el("span", { class: "ai-file-ic" }, icon(v.recorded ? "mic" : "file")),
          el("div", {}, el("div", { class: "ai-file-name", text: v.name, title: v.name }), el("div", { class: "ai-file-meta", text: meta })),
          el("button", { type: "button", class: "btn btn-ghost btn-sm", onclick: () => { set(null); renderChoose(); } }, icon("x"), "Dəyiş")),
        preview.root));
    }
    function stopPreview() { if (preview) { preview.destroy(); preview = null; } }

    function set(v) { value = v; if (onChange) onChange(v); }

    async function pick(file) {
      if (!file) return;
      setError("");
      const name = file.name || "fayl";
      const typeOk = (file.type && (file.type.startsWith("audio/") || file.type.startsWith("video/"))) || AUDIO_EXT.test(name);
      if (!typeOk) { setError("Bu fayl səs faylı deyil. WAV, MP3, M4A, OGG, FLAC və ya WEBM seçin."); return; }
      if (!file.size) { setError("Fayl boşdur."); return; }
      if (file.size > limits.max_upload_mb * 1048576) { setError(`Fayl çox böyükdür (${size(file.size)}). Maksimum ${limits.max_upload_mb} MB.`); return; }
      body.replaceChildren(el("div", { class: "ai-ready" }, el("div", { class: "ai-file" }, el("span", { class: "spin" }), el("span", { class: "muted", text: "Fayl yoxlanılır…" }))));
      const d = await probeDuration(file);
      if (d && d > maxSec() + 1) {
        renderChoose();
        setError(`Səs çox uzundur (${mmss(d)}). Bu bölmə üçün maksimum ${limitText()}.`);
        return;
      }
      set({ blob: file, name, duration: d, recorded: false });
      renderReady();
    }
    fileInput.addEventListener("change", () => { const f = fileInput.files && fileInput.files[0]; fileInput.value = ""; pick(f); });
    host.addEventListener("dragover", (e) => {
      if (rec) return; e.preventDefault(); const t = body.querySelector("[data-drop]"); if (t) t.classList.add("over");
    });
    host.addEventListener("dragleave", (e) => { if (!host.contains(e.relatedTarget)) { const t = body.querySelector("[data-drop]"); if (t) t.classList.remove("over"); } });
    host.addEventListener("drop", (e) => {
      e.preventDefault(); const t = body.querySelector("[data-drop]"); if (t) t.classList.remove("over");
      if (rec) return;
      const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (f) pick(f);
    });

    async function startRec() {
      setError("");
      const cap = Math.min(maxSec(), recMaxSec);
      const canvas = el("canvas", { "aria-hidden": "true" });
      const tEl = el("span", { class: "rec-time", text: "0:00" });
      const stopBtn = el("button", { type: "button", class: "rec-stop", "aria-label": "Yazını dayandır", disabled: true }, icon("stop"));
      const cancelBtn = el("button", { type: "button", class: "btn btn-ghost btn-sm" }, "Ləğv et");
      const hint = el("span", { class: "muted small", text: "Mikrofon açılır…" });
      body.replaceChildren(el("div", { class: "ai-rec" }, canvas,
        el("div", { class: "ai-rec-row" }, el("span", { class: "rec-dot" }), tEl, el("span", { class: "rec-max", text: `/ ${mmss(cap)}` })),
        stopBtn, el("div", { class: "ai-rec-row" }, hint, cancelBtn)));
      levels = []; level = 0;
      const draw = () => {
        const w = canvas.clientWidth, h = canvas.clientHeight;
        if (w && h) {
          const dpr = Math.min(2, window.devicePixelRatio || 1);
          if (canvas.width !== Math.round(w * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); }
          const c = canvas.getContext("2d"); c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, w, h);
          levels.push(level); level = 0;
          const n = Math.floor(w / 4); if (levels.length > n) levels.splice(0, levels.length - n);
          c.fillStyle = getComputedStyle(host).getPropertyValue("--bad").trim() || "#d92d20";
          for (let i = 0; i < levels.length; i++) {
            const v = Math.min(1, Math.pow(levels[i] * 6, 0.7));
            const bh = Math.max(2, v * (h - 4)), x = w - (levels.length - i) * 4;
            c.beginPath(); if (c.roundRect) c.roundRect(x, (h - bh) / 2, 2, bh, 1); else c.rect(x, (h - bh) / 2, 2, bh); c.fill();
          }
        }
        raf = requestAnimationFrame(draw);
      };
      const finish = async () => {
        if (!rec) return;
        const r = rec; rec = null; cancelAnimationFrame(raf);
        stopBtn.disabled = true; hint.textContent = "Hazırlanır…";
        const out = await r.stop();
        if (!out || out.duration < 0.5) { renderChoose(); setError("Yazı çox qısadır. Bir az daha uzun danışın."); return; }
        const d = new Date();
        set({ blob: out.blob, name: `yazi-${clock(d).replace(":", "")}.wav`, duration: out.duration, recorded: true });
        renderReady();
      };
      cancelBtn.addEventListener("click", async () => { const r = rec; rec = null; cancelAnimationFrame(raf); if (r) await r.cancel(); renderChoose(); });
      stopBtn.addEventListener("click", finish);
      try {
        rec = await startRecording({
          maxSec: cap,
          onLevel: (l) => { if (l > level) level = l; },
          onTick: (s) => { tEl.textContent = mmss(s); },
          onLimit: () => { toast("Maksimum yazı müddətinə çatdı."); finish(); },
        });
        stopBtn.disabled = false; hint.textContent = "Danışın… bitirəndə dayandırın.";
        stopBtn.focus();
        raf = requestAnimationFrame(draw);
      } catch (e) {
        rec = null; renderChoose(); setError(e.message);
      }
    }

    renderChoose();
    return {
      get value() { return value; },
      refresh() {
        const key = `${limits.max_upload_mb}/${limits.max_audio_min}`;
        if (key !== limitsKey && !value && !rec && !body.querySelector(".spin")) { limitsKey = key; renderChoose(); }
      },
      setError,
    };
  }

  function voiceCard() {
    return [el("span", { class: "avatar", "aria-hidden": "true" }, "A"),
      el("div", { class: "voice-info" },
        el("div", { class: "voice-name" }, "Avaz · Bakı operatoru"),
        el("div", { class: "voice-sub" }, "Azərbaycan dili · çağrı mərkəzi"),
        el("span", { class: "tag tag-voice" }, icon("check"), "Avaz modeli"))];
  }
  $$("[data-voice]").forEach((v) => v.replaceChildren(...voiceCard()));

  // ================================================================ 1. TTS
  const TTS = (() => {
    const ta = $("#tts-text"), go = $("#tts-go"), count = $("#tts-count"), est = $("#tts-est"), hist = $("#tts-hist"), empty = $("#tts-empty"), clearBtn = $("#tts-clear");
    let submitting = false;
    const quality = () => { const r = $('input[name="tts-quality"]:checked'); return r ? r.value : "best"; };
    const estimate = (text, q) => 3 + (0.065 * text.length + 0.3 * Math.max(1, (text.match(/[.?!]/g) || []).length)) * (q === "best" ? speed.tts_rtf_best : speed.tts_rtf);

    function update() {
      const n = ta.value.length, max = limits.max_tts_chars, t = ta.value.trim();
      count.textContent = `${n} / ${max}`;
      count.className = "counter" + (n > max ? " over" : n > max * 0.9 ? " near" : "");
      go.disabled = submitting || !t || n > max;
      clearBtn.hidden = !n;
      if (status && !status.tts) est.replaceChildren(icon("alert"), "Səs modeli hazırda işləmir");
      else est.replaceChildren(...(t ? [icon("clock"), `Təxminən ${secs(estimate(t, quality()))}`] : []));
    }
    ta.addEventListener("input", update);
    const qCompact = $("#tts-q-compact");
    const setQuality = (q) => { const r = $(`input[name="tts-quality"][value="${q}"]`); if (r) r.checked = true; qCompact.value = q; store.set("azs-tts-q", q); update(); };
    $$('input[name="tts-quality"]').forEach((r) => r.addEventListener("change", () => setQuality(quality())));
    qCompact.addEventListener("change", () => setQuality(qCompact.value));
    const savedQ = store.get("azs-tts-q", null);
    if (savedQ === "fast" || savedQ === "best") { const r = $(`input[name="tts-quality"][value="${savedQ}"]`); if (r) r.checked = true; }
    qCompact.value = quality();
    $$("#tts-samples [data-sample]").forEach((b) => b.addEventListener("click", () => { ta.value = b.dataset.sample; update(); ta.focus(); }));
    clearBtn.addEventListener("click", () => { ta.value = ""; update(); ta.focus(); });
    ta.addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) { e.preventDefault(); if (!go.disabled) submit(); } });
    go.addEventListener("click", () => submit());

    async function submit(textArg, qArg) {
      const text = (textArg != null ? textArg : ta.value).trim(), q = qArg || quality();
      if (!text || text.length > limits.max_tts_chars || submitting) return;
      submitting = true; setBtnBusy(go, true, "Göndərilir…"); update();
      try {
        const v = await postJSON("/api/tts", { text, quality: q });
        const entry = { id: v.id, kind: "tts", t: Date.now(), text, q };
        saveJob(entry);
        addItem(entry, v, true);
      } catch (e) {
        if (e.kind !== "auth") toast(e.message, "bad");
      } finally {
        submitting = false; setBtnBusy(go, false); update();
      }
    }

    function addItem(entry, view, live) {
      const body = el("div", { class: "item-body" });
      const textP = el("p", { class: "item-text", text: entry.text, title: "Tam mətni göstər / gizlət" });
      textP.addEventListener("click", () => textP.classList.toggle("open"));
      const item = el("article", { class: "item" },
        el("div", { class: "item-head" }, el("span", { class: "avatar", "aria-hidden": "true" }, "A"), el("b", { text: "Avaz" }),
          el("span", { class: "sep", text: "·" }), el("span", { text: entry.q === "fast" ? "Sürətli" : "Ən aydın" }),
          el("span", { class: "grow" }), el("time", { datetime: new Date(entry.t).toISOString(), text: clock(entry.t) })),
        textP, body);
      hist.prepend(item); empty.hidden = true;
      runJob("tts", entry, view, body, {
        gone: live ? null : () => { item.remove(); if (!hist.children.length) empty.hidden = false; },
        retry: () => { item.remove(); dropJob(entry.id); if (!hist.children.length) empty.hidden = false; submit(entry.text, entry.q); },
      }).then((v) => {
        if (!v) return;
        const r = v.result || {};
        const player = createPlayer({ src: `/api/jobs/${encodeURIComponent(entry.id)}/audio`, label: "Hazır səs" });
        if (live && currentSec === "tts") player.onReady = (p) => p.play();
        const reuse = el("button", { type: "button", class: "btn btn-ghost btn-sm", onclick: () => { ta.value = entry.text; update(); ta.focus(); window.scrollTo({ top: 0, behavior: "smooth" }); } }, icon("refresh"), "Mətni redaktə et");
        const dl = el("a", { class: "btn btn-ghost btn-sm", href: `/api/jobs/${encodeURIComponent(entry.id)}/audio?download=1`, download: `azcall-ses-${entry.id.slice(0, 6)}.wav` }, icon("download"), "WAV yüklə");
        body.replaceChildren(player.root,
          el("div", { class: "item-foot" }, el("span", { text: `${num(r.audio_s)} san səs · ${num(v.took_s)} saniyəyə hazırlandı` }), el("span", { class: "grow" }), reuse, dl));
        if (r.normalized_note) body.append(el("div", { class: "note-line" }, icon("info"), el("span", { text: r.normalized_note })));
      });
    }

    return {
      update,
      addItem,
      onStatus() { ta.maxLength = limits.max_tts_chars; update(); },
      restore(entry) { addItem(entry, null, false); },
      clear() { hist.replaceChildren(); empty.hidden = false; },
    };
  })();

  // ================================================================ 2. STS
  const STS = (() => {
    const go = $("#sts-go"), est = $("#sts-est"), srcLabel = $("#sts-src-label"), hist = $("#sts-hist"), empty = $("#sts-empty");
    const sources = new Map();
    let submitting = false;
    const input = createAudioInput($("#sts-input"), { maxSec: () => STS_MAX_S, recMaxSec: STS_MAX_S, allowRecord: true, onChange: update });

    function update() {
      const v = input.value;
      go.disabled = submitting || !v;
      srcLabel.textContent = v ? v.name : "Səsinizi yazın və ya fayl seçin";
      est.replaceChildren(...(v && v.duration ? [icon("clock"), `Təxminən ${secs(6 + v.duration * speed.sts_factor)}`] : ["Ən çoxu 2 dəqiqə"]));
    }
    async function submit(blob, name, dur) {
      if (submitting) return;
      submitting = true; setBtnBusy(go, true, "Göndərilir…"); input.setError("");
      try {
        const view = await uploadAudio("/api/sts", blob, name, (p) => setBtnLabel(go, `Göndərilir… ${Math.round(p * 100)}%`));
        const entry = { id: view.id, kind: "sts", t: Date.now(), name, dur: dur || null };
        sources.set(entry.id, blob);
        saveJob(entry);
        addItem(entry, view, true);
      } catch (e) {
        if (e.kind !== "auth") { input.setError(e.message); toast(e.message, "bad"); }
      } finally { submitting = false; setBtnBusy(go, false); update(); }
    }
    go.addEventListener("click", () => { const v = input.value; if (v) submit(v.blob, v.name, v.duration); });

    function addItem(entry, view, live) {
      const body = el("div", { class: "item-body" });
      const item = el("article", { class: "item" },
        el("div", { class: "item-head" }, icon("sts"), el("b", { text: entry.name }),
          entry.dur ? el("span", { class: "sep", text: "·" }) : null, entry.dur ? el("span", { text: mmss(entry.dur) }) : null,
          el("span", { class: "grow" }), el("time", { text: clock(entry.t) })), body);
      hist.prepend(item); empty.hidden = true;
      runJob("sts", entry, view, body, {
        gone: live ? null : () => { item.remove(); if (!hist.children.length) empty.hidden = false; },
        retry: sources.has(entry.id) ? () => {
          item.remove(); dropJob(entry.id); if (!hist.children.length) empty.hidden = false;
          submit(sources.get(entry.id), entry.name, entry.dur);
        } : null,
      }).then((v) => {
        if (!v) return;
        const r = v.result || {};
        const srcBlob = sources.get(entry.id);
        const orig = el("div", { class: "duo-cell" }, el("div", { class: "duo-label" }, icon("mic"), "Orijinal"));
        if (srcBlob) orig.append(createPlayer({ blob: srcBlob, label: "Orijinal səs", compact: true }).root);
        else orig.append(el("div", { class: "muted small", text: "Orijinal səs yalnız göndərildiyi səhifədə saxlanılır." }));
        const target = createPlayer({ src: `/api/jobs/${encodeURIComponent(entry.id)}/audio`, label: "Çevrilmiş səs", compact: true });
        if (live && currentSec === "sts") target.onReady = (p) => p.play();
        const conv = el("div", { class: "duo-cell target" }, el("div", { class: "duo-label" }, icon("sparkle"), "Avaz səsi", el("span", { class: "grow" })), target.root);
        const dl = el("a", { class: "btn btn-ghost btn-sm", href: `/api/jobs/${encodeURIComponent(entry.id)}/audio?download=1`, download: `azcall-cevrilmis-${entry.id.slice(0, 6)}.wav` }, icon("download"), "WAV yüklə");
        body.replaceChildren(el("div", { class: "duo" }, orig, conv),
          el("div", { class: "item-foot" }, el("span", { text: `${num(r.audio_s || r.source_s)} san · ${num(v.took_s)} saniyəyə çevrildi` }), el("span", { class: "grow" }), dl));
      });
    }
    update();
    return { onStatus() { update(); input.refresh(); }, restore(entry) { addItem(entry, null, false); } };
  })();

  // ================================================================ 3 + 4. STT and call analysis (shared shell)
  const KIND_BADGE = {
    stereo: ["stereo", "Stereo zəng", "Hər tərəf öz kanalındadır — kim nə dedi dəqiq bilinir."],
    mono: ["mono", "Mono zəng", "Bir kanal: danışanlar səs xüsusiyyətinə görə ayrılıb."],
    dual_mono: ["mono", "Mono zəng", "Fayl stereodur, amma iki kanal eynidir — mono kimi işləndi."],
  };
  const STRENGTH = { high: "Yüksək əminlik", medium: "Orta əminlik", low: "Aşağı əminlik", none: "Rol təyin olunmadı" };
  const chName = (i, stereo) => (stereo ? `${i + 1}-ci kanal` : `Danışan ${i + 1}`);

  function analysisSection({ sec, kind, inputHost, go, est, resultHost, empty, mini, allowRecord, renderResult, goLabel }) {
    const sources = new Map(), panels = new Map(), entries = new Map();
    let submitting = false, active = null;
    const input = createAudioInput(inputHost, {
      maxSec: () => limits.max_audio_min * 60, recMaxSec: STT_REC_MAX_S, allowRecord, onChange: update,
      uploadTitle: kind === "call" ? "Zəng faylını yüklə" : "Fayl yüklə",
      uploadHint: () => `Faylı bura atın və ya seçin · ${kind === "call" ? "mono və ya stereo, " : ""}ən çoxu ${limits.max_audio_min} dəq, ${limits.max_upload_mb} MB`,
    });
    function update() {
      const v = input.value;
      go.disabled = submitting || !v;
      const base = kind === "call" ? "Mono və ya stereo" : "WAV, MP3, M4A, OGG, FLAC";
      est.replaceChildren(...(v && v.duration ? [icon("clock"), `Təxminən ${secs(8 + v.duration * speed.stt_factor * (kind === "call" ? 1.2 : 1))}`] : [`${base} · ən çoxu ${limits.max_audio_min} dəqiqə`]));
    }
    function show(id) {
      active = id;
      const p = panels.get(id);
      resultHost.replaceChildren(...(p ? [p] : []));
      empty.hidden = !!p;
      renderMini();
    }
    function renderMini() {
      const list = Array.from(entries.values()).sort((a, b) => b.t - a.t);
      if (!list.length) { mini.replaceChildren(el("p", { class: "muted small", text: kind === "call" ? "Hələ analiz yoxdur." : "Hələ nəticə yoxdur." })); return; }
      mini.replaceChildren(...list.map((e) => el("button", { type: "button", class: "mini-item" + (e.id === active ? " active" : ""), "aria-current": e.id === active ? "true" : null, onclick: () => show(e.id) },
        e.state === "running" ? el("span", { class: "spin", "aria-hidden": "true" }) : icon(e.state === "error" ? "alert" : "file"),
        el("span", { class: "mini-item-body" }, el("span", { class: "mini-item-name", text: e.name }),
          el("span", { class: "mini-item-meta", text: `${clock(e.t)}${e.dur ? " · " + mmss(e.dur) : ""}${e.state === "running" ? " · işlənir" : e.state === "error" ? " · alınmadı" : ""}` })))));
    }

    go.addEventListener("click", async () => {
      const v = input.value; if (!v || submitting) return;
      submitting = true; setBtnBusy(go, true, "Göndərilir…"); input.setError("");
      try {
        const view = await uploadAudio(`/api/${kind}`, v.blob, v.name, (p) => setBtnLabel(go, `Göndərilir… ${Math.round(p * 100)}%`));
        const entry = { id: view.id, kind, t: Date.now(), name: v.name, dur: v.duration || null };
        sources.set(entry.id, v.blob);
        saveJob(entry);
        add(entry, view);
      } catch (e) {
        if (e.kind !== "auth") { input.setError(e.message); toast(e.message, "bad"); }
      } finally { submitting = false; setBtnBusy(go, false); update(); }
    });

    function add(entry, view) {
      const e = { ...entry, state: "running" };
      entries.set(entry.id, e);
      const body = el("div", { class: "item-body", style: "margin-top:0" });
      const panel = el("div", { class: "item" },
        el("div", { class: "item-head" }, icon(kind === "call" ? "call" : "stt"), el("b", { text: entry.name }),
          entry.dur ? el("span", { class: "sep", text: "·" }) : null, entry.dur ? el("span", { text: mmss(entry.dur) }) : null,
          el("span", { class: "grow" }), el("time", { text: clock(entry.t) })),
        el("div", { style: "margin-top:12px" }, body));
      panels.set(entry.id, panel);
      show(entry.id);
      runJob(sec, entry, view, body, {
        gone: view ? null : () => {
          entries.delete(entry.id); panels.delete(entry.id);
          if (active === entry.id) { const next = Array.from(entries.values()).sort((a, b) => b.t - a.t)[0]; show(next ? next.id : null); } else renderMini();
        },
        after: () => { e.state = "error"; renderMini(); },
      }).then((v) => {
        if (!v) return;
        e.state = "done";
        const res = renderResult(v, { entry, srcBlob: sources.get(entry.id) });
        panels.set(entry.id, res);
        if (active === entry.id) show(entry.id); else renderMini();
      });
    }
    update();
    return { onStatus() { update(); input.refresh(); }, restore(entry) { add(entry, null); } };
  }

  // ---- shared transcript pieces
  function sourcePlayerSection(srcBlob, title) {
    if (!srcBlob) return { sec: null, player: null };
    const player = createPlayer({ blob: srcBlob, label: title, compact: true });
    return { sec: el("div", { class: "result-sec" }, el("h3", {}, icon("mic"), title), player.root), player };
  }
  function fullTextSection(text) {
    const t = (text || "").trim();
    const p = el("div", { class: "full-text", text: t || "(Danışıq tapılmadı)" });
    const sec = el("div", { class: "result-sec" }, el("h3", { text: "Tam mətn" }), p);
    if (t.length > 600) {
      p.classList.add("clamp");
      const more = el("button", { type: "button", class: "link-btn", "aria-expanded": "false" }, "Hamısını göstər");
      more.addEventListener("click", () => { const open = p.classList.toggle("clamp"); more.textContent = open ? "Hamısını göstər" : "Qısalt"; more.setAttribute("aria-expanded", String(!open)); });
      sec.append(more);
    }
    return sec;
  }
  function turnRow(t, { chip, chipClass, src, unsure, reasons, player }) {
    const timeBtn = el("button", { type: "button", class: "turn-time", disabled: !player, title: player ? "Bu yerdən dinlə" : null, "aria-label": `${mmss(t.start)} — ${player ? "bu yerdən dinlə" : "vaxt"}` }, mmss(t.start));
    if (player) timeBtn.addEventListener("click", () => { player.seek(t.start); player.play(); });
    const who = el("div", { class: "turn-who" }, timeBtn, el("span", { class: "spk " + chipClass, text: chip }), src ? el("span", { class: "src-label", text: src }) : null);
    const row = el("div", { class: "turn" + (unsure ? " unsure" : "") }, who, el("div", { class: "turn-text", text: t.text || "…" }));
    if (unsure) {
      const list = reasons.length ? reasons : ["Bu hissədə kimin danışdığı dəqiq deyil."];
      row.title = list.join("\n");
      const why = el("div", { class: "why", hidden: true }, el("ul", {}, list.map((r) => el("li", { text: r }))));
      const flag = el("button", { type: "button", class: "unsure-flag", "aria-expanded": "false" }, icon("alert"), "Dəqiq deyil");
      flag.addEventListener("click", () => { why.hidden = !why.hidden; flag.setAttribute("aria-expanded", String(!why.hidden)); });
      who.append(flag);
      row.append(why);
    }
    row._t = t;
    return row;
  }
  function followPlayback(player, turnsEl) {
    if (!player) return;
    let last = null;
    player.onTime = (cur) => {
      const rows = turnsEl.children;
      let hit = null;
      if (!player.audio.paused || cur > 0) for (const r of rows) if (r._t && cur >= r._t.start && cur < (r._t.end || r._t.start + 1)) { hit = r; break; }
      if (hit !== last) { if (last) last.classList.remove("playing"); if (hit) hit.classList.add("playing"); last = hit; }
    };
  }
  function resultHead(title, r, v, actions, noun) {
    const meta = [r.audio && r.audio.duration_s ? mmss(r.audio.duration_s) : null, r.speakers >= 2 ? "2 danışan" : r.speakers === 1 ? "1 danışan" : null,
      v.took_s != null ? `${num(v.took_s)} saniyəyə hazırlandı` : null].filter(Boolean).join(" · ");
    const k = KIND_BADGE[(r.audio && r.audio.kind) || "mono"] || KIND_BADGE.mono;
    return el("div", { class: "result-head" }, el("h2", { text: title }),
      el("span", { class: "badge " + k[0], title: k[2] }, icon(k[0] === "stereo" ? "check" : "info"), noun ? k[1].replace("zəng", noun) : k[1]),
      el("span", { class: "result-meta", text: meta }), el("span", { class: "grow" }), actions);
  }
  function copyDlButtons(getText, filename) {
    const copy = el("button", { type: "button", class: "btn btn-sm btn-outline" }, icon("copy"), "Kopyala");
    copy.addEventListener("click", async () => { toast((await copyText(getText())) ? "Mətn kopyalandı" : "Kopyalamaq alınmadı", undefined); });
    const dl = el("button", { type: "button", class: "btn btn-sm btn-outline" }, icon("download"), ".txt");
    dl.setAttribute("aria-label", "Mətni .txt faylı kimi yüklə");
    dl.addEventListener("click", () => downloadText(getText(), filename));
    return el("span", { style: "display:flex;gap:6px;flex-wrap:wrap" }, copy, dl);
  }

  // ---- 3. STT result
  function renderStt(v, { entry, srcBlob }) {
    const r = v.result || {};
    const stereo = r.audio && r.audio.kind === "stereo";
    const turns = Array.isArray(r.turns) ? r.turns : [];
    const label = (t) => (t.speaker == null ? "Naməlum" : `Danışan ${t.speaker + 1}`);
    const asText = () => (r.speakers >= 2 && turns.length ? turns.map((t) => `[${mmss(t.start)}] ${label(t)}${t.speaker_certain === false ? " (?)" : ""}: ${t.text}`).join("\n") : (r.text || "").trim());
    const src = sourcePlayerSection(srcBlob, "Orijinal səs");
    const root = el("div", { class: "result" }, resultHead("Mətn", r, v, copyDlButtons(asText, `metn-${baseName(entry.name)}.txt`), "səs"));
    if (src.sec) root.append(src.sec);
    root.append(fullTextSection(r.text));
    if (turns.length) {
      const list = el("div", { class: "turns" }, turns.map((t) => turnRow(t, {
        chip: label(t), chipClass: t.speaker == null ? "sx" : "s" + (t.speaker % 2),
        src: stereo && t.speaker != null ? chName(t.speaker, true) : null,
        unsure: t.speaker_certain === false, reasons: Array.isArray(t.why) ? t.why : [], player: src.player,
      })));
      followPlayback(src.player, list);
      root.append(el("div", { class: "result-sec" }, el("h3", { text: "Danışanlar" }),
        r.diarization_note ? el("div", { class: "diar-note", style: "margin-bottom:12px" }, icon("info"), el("span", { text: r.diarization_note })) : null, list));
    }
    return root;
  }

  // ---- 4a. Claude call analysis (summary, intent, sentiment, operator QA score, next steps, risks)
  function renderAnalysis(a) {
    const SENT = { "müsbət": "pos", "neytral": "neu", "mənfi": "neg", "qarışıq": "mix" };
    const list = (title, items, cls) => (items && items.length)
      ? el("div", { class: "an-block " + (cls || "") }, el("div", { class: "an-label", text: title }), el("ul", {}, items.map((x) => el("li", { text: x }))))
      : null;
    const score = Math.max(1, Math.min(10, Number(a.operator_score) || 0));
    return el("div", { class: "result-sec analysis" },
      el("h3", {}, el("span", { text: "Süni intellekt təhlili" }), el("span", { class: "an-model muted small", text: " · Claude" })),
      el("p", { class: "an-summary", text: a.summary || "" }),
      el("div", { class: "an-chips" },
        el("span", { class: "an-chip" }, el("b", { text: "Məqsəd: " }), el("span", { text: a.customer_intent || "—" })),
        el("span", { class: "an-chip sent-" + (SENT[a.customer_sentiment] || "neu") }, el("b", { text: "Müştərinin əhvalı: " }), el("span", { text: a.customer_sentiment || "—" })),
        el("span", { class: "an-chip" }, el("b", { text: "Həll olundu: " }), el("span", { text: a.resolved || "—" }))),
      el("div", { class: "an-score" },
        el("div", { class: "an-label", text: "Operatorun qiyməti" }),
        el("div", { class: "an-bar" }, el("div", { class: "an-fill", style: `width:${score * 10}%` })),
        el("div", { class: "an-num", text: `${score} / 10` })),
      el("div", { class: "an-grid" },
        list("Güclü tərəflər", a.operator_strengths, "good"),
        list("Yaxşılaşdırmaq olar", a.operator_improvements, "improve"),
        list("Növbəti addımlar", a.next_steps, ""),
        list("Risk siqnalları", a.risk_flags, "risk")));
  }

  // ---- 4. Call result (roles + client-side swap)
  function renderCall(v, { entry, srcBlob }) {
    const r = v.result || {};
    const stereo = r.audio && r.audio.kind === "stereo";
    const roles = r.roles || { operator: null, strength: "none", reasons: [] };
    const turns = Array.isArray(r.turns) ? r.turns : [];
    let swapped = false, manualOp = null;
    const opEff = () => { const base = manualOp != null ? manualOp : roles.operator; return base == null ? null : swapped ? 1 - base : base; };
    const manual = () => swapped || manualOp != null;
    const roleOf = (t) => {
      let role = manualOp == null ? t.role : null;
      if (!role && t.speaker != null) { const b = manualOp != null ? manualOp : roles.operator; if (b != null) role = t.speaker === b ? "operator" : "customer"; }
      if (role && swapped) role = role === "operator" ? "customer" : "operator";
      return role || null;
    };
    const roleName = (role) => (role === "operator" ? "Operator" : role === "customer" ? "Müştəri" : null);
    const isUnsure = (t) => t.speaker_certain === false || (!manual() && t.role_certain === false);
    const reasonsOf = (t) => {
      const out = Array.isArray(t.why) ? t.why.slice() : [];
      if (!manual() && t.role_certain === false) out.push(`Rol qərarı ${(STRENGTH[roles.strength] || "aşağı əminlik").toLowerCase()} ilə verilib — yoxlayın.`);
      return out;
    };
    const asText = () => {
      const op = opEff();
      const head = [`Zəng analizi — ${(KIND_BADGE[(r.audio && r.audio.kind) || "mono"] || KIND_BADGE.mono)[1]}`,
        op != null ? `Operator: ${chName(op, stereo)} (${manual() ? "əl ilə təyin edilib" : STRENGTH[roles.strength] || ""})` : "Rollar təyin olunmayıb", ""];
      return head.concat(turns.map((t) => {
        const name = roleName(roleOf(t)) || (t.speaker == null ? "Naməlum" : chName(t.speaker, stereo));
        return `[${mmss(t.start)}] ${name}${isUnsure(t) ? " (?)" : ""}: ${t.text}`;
      })).join("\n");
    };

    const src = sourcePlayerSection(srcBlob, "Zəng səsi");
    const decisionHost = el("div", { class: "result-sec" });
    const turnsHost = el("div", { class: "turns" });
    const root = el("div", { class: "result" }, resultHead("Zəng analizi", r, v, copyDlButtons(asText, `zeng-${baseName(entry.name)}.txt`)));
    if (src.sec) root.append(src.sec);
    root.append(decisionHost);
    if (r.analysis) root.append(renderAnalysis(r.analysis));
    else if (r.analysis_error) root.append(el("div", { class: "result-sec" }, el("div", { class: "diar-note" }, icon("info"), el("span", { text: r.analysis_error }))));
    root.append(el("div", { class: "result-sec" }, el("h3", { text: "Danışıq" }),
      r.diarization_note ? el("div", { class: "diar-note", style: "margin-bottom:12px" }, icon("info"), el("span", { text: r.diarization_note })) : null, turnsHost));
    root.append(fullTextSection(r.text));

    function renderDecision() {
      const op = opEff();
      const cls = manual() ? "manual" : roles.strength || "none";
      const title = op != null ? `Operator: ${chName(op, stereo)}` : "Rolları avtomatik təyin etmək olmadı";
      const strength = manual() ? "Əl ilə dəyişdirilib" : STRENGTH[roles.strength] || STRENGTH.none;
      const reasons = manual() ? ["Rolları əl ilə dəyişdiniz — nəticə sizin seçiminizə görə göstərilir."] : (roles.reasons || []);
      const actions = el("div", { class: "decision-actions" });
      if (op != null) {
        const sw = el("button", { type: "button", class: "btn btn-sm btn-outline", "aria-pressed": String(swapped) }, icon("swap"), "Rolları dəyiş");
        sw.addEventListener("click", () => { swapped = !swapped; renderDecision(); renderTurns(); toast(`Operator indi: ${chName(opEff(), stereo)}`); });
        actions.append(sw);
      } else if (r.speakers >= 2) {
        const set = el("button", { type: "button", class: "btn btn-sm btn-outline" }, icon("swap"), `${chName(0, stereo)} — operator`);
        set.addEventListener("click", () => { manualOp = 0; swapped = false; renderDecision(); renderTurns(); });
        actions.append(set);
      }
      decisionHost.replaceChildren(el("div", { class: "decision " + cls },
        el("span", { class: "decision-ic" }, icon(cls === "high" ? "check" : cls === "manual" ? "swap" : "alert")),
        el("div", { class: "decision-body" },
          el("div", { class: "decision-title" }, el("span", { text: title }), el("span", { class: "strength", text: strength }),
            !manual() && (roles.strength === "medium" || roles.strength === "low") ? el("span", { class: "muted small", style: "font-weight:500", text: "— zəhmət olmasa yoxlayın" }) : null),
          reasons.length ? el("ul", {}, reasons.map((x) => el("li", { text: x }))) : null,
          actions.children.length ? actions : null)));
    }
    function renderTurns() {
      turnsHost.replaceChildren(...turns.map((t) => {
        const role = roleOf(t);
        return turnRow(t, {
          chip: roleName(role) || (t.speaker == null ? "Naməlum" : chName(t.speaker, stereo)),
          chipClass: role || (t.speaker == null ? "sx" : "s" + (t.speaker % 2)),
          src: role && t.speaker != null ? chName(t.speaker, stereo) : null,
          unsure: isUnsure(t), reasons: reasonsOf(t), player: src.player,
        });
      }));
    }
    renderDecision(); renderTurns();
    followPlayback(src.player, turnsHost);
    return root;
  }

  const STT = analysisSection({ sec: "stt", kind: "stt", inputHost: $("#stt-input"), go: $("#stt-go"), est: $("#stt-est"), resultHost: $("#stt-result"), empty: $("#stt-empty"), mini: $("#stt-hist"), allowRecord: true, renderResult: renderStt });
  const CALL = analysisSection({ sec: "call", kind: "call", inputHost: $("#call-input"), go: $("#call-go"), est: $("#call-est"), resultHost: $("#call-result"), empty: $("#call-empty"), mini: $("#call-hist"), allowRecord: false, renderResult: renderCall });

  // ================================================================ 5. live agent
  const Agent = (() => {
    const start = $("#agent-start"), stop = $("#agent-stop"), screen = $("#agent-screen"), state = $("#agent-state");
    const idle = screen.firstElementChild;
    start.addEventListener("click", () => {
      const f = el("iframe", { src: "/live/", allow: "microphone; autoplay", title: "Aysel — canlı zəng" });
      screen.replaceChildren(f);
      start.hidden = true; stop.hidden = false; stop.focus();
      busy.agent = 1; updateDots();
      if (window.innerWidth <= 1180) $("#agent-phone").scrollIntoView({ behavior: "smooth", block: "start" });
    });
    stop.addEventListener("click", () => {
      screen.replaceChildren(idle);
      start.hidden = false; stop.hidden = true; start.focus();
      busy.agent = 0; updateDots();
    });
    return {
      onStatus() {
        $("#live-max").textContent = String(limits.live_max_min);
        if (!status) return;
        const q = status.queue || {};
        let cls = "ok", text = "Onlayn — zəngə hazırdır";
        if (!status.live) { cls = "part"; text = "Hazırda əlçatan deyil — bir az sonra yoxlayın"; } else if (q.live_active && stop.hidden) { cls = "part"; text = "Hazırda başqa zəng gedir"; }
        state.replaceChildren(el("i", { class: "state-dot " + cls }), text);
      },
    };
  })();

  // ================================================================ auth: login / logout
  const loginView = $("#login"), appView = $("#app"), loginForm = $("#login-form"), pw = $("#login-pw"), loginErr = $("#login-err"), loginBtn = $("#login-btn");
  let loginFails = 0;
  function showLogin() {
    appView.hidden = true; loginView.hidden = false; setOffline(false);
    trackers.forEach((t) => t.cancel());
    players.forEach((p) => p.pause());
    setTimeout(() => pw.focus(), 30);
  }
  function onUnauthorized() { if (!loginView.hidden) return; authed = false; showLogin(); }
  function enterApp() {
    loginView.hidden = true; appView.hidden = false;
    if (restored) { location.reload(); return; } // session changed: start from a clean slate
    restored = true;
    route(false);
    savedJobs().sort((a, b) => a.t - b.t).forEach((j) => {
      if (j.kind === "tts") TTS.restore(j); else if (j.kind === "sts") STS.restore(j);
      else if (j.kind === "stt") STT.restore(j); else if (j.kind === "call") CALL.restore(j);
    });
    requestAnimationFrame(redrawAll);
  }
  $("#login-eye").addEventListener("click", () => {
    const show = pw.type === "password";
    pw.type = show ? "text" : "password";
    $("#login-eye").setAttribute("aria-label", show ? "Şifrəni gizlət" : "Şifrəni göstər");
    $("#login-eye").replaceChildren(icon(show ? "eye-off" : "eye"));
    pw.focus();
  });
  pw.addEventListener("input", () => { pw.classList.remove("invalid"); loginErr.textContent = ""; });
  loginForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const value = pw.value;
    if (!value) { loginErr.textContent = "Şifrəni yazın."; pw.focus(); return; }
    setBtnBusy(loginBtn, true, "Yoxlanılır…");
    loginErr.textContent = "";
    try {
      let lr;
      try {
        lr = await fetch("/login", { method: "POST", credentials: "same-origin", redirect: "manual", cache: "no-store",
          headers: { "Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json" }, body: "password=" + encodeURIComponent(value) });
      } catch (er) { loginErr.textContent = OFFLINE_MSG; return; }
      if (lr.status === 401 || lr.status === 429) {  // JSON answer of the backend: wrong password / 10-minute lockout
        const j = await lr.json().catch(() => null);
        loginFails++;
        loginErr.textContent = (j && j.error) || "Şifrə səhvdir.";
        pw.classList.add("invalid"); pw.select();
        return;
      }
      let r;
      try { r = await fetch("/api/status", { credentials: "same-origin", cache: "no-store" }); } catch (er) { loginErr.textContent = OFFLINE_MSG; return; }
      if (r.status === 200) {
        const s = await r.json().catch(() => null);
        pw.value = ""; loginFails = 0; authed = true;
        if (s) applyStatus(s);
        enterApp();
        scheduleStatus();
      } else if (r.status === 401) {
        loginFails++;
        loginErr.textContent = loginFails >= 3 ? "Şifrə səhvdir. Çox cəhd olarsa, giriş 10 dəqiqəlik bağlanır." : "Şifrə səhvdir.";
        pw.classList.add("invalid"); pw.select();
      } else {
        loginErr.textContent = OFFLINE_MSG;
      }
    } finally { setBtnBusy(loginBtn, false); }
  });
  async function logout() {
    trackers.forEach((t) => t.cancel());
    players.forEach((p) => p.pause());
    try { await fetch("/logout", { method: "POST", credentials: "same-origin", redirect: "manual", cache: "no-store" }); } catch (e) { /* ignore */ }
    store.del(JOBS_KEY);
    location.reload();
  }
  $$("[data-logout]").forEach((b) => b.addEventListener("click", logout));

  // ================================================================ boot
  document.addEventListener("visibilitychange", () => { if (!document.hidden && (authed || offlineNow)) { refreshStatus(); scheduleStatus(); } });
  (async function boot() {
    route(false);
    let r;
    try { r = await fetch("/api/status", { credentials: "same-origin", cache: "no-store" }); } catch (e) { r = null; }
    if (r && r.status === 401) { showLogin(); return; }
    let s = null;
    if (r) { const data = await r.json().catch(() => null); try { s = interpret(r.status, data); } catch (e) { s = null; } }
    else setOffline(true);
    if (s) { authed = true; applyStatus(s); }
    loginView.hidden = true; appView.hidden = false;
    if (s) enterApp();
    else {
      // Backend unreachable: show the shell with the offline banner; status polling will bring us in (or show login).
      route(false);
      const wait = setInterval(() => { if (authed && !restored) { clearInterval(wait); enterApp(); } }, 1000);
    }
    scheduleStatus();
  })();
})();
