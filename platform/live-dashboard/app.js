const REVIEW_ENDPOINTS = {
  dashboard: "http://127.0.0.1:8766",
  targeted: "http://127.0.0.1:8767",
};

const PREFERRED_MODEL = "Production / gold-calibrated ensemble v3";
const VIEW_META = {
  review: ["Transcript intelligence", "Zəng yoxlaması"],
  quality: ["Measured evidence", "Keyfiyyət auditi"],
  system: ["Production runtime", "Sistem pipeline"],
};

const VIEW_ALIASES = {
  calls: "review",
  transcript: "review",
  "transcript-review": "review",
  pipeline: "system",
};

const state = {
  benchmark: null,
  ensemble: null,
  calibration: null,
  goldBenchmark: null,
  sounds2Evaluation: null,
  runtime: null,
  review: {},
  selectedCallId: "call_01",
  selectedModel: PREFERRED_MODEL,
  filter: "all",
  transcriptQuery: "",
  activeSegment: -1,
  waveformCache: new Map(),
};

const $ = (id) => document.getElementById(id);
const clamp = (value, min, max) => Math.min(max, Math.max(min, value));
const pct = (value, digits = 1) => `${((Number(value) || 0) * 100).toFixed(digits)}%`;
const escapeHtml = (value) => String(value ?? "")
  .replaceAll("&", "&amp;")
  .replaceAll("<", "&lt;")
  .replaceAll(">", "&gt;")
  .replaceAll('"', "&quot;")
  .replaceAll("'", "&#039;");

function hydrateIcons() {
  if (window.lucide?.createIcons) window.lucide.createIcons({ attrs: { "stroke-width": 1.8 } });
}

function formatClock(value) {
  const seconds = Math.max(0, Number(value) || 0);
  return `${String(Math.floor(seconds / 60)).padStart(2, "0")}:${String(Math.floor(seconds % 60)).padStart(2, "0")}`;
}

function formatDuration(value) {
  const seconds = Math.max(0, Number(value) || 0);
  return seconds >= 60 ? `${Math.floor(seconds / 60)} dəq ${Math.round(seconds % 60)} san` : `${seconds.toFixed(1)} san`;
}

function showToast(message) {
  const toast = $("toast");
  toast.textContent = message;
  toast.classList.add("visible");
  window.clearTimeout(showToast.timer);
  showToast.timer = window.setTimeout(() => toast.classList.remove("visible"), 2600);
}

async function fetchJson(url, options = {}) {
  const response = await fetch(url, { cache: "no-store", ...options });
  if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
  return response.json();
}

async function connectReview(name, base) {
  const session = await fetchJson(`${base}/api/session`);
  if (!session.token) throw new Error("Sessiya tokeni qaytarılmadı");
  const query = `token=${encodeURIComponent(session.token)}`;
  const [manifest, progress] = await Promise.all([
    fetchJson(`${base}/api/tasks?${query}`),
    fetchJson(`${base}/api/progress?${query}`),
  ]);
  state.review[name] = { base, token: session.token, manifest, progress };
  return state.review[name];
}

async function loadData(showSuccess = false) {
  const service = $("serviceState");
  service.classList.remove("offline");
  service.querySelector("span").textContent = "Yenilənir";
  $("refreshButton").querySelector("svg")?.classList.add("spinning");

  const jobs = [
    ["benchmark", fetchJson("/data/benchmark.json")],
    ["ensemble", fetchJson("/data/ensemble.json")],
    ["calibration", fetchJson("/data/private-calibration.json")],
    ["goldBenchmark", fetchJson("/data/gold-benchmark.json")],
    ["sounds2Evaluation", fetchJson("/data/sounds_2_evaluation.json")],
    ["runtime", fetchJson("/api/runtime")],
    ["reviewDashboard", connectReview("dashboard", REVIEW_ENDPOINTS.dashboard)],
    ["reviewTargeted", connectReview("targeted", REVIEW_ENDPOINTS.targeted)],
  ];

  const results = await Promise.allSettled(jobs.map(([, promise]) => promise));
  let failed = 0;
  results.forEach((result, index) => {
    const [key] = jobs[index];
    if (result.status === "fulfilled" && !key.startsWith("review")) state[key] = result.value;
    if (result.status === "rejected") failed += 1;
  });

  renderAll();
  const connected = Object.keys(state.review).length;
  service.classList.toggle("offline", failed > 0);
  service.querySelector("span").textContent = failed > 0 ? `${connected}/2 servis` : "Sistem hazırdır";
  $("refreshButton").querySelector("svg")?.classList.remove("spinning");
  if (showSuccess) showToast(failed ? "Data yeniləndi, bəzi review servisləri bağlıdır" : "Bütün real məlumatlar yeniləndi");
}

function renderAll() {
  renderCallQueue();
  renderQualitySummary();
  renderQuality();
  renderGoldProgress();
  renderModelTable();
  renderPipeline();
  renderProviders();
  if (state.review.dashboard?.manifest) selectStudioCall(state.selectedCallId, false);
  hydrateIcons();
}

function benchmarkById() {
  return new Map((state.benchmark?.calls || []).map((call) => [call.id, call]));
}

function renderCallQueue() {
  const manifest = state.review.dashboard?.manifest;
  const calls = manifest?.calls || [];
  const benchmarks = benchmarkById();
  const reviewCount = state.benchmark?.summary?.selected_review_required || 0;
  const filtered = calls.filter((call) => {
    const decision = benchmarks.get(call.call_id)?.selected_quality?.decision;
    return state.filter === "all" || decision === state.filter;
  });

  $("archiveCount").textContent = `${calls.length} qeyd`;
  $("queueReviewCount").textContent = `${reviewCount} review`;
  $("studioCallList").innerHTML = filtered.length ? filtered.map((call) => {
    const benchmark = benchmarks.get(call.call_id);
    const score = Number(benchmark?.selected_quality?.score) || 0;
    const decision = benchmark?.selected_quality?.decision || "review_required";
    return `
      <button class="call-item${call.call_id === state.selectedCallId ? " active" : ""}" data-studio-call="${escapeHtml(call.call_id)}">
        <span class="call-item-icon"><i data-lucide="phone" aria-hidden="true"></i></span>
        <span class="call-item-copy"><strong>${escapeHtml(call.call_id)}</strong><span>${formatDuration(call.audio_duration_sec)} · ${Number(benchmark?.overlap_pct || 0).toFixed(1)}% overlap</span></span>
        <span class="call-score${decision === "accepted" ? " clean" : ""}"><b>${pct(score, 0)}</b><i></i></span>
      </button>`;
  }).join("") : `<div class="empty-state">Bu filtrdə zəng yoxdur.</div>`;

  document.querySelectorAll("[data-studio-call]").forEach((button) => {
    button.addEventListener("click", () => selectStudioCall(button.dataset.studioCall));
  });
  const apiState = $("reviewApiState");
  apiState.classList.toggle("offline", !manifest);
  apiState.querySelector("span").textContent = manifest ? "Review API bağlıdır" : "Review API bağlı deyil";
  hydrateIcons();
}

function selectedManifestCall() {
  return state.review.dashboard?.manifest?.calls?.find((call) => call.call_id === state.selectedCallId) || null;
}

function selectedBenchmarkCall() {
  return state.benchmark?.calls?.find((call) => call.id === state.selectedCallId) || null;
}

function selectedEnsembleCall() {
  return state.ensemble?.calls?.find((call) => call.id === state.selectedCallId) || null;
}

function getCandidateSegments(candidate) {
  if (Array.isArray(candidate)) return candidate;
  if (Array.isArray(candidate?.segments)) return candidate.segments;
  if (Array.isArray(candidate?.transcript?.segments)) return candidate.transcript.segments;
  return [];
}

function modelPriority(names) {
  const preferred = [
    PREFERRED_MODEL,
    "Consensus / adaptive 3-STT text + Scribe roles",
    "Hybrid / Gemini 3.7 text + Scribe v2 roles",
    "ElevenLabs / Scribe v2 roles t0.10",
    "strict-v05",
  ];
  return [...names].sort((a, b) => {
    const ai = preferred.indexOf(a);
    const bi = preferred.indexOf(b);
    if (ai !== -1 || bi !== -1) return (ai === -1 ? 999 : ai) - (bi === -1 ? 999 : bi);
    return a.localeCompare(b, "az");
  });
}

function selectStudioCall(callId, resetAudio = true) {
  const review = state.review.dashboard;
  if (!review?.manifest) {
    $("transcriptList").innerHTML = `<div class="empty-state">Transcript Review API 8766 portunda başladılmalıdır.</div>`;
    return;
  }

  const call = review.manifest.calls.find((item) => item.call_id === callId) || review.manifest.calls[0];
  if (!call) return;
  state.selectedCallId = call.call_id;
  const names = modelPriority(Object.keys(call.candidates || {}));
  if (!names.includes(state.selectedModel)) state.selectedModel = names[0] || "";
  const segmentTotal = getCandidateSegments(call.candidates?.[state.selectedModel]).length;

  $("modelSelect").innerHTML = names.map((name) => `<option value="${escapeHtml(name)}"${name === state.selectedModel ? " selected" : ""}>${escapeHtml(name)}</option>`).join("");
  $("studioCallTitle").textContent = call.call_id;
  $("studioCallMeta").textContent = `${formatDuration(call.audio_duration_sec)} · 8 kHz mono · ${segmentTotal} segment`;
  renderCallQueue();
  renderTranscript();
  renderInspector();
  renderTimeline();
  if (resetAudio || !$("audioElement").src) setAudioSource(call.call_id, call.audio_duration_sec);
}

function renderTranscript() {
  const call = selectedManifestCall();
  if (!call) return;
  const segments = getCandidateSegments(call.candidates?.[state.selectedModel]);
  const query = state.transcriptQuery.trim().toLocaleLowerCase("az");
  const matches = segments.map((segment, index) => ({ segment, index })).filter(({ segment }) => !query || String(segment.text || "").toLocaleLowerCase("az").includes(query));
  $("segmentCount").textContent = query ? `${matches.length}/${segments.length} segment` : `${segments.length} segment`;
  $("transcriptSearch").parentElement.classList.toggle("has-value", Boolean(query));

  if (!matches.length) {
    $("transcriptList").innerHTML = `<div class="empty-state">${query ? "Axtarışa uyğun transkript hissəsi tapılmadı." : "Bu model üçün transkript segmenti yoxdur."}</div>`;
    return;
  }

  $("transcriptList").innerHTML = matches.map(({ segment, index }) => {
    const role = String(segment.role || "unknown").toLowerCase();
    const roleLabel = role === "operator" ? "Operator" : role === "customer" ? "Müştəri" : role === "system" ? "Sistem" : role === "overlap" ? "Overlap" : "Qeyri-müəyyən";
    let text = escapeHtml(segment.text || "");
    if (query) {
      const safeQuery = query.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      text = text.replace(new RegExp(`(${safeQuery})`, "giu"), "<mark>$1</mark>");
    }
    return `
      <article class="transcript-row${index === state.activeSegment ? " active" : ""}" data-segment-index="${index}" data-start="${Number(segment.start) || 0}">
        <span class="segment-time">${formatClock(segment.start)}–${formatClock(segment.end)}</span>
        <span class="role-chip ${escapeHtml(role.replaceAll("_", "-"))}">${roleLabel}</span>
        <p class="segment-text">${text}</p>
      </article>`;
  }).join("");

  document.querySelectorAll("[data-segment-index]").forEach((row) => {
    row.addEventListener("click", () => seekAndPlay(Number(row.dataset.start)));
  });
}

function renderInspector() {
  const call = selectedBenchmarkCall();
  const ensemble = selectedEnsembleCall();
  if (!call) return;
  const score = Number(call.selected_quality?.score) || 0;
  const decision = call.selected_quality?.decision || "review_required";
  $("studioScore").textContent = pct(score, 0);
  $("studioScoreBar").style.width = `${score * 100}%`;
  $("studioDecision").classList.toggle("accepted", decision === "accepted");
  $("studioDecision").lastChild.textContent = decision === "accepted" ? "Qəbul" : "Yoxlama";

  const metrics = [
    ["Söz sayı", call.selected_quality?.metrics?.word_count || ensemble?.word_count || "--"],
    ["Rol coverage", pct(ensemble?.known_role_ratio)],
    ["Sequence match", pct(ensemble?.sequence_match_ratio)],
    ["Overlap", `${Number(call.overlap_sec || 0).toFixed(1)} san`],
  ];
  $("studioMetrics").innerHTML = metrics.map(([key, value]) => `<div><dt>${escapeHtml(key)}</dt><dd>${escapeHtml(value)}</dd></div>`).join("");

  const risks = call.uncertainty_regions || [];
  $("riskCount").textContent = risks.length;
  $("riskList").innerHTML = risks.length ? risks.slice(0, 8).map((risk) => `
    <div class="risk-item"><span>${formatClock(risk.start)}–${formatClock(risk.end)} · ${risk.low_confidence_words || 0} söz</span><button data-risk-start="${risk.start}">Dinlə</button></div>`).join("") : `<div class="risk-item"><span>Risk intervalı yoxdur</span></div>`;
  document.querySelectorAll("[data-risk-start]").forEach((button) => button.addEventListener("click", () => seekAndPlay(Number(button.dataset.riskStart))));
}

function renderProviders() {
  const providers = state.runtime?.providers || {};
  const labels = { openrouter: "OpenRouter", soniox: "Soniox", elevenlabs: "ElevenLabs" };
  $("providerList").innerHTML = Object.entries(labels).map(([key, label]) => {
    const configured = Boolean(providers[key]?.configured);
    return `<div class="provider-item${configured ? "" : " offline"}"><i></i><span>${label}</span><small>${configured ? "Hazır" : "Açar yoxdur"}</small></div>`;
  }).join("");
  $("runtimeProviders").innerHTML = Object.entries(labels).map(([key, label]) => {
    const configured = Boolean(providers[key]?.configured);
    const mode = key === "openrouter" ? "Audio adjudication və selector" : key === "soniox" ? "Word timing və STT" : "Scribe v2 və diarization";
    return `<div class="runtime-provider${configured ? "" : " offline"}"><i></i><strong>${label}</strong><span>${configured ? mode : "Konfiqurasiya edilməyib"}</span></div>`;
  }).join("");
}

function setAudioSource(callId, duration) {
  const review = state.review.dashboard;
  if (!review) return;
  const audio = $("audioElement");
  audio.pause();
  audio.src = `${review.base}/api/audio/${encodeURIComponent(callId)}?token=${encodeURIComponent(review.token)}`;
  audio.load();
  state.activeSegment = -1;
  $("currentClock").textContent = "00:00";
  $("durationClock").textContent = formatClock(duration);
  setPlayIcon(false);
  loadWaveform(callId, audio.src);
}

async function loadWaveform(callId, url) {
  if (state.waveformCache.has(callId)) {
    drawWaveform(state.waveformCache.get(callId));
    return;
  }
  try {
    const response = await fetch(url, { cache: "force-cache" });
    if (!response.ok) throw new Error("Audio oxunmadı");
    const bytes = await response.arrayBuffer();
    const Context = window.AudioContext || window.webkitAudioContext;
    const context = new Context();
    const buffer = await context.decodeAudioData(bytes.slice(0));
    const source = buffer.getChannelData(0);
    const sampleCount = 900;
    const block = Math.max(1, Math.floor(source.length / sampleCount));
    const peaks = new Float32Array(sampleCount);
    for (let i = 0; i < sampleCount; i += 1) {
      let peak = 0;
      const start = i * block;
      const end = Math.min(source.length, start + block);
      for (let j = start; j < end; j += 1) peak = Math.max(peak, Math.abs(source[j]));
      peaks[i] = peak;
    }
    await context.close();
    state.waveformCache.set(callId, peaks);
    drawWaveform(peaks);
  } catch {
    drawWaveform(null);
  }
}

function drawWaveform(peaks) {
  const canvas = $("waveformCanvas");
  const rect = canvas.getBoundingClientRect();
  if (!rect.width || !rect.height) return;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(rect.width * ratio);
  canvas.height = Math.round(rect.height * ratio);
  const context = canvas.getContext("2d");
  context.scale(ratio, ratio);
  context.clearRect(0, 0, rect.width, rect.height);
  context.strokeStyle = "#3a414c";
  context.lineWidth = 1;
  context.beginPath();
  context.moveTo(0, rect.height / 2);
  context.lineTo(rect.width, rect.height / 2);
  context.stroke();
  if (!peaks?.length) return;
  const center = rect.height / 2;
  const progress = getAudioProgress();
  const step = peaks.length / rect.width;
  for (let x = 0; x < rect.width; x += 2) {
    const peak = peaks[Math.min(peaks.length - 1, Math.floor(x * step))] || 0;
    const height = Math.max(1, peak * (rect.height - 8));
    context.fillStyle = x / rect.width <= progress ? "#5b8ff2" : "#66707d";
    context.fillRect(x, center - height / 2, 1, height);
  }
}

function getAudioProgress() {
  const audio = $("audioElement");
  return audio.duration ? clamp(audio.currentTime / audio.duration, 0, 1) : 0;
}

function renderTimeline() {
  const call = selectedManifestCall();
  const benchmark = selectedBenchmarkCall();
  if (!call) return;
  const duration = Number(call.audio_duration_sec) || 1;
  const segments = getCandidateSegments(call.candidates?.[state.selectedModel]);
  $("speechTrack").innerHTML = segments.map((segment) => {
    const left = clamp((Number(segment.start) || 0) / duration * 100, 0, 100);
    const width = clamp(((Number(segment.end) || 0) - (Number(segment.start) || 0)) / duration * 100, 0.15, 100 - left);
    return `<i style="left:${left}%;width:${width}%"></i>`;
  }).join("");
  $("riskTrack").innerHTML = (benchmark?.uncertainty_regions || []).map((region) => {
    const left = clamp((Number(region.start) || 0) / duration * 100, 0, 100);
    const width = clamp(((Number(region.end) || 0) - (Number(region.start) || 0)) / duration * 100, 0.2, 100 - left);
    return `<i style="left:${left}%;width:${width}%"></i>`;
  }).join("");
}

function seekAndPlay(seconds) {
  const audio = $("audioElement");
  audio.currentTime = clamp(seconds, 0, audio.duration || seconds);
  audio.play().catch(() => showToast("Səsi başlatmaq üçün play düyməsinə klikləyin"));
}

function setPlayIcon(playing) {
  $("playButton").innerHTML = `<i data-lucide="${playing ? "pause" : "play"}" aria-hidden="true"></i>`;
  $("playButton").setAttribute("aria-label", playing ? "Pauza" : "Səsləndir");
  $("playButton").setAttribute("title", playing ? "Pauza" : "Səsləndir");
  hydrateIcons();
}

function updatePlayback() {
  const audio = $("audioElement");
  $("currentClock").textContent = formatClock(audio.currentTime);
  $("durationClock").textContent = formatClock(audio.duration || selectedManifestCall()?.audio_duration_sec);
  const progress = getAudioProgress();
  $("playhead").style.left = `${progress * 100}%`;
  const peaks = state.waveformCache.get(state.selectedCallId);
  if (peaks) drawWaveform(peaks);

  const call = selectedManifestCall();
  const segments = call ? getCandidateSegments(call.candidates?.[state.selectedModel]) : [];
  const active = segments.findIndex((segment) => audio.currentTime >= Number(segment.start) && audio.currentTime < Number(segment.end));
  if (active !== state.activeSegment) {
    state.activeSegment = active;
    document.querySelectorAll("[data-segment-index]").forEach((row) => row.classList.toggle("active", Number(row.dataset.segmentIndex) === active));
    const activeRow = document.querySelector(`[data-segment-index="${active}"]`);
    if (activeRow && !state.transcriptQuery) activeRow.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }
}

function renderQualitySummary() {
  if (!state.calibration) return;
  const metrics = state.calibration.metrics;
  $("headlineAccuracy").textContent = pct(metrics.micro_word_accuracy);
  $("evidenceCopy").textContent = `${state.calibration.summary.clip_count} interval · ${state.calibration.summary.reference_words} insan tərəfindən yazılmış söz · sərt call-center audio`;
  const evidence = [
    ["Clear speech", pct(metrics.micro_clear_speech_word_accuracy)],
    ["Overlap", pct(metrics.mean_overlap_word_accuracy)],
    ["Speaker-attributed", pct(metrics.micro_speaker_attributed_accuracy)],
    ["Rəqəmlər", pct(metrics.micro_numeric_accuracy)],
    ["Rol median", pct(metrics.median_non_overlap_role_accuracy, 0)],
  ];
  if (state.sounds2Evaluation) {
    evidence.push(
      ["sounds_2 proxy söz", `${Number(state.sounds2Evaluation.overall_word_accuracy || 0).toFixed(2)}%`],
      ["sounds_2 proxy rol", `${Number(state.sounds2Evaluation.overall_role_accuracy || 0).toFixed(2)}%`],
    );
  }
  $("evidenceMetrics").innerHTML = evidence.map(([key, value]) => `<div><dt>${escapeHtml(key)}</dt><dd>${escapeHtml(value)}</dd></div>`).join("");
}

function renderQuality() {
  if (!state.calibration) return;
  const metrics = state.calibration.metrics;
  const rows = [
    ["Mikro söz dəqiqliyi", metrics.micro_word_accuracy],
    ["Speaker-attributed mikro", metrics.micro_speaker_attributed_accuracy],
    ["Clear speech", metrics.micro_clear_speech_word_accuracy],
    ["Non-overlap söz", metrics.micro_non_overlap_word_accuracy],
    ["Overlap söz", metrics.mean_overlap_word_accuracy],
    ["Rəqəm mikro dəqiqliyi", metrics.micro_numeric_accuracy],
    ["Non-overlap rol medianı", metrics.median_non_overlap_role_accuracy],
  ];
  $("qualityBars").innerHTML = rows.map(([label, value]) => `
    <div class="quality-row${value < 0.85 ? " warning" : ""}"><span>${escapeHtml(label)}</span><div><i style="width:${clamp(value * 100, 0, 100)}%"></i></div><strong>${pct(value)}</strong></div>`).join("");
}

function progressValue(review) {
  if (!review?.progress) return { completed: 0, total: review?.manifest?.call_count || 0 };
  const blind = Object.values(review.progress.blind_draft_counts || {}).map(Number);
  const drafts = Object.values(review.progress.draft_counts || {}).map(Number);
  return {
    completed: Math.max(0, ...blind, ...drafts),
    total: Number(review.progress.call_count || review.manifest?.call_count) || 0,
  };
}

function renderGoldProgress() {
  const targeted = progressValue(state.review.targeted);
  $("targetedProgress").textContent = state.review.targeted ? `${targeted.completed} / ${targeted.total}` : "Offline";
  $("openTargetedGold").disabled = !state.review.targeted;
  $("releaseProgressBar").style.width = "100%";
  $("releaseProgressText").textContent = "30 / 30 əsas Gold";
}

function openReview(name) {
  const review = state.review[name];
  if (!review) return showToast("Review server hazır deyil");
  window.open(`${review.base}/?token=${encodeURIComponent(review.token)}`, "_blank", "noopener,noreferrer");
}

function renderModelTable() {
  const models = state.goldBenchmark?.models || [];
  const header = `<div class="model-row header"><span>Model</span><span>Söz dəqiqliyi</span><span>WER</span><span>CER</span><span>Exact</span></div>`;
  const rows = models.map((model) => `
    <div class="model-row"><strong>${escapeHtml(model.label)}</strong><span>${pct(model.word_accuracy)}</span><span>${pct(model.micro_wer)}</span><span>${pct(model.micro_cer)}</span><span>${model.exact_match_count} / ${state.goldBenchmark.summary.clip_count}</span></div>`).join("");
  $("modelTable").innerHTML = header + rows;
}

function renderPipeline() {
  const runtime = state.runtime;
  $("pipelineDigest").textContent = runtime ? `Config ${runtime.config_digest} · yalnız ölçülmüş route aktivdir` : "Konfiqurasiya oxunmadı";
  $("routeState").innerHTML = `<i></i>${runtime?.route?.require_measured ? "Fail-closed" : "Yoxlanmayıb"}`;
  const steps = [
    ["Audio intake", "8 kHz mono PCM və audio health", "Deterministik"],
    ["Parallel STT", "Gemini, Soniox, Scribe və GPT", "Provider route"],
    ["Word consensus", "Confidence ROVER söz birləşməsi", "Ölçülmüş"],
    ["Guarded selector", "Yalnız kalibrə edilmiş seçim", "Fail-closed"],
    ["Role fusion", "PBX, voiceprint, timing və context", "Identity guard"],
    ["Quality gate", "Risk intervalı və insan Gold auditi", "Human loop"],
  ];
  $("pipelineFlow").innerHTML = steps.map(([title, copy, status], index) => `
    <li class="pipeline-step"><span class="step-number">${index + 1}</span><h3>${title}</h3><p>${copy}</p><small>${status}</small></li>`).join("");
}

function normalizeView(view) {
  const mapped = VIEW_ALIASES[view] || view;
  return VIEW_META[mapped] ? mapped : "review";
}

function setView(requestedView) {
  const view = normalizeView(requestedView);
  document.querySelectorAll("[data-view-panel]").forEach((panel) => panel.classList.toggle("active", panel.dataset.viewPanel === view));
  document.querySelectorAll(".nav-button").forEach((button) => button.classList.toggle("active", button.dataset.view === view));
  $("viewEyebrow").textContent = VIEW_META[view][0];
  $("viewTitle").textContent = VIEW_META[view][1];
  $("searchJump").style.display = view === "review" ? "flex" : "none";
  window.location.hash = view;
  if (view === "review") window.setTimeout(() => drawWaveform(state.waveformCache.get(state.selectedCallId)), 60);
}

function focusTranscriptSearch() {
  setView("review");
  window.setTimeout(() => $("transcriptSearch").focus(), 40);
}

function bindEvents() {
  document.querySelectorAll("[data-view]").forEach((button) => button.addEventListener("click", () => {
    setView(button.dataset.view);
    $("mainContent").focus({ preventScroll: true });
  }));
  document.querySelectorAll("[data-filter]").forEach((button) => button.addEventListener("click", () => {
    state.filter = button.dataset.filter;
    document.querySelectorAll("[data-filter]").forEach((item) => item.classList.toggle("active", item === button));
    renderCallQueue();
  }));
  $("refreshButton").addEventListener("click", () => loadData(true));
  $("searchJump").addEventListener("click", focusTranscriptSearch);
  $("clearSearch").addEventListener("click", () => {
    state.transcriptQuery = "";
    $("transcriptSearch").value = "";
    renderTranscript();
    $("transcriptSearch").focus();
  });
  $("modelSelect").addEventListener("change", (event) => {
    state.selectedModel = event.target.value;
    state.activeSegment = -1;
    renderTranscript();
    renderTimeline();
    const call = selectedManifestCall();
    const count = call ? getCandidateSegments(call.candidates?.[state.selectedModel]).length : 0;
    if (call) $("studioCallMeta").textContent = `${formatDuration(call.audio_duration_sec)} · 8 kHz mono · ${count} segment`;
    updatePlayback();
  });
  $("transcriptSearch").addEventListener("input", (event) => {
    state.transcriptQuery = event.target.value;
    renderTranscript();
  });
  $("playButton").addEventListener("click", () => {
    const audio = $("audioElement");
    if (audio.paused) audio.play().catch(() => showToast("Audio başlatmaq mümkün olmadı"));
    else audio.pause();
  });
  $("skipBack").addEventListener("click", () => { $("audioElement").currentTime = Math.max(0, $("audioElement").currentTime - 5); });
  $("skipForward").addEventListener("click", () => { $("audioElement").currentTime = Math.min($("audioElement").duration || Infinity, $("audioElement").currentTime + 5); });
  $("speedSelect").addEventListener("change", (event) => { $("audioElement").playbackRate = Number(event.target.value); });
  $("volumeInput").addEventListener("input", (event) => { $("audioElement").volume = Number(event.target.value); });
  $("audioElement").addEventListener("timeupdate", updatePlayback);
  $("audioElement").addEventListener("play", () => setPlayIcon(true));
  $("audioElement").addEventListener("pause", () => setPlayIcon(false));
  $("audioElement").addEventListener("ended", () => setPlayIcon(false));
  $("audioElement").addEventListener("loadedmetadata", updatePlayback);
  $("waveformCanvas").parentElement.addEventListener("click", (event) => {
    const rect = event.currentTarget.getBoundingClientRect();
    const audio = $("audioElement");
    if (audio.duration) audio.currentTime = clamp((event.clientX - rect.left) / rect.width, 0, 1) * audio.duration;
  });
  $("openTargetedGold").addEventListener("click", () => openReview("targeted"));
  document.addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
      event.preventDefault();
      focusTranscriptSearch();
    }
  });
  window.addEventListener("resize", () => drawWaveform(state.waveformCache.get(state.selectedCallId)));
  window.addEventListener("hashchange", () => setView(window.location.hash.slice(1)));
}

hydrateIcons();
bindEvents();
setView(window.location.hash.slice(1));
loadData();
