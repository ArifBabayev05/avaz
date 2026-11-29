"use client";

import {
  ArrowRight,
  ChartBar,
  CheckCircle,
  FileAudio,
  FlowArrow,
  Gauge,
  ListBullets,
  MagnifyingGlass,
  Play,
  ShieldCheck,
  SlidersHorizontal,
  SpinnerGap,
  UploadSimple,
  Warning,
  Waveform,
  X,
} from "@phosphor-icons/react";
import { useEffect, useMemo, useRef, useState } from "react";

import { TranscriptStudio } from "./TranscriptStudio";

type View = "calls" | "quality" | "pipeline";
type UploadState = "idle" | "uploading" | "processing" | "success" | "error";
type AnalysisStatus = "ready" | "processing" | "failed";
type QualityBasis = "owner_gold" | "model_reference" | "runtime_evidence";
type TranscriptRole = "operator" | "customer" | "system" | "unknown" | "speaker_0" | "speaker_1";

export type Call = {
  id: string;
  display_name?: string;
  analysis_status?: AnalysisStatus;
  analysis_error?: string;
  duration_sec: number;
  speech_duration_sec: number;
  sample_rate_hz: number;
  channels: number;
  overlap_sec: number;
  overlap_pct: number;
  selected_quality: {
    score: number;
    score_basis?: QualityBasis | string;
    decision: "accepted" | "review_required" | "retry_required";
    critical: string[];
    warnings: string[];
    metrics?: {
      mean_word_probability: number | null;
      low_confidence_word_ratio: number;
      word_count: number;
    };
  };
  uncertainty_regions: Array<{ start: number; end: number; duration_sec: number }>;
  selected_pass?: string;
  selected_model?: string;
  production_run?: {
    pipeline_version?: string;
    job_id?: string;
  };
  operator_name?: string;
  audio_url?: string;
  transcript_segments?: Array<{
    start: number;
    end: number;
    role: TranscriptRole;
    text: string;
    words?: Array<{
      start: number;
      end: number;
      text: string;
      probability?: number | null;
    }>;
  }>;
};

type ProxyEvaluation = {
  per_call?: Array<{ id: string; word_acc: number }>;
};

type GoldEvaluation = {
  matched_calls?: Array<{ id: string; word_accuracy: number }>;
};

type JsonRecord = Record<string, unknown>;
type StoredCall = { call: Call; audio: Blob; updated_at: string };

const LOCAL_AUDIO_DB = "azcall-local-audio";
const LOCAL_AUDIO_STORE = "analyzed-calls";
// Version 2 starts the production-results rollout with an empty local list so
// stale browser-only analyses cannot shadow the freshly rebuilt 8 kHz corpus.
const LOCAL_AUDIO_DB_VERSION = 2;
const HIGH_CONFIDENCE_THRESHOLD = 0.72;

export type ModernCallDashboardProps = {
  benchmark: { calls: Call[]; summary?: Record<string, number> };
  sounds2Benchmark?: { calls?: Call[]; summary?: Record<string, number> };
  sounds2Evaluation?: ProxyEvaluation;
  ensemble?: unknown;
  goldBenchmark?: unknown;
  privateCalibration?: unknown;
  sounds2GoldEvaluation?: GoldEvaluation;
  goldModelLeaderboard?: unknown;
};

const decisionLabel = {
  accepted: "Tamamlandı",
  review_required: "Əlavə diqqət",
  retry_required: "Yenidən işlənir",
} as const;

const analysisLabel = {
  processing: "Analiz olunur",
  failed: "Xəta baş verdi",
} as const;

function clampScore(value: number) {
  return Math.max(0, Math.min(1, value));
}

function confidenceBand(call: Call) {
  return call.selected_quality.score >= HIGH_CONFIDENCE_THRESHOLD
    ? "Yüksək əminlik"
    : "Orta əminlik";
}

function confidenceBandClass(call: Call) {
  return call.selected_quality.score >= HIGH_CONFIDENCE_THRESHOLD ? "high" : "medium";
}

function numeric(value: unknown, fallback = 0) {
  return typeof value === "number" && Number.isFinite(value) ? value : fallback;
}

function asRecord(value: unknown): JsonRecord {
  return value !== null && typeof value === "object" && !Array.isArray(value)
    ? value as JsonRecord
    : {};
}

function openLocalAudioDatabase(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(LOCAL_AUDIO_DB, LOCAL_AUDIO_DB_VERSION);
    request.onupgradeneeded = (event) => {
      if (!request.result.objectStoreNames.contains(LOCAL_AUDIO_STORE)) {
        request.result.createObjectStore(LOCAL_AUDIO_STORE, { keyPath: "call.id" });
      } else if (event.oldVersion < LOCAL_AUDIO_DB_VERSION) {
        request.transaction?.objectStore(LOCAL_AUDIO_STORE).clear();
      }
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

async function saveLocalCall(call: Call, audio: Blob) {
  const database = await openLocalAudioDatabase();
  const serializableCall = { ...call, audio_url: undefined };
  await new Promise<void>((resolve, reject) => {
    const transaction = database.transaction(LOCAL_AUDIO_STORE, "readwrite");
    transaction.objectStore(LOCAL_AUDIO_STORE).put({
      call: serializableCall,
      audio,
      updated_at: new Date().toISOString(),
    } satisfies StoredCall);
    transaction.oncomplete = () => resolve();
    transaction.onerror = () => reject(transaction.error);
  });
  database.close();
}

async function updateLocalCall(call: Call) {
  const database = await openLocalAudioDatabase();
  const existing = await new Promise<StoredCall | undefined>((resolve, reject) => {
    const request = database.transaction(LOCAL_AUDIO_STORE).objectStore(LOCAL_AUDIO_STORE).get(call.id);
    request.onsuccess = () => resolve(request.result as StoredCall | undefined);
    request.onerror = () => reject(request.error);
  });
  database.close();
  if (existing) await saveLocalCall(call, existing.audio);
}

async function loadLocalCalls(): Promise<StoredCall[]> {
  const database = await openLocalAudioDatabase();
  const stored = await new Promise<StoredCall[]>((resolve, reject) => {
    const request = database.transaction(LOCAL_AUDIO_STORE).objectStore(LOCAL_AUDIO_STORE).getAll();
    request.onsuccess = () => resolve(request.result as StoredCall[]);
    request.onerror = () => reject(request.error);
  });
  database.close();
  return stored.sort((left, right) => right.updated_at.localeCompare(left.updated_at));
}

function callTitle(call: Call) {
  return (call.display_name ?? call.id)
    .replace(/\.[^.]+$/u, "")
    .replaceAll("_", " ")
    .toUpperCase();
}

function qualityBasisLabel(call: Call) {
  if (call.selected_quality.score_basis === "owner_gold") return "Gold mətnlə ölçülüb";
  if (call.selected_quality.score_basis === "model_reference") return "Mətn uyğunluğu ilə hesablanıb";
  return "Gold dəqiqliyi deyil — bu səs üçün sistemin əminlik hesabıdır";
}

function callStatusClass(call: Call) {
  return call.analysis_status === "processing" || call.analysis_status === "failed"
    ? call.analysis_status
    : call.selected_quality.decision;
}

function callStatusLabel(call: Call) {
  return call.analysis_status === "processing" || call.analysis_status === "failed"
    ? analysisLabel[call.analysis_status]
    : decisionLabel[call.selected_quality.decision];
}

function uniqueCodes(values: unknown[]) {
  return [...new Set(values.filter((value): value is string => typeof value === "string" && Boolean(value)))];
}

function resultCall(result: JsonRecord, previous: Call): Call {
  const audio = asRecord(result.audio);
  const diarization = asRecord(result.diarization);
  const transcript = asRecord(result.transcript);
  const quality = asRecord(result.quality);
  const ensemble = asRecord(result.ensemble);
  const attempts = Array.isArray(result.attempts)
    ? result.attempts.map(asRecord).filter((attempt) => Object.keys(attempt).length)
    : [];
  const localPass = ensemble.local_selected_pass;
  const selectedAttempt = attempts.find((attempt) => attempt.name === localPass)
    ?? attempts.find((attempt) => typeof attempt.quality_score === "number")
    ?? {};
  const directMetrics = asRecord(quality.metrics);
  const metrics = Object.keys(directMetrics).length ? directMetrics : asRecord(selectedAttempt.metrics);
  const directScore = typeof quality.score === "number" ? quality.score : undefined;
  const attemptScore = typeof selectedAttempt.quality_score === "number"
    ? selectedAttempt.quality_score
    : undefined;
  const meanProbability = numeric(metrics.mean_word_probability, 0.55);
  const lowConfidence = numeric(metrics.low_confidence_word_ratio, 0.25);
  const evidenceFallback = 0.7 * meanProbability + 0.3 * (1 - lowConfidence);
  const findings = Array.isArray(quality.findings) ? quality.findings.map(asRecord) : [];
  const critical = uniqueCodes([
    ...findings.filter((finding) => finding.severity === "critical").map((finding) => finding.code),
    ...(Array.isArray(selectedAttempt.critical_codes) ? selectedAttempt.critical_codes : []),
  ]);
  const warnings = uniqueCodes([
    ...findings.filter((finding) => finding.severity === "warning").map((finding) => finding.code),
    ...(Array.isArray(selectedAttempt.warning_codes) ? selectedAttempt.warning_codes : []),
  ]);
  const rawSegments = Array.isArray(transcript.dialogue_turns) && transcript.dialogue_turns.length
    ? transcript.dialogue_turns
    : Array.isArray(transcript.segments) ? transcript.segments : [];
  const transcriptSegments = rawSegments
    .map(asRecord)
    .filter((segment) => typeof segment.text === "string")
    .map((segment) => {
      const words = Array.isArray(segment.words)
        ? segment.words
          .map(asRecord)
          .filter((word) => typeof word.text === "string" && typeof word.start === "number")
          .map((word) => ({
            start: numeric(word.start),
            end: numeric(word.end, numeric(word.start)),
            text: (word.text as string).trim(),
            probability: typeof word.probability === "number" ? word.probability : null,
          }))
          .filter((word) => Boolean(word.text))
        : [];
      return {
        start: numeric(segment.start),
        end: numeric(segment.end, numeric(segment.start)),
        role: (typeof segment.role === "string" && ["operator", "customer", "system", "unknown", "speaker_0", "speaker_1"].includes(segment.role)
          ? segment.role
          : "unknown") as TranscriptRole,
        text: (segment.text as string).trim(),
        words,
      };
    });
  const durationSec = numeric(audio.duration_sec, previous.duration_sec);
  const overlapSec = numeric(diarization.overlap_duration_sec, previous.overlap_sec);
  const speakerDurations = diarization.speaker_durations_sec && typeof diarization.speaker_durations_sec === "object"
    ? Object.values(diarization.speaker_durations_sec).reduce<number>((sum, value) => sum + numeric(value), 0)
    : 0;

  return {
    ...previous,
    analysis_status: "ready",
    analysis_error: undefined,
    duration_sec: durationSec,
    speech_duration_sec: numeric(transcript.speech_duration_sec, speakerDurations || numeric(audio.vad_speech_sec, durationSec)),
    sample_rate_hz: numeric(audio.sample_rate_hz, previous.sample_rate_hz || 8000),
    channels: numeric(audio.channels, previous.channels || 1),
    overlap_sec: overlapSec,
    overlap_pct: durationSec ? (overlapSec / durationSec) * 100 : 0,
    selected_quality: {
      score: clampScore(directScore ?? attemptScore ?? evidenceFallback),
      score_basis: "runtime_evidence",
      decision: quality.decision === "accepted" || quality.decision === "retry_required"
        ? quality.decision
        : "review_required",
      critical,
      warnings,
      metrics: {
        mean_word_probability: typeof metrics.mean_word_probability === "number" ? metrics.mean_word_probability : null,
        low_confidence_word_ratio: numeric(metrics.low_confidence_word_ratio),
        word_count: numeric(metrics.word_count),
      },
    },
    uncertainty_regions: Array.isArray(metrics.uncertainty_regions) ? metrics.uncertainty_regions : [],
    selected_pass: typeof result.selected_pass === "string" ? result.selected_pass : previous.selected_pass,
    selected_model: typeof transcript.model === "string"
      ? transcript.model
      : typeof result.selected_pass === "string" ? result.selected_pass : previous.selected_model,
    production_run: {
      ...previous.production_run,
      pipeline_version: typeof result.pipeline_version === "string"
        ? result.pipeline_version
        : previous.production_run?.pipeline_version,
    },
    transcript_segments: transcriptSegments,
  } as Call;
}

function duration(value: number) {
  const minutes = Math.floor(value / 60);
  const seconds = Math.round(value % 60);
  return `${minutes}:${seconds.toString().padStart(2, "0")}`;
}

function humanFinding(value: string) {
  const labels: Record<string, string> = {
    ENSEMBLE_REQUIRES_HUMAN_GOLD: "Nəticə əlavə diqqət tələb edir",
    ENSEMBLE_PROVIDER_DEGRADED: "Səs provayderlərindən biri zəif cavab verib",
    LOW_WORD_CONFIDENCE: "Bəzi sözlərdə əminlik aşağıdır",
    HIGH_SPEAKER_OVERLAP: "Danışanlar eyni anda danışıb",
    ROLE_ATTRIBUTION_UNCERTAIN: "Danışan bölgüsü yoxlanmalıdır",
    SPEAKER_DIARIZATION_FAILED: "Danışanların ayrılması tamamlanmayıb",
    REPETITION_HALLUCINATION: "Təkrar mətn ehtimalı aşkarlanıb",
  };
  return labels[value] ?? value.toLowerCase().replaceAll("_", " ");
}

export function ModernCallDashboard({
  benchmark,
  sounds2Benchmark,
}: ModernCallDashboardProps) {
  const initialCalls = useMemo(() => {
    const source = sounds2Benchmark?.calls?.length ? sounds2Benchmark.calls : benchmark.calls;
    return source.map((call) => ({
      ...call,
      analysis_status: "ready" as const,
      selected_quality: {
        ...call.selected_quality,
        score: clampScore(call.selected_quality.score),
        score_basis: call.selected_quality.score_basis ?? "runtime_evidence",
      },
    }));
  }, [benchmark.calls, sounds2Benchmark?.calls]);
  const [calls, setCalls] = useState<Call[]>(initialCalls);
  const [publishedProgress, setPublishedProgress] = useState(() => ({
    complete: numeric(sounds2Benchmark?.summary?.call_count, initialCalls.length),
    total: numeric(sounds2Benchmark?.summary?.total_calls, initialCalls.length),
  }));
  const [view, setView] = useState<View>("calls");
  const [selectedId, setSelectedId] = useState(calls[0]?.id ?? "");
  const [studioCallId, setStudioCallId] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const [statusFilter, setStatusFilter] = useState<"all" | "accepted" | "review_required">("all");
  const [uploadOpen, setUploadOpen] = useState(false);
  const [uploadState, setUploadState] = useState<UploadState>("idle");
  const [uploadMessage, setUploadMessage] = useState("");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [operatorName, setOperatorName] = useState("");
  const pollTimers = useRef(new Map<string, number>());
  const objectUrls = useRef(new Set<string>());
  const callsRef = useRef(calls);
  const storageHydrated = useRef(false);
  const publishedCallIds = useRef(new Set(initialCalls.map((call) => call.id)));

  useEffect(() => {
    callsRef.current = calls;
  }, [calls]);

  useEffect(() => () => {
    for (const timer of pollTimers.current.values()) window.clearTimeout(timer);
    for (const url of objectUrls.current) URL.revokeObjectURL(url);
  }, []);

  useEffect(() => {
    let cancelled = false;
    let refreshTimer: number | undefined;

    async function refreshPublishedCalls() {
      try {
        const response = await fetch(`/data/sounds_2_benchmark.json?refresh=${Date.now()}`, {
          cache: "no-store",
        });
        if (!response.ok) throw new Error("Published analyses are unavailable");
        const payload = await response.json() as {
          calls?: Call[];
          summary?: { call_count?: number; total_calls?: number };
        };
        if (cancelled || !Array.isArray(payload.calls) || !payload.calls.length) return;
        setPublishedProgress({
          complete: numeric(payload.summary?.call_count, payload.calls.length),
          total: numeric(payload.summary?.total_calls, payload.calls.length),
        });
        const published = payload.calls.map((call) => ({
          ...call,
          analysis_status: "ready" as const,
          selected_quality: {
            ...call.selected_quality,
            score: clampScore(call.selected_quality.score),
            score_basis: call.selected_quality.score_basis ?? "runtime_evidence",
          },
        }));
        const previousPublishedIds = publishedCallIds.current;
        setCalls((current) => {
          const local = current.filter((call) => !previousPublishedIds.has(call.id));
          return [...local, ...published];
        });
        publishedCallIds.current = new Set(published.map((call) => call.id));
        if (numeric(payload.summary?.call_count) < numeric(payload.summary?.total_calls, 18)) {
          refreshTimer = window.setTimeout(() => void refreshPublishedCalls(), 5000);
        }
      } catch {
        if (!cancelled) refreshTimer = window.setTimeout(() => void refreshPublishedCalls(), 5000);
      }
    }

    void refreshPublishedCalls();
    return () => {
      cancelled = true;
      if (refreshTimer !== undefined) window.clearTimeout(refreshTimer);
    };
  }, []);

  useEffect(() => {
    if (storageHydrated.current || typeof indexedDB === "undefined") return;
    storageHydrated.current = true;
    void loadLocalCalls().then((storedCalls) => {
      const restored = storedCalls.map(({ call, audio }) => {
        const audioUrl = URL.createObjectURL(audio);
        objectUrls.current.add(audioUrl);
        return { ...call, audio_url: audioUrl };
      });
      setCalls((current) => {
        const restoredIds = new Set(restored.map((call) => call.id));
        return [...restored, ...current.filter((call) => !restoredIds.has(call.id))];
      });
      callsRef.current = [
        ...restored,
        ...callsRef.current.filter((call) => !restored.some((saved) => saved.id === call.id)),
      ];
      for (const call of restored) {
        if (call.analysis_status === "processing") void pollJob(call.id);
      }
    }).catch(() => {
      // Local persistence is optional; the analysis flow still works without it.
    });
    // Restored jobs are resumed once; pollJob handles its own recursive scheduling.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const selected = calls.find((call) => call.id === selectedId) ?? calls[0];
  const filtered = useMemo(() => {
    const needle = query.trim().toLocaleLowerCase("az");
    return calls.filter((call) => {
      const matchesStatus = statusFilter === "all" || call.selected_quality.decision === statusFilter;
      const matchesText = !needle || `${call.id} ${call.display_name ?? ""} ${call.operator_name ?? ""}`.toLocaleLowerCase("az").includes(needle);
      return matchesStatus && matchesText;
    });
  }, [calls, query, statusFilter]);

  const readyCalls = calls.filter((call) => call.analysis_status !== "processing" && call.analysis_status !== "failed");
  const processingCount = calls.filter((call) => call.analysis_status === "processing").length;
  const acceptedCount = readyCalls.filter((call) => call.selected_quality.decision === "accepted").length;
  const reviewCount = readyCalls.filter((call) => call.selected_quality.decision === "review_required").length;
  const highConfidenceCount = readyCalls.filter(
    (call) => call.selected_quality.score >= HIGH_CONFIDENCE_THRESHOLD,
  ).length;
  const mediumConfidenceCount = readyCalls.length - highConfidenceCount;

  function chooseCall(callId: string, openStudio = false) {
    setSelectedId(callId);
    const call = calls.find((candidate) => candidate.id === callId);
    if (openStudio && call?.analysis_status !== "processing" && call?.analysis_status !== "failed") setStudioCallId(callId);
  }

  async function pollJob(jobId: string) {
    try {
      const response = await fetch(`/api/analyze?job=${encodeURIComponent(jobId)}`, { cache: "no-store" });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.detail || "Analiz statusu alınmadı");
      if (payload.status === "succeeded") {
        pollTimers.current.delete(jobId);
        const previous = callsRef.current.find((call) => call.id === jobId);
        if (previous) {
          const completed = resultCall(asRecord(payload.result), previous);
          setCalls((current) => current.map((call) => call.id === jobId ? completed : call));
          callsRef.current = callsRef.current.map((call) => call.id === jobId ? completed : call);
          void updateLocalCall(completed);
        }
        setUploadState("success");
        setUploadMessage("Analiz tamamlandı — fərdi keyfiyyət göstəricisi hazırdır.");
        return;
      }
      if (payload.status === "failed") {
        throw new Error(payload.error_code || "Səs analizi tamamlanmadı");
      }
      setUploadState("processing");
      setUploadMessage("Səs analiz olunur…");
      const timer = window.setTimeout(() => void pollJob(jobId), 1800);
      pollTimers.current.set(jobId, timer);
    } catch (error) {
      pollTimers.current.delete(jobId);
      const message = error instanceof Error ? error.message : "Analiz zamanı xəta baş verdi";
      setCalls((current) => current.map((call) => call.id === jobId ? {
        ...call,
        analysis_status: "failed",
        analysis_error: message,
        selected_quality: {
          ...call.selected_quality,
          decision: "retry_required",
          critical: uniqueCodes([...call.selected_quality.critical, "PROCESSING_FAILED"]),
        },
      } : call));
      const previous = callsRef.current.find((call) => call.id === jobId);
      if (previous) {
        const failed: Call = {
          ...previous,
          analysis_status: "failed",
          analysis_error: message,
          selected_quality: {
            ...previous.selected_quality,
            decision: "retry_required",
            critical: uniqueCodes([...previous.selected_quality.critical, "PROCESSING_FAILED"]),
          },
        };
        callsRef.current = callsRef.current.map((call) => call.id === jobId ? failed : call);
        void updateLocalCall(failed);
      }
      setUploadState("error");
      setUploadMessage(message);
    }
  }

  async function submitAudio() {
    if (!selectedFile) {
      setUploadState("error");
      setUploadMessage("Əvvəlcə səs faylı seçin.");
      return;
    }
    const file = selectedFile;
    const submittedOperator = operatorName.trim();
    setUploadState("uploading");
    setUploadMessage("Səs təhlükəsiz şəkildə yüklənir…");
    const form = new FormData();
    form.append("audio", file);
    if (submittedOperator) form.append("operator_name", submittedOperator);
    try {
      const response = await fetch("/api/analyze", { method: "POST", body: form });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.detail || "Səs yüklənmədi");
      const audioUrl = URL.createObjectURL(file);
      objectUrls.current.add(audioUrl);
      const processingCall: Call = {
        id: payload.id,
        display_name: file.name,
        analysis_status: "processing",
        duration_sec: 0,
        speech_duration_sec: 0,
        sample_rate_hz: 8000,
        channels: 1,
        overlap_sec: 0,
        overlap_pct: 0,
        selected_pass: "processing",
        selected_model: "AzCall pipeline",
        selected_quality: {
          score: 0,
          score_basis: "runtime_evidence",
          decision: "retry_required",
          critical: [],
          warnings: [],
          metrics: {
            mean_word_probability: null,
            low_confidence_word_ratio: 0,
            word_count: 0,
          },
        },
        uncertainty_regions: [],
        operator_name: submittedOperator || "Operator",
        audio_url: audioUrl,
        transcript_segments: [],
      };
      setCalls((current) => [processingCall, ...current.filter((call) => call.id !== payload.id)]);
      callsRef.current = [processingCall, ...callsRef.current.filter((call) => call.id !== payload.id)];
      void saveLocalCall(processingCall, file);
      setSelectedId(payload.id);
      setView("calls");
      setUploadState("processing");
      setUploadMessage("Səs analiz olunur…");
      setUploadOpen(false);
      setSelectedFile(null);
      setOperatorName("");
      void pollJob(payload.id);
    } catch (error) {
      setUploadState("error");
      setUploadMessage(error instanceof Error ? error.message : "Səs yüklənmədi");
    }
  }

  if (!selected) return null;

  return (
    <main className="modern-shell">
      <header className="modern-header">
        <button className="modern-brand" type="button" onClick={() => setView("calls")} aria-label="AzCall ana səhifə">
          <span className="modern-brand-icon"><Waveform size={20} weight="duotone" /></span>
          <strong>AzCall</strong>
        </button>
        <nav className="modern-nav" aria-label="Əsas naviqasiya">
          <button className={view === "calls" ? "active" : ""} type="button" onClick={() => setView("calls")}><ListBullets size={17} /> Zənglər</button>
          <button className={view === "quality" ? "active" : ""} type="button" onClick={() => setView("quality")}><ChartBar size={17} /> Analiz</button>
          <button className={view === "pipeline" ? "active" : ""} type="button" onClick={() => setView("pipeline")}><FlowArrow size={17} /> Pipeline</button>
        </nav>
        <label className="modern-global-search">
          <MagnifyingGlass size={16} />
          <input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Zəng və ya operator axtar…" />
        </label>
        <button className="modern-upload-button" type="button" onClick={() => setUploadOpen(true)}><UploadSimple size={17} /> Yeni səs</button>
      </header>

      {view === "calls" ? (
        <div className="modern-page modern-calls-page">
          <section className="modern-page-heading">
            <div>
              <p className="modern-kicker">Səs keyfiyyəti</p>
              <h1>Zənglər</h1>
            </div>
            <div className="modern-view-summary">
              {processingCount ? <span className="processing"><SpinnerGap className="spin" /> {processingCount} səs analiz olunur</span> : publishedProgress.complete < publishedProgress.total ? <span className="processing"><SpinnerGap className="spin" /> {publishedProgress.complete}/{publishedProgress.total} yeni analiz hazırdır</span> : <span><i className="online" /> {readyCalls.length} səs hazırdır</span>}
            </div>
          </section>

          <div className="modern-call-layout">
            <section className="modern-call-list-panel">
              <div className="modern-list-toolbar">
                <label><MagnifyingGlass size={15} /><input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Zənglərdə axtar" /></label>
                <button type="button" aria-label="Filtrlər"><SlidersHorizontal size={16} /></button>
              </div>
              <div className="modern-segments" aria-label="Status filtri">
                <button className={statusFilter === "all" ? "active" : ""} onClick={() => setStatusFilter("all")}>Hamısı <span>{calls.length}</span></button>
                <button className={statusFilter === "review_required" ? "active" : ""} onClick={() => setStatusFilter("review_required")}>Yoxlama <span>{reviewCount}</span></button>
                <button className={statusFilter === "accepted" ? "active" : ""} onClick={() => setStatusFilter("accepted")}>Hazır <span>{acceptedCount}</span></button>
              </div>
              <div className="modern-call-list">
                {filtered.map((call) => (
                  <button key={call.id} type="button" className={call.id === selected.id ? "selected" : ""} onClick={() => chooseCall(call.id)} onDoubleClick={() => chooseCall(call.id, true)}>
                    <span className="modern-file-icon"><FileAudio size={17} /></span>
                    <span className="modern-call-copy">
                      <strong>{callTitle(call)}</strong>
                      <small>{call.operator_name ?? "Operator"} · {call.duration_sec ? duration(call.duration_sec) : "hazırlanır"}</small>
                    </span>
                    <span className="modern-call-result">
                      {call.analysis_status === "processing" ? <SpinnerGap className="spin" size={15} /> : call.analysis_status === "failed" ? <Warning size={15} /> : <strong className={`modern-confidence-band ${confidenceBandClass(call)}`}>{confidenceBand(call)}</strong>}
                      <span className={`modern-status ${callStatusClass(call)}`}>{callStatusLabel(call)}</span>
                    </span>
                  </button>
                ))}
                {!filtered.length ? <div className="modern-empty">Uyğun zəng tapılmadı.</div> : null}
              </div>
            </section>

            <section className="modern-call-preview">
              <div className="modern-preview-heading">
                <div>
                  <p className="modern-kicker">Seçilmiş zəng</p>
                  <h2>{callTitle(selected)}</h2>
                  <p>{selected.operator_name ?? "Operator"} · {selected.duration_sec ? duration(selected.duration_sec) : "müddət hesablanır"} · {selected.channels === 1 ? "mono" : `${selected.channels} kanal`} {selected.sample_rate_hz / 1000} kHz{selected.production_run?.pipeline_version ? ` · Sistem ${selected.production_run.pipeline_version.split("+")[0]}` : ""}</p>
                </div>
                <span className={`modern-status ${callStatusClass(selected)}`}>{callStatusLabel(selected)}</span>
              </div>

              {selected.analysis_status === "processing" ? (
                <div className="modern-audio-hero modern-processing-hero">
                  <span className="modern-play"><SpinnerGap className="spin" size={22} /></span>
                  <span className="modern-audio-copy"><strong>Səs analiz olunur</strong><small>Diarization, transkripsiya və fərdi keyfiyyət hesabı işləyir</small></span>
                  <span className="modern-analysis-steps"><i /><i /><i /></span>
                  <span className="modern-live-label">CANLI</span>
                </div>
              ) : selected.analysis_status === "failed" ? (
                <div className="modern-audio-hero modern-processing-hero failed">
                  <span className="modern-play"><Warning size={22} /></span>
                  <span className="modern-audio-copy"><strong>Analiz tamamlanmadı</strong><small>{selected.analysis_error ?? "Faylı yenidən göndərin"}</small></span>
                </div>
              ) : (
                <button className="modern-audio-hero" type="button" onClick={() => setStudioCallId(selected.id)}>
                  <span className="modern-play"><Play size={21} fill="currentColor" /></span>
                  <span className="modern-audio-copy"><strong>Səsi dinlə və transkripti yoxla</strong><small>Mətnə klikləyərək həmin saniyədən dinləyin</small></span>
                  <span className="modern-mini-wave" aria-hidden="true"><Waveform size={42} weight="duotone" /></span>
                  <ArrowRight size={20} />
                </button>
              )}

              <div className="modern-preview-grid">
                <div className="modern-quality-block">
                  <span>Sistemin əminliyi</span>
                  <strong className={selected.analysis_status === "ready" ? `modern-confidence-band ${confidenceBandClass(selected)}` : undefined}>{selected.analysis_status === "processing" ? "—" : confidenceBand(selected)}</strong>
                  {selected.analysis_status === "ready" ? <small>{qualityBasisLabel(selected)}</small> : null}
                </div>
                <dl className="modern-inline-metrics">
                  <div><dt>Danışıq</dt><dd>{duration(selected.speech_duration_sec)}</dd></div>
                  <div><dt>Overlap</dt><dd>{selected.overlap_pct.toFixed(1)}%</dd></div>
                  <div><dt>Risk intervalı</dt><dd>{selected.uncertainty_regions?.length ?? 0}</dd></div>
                </dl>
              </div>

              <div className="modern-findings">
                <div className="modern-section-title"><h3>Yoxlama</h3><span>{selected.selected_quality.critical.length + selected.selected_quality.warnings.length}</span></div>
                {selected.analysis_status === "processing" ? <div className="modern-clear processing"><SpinnerGap className="spin" size={17} /> Nəticə səsə uyğun hesablanır</div> : null}
                {selected.analysis_status === "ready" && !selected.uncertainty_regions?.length ? <div className="modern-clear"><ShieldCheck size={17} /> Risk intervalı yoxdur</div> : null}
                {[...selected.selected_quality.critical, ...selected.selected_quality.warnings].slice(0, 3).map((finding) => (
                  <div className="modern-finding" key={finding}><Warning size={16} /><span>{humanFinding(finding)}</span></div>
                ))}
              </div>
            </section>
          </div>
        </div>
      ) : null}

      {view === "quality" ? (
        <div className="modern-page">
          <section className="modern-page-heading"><div><p className="modern-kicker">Ümumi görünüş</p><h1>Keyfiyyət</h1></div></section>
          <section className="modern-metric-strip">
            <article><Gauge size={19} /><span>Yüksək əminlik</span><strong>{highConfidenceCount}</strong><small>72 və yuxarı əminlik səviyyəsi</small></article>
            <article><ChartBar size={19} /><span>Orta əminlik</span><strong>{mediumConfidenceCount}</strong><small>72-dən aşağı əminlik səviyyəsi</small></article>
            <article><Warning size={19} /><span>Əlavə diqqət</span><strong>{reviewCount}</strong><small>Əlavə diqqət tələb olunur</small></article>
          </section>
          <section className="modern-quality-list">
            <div className="modern-section-title"><h2>Zəng keyfiyyəti</h2><span>{calls.length}</span></div>
            {calls.map((call) => (
              <button type="button" key={call.id} onClick={() => { chooseCall(call.id, true); }}>
                <span><strong>{callTitle(call)}</strong><small>{call.analysis_status === "processing" ? "Analiz olunur" : qualityBasisLabel(call)}</small></span>
                <b className={call.analysis_status === "ready" ? `modern-confidence-band ${confidenceBandClass(call)}` : undefined}>{call.analysis_status === "processing" ? <SpinnerGap className="spin" /> : confidenceBand(call)}</b>
                <ArrowRight size={17} />
              </button>
            ))}
          </section>
        </div>
      ) : null}

      {view === "pipeline" ? (
        <div className="modern-page">
          <section className="modern-page-heading"><div><p className="modern-kicker">Səsdən nəticəyə</p><h1>Pipeline</h1></div></section>
          <section className="modern-pipeline">
            <div className="modern-pipeline-copy"><Waveform size={24} weight="duotone" /><h2>Hər zəng üçün uyğun analiz yolu</h2><p>Səs əvvəlcə ölçülür, sonra yalnız ehtiyac olan mərhələlər işləyir. Bu, nəticəni sürətli və yoxlanıla bilən saxlayır.</p></div>
            <ol>
              {[
                ["01", "Səs yoxlaması", "Format, səviyyə və kəsilmə"],
                ["02", "Danışan bölgüsü", "Operator, müştəri və overlap"],
                ["03", "Transkripsiya", "Sözlər və dəqiq zamanlar"],
                ["04", "Keyfiyyət yoxlaması", "Əminlik və risk intervalları"],
                ["05", "Nəticə", "Hazır və ya əlavə diqqət"],
              ].map(([number, title, copy], index) => (
                <li key={number} className={index === 3 ? "active" : ""}><span>{number}</span><div><strong>{title}</strong><small>{copy}</small></div>{index < 4 ? <ArrowRight size={18} /> : <CheckCircle size={18} />}</li>
              ))}
            </ol>
          </section>
        </div>
      ) : null}

      {uploadOpen ? (
        <div className="modern-modal-backdrop" role="presentation" onMouseDown={(event) => { if (event.target === event.currentTarget && uploadState !== "uploading" && uploadState !== "processing") setUploadOpen(false); }}>
          <section className="modern-upload-modal" role="dialog" aria-modal="true" aria-label="Yeni səs analizi">
            <div className="modern-modal-heading"><div><p className="modern-kicker">Yeni analiz</p><h2>Səs əlavə et</h2></div><button type="button" aria-label="Bağla" onClick={() => setUploadOpen(false)}><X size={19} /></button></div>
            <label className="modern-file-drop">
              <UploadSimple size={22} />
              <strong>{selectedFile ? selectedFile.name : "Səs faylı seçin"}</strong>
              <span>WAV, MP3, M4A və ya FLAC</span>
              <input type="file" accept="audio/*,.wav,.mp3,.m4a,.flac" onChange={(event) => { setSelectedFile(event.target.files?.[0] ?? null); setUploadState("idle"); setUploadMessage(""); }} />
            </label>
            <label className="modern-field"><span>Operator adı <small>istəyə bağlı</small></span><input value={operatorName} onChange={(event) => setOperatorName(event.target.value)} placeholder="Məsələn, Operator 4" /></label>
            {uploadMessage ? <div className={`modern-upload-message ${uploadState}`}>{uploadState === "uploading" || uploadState === "processing" ? <SpinnerGap className="spin" size={17} /> : uploadState === "success" ? <CheckCircle size={17} /> : <Warning size={17} />}<span>{uploadMessage}</span></div> : null}
            <div className="modern-modal-actions"><button type="button" className="secondary" onClick={() => setUploadOpen(false)}>Ləğv et</button><button type="button" className="primary" disabled={!selectedFile || uploadState === "uploading" || uploadState === "processing"} onClick={() => void submitAudio()}>{uploadState === "uploading" || uploadState === "processing" ? <SpinnerGap className="spin" size={16} /> : <Waveform size={16} />} Analizi başlat</button></div>
          </section>
        </div>
      ) : null}

      <TranscriptStudio
        openCallId={studioCallId}
        calls={calls as never[]}
        onClose={() => setStudioCallId(null)}
        onSelectCall={setSelectedId}
        onUpload={() => {
          setStudioCallId(null);
          setUploadOpen(true);
        }}
      />
    </main>
  );
}
