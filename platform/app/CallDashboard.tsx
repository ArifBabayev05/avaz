"use client";

import { BarChart3, Bell, ClipboardCheck, FileAudio, ListMusic, Workflow } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";

import { TranscriptStudio } from "./TranscriptStudio";

type Decision = "accepted" | "review_required" | "retry_required";

type Quality = {
  decision: Decision;
  score: number;
  critical: string[];
  warnings: string[];
  metrics: {
    word_count: number;
    words_per_speech_second: number;
    mean_word_probability: number | null;
    low_confidence_word_ratio: number;
    repetition: { max_count: number; duplicate_ratio: number };
  };
};

type Attempt = Quality & { name: string };

type UncertaintyRegion = {
  start: number;
  end: number;
  duration_sec: number;
  low_confidence_words: number;
  total_words: number;
  mean_probability: number;
  overlap_words: number;
  priority_score: number;
};

type Call = {
  id: string;
  duration_sec: number;
  speech_duration_sec: number;
  sample_rate_hz: number;
  channels: number;
  level_separation_db: number;
  overlap_sec: number;
  overlap_pct: number;
  selected_pass: string;
  selected_model: string;
  selected_quality: Quality;
  attempts: Attempt[];
  uncertainty_regions: UncertaintyRegion[];
  operator_name?: string;
};

type Sounds2Benchmark = Omit<Benchmark, "calls"> & { calls: Call[] };

type Benchmark = {
  privacy: string;
  summary: {
    call_count: number;
    duration_sec: number;
    mono_8khz_count: number;
    primary_retry_required: number;
    auto_recovered_with_retry: number;
    hallucination_regressions_cleared: number;
    current_pipeline_calls: number;
    selected_accepted: number;
    selected_review_required: number;
    selected_retry_unresolved: number;
    total_overlap_sec: number;
    review_region_count: number;
    review_region_duration_sec: number;
  };
  calls: Call[];
};

type Ensemble = {
  summary: {
    call_count: number;
    completed_without_provider_failure_count?: number;
    provider_failure_count?: number;
    primary_model_counts: Record<string, number>;
    excluded_output_count: number;
    applied_change_count: number;
    blocked_change_count: number;
    disagreement_region_count: number;
    review_region_count: number;
    role_review_segment_count?: number;
    resolved_disagreement_ratio: number;
    known_role_ratio: number;
    unknown_role_word_count: number;
    median_alignment_ratio: number;
    automatic_accept_count: number;
    human_gold_call_count: number;
    accuracy_status: string;
  };
  calls: Array<{
    id: string;
    primary_model: string;
    selected_model_count: number;
    excluded_models: string[];
    word_count: number;
    applied_change_count: number;
    review_region_count: number;
    known_role_ratio: number;
    sequence_match_ratio: number;
    status: "review_required";
  }>;
};

type GoldBenchmark = {
  summary: {
    dataset: string;
    configuration: string;
    clip_count: number;
    audio_duration_sec: number;
    reference_words: number;
  };
  selected: {
    label: string;
    micro_wer: number;
    micro_cer: number;
    word_accuracy: number;
    deletion_rate: number;
    exact_match_count: number;
  };
};

type PrivateCalibration = {
  summary: {
    dataset: string;
    evaluation_scope: string;
    model: string;
    clip_count: number;
    scored_audio_sec: number;
    coarse_timing_excluded_sec: number;
    precise_overlap_timing_call_count: number;
    reference_words: number;
    reference_evaluation_tokens: number;
    gold_standard: string;
    status: "diagnostic_only";
  };
  metrics: {
    micro_word_accuracy: number;
    micro_speaker_attributed_accuracy: number;
    micro_numeric_accuracy: number;
    median_word_accuracy: number;
    median_speaker_attributed_accuracy: number;
    micro_non_overlap_word_accuracy: number;
    median_non_overlap_word_accuracy: number;
    micro_clear_speech_word_accuracy: number;
    median_clear_speech_word_accuracy: number;
    median_non_overlap_role_accuracy: number;
    mean_overlap_word_accuracy: number;
    mean_precise_overlap_recall: number | null;
    mean_numeric_accuracy: number;
  };
};

type GoldProgress = {
  call_count: number;
  draft_counts: Record<string, number>;
  blind_draft_counts: Record<string, number>;
  assisted_draft_counts: Record<string, number>;
  adjudicated_count: number;
  production_adjudicated_count: number;
};

type Sounds2GoldEvaluation = {
  metric_status: "private_owner_gold_exact_audio_subset";
  matched_audio_count: number;
  unmatched_audio_count: number;
  clips_evaluated: number;
  reference_words: number;
  overall_word_accuracy: number | null;
  overall_wer: number | null;
  speaker_attributed_word_accuracy: number | null;
  previous_gold_reused?: boolean;
  additional_annotation_required?: boolean;
  unmatched_calls_policy?: string;
  unmatched_calls?: string[];
  matched_calls: Array<{
    id: string;
    clip_count: number;
    reference_words: number;
    word_accuracy: number | null;
    match_method?: "exact_file_sha256" | "exact_pcm_sha256";
  }>;
};

type GoldModelLeaderboard = {
  metric_status: "private_owner_gold_diagnostic_only";
  evaluation_scope: string;
  promotion_status: "not_promoted";
  leaderboard: Array<{
    model: string;
    word_accuracy: number;
    speaker_attributed_accuracy: number | null;
    overlap_accuracy: number | null;
    numeric_accuracy: number | null;
  }>;
};

type ReviewSegment = {
  start: number;
  end: number;
  role: "operator" | "customer" | "system" | "unknown" | "speaker_0" | "speaker_1";
  text: string;
};

const GOLD_REVIEW_API = "http://127.0.0.1:8767";

type ReviewCall = {
  call_id: string;
  audio_duration_sec: number;
  candidates: Record<string, ReviewSegment[]>;
};

type ReviewManifest = {
  private: true;
  model_names: string[];
  call_count: number;
  calls: ReviewCall[];
};

const statusMeta: Record<Decision, { label: string; className: string }> = {
  accepted: { label: "Avtomatik qəbul", className: "status-accepted" },
  review_required: { label: "Əlavə diqqət", className: "status-review" },
  retry_required: { label: "Retry gözləyir", className: "status-retry" },
};

const findingLabels: Record<string, string> = {
  REPETITION_HALLUCINATION: "Təkrar hallusinasiyası",
  SEGMENT_REPETITION: "Seqment təkrarı",
  LOW_LEXICAL_ENTROPY: "Aşağı leksik müxtəliflik",
  PROMPT_LEAKAGE: "Prompt sızması",
  LOW_WORD_CONFIDENCE: "Zəif söz confidence-i",
  WEAK_MEAN_ACOUSTIC_SUPPORT: "Zəif akustik dayaq",
  TRANSCRIPT_UNDERRUN: "Natamam transkript",
  TRANSCRIPT_OVERRUN: "Şübhəli mətn sıxlığı",
  HIGH_SPEAKER_OVERLAP: "Yüksək mono overlap",
  ROLE_ATTRIBUTION_UNCERTAIN: "Danışan rolu qeyri-müəyyəndir",
  SPEAKER_DIARIZATION_FAILED: "Diarizasiya nəticə vermədi",
  VERY_LOW_SIGNAL: "Çox zəif audio siqnalı",
  SEVERE_CLIPPING: "Ciddi audio clipping",
};

function seconds(value: number) {
  const minutes = Math.floor(value / 60);
  const remainder = Math.round(value % 60);
  return `${minutes}:${remainder.toString().padStart(2, "0")}`;
}

function percent(value: number) {
  return `${Math.round(value * 100)}%`;
}

function precisePercent(value: number) {
  return `${(value * 100).toFixed(1)}%`;
}

function preciseTime(value: number) {
  const minutes = Math.floor(value / 60);
  const remainder = (value % 60).toFixed(1).padStart(4, "0");
  return `${minutes}:${remainder}`;
}

function vttTime(value: number) {
  const hours = Math.floor(value / 3600).toString().padStart(2, "0");
  const minutes = Math.floor((value % 3600) / 60).toString().padStart(2, "0");
  const seconds = (value % 60).toFixed(3).padStart(6, "0");
  return `${hours}:${minutes}:${seconds}`;
}

function privateApiUrl(endpoint: string, path: string, token: string) {
  const root = endpoint.endsWith("/") ? endpoint : `${endpoint}/`;
  const url = new URL(path.replace(/^\//, ""), root);
  url.searchParams.set("token", token);
  return url.toString();
}

const reviewEndpointStorageKey = "azcall.review.endpoint";
const reviewTokenStorageKey = "azcall.review.token";

export function LegacyPrivateTranscriptReview() {
  const [endpoint, setEndpoint] = useState("http://127.0.0.1:8766");
  const [token, setToken] = useState("");
  const [manifest, setManifest] = useState<ReviewManifest | null>(null);
  const [selectedCallId, setSelectedCallId] = useState("");
  const [selectedModel, setSelectedModel] = useState("");
  const [currentTime, setCurrentTime] = useState(0);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const audioRef = useRef<HTMLAudioElement>(null);
  const transcriptRef = useRef<HTMLDivElement>(null);

  async function loadManifest(reviewEndpoint: string, reviewToken: string) {
    setLoading(true);
    setError("");
    try {
      const response = await fetch(
        privateApiUrl(reviewEndpoint, "/api/tasks", reviewToken),
        { cache: "no-store" },
      );
      if (!response.ok) {
        throw new Error(`Review API ${response.status} qaytardı`);
      }
      const next = (await response.json()) as ReviewManifest;
      if (next.private !== true || !next.calls.length || !next.model_names.length) {
        throw new Error("Private review manifest etibarsızdır");
      }
      setEndpoint(reviewEndpoint);
      setToken(reviewToken);
      setManifest(next);
      setSelectedCallId(next.calls[0].call_id);
      setSelectedModel(
        next.model_names.includes("adaptive") ? "adaptive" : next.model_names[0],
      );
      setCurrentTime(0);
      window.sessionStorage.setItem(reviewEndpointStorageKey, reviewEndpoint);
      window.sessionStorage.setItem(reviewTokenStorageKey, reviewToken);
    } catch (cause) {
      setManifest(null);
      setError(cause instanceof Error ? cause.message : "Review sessiyası açılmadı");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    const url = new URL(window.location.href);
    const queryEndpoint = url.searchParams.get("review_api");
    const queryToken = url.searchParams.get("review_token");
    const reviewEndpoint =
      queryEndpoint ?? window.sessionStorage.getItem(reviewEndpointStorageKey);
    const reviewToken =
      queryToken ?? window.sessionStorage.getItem(reviewTokenStorageKey);
    if (!reviewEndpoint || !reviewToken) return;
    if (queryEndpoint || queryToken) {
      url.searchParams.delete("review_api");
      url.searchParams.delete("review_token");
      window.history.replaceState({}, "", `${url.pathname}${url.search}${url.hash}`);
    }
    const timer = window.setTimeout(() => {
      void loadManifest(reviewEndpoint, reviewToken);
    }, 0);
    return () => window.clearTimeout(timer);
  }, []);

  const selectedCall = useMemo(
    () => manifest?.calls.find((call) => call.call_id === selectedCallId),
    [manifest, selectedCallId],
  );
  const segments = useMemo(
    () => selectedCall?.candidates[selectedModel] ?? [],
    [selectedCall, selectedModel],
  );
  const captionsUrl = useMemo(() => {
    const cues = segments.map(
      (segment, index) =>
        `${index + 1}\n${vttTime(segment.start)} --> ${vttTime(segment.end)}\n${segment.text}`,
    );
    return `data:text/vtt;charset=utf-8,${encodeURIComponent(`WEBVTT\n\n${cues.join("\n\n")}`)}`;
  }, [segments]);
  const activeIndex = segments.findIndex(
    (segment) => currentTime >= segment.start && currentTime < segment.end,
  );

  useEffect(() => {
    if (activeIndex < 0) return;
    const active = transcriptRef.current?.querySelector(
      `[data-segment-index="${activeIndex}"]`,
    );
    active?.scrollIntoView({ block: "nearest" });
  }, [activeIndex]);

  function changeCall(callId: string) {
    audioRef.current?.pause();
    setSelectedCallId(callId);
    setCurrentTime(0);
  }

  function playSegment(segment: ReviewSegment) {
    const audio = audioRef.current;
    if (!audio) return;
    audio.currentTime = segment.start;
    setCurrentTime(segment.start);
    void audio.play();
  }

  const audioUrl =
    selectedCall && token
      ? privateApiUrl(endpoint, `/api/audio/${selectedCall.call_id}`, token)
      : "";

  return (
    <section className="transcript-review-panel" id="transcript-review">
      <div className="transcript-review-heading">
        <div>
          <p className="eyebrow">Tokenlə qorunan lokal sessiya</p>
          <h2>Canlı transkript yoxlaması</h2>
        </div>
        <span className={`review-connection ${manifest ? "connected" : ""}`}>
          <i /> {manifest ? "Private API qoşulub" : "Private API gözləyir"}
        </span>
      </div>

      {!manifest ? (
        <form
          className="review-connect"
          onSubmit={(event) => {
            event.preventDefault();
            void loadManifest(endpoint, token);
          }}
        >
          <label>
            Review API
            <input
              type="url"
              value={endpoint}
              onChange={(event) => setEndpoint(event.target.value)}
              required
            />
          </label>
          <label>
            Sessiya tokeni
            <input
              type="password"
              value={token}
              onChange={(event) => setToken(event.target.value)}
              required
            />
          </label>
          <button type="submit" disabled={loading}>
            {loading ? "Qoşulur…" : "Qoşul"}
          </button>
          {error ? <p className="review-error">{error}</p> : null}
        </form>
      ) : (
        <>
          <div className="review-toolbar">
            <label>
              Zəng
              <select
                value={selectedCallId}
                onChange={(event) => changeCall(event.target.value)}
              >
                {manifest.calls.map((call) => (
                  <option key={call.call_id} value={call.call_id}>
                    {call.call_id.replace("_", " ").toUpperCase()} · {seconds(call.audio_duration_sec)}
                  </option>
                ))}
              </select>
            </label>
            <label>
              Sistem çıxışı
              <select
                value={selectedModel}
                onChange={(event) => setSelectedModel(event.target.value)}
              >
                {manifest.model_names.map((model) => (
                  <option key={model} value={model}>{model}</option>
                ))}
              </select>
            </label>
            <span className="review-clock">
              {preciseTime(currentTime)} / {preciseTime(selectedCall?.audio_duration_sec ?? 0)}
            </span>
          </div>

          <div className="review-workspace">
            <div className="review-audio-pane">
              <div className="audio-titleline">
                <span className="signal-icon" aria-hidden="true"><i /><i /><i /><i /></span>
                <div>
                  <strong>{selectedCallId.replace("_", " ").toUpperCase()}</strong>
                  <small>{selectedModel} · lokal audio</small>
                </div>
              </div>
              <audio
                key={audioUrl}
                ref={audioRef}
                controls
                preload="metadata"
                src={audioUrl}
                onTimeUpdate={(event) => setCurrentTime(event.currentTarget.currentTime)}
                onSeeked={(event) => setCurrentTime(event.currentTarget.currentTime)}
              >
                <track
                  default
                  kind="captions"
                  src={captionsUrl}
                  srcLang="az"
                  label="Azərbaycan dili"
                />
              </audio>
              <dl className="review-audio-stats">
                <div><dt>Seqment</dt><dd>{activeIndex >= 0 ? activeIndex + 1 : "—"}</dd></div>
                <div><dt>Cəmi</dt><dd>{segments.length}</dd></div>
                <div><dt>Mənbə</dt><dd>local-only</dd></div>
              </dl>
              <p className="private-review-note">
                Audio və transkript yalnız tokenli loopback sessiyasından oxunur.
              </p>
            </div>

            <div className="synced-transcript" ref={transcriptRef} aria-live="polite">
              {segments.map((segment, index) => (
                <button
                  type="button"
                  key={`${segment.start}-${segment.end}-${index}`}
                  data-segment-index={index}
                  className={index === activeIndex ? "active" : ""}
                  onClick={() => playSegment(segment)}
                >
                  <span className="segment-time">
                    {preciseTime(segment.start)}–{preciseTime(segment.end)}
                  </span>
                  <span className="segment-text">{segment.text}</span>
                </button>
              ))}
            </div>
          </div>
        </>
      )}
    </section>
  );
}

function SignalIcon() {
  return (
    <span className="signal-icon" aria-hidden="true">
      <i />
      <i />
      <i />
      <i />
    </span>
  );
}

export function CallDashboard({
  benchmark,
  ensemble,
  goldBenchmark,
  privateCalibration,
  sounds2Benchmark,
  sounds2GoldEvaluation,
  goldModelLeaderboard,
}: {
  benchmark: Benchmark;
  ensemble: Ensemble;
  goldBenchmark: GoldBenchmark;
  privateCalibration: PrivateCalibration;
  sounds2Benchmark?: Sounds2Benchmark;
  sounds2GoldEvaluation?: Sounds2GoldEvaluation;
  goldModelLeaderboard?: GoldModelLeaderboard;
}) {
  const [datasetSource, setDatasetSource] = useState<"sounds_2" | "benchmark">("sounds_2");
  const [operatorFilter, setOperatorFilter] = useState<string>("all");
  const [filter, setFilter] = useState<"all" | Decision>("all");

  const activeBenchmark = useMemo(() => {
    if (datasetSource === "sounds_2" && sounds2Benchmark?.calls?.length) {
      return sounds2Benchmark;
    }
    return benchmark;
  }, [datasetSource, sounds2Benchmark, benchmark]);

  const activeCalls = useMemo(() => {
    return (activeBenchmark.calls ?? []) as Call[];
  }, [activeBenchmark]);
  const usesSounds2 = datasetSource === "sounds_2" && activeBenchmark === sounds2Benchmark;
  const activeSummary = activeBenchmark.summary;

  const [selectedId, setSelectedId] = useState("");

  const effectiveSelectedId = useMemo(() => {
    if (selectedId && activeCalls.some((call) => call.id === selectedId)) {
      return selectedId;
    }
    return activeCalls[0]?.id ?? "";
  }, [selectedId, activeCalls]);
  const [studioCallId, setStudioCallId] = useState<string | null>(null);
  const [goldSessionToken, setGoldSessionToken] = useState<string | null>(null);
  const [goldLaunchStatus, setGoldLaunchStatus] = useState<
    "idle" | "loading" | "error"
  >("loading");
  const [goldProgress, setGoldProgress] = useState<GoldProgress | null>(null);
  const filtered = useMemo(
    () =>
      activeCalls.filter(
        (call) => (filter === "all" || call.selected_quality?.decision === filter) && (operatorFilter === "all" || call.operator_name === operatorFilter),
      ),
    [activeCalls, filter, operatorFilter],
  );
  const selected =
    activeCalls.find((call) => call.id === effectiveSelectedId) ?? activeCalls[0] ?? benchmark.calls[0];
  const selectedMeta = statusMeta[selected.selected_quality.decision];
  const signals = [
    ...selected.selected_quality.critical,
    ...selected.selected_quality.warnings,
  ];
  const selectedRegions = selected.uncertainty_regions ?? [];
  const reviewCallDuration = benchmark.calls
    .filter((call) => call.selected_quality.decision === "review_required")
    .reduce((sum, call) => sum + call.duration_sec, 0);
  const reviewReduction = Math.max(
    0,
    Math.round(
      (1 - benchmark.summary.review_region_duration_sec / reviewCallDuration) * 100,
    ),
  );
  const ensembleById = useMemo(
    () => new Map(ensemble.calls.map((call) => [call.id, call])),
    [ensemble.calls],
  );

  useEffect(() => {
    let active = true;
    fetch(`${GOLD_REVIEW_API}/api/session`, { cache: "no-store" })
      .then((response) => {
        if (!response.ok) throw new Error("Gold review sessiyası alınmadı");
        return response.json() as Promise<{ token?: string }>;
      })
      .then((payload) => {
        if (!payload.token) throw new Error("Gold review tokeni boşdur");
        if (active) {
          setGoldSessionToken(payload.token);
          setGoldLaunchStatus("idle");
          void fetch(
            `${GOLD_REVIEW_API}/api/progress?token=${encodeURIComponent(payload.token)}`,
            { cache: "no-store" },
          )
            .then((response) => {
              if (!response.ok) throw new Error("Gold progress alınmadı");
              return response.json() as Promise<GoldProgress>;
            })
            .then((progress) => {
              if (active) setGoldProgress(progress);
            })
            .catch(() => undefined);
        }
      })
      .catch(() => {
        if (active) setGoldLaunchStatus("error");
      });
    return () => {
      active = false;
    };
  }, []);

  function compactPrimary(model: string) {
    if (model === "gemini-3.7-flash") return "G3.7";
    if (model === "gemini-3.6-flash") return "G3.6";
    if (model === "gpt-transcribe") return "GPT";
    return model;
  }

  function openGoldAnnotation() {
    if (!goldSessionToken) {
      setGoldLaunchStatus("error");
      return;
    }
    window.open(
      `${GOLD_REVIEW_API}/?token=${encodeURIComponent(goldSessionToken)}`,
      "_blank",
      "noopener,noreferrer",
    );
  }

  const goldCallCount = goldProgress?.call_count ?? 30;

  return (
    <main className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark" aria-hidden="true">
            <span />
            <span />
            <span />
          </div>
          <div>
            <strong>AzCall</strong>
            <small>Intelligence</small>
          </div>
        </div>

        <nav aria-label="Əsas naviqasiya">
          <a className="nav-item active" href="#calls">
            <ListMusic size={17} aria-hidden="true" /> Zənglər
          </a>
          <a className="nav-item" href="#quality">
            <BarChart3 size={17} aria-hidden="true" /> Keyfiyyət
          </a>
          <button
            type="button"
            className="nav-item"
            onClick={() => setStudioCallId(selected.id)}
          >
            <FileAudio size={17} aria-hidden="true" /> Transkript
          </button>
          <a className="nav-item" href="#pipeline">
            <Workflow size={17} aria-hidden="true" /> Pipeline
          </a>
        </nav>

        <div className="privacy-note">
          <span className="privacy-dot" />
          <div>
            <strong>Lokal pilot</strong>
            <p>Private review audio və PII-si lokal saxlanılır.</p>
          </div>
        </div>
      </aside>

      <section className="workspace">
        <header className="topbar">
          <div>
            <p className="eyebrow">Pilot audit · v0.6</p>
            <h1>Zəng keyfiyyəti mərkəzi</h1>
          </div>
          <div className="topbar-actions">
            <span className="live-pill"><i /> {activeSummary?.call_count ?? activeCalls.length}/{activeSummary?.total_calls ?? activeCalls.length} real zəng · v0.6 production</span>
            <button className="icon-button" aria-label="Bildirişlər" title="Bildirişlər"><Bell size={15} /></button>
            <div className="avatar" aria-label="Pilot administratoru">PA</div>
          </div>
        </header>

        <div className="dataset-switcher" aria-label="Məlumat bazası seçimi">
          <button
            type="button"
            className={`dataset-tab ${datasetSource === "sounds_2" ? "active" : ""}`}
            onClick={() => {
              setDatasetSource("sounds_2");
              setFilter("all");
              setOperatorFilter("all");
            }}
          >
            <FileAudio size={16} />
            <span>sounds_2 Auditi ({sounds2Benchmark?.summary?.call_count ?? 0}/18 Zəng)</span>
            <span className="badge-new">İstifadəçi Səsləri</span>
          </button>
          <button
            type="button"
            className={`dataset-tab ${datasetSource === "benchmark" ? "active" : ""}`}
            onClick={() => {
              setDatasetSource("benchmark");
              setFilter("all");
              setOperatorFilter("all");
            }}
          >
            <BarChart3 size={16} />
            <span>Pilot Benchmark (9 Zəng)</span>
          </button>
        </div>

        <section className="summary-grid" aria-label="Pilot nəticələri">
          <article className="summary-lead">
            <div>
              <p>Test olunmuş audio</p>
              <strong>{seconds(activeSummary?.duration_sec ?? 0)}</strong>
              <span>{activeSummary?.call_count ?? activeCalls.length} zəng · hamısı mono 8 kHz</span>
            </div>
            <div className="waveform" aria-hidden="true">
              {Array.from({ length: 27 }, (_, index) => (
                <i key={index} style={{ height: `${18 + ((index * 17) % 49)}%` }} />
              ))}
            </div>
          </article>
          <article className="metric">
            <p>{usesSounds2 ? "Real Gold söz dəqiqliyi" : "Avtomatik qəbul"}</p>
            <strong>{usesSounds2 ? `${sounds2GoldEvaluation?.overall_word_accuracy ?? "—"}%` : benchmark.summary.selected_accepted}</strong>
            <span className={usesSounds2 ? "metric-trend" : "metric-trend positive"}>{usesSounds2 ? `${sounds2GoldEvaluation?.clips_evaluated ?? 0} əvvəlki Gold intervalı · avtomatik reuse` : "speaker-risk gate-dən sonra"}</span>
          </article>
          <article className="metric">
            <p>{usesSounds2 ? "Gold speaker-attributed" : "Hallusinasiya təmizləndi"}</p>
            <strong>{usesSounds2 ? `${sounds2GoldEvaluation?.speaker_attributed_word_accuracy ?? "—"}%` : benchmark.summary.hallucination_regressions_cleared}</strong>
            <span>{usesSounds2 ? `${sounds2GoldEvaluation?.matched_audio_count ?? 0}/18 eyni audio · rol + mətn` : "regressiya nümunəsi artıq təhlükəsizdir"}</span>
          </article>
          <article className="metric">
            <p>{usesSounds2 ? "Gold WER" : "Prioritet review audio"}</p>
            <strong>{usesSounds2 ? `${sounds2GoldEvaluation?.overall_wer ?? "—"}%` : seconds(benchmark.summary.review_region_duration_sec)}</strong>
            <span>{usesSounds2 ? `${sounds2GoldEvaluation?.reference_words ?? 0} insan referens sözü · yeni giriş yoxdur` : `${benchmark.summary.review_region_count} interval · tam zəngdən ${reviewReduction}% az`}</span>
          </article>
        </section>

        {usesSounds2 && sounds2GoldEvaluation ? (
          <section className="consensus-banner representative-banner" aria-label="sounds_2 Gold reuse siyasəti">
            <div>
              <p className="eyebrow">Owner Gold reuse · əlavə annotasiya tələb olunmur</p>
              <h2>Əvvəlki yazdıqların saxlanılır və avtomatik əsas götürülür</h2>
              <p>
                Audio və mətn auditi {sounds2GoldEvaluation.matched_audio_count} tam zəngdə əvvəlki owner Gold-un
                {" "}{sounds2GoldEvaluation.clips_evaluated} intervalını təsdiqlədi. Qalan {sounds2GoldEvaluation.unmatched_audio_count} zəng
                fərqli audio olduğu üçün onların AI transkriptləri yalnız regressiya və model müqayisəsində işlədilir;
                real Gold faizi kimi hesablanmır və onları yenidən doldurmaq tələb olunmur.
              </p>
            </div>
            <dl>
              <div><dt>Reuse olunmuş Gold</dt><dd>{sounds2GoldEvaluation.clips_evaluated} interval</dd></div>
              <div><dt>Uyğun tam səs</dt><dd>{sounds2GoldEvaluation.matched_audio_count}/18</dd></div>
              <div><dt>AI-draft test</dt><dd>{sounds2GoldEvaluation.unmatched_audio_count} zəng</dd></div>
              <div><dt>Səndən əlavə iş</dt><dd>Yoxdur</dd></div>
            </dl>
          </section>
        ) : null}

        <section className="consensus-banner" aria-label="Production multi-STT nəticəsi">
          <div>
            <p className="eyebrow">Production · confidence ROVER / guarded 6-provider selector</p>
            <h2>
              {ensemble.summary.completed_without_provider_failure_count ?? ensemble.summary.call_count}/{ensemble.summary.call_count} zəng bütün provayderlərlə tamamlandı
            </h2>
            <p>
              Yeni production axını Gemini 3.7, Gemini 3.5, Soniox və Scribe v2 ilə confidence-aware
              söz-səviyyəli ROVER anchor-u qurur. Gemini 3.1 Pro və Chirp 3 yalnız hizalanmış söz seçimində əlavə sübutdur;
              selector yeni söz və gap əlavə etmir, rəqəm tokenlərini dəyişmir. Saat formatı yalnız dörd provider eyni HH:00 formasını təsdiqləyəndə bərpa olunur. Scribe yalnız mətn namizədi, Soniox isə zamanlama və speaker siqnalıdır.
              Gemini 3.7 rol və overlap etiketlərini seçilmiş mətnə
              söz səviyyəsində köçürür, yalnız qərarsız sərhədlər yüngül nano/lite modellərlə audit olunur.
              Aşağıdakı coverage göstəriciləri əvvəlki tam-zəng smoke testidir, WER deyil.
            </p>
          </div>
          <dl>
            <div><dt>Məlum rol coverage-i</dt><dd>{precisePercent(ensemble.summary.known_role_ratio)}</dd></div>
            <div><dt>Rol review seqmenti</dt><dd>{ensemble.summary.role_review_segment_count ?? 0}</dd></div>
            <div><dt>Median hizalanma</dt><dd>{precisePercent(ensemble.summary.median_alignment_ratio)}</dd></div>
            <div><dt>Provider xətası</dt><dd>{ensemble.summary.provider_failure_count ?? 0}</dd></div>
          </dl>
        </section>

        <section className="consensus-banner" aria-label="Public human gold STT nəticəsi">
          <div>
            <p className="eyebrow">Public human gold · Google FLEURS az_az · 8 kHz mono</p>
            <h2>{precisePercent(goldBenchmark.selected.word_accuracy)} söz dəqiqliyi</h2>
            <p>
              {goldBenchmark.selected.label} {goldBenchmark.summary.clip_count} insan-transkriptli klip və {goldBenchmark.summary.reference_words} söz üzərində ən yaxşı nəticəni verdi.
              Bu rəqəm Azərbaycan dilində oxu nitqinin mətn dəqiqliyidir; call-center rol, overlap və private SA-WER göstəricisi deyil.
            </p>
          </div>
          <dl>
            <div><dt>WER</dt><dd>{precisePercent(goldBenchmark.selected.micro_wer)}</dd></div>
            <div><dt>CER</dt><dd>{precisePercent(goldBenchmark.selected.micro_cer)}</dd></div>
            <div><dt>Silinən söz</dt><dd>{precisePercent(goldBenchmark.selected.deletion_rate)}</dd></div>
            <div><dt>Tam uyğun klip</dt><dd>{goldBenchmark.selected.exact_match_count}/{goldBenchmark.summary.clip_count}</dd></div>
          </dl>
        </section>

        <section className="consensus-banner" aria-label="Gold hazırlıq auditi">
          <div>
            <p className="eyebrow">Private owner Gold · ən çətin 30 interval · diagnostic only</p>
            <h2>{precisePercent(privateCalibration.metrics.micro_word_accuracy)} mikro söz dəqiqliyi</h2>
            <p>
              Sənin doldurduğun {privateCalibration.summary.clip_count} Gold intervalı, {privateCalibration.summary.reference_words} yazılmış söz
              və rəqəm normallaşdırması ilə {privateCalibration.summary.reference_evaluation_tokens} evaluation token əsasında hesablanıb.
              Bu ölçüdə confidence-aware dörd-provider ROVER anchor-u, qorunan altı-provider söz selector-u, konsensus saat formatı, Soniox zamanlaması, leksikonla təsdiqlənmiş IVR guard-ı və lokal diarizasiya işləyir.
              Dəqiq zamanlı Gold intervalları non-overlap və overlap nitqini ayrıca score edir. Eyni geniş intervalda bir neçə rol yazılan hissələr ümumi söz və rol mətnində saxlanılıb, amma frame-level timing metriyindən çıxarılıb; non-overlap rol bölgüsü güclü qalsa da, söz dəqiqliyi 85% hədəfinin altındadır.
              Bu set qəsdən model ziddiyyətlərindən seçildiyi üçün nəticə production trafikinin ümumi faizi kimi təqdim edilmir.
            </p>
            <div className="gold-launch-row">
              <button
                type="button"
                className="gold-launch-button"
                aria-label={`${goldCallCount} Gold intervalını aç`}
                onClick={openGoldAnnotation}
                disabled={goldLaunchStatus !== "idle"}
              >
                <ClipboardCheck size={15} aria-hidden="true" />
                {goldLaunchStatus === "loading"
                  ? "Açılır..."
                  : `${goldCallCount} Gold intervalını aç`}
              </button>
              {goldLaunchStatus === "error" && (
                <span role="status">Lokal gold review servisi əlçatan deyil.</span>
              )}
            </div>
          </div>
          <dl>
            <div><dt>Median söz dəqiqliyi</dt><dd>{precisePercent(privateCalibration.metrics.median_word_accuracy)}</dd></div>
            <div><dt>Speaker-attributed mikro</dt><dd>{precisePercent(privateCalibration.metrics.micro_speaker_attributed_accuracy)}</dd></div>
            <div><dt>Rəqəm mikro</dt><dd>{precisePercent(privateCalibration.metrics.micro_numeric_accuracy)}</dd></div>
            <div><dt>Non-overlap söz mikro</dt><dd>{precisePercent(privateCalibration.metrics.micro_non_overlap_word_accuracy)}</dd></div>
            <div><dt>Non-overlap söz medianı</dt><dd>{precisePercent(privateCalibration.metrics.median_non_overlap_word_accuracy)}</dd></div>
            <div><dt>Aydın nitq söz mikro</dt><dd>{precisePercent(privateCalibration.metrics.micro_clear_speech_word_accuracy)}</dd></div>
            <div><dt>Aydın nitq söz medianı</dt><dd>{precisePercent(privateCalibration.metrics.median_clear_speech_word_accuracy)}</dd></div>
            <div><dt>Non-overlap rol medianı</dt><dd>{precisePercent(privateCalibration.metrics.median_non_overlap_role_accuracy)}</dd></div>
            <div><dt>Overlap söz ortalaması</dt><dd>{precisePercent(privateCalibration.metrics.mean_overlap_word_accuracy)}</dd></div>
            <div><dt>Dəqiq overlap timing</dt><dd>{privateCalibration.summary.precise_overlap_timing_call_count} çağırış</dd></div>
            <div><dt>Coarse timing xaric</dt><dd>{privateCalibration.summary.coarse_timing_excluded_sec.toFixed(1)} san</dd></div>
          </dl>
        </section>

        {goldModelLeaderboard?.leaderboard?.length ? (
          <section className="consensus-banner" aria-label="Gold model müqayisəsi">
            <div>
              <p className="eyebrow">Private Gold · model comparison · diagnostic only</p>
              <h2>{goldModelLeaderboard.leaderboard[0].word_accuracy.toFixed(1)}% ən yüksək ölçülmüş söz dəqiqliyi</h2>
              <p>
                Bu cədvəl eyni çətin Gold intervallarında sınaqdan keçmiş variantları müqayisə edir. Heç biri release üçün təsdiqlənməyib;
                hədəf 85%+ nəticəni mövcud owner Gold və sonrakı müstəqil holdout-larda göstərməkdir.
              </p>
            </div>
            <dl>
              {goldModelLeaderboard.leaderboard.slice(0, 4).map((entry) => (
                <div key={entry.model}>
                  <dt>{entry.model}</dt>
                  <dd>{entry.word_accuracy.toFixed(1)}%</dd>
                </div>
              ))}
            </dl>
          </section>
        ) : null}

        <section className="consensus-banner representative-banner" aria-label="Gold ölçmə əhatəsi">
          <div>
            <p className="eyebrow">Private owner Gold · əsas ölçü hazırdır</p>
            <h2>Əvvəlki 30 Gold intervalı əsas götürülür</h2>
            <p>
              Sənin yazdığın 30 interval, 803 qiymətləndirmə tokeni, rol, overlap və note qeydləri model müqayisəsinin əsas insan referensidir.
              Yeni reprezentativ kliplər eyni zənglərin başqa zaman hissələridir və əvvəlki Gold ilə kəsişmir; onları yenidən doldurmaq tələb olunmur.
              Gələcəkdə müstəqil holdout lazım olarsa ayrıca, könüllü audit kimi istifadə edilə bilər.
            </p>
          </div>
          <dl>
            <div><dt>Gold intervalı</dt><dd>{privateCalibration.summary.clip_count}</dd></div>
            <div><dt>Referens söz</dt><dd>{privateCalibration.summary.reference_words}</dd></div>
            <div><dt>Status</dt><dd>Əsas ölçü</dd></div>
            <div><dt>Əlavə iş</dt><dd>Tələb olunmur</dd></div>
          </dl>
        </section>

        <section className="content-grid" id="calls">
          <div className="call-panel">
            <div className="panel-heading">
              <div>
                <p className="eyebrow">Anonymized benchmark</p>
                <h2>Zəng axını</h2>
              </div>
              <div className="segmented" aria-label="Status filtri">
                {[
                  ["all", "Hamısı"],
                  ["accepted", "Qəbul"],
                  ["review_required", "Yoxlama"],
                  ["retry_required", "Retry"],
                ].map(([value, label]) => (
                  <button
                    key={value}
                    className={filter === value ? "selected" : ""}
                    onClick={() => setFilter(value as typeof filter)}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>
            {datasetSource === "sounds_2" && (
              <div style={{ padding: "12px 20px 0", display: "flex", alignItems: "center", gap: "10px" }}>
                <span style={{ fontSize: "11px", fontWeight: 700, color: "#6e7085" }}>Operator filtri:</span>
                <div className="operator-filters" aria-label="Operator filtri">
                  {["all", "Operator 1", "Operator 2", "Operator 3"].map((op) => (
                    <button
                      key={op}
                      type="button"
                      className={`operator-filter-btn ${operatorFilter === op ? "selected" : ""}`}
                      onClick={() => setOperatorFilter(op)}
                    >
                      {op === "all" ? "Bütün Operatorlar" : op}
                    </button>
                  ))}
                </div>
              </div>
            )}

            <div className="call-table" role="table" aria-label="Zəng benchmarkı">
              <div className="table-row table-header" role="row">
                <span role="columnheader">Zəng</span>
                <span role="columnheader">Səs</span>
                <span role="columnheader">Overlap</span>
                <span role="columnheader">Keçid</span>
                <span role="columnheader">Nəticə</span>
                <span />
              </div>
              {filtered.map((call) => {
                const meta = statusMeta[call.selected_quality.decision];
                const ensembleCall = ensembleById.get(call.id);
                return (
                  <div
                    className={`table-row call-row ${selected.id === call.id ? "is-active" : ""}`}
                    role="row"
                    key={call.id}
                  >
                    <span role="cell">
                      <button
                        type="button"
                        className="call-name call-select-button"
                        onClick={() => setSelectedId(call.id)}
                      >
                        <SignalIcon />
                        <span>
                          <div style={{ display: "flex", alignItems: "center", gap: "6px" }}>
                            <strong>{call.id.replace("_", " ").toUpperCase()}</strong>
                            {call.operator_name && (
                              <span className={`operator-badge op-${call.operator_name.replace(/[^0-9]/g, "")}`}>
                                {call.operator_name}
                              </span>
                            )}
                          </div>
                          <small>{seconds(call.duration_sec)}</small>
                        </span>
                      </button>
                    </span>
                    <span role="cell">
                      <button
                        type="button"
                        className="call-audio-button"
                        title={`${call.id.replace("_", " ").toUpperCase()} transkript studiyasını aç`}
                        onClick={() => {
                          setSelectedId(call.id);
                          setStudioCallId(call.id);
                        }}
                      >
                        <FileAudio size={14} /> {call.sample_rate_hz / 1000} kHz · mono
                      </button>
                    </span>
                    <span role="cell">{call.overlap_pct.toFixed(1)}%</span>
                    <span role="cell" className="pass-label">
                      {ensembleCall
                        ? `${compactPrimary(ensembleCall.primary_model)} / adaptive`
                        : "review"}
                    </span>
                    <span role="cell">
                      <span className={`status ${meta.className}`}>{meta.label}</span>
                    </span>
                    <span role="cell">
                      <button
                        type="button"
                        className="row-open-button"
                        aria-label={`${call.id.replace("_", " ").toUpperCase()} transkript studiyasını aç`}
                        title="Transkript studiyasını aç"
                        onClick={() => {
                          setSelectedId(call.id);
                          setStudioCallId(call.id);
                        }}
                      >
                        <FileAudio size={14} />
                      </button>
                    </span>
                  </div>
                );
              })}
            </div>
          </div>

          <aside className="detail-panel" id="quality">
            <div className="detail-topline">
              <p className="eyebrow">Seçilmiş zəng</p>
              <span className={`status ${selectedMeta.className}`}>{selectedMeta.label}</span>
            </div>
            <h2>{selected.id.replace("_", " ").toUpperCase()}</h2>
            <p className="detail-subtitle">
              {seconds(selected.duration_sec)} · mono {selected.sample_rate_hz / 1000} kHz · iki danışan
            </p>

            <div className="score-ring" style={{ "--score": selected.selected_quality.score } as React.CSSProperties}>
              <div>
                <strong>{percent(selected.selected_quality.score)}</strong>
                <span>risk gate score</span>
              </div>
            </div>

            <dl className="detail-stats">
              <div>
                <dt>Danışıq</dt>
                <dd>{seconds(selected.speech_duration_sec)}</dd>
              </div>
              <div>
                <dt>Overlap</dt>
                <dd>{selected.overlap_sec.toFixed(1)} san</dd>
              </div>
              <div>
                <dt>Risk intervalı</dt>
                <dd>{selectedRegions.length} · {seconds(selectedRegions.reduce((sum, region) => sum + region.duration_sec, 0))}</dd>
              </div>
            </dl>

            <div className="risk-map">
              <div className="subheading">
                <h3>Risk interval xəritəsi</h3>
                <span>{selectedRegions.length}</span>
              </div>
              <div className="risk-track" aria-label="Aşağı confidence intervallarının zaman xəritəsi">
                {selectedRegions.map((region) => (
                  <i
                    key={`${region.start}-${region.end}`}
                    title={`${seconds(region.start)}–${seconds(region.end)} · ${region.low_confidence_words} zəif söz`}
                    style={{
                      left: `${(region.start / selected.duration_sec) * 100}%`,
                      width: `${Math.max(1.2, (region.duration_sec / selected.duration_sec) * 100)}%`,
                    }}
                  />
                ))}
              </div>
              <div className="risk-times">
                {selectedRegions.length ? selectedRegions.map((region) => (
                  <span key={`${region.start}-${region.end}-label`}>
                    {seconds(region.start)}–{seconds(region.end)}
                  </span>
                )) : <span>Prioritet review intervalı yoxdur</span>}
              </div>
            </div>

            <div className="signal-list">
              <div className="subheading">
                <h3>Risk siqnalları</h3>
                <span>{signals.length}</span>
              </div>
              {signals.length ? (
                signals.map((signal, index) => (
                  <div className="finding" key={`${signal}-${index}`}>
                    <i className={index < selected.selected_quality.critical.length ? "critical" : "warning"} />
                    <span>{findingLabels[signal] ?? signal}</span>
                  </div>
                ))
              ) : (
                <div className="empty-finding">
                  <span>✓</span>
                  Gate kritik risk tapmadı
                </div>
              )}
            </div>

            <div className="privacy-strip">
              <span aria-hidden="true">⌾</span>
              <div>
                <p><strong>Məxfilik qorunur.</strong> Public benchmark panelində ad, nömrə və transkript saxlanmır.</p>
                <p><strong>Gate statusu WER deyil.</strong> Dil dəqiqliyi private owner Gold setində ayrıca ölçülür.</p>
              </div>
            </div>
          </aside>
        </section>

        <section className="pipeline-panel" id="pipeline">
          <div>
            <p className="eyebrow">Adaptive routing</p>
            <h2>Hər zəng eyni yoldan keçmir</h2>
            <p>Şübhəli interval əvvəlcə xəritələnir; bahalı ikinci dekod yalnız ölçülən fayda verirsə aktivləşdirilir.</p>
          </div>
          <ol className="pipeline-flow">
            <li><span>01</span><strong>Audio probe</strong><small>8 kHz · VAD · clipping</small></li>
            <li><span>02</span><strong>Speaker map</strong><small>operator · müştəri · overlap</small></li>
            <li><span>03</span><strong>Fast ASR</strong><small>Azərbaycan dili · timestamps</small></li>
            <li className="decision"><span>◇</span><strong>Risk gate</strong><small>entropy · repetition · confidence</small></li>
            <li><span>04</span><strong>Review map</strong><small>bounded spans · PII-siz</small></li>
          </ol>
        </section>
      </section>
      <TranscriptStudio
        openCallId={studioCallId}
        calls={activeCalls}
        onClose={() => setStudioCallId(null)}
        onSelectCall={setSelectedId}
      />
    </main>
  );
}
