"use client";

import {
  ArrowCounterClockwise,
  ArrowLeft,
  ArrowClockwise,
  BookmarkSimple,
  CaretDown,
  ChartBar,
  Check,
  CornersOut,
  Eye,
  FileText,
  FloppyDisk,
  Gauge,
  Gear,
  Headphones,
  LockKey,
  MagnifyingGlass,
  Minus,
  Pause,
  PhoneCall,
  Play,
  Plus,
  Question,
  ShieldCheck,
  SignOut,
  SkipBack,
  SkipForward,
  SlidersHorizontal,
  SpeakerHigh,
  SpinnerGap,
  Trash,
  UploadSimple,
  UserCircle,
  Warning,
  Waveform,
  X,
} from "@phosphor-icons/react";
import {
  type CSSProperties,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";

type Decision = "accepted" | "review_required" | "retry_required";

type Quality = {
  decision: Decision;
  score: number;
  critical: string[];
  warnings: string[];
  metrics: {
    mean_word_probability: number | null;
    low_confidence_word_ratio: number;
    word_count: number;
  };
};

type RiskRegion = {
  start: number;
  end: number;
  duration_sec: number;
  low_confidence_words: number;
  total_words: number;
  mean_probability: number;
};

export type TranscriptStudioCall = {
  id: string;
  duration_sec: number;
  speech_duration_sec: number;
  sample_rate_hz: number;
  overlap_sec: number;
  overlap_pct: number;
  selected_pass: string;
  selected_model: string;
  selected_quality: Quality;
  uncertainty_regions: RiskRegion[];
  audio_url?: string;
  operator_name?: string;
  transcript_segments?: Array<{
    start: number;
    end: number;
    role: "operator" | "customer" | "system" | "unknown" | "speaker_0" | "speaker_1";
    text: string;
    words?: Array<{
      start: number;
      end: number;
      text: string;
      probability?: number | null;
    }>;
  }>;
};

type ReviewSegment = {
  start: number;
  end: number;
  role: "operator" | "customer" | "system" | "unknown" | "speaker_0" | "speaker_1";
  text: string;
  words?: Array<{
    start: number;
    end: number;
    text: string;
    probability?: number | null;
  }>;
};

type AnnotationRole = "" | "operator" | "customer" | "system";

type AnnotationSegment = {
  start: number;
  end: number;
  role: AnnotationRole;
  text: string;
  overlap: boolean;
  unintelligible: boolean;
};

type ReviewRow = {
  start: number;
  end: number;
  suggested_role?: string;
  text?: string;
  overlap?: boolean;
  unintelligible?: boolean;
};

type GoldDraft = {
  source_id: string;
  annotator: string;
  review_status: "draft";
  annotation_provenance?: {
    model_candidates_revealed?: boolean;
  };
  segments: AnnotationSegment[];
};

type ReviewProgress = {
  call_count: number;
  draft_counts?: Record<string, number>;
  blind_draft_counts?: Record<string, number>;
  assisted_draft_counts?: Record<string, number>;
  quality_review_call_ids?: Record<string, string[]>;
  quality_warnings?: Record<string, Record<string, GoldQualityWarning[]>>;
};

type GoldQualityWarning = {
  code: string;
  segment_indices: number[];
  shared_phrase?: string;
  duration_sec?: number;
  word_count?: number;
  message: string;
};

type ReviewCall = {
  call_id: string;
  source_id: string;
  audio_duration_sec: number;
  candidates: Record<string, ReviewSegment[]>;
  review_rows?: ReviewRow[];
  candidate_role_identity?: Record<
    string,
    {
      source?: string;
      verified?: boolean;
      provider_native_labels_returned?: boolean;
      provider_role_source_verified?: boolean;
      requires_human_gold?: boolean;
      requires_human_review?: boolean;
      role_unanimous_segment_count?: number;
      role_review_segment_count?: number;
    }
  >;
  candidate_metadata?: Record<
    string,
    {
      primary_model?: string;
      selected_models?: string[];
      excluded_models?: string[];
      applied_change_count?: number;
      review_region_count?: number;
      sequence_match_ratio?: number;
      provider_failure_count?: number;
      ensemble_status?: string;
      accuracy_status?: string;
    }
  >;
};

type ReviewManifest = {
  private: true;
  model_names: string[];
  call_count: number;
  calls: ReviewCall[];
};

type WaveformProps = {
  audioUrl: string;
  currentTime: number;
  duration: number;
  regions: RiskRegion[];
  amplitudeScale?: number;
  onSeek: (time: number, autoplay?: boolean) => void;
};

const defaultReviewEndpoint = "http://127.0.0.1:8766";
const preferredReviewModels = [
  "Production / gold-calibrated ensemble v3",
  "Production targeted / gold-calibrated ensemble v3",
  "Production / adaptive Scribe ensemble v2",
  "Production / guarded multi-provider ensemble v1",
  "Consensus / adaptive 3-STT text + Scribe roles",
  "Adjudicated / Gemini ensemble + GPT-5.6 + Scribe roles",
  "Hybrid / Gemini 3.7 text + Scribe v2 roles",
  "Role consensus / 3 LLM + GPT text + Scribe timing",
  "Hybrid / GPT Transcribe text + Scribe v2 roles",
  "ElevenLabs / Scribe v2 roles t0.10",
  "adaptive",
];

function preferredReviewModel(models: string[]) {
  return (
    preferredReviewModels.find((model) => models.includes(model)) ?? models[0] ?? ""
  );
}

function compactModelName(model?: string) {
  if (!model) return "";
  return model.split("/").at(-1)?.replaceAll("-", " ") ?? model;
}

const decisionMeta: Record<Decision, { label: string; className: string }> = {
  accepted: { label: "Avtomatik qəbul", className: "accepted" },
  review_required: { label: "Əlavə diqqət", className: "review" },
  retry_required: { label: "Retry gözləyir", className: "retry" },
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
  AMBIGUOUS_OVERLAP_ATTRIBUTION: "Overlap sözü bir rola bağlanmayıb",
  ROLE_IDENTITY_UNVERIFIED: "Operator identikliyi sübut edilməyib",
  SPEAKER_DIARIZATION_FAILED: "Diarizasiya nəticə vermədi",
  VERY_LOW_SIGNAL: "Çox zəif audio siqnalı",
  SEVERE_CLIPPING: "Ciddi audio clipping",
  ENSEMBLE_REQUIRES_HUMAN_GOLD: "Nəticə əlavə diqqət tələb edir",
  ENSEMBLE_PROVIDER_DEGRADED: "Səs provayderlərindən biri zəif cavab verib",
};

const roleLabels: Record<ReviewSegment["role"], string> = {
  operator: "Operator",
  customer: "Müştəri",
  system: "Sistem",
  speaker_0: "Danışan 1",
  speaker_1: "Danışan 2",
  unknown: "Rol təsdiqlənməyib",
};

function preciseTime(value: number) {
  const safe = Number.isFinite(value) ? Math.max(0, value) : 0;
  const minutes = Math.floor(safe / 60);
  const remainder = (safe % 60).toFixed(1).padStart(4, "0");
  return `${minutes}:${remainder}`;
}

function shortTime(value: number) {
  const safe = Number.isFinite(value) ? Math.max(0, value) : 0;
  const minutes = Math.floor(safe / 60);
  const seconds = Math.floor(safe % 60).toString().padStart(2, "0");
  return `${minutes}:${seconds}`;
}

function percent(value: number) {
  return `${Math.round(value * 100)}%`;
}

function vttTime(value: number) {
  const hours = Math.floor(value / 3600).toString().padStart(2, "0");
  const minutes = Math.floor((value % 3600) / 60).toString().padStart(2, "0");
  const seconds = (value % 60).toFixed(3).padStart(6, "0");
  return `${hours}:${minutes}:${seconds}`;
}

function timedWords(segment: ReviewSegment) {
  const measured = (segment.words ?? []).filter(
    (word) => Number.isFinite(word.start) && Number.isFinite(word.end) && Boolean(word.text.trim()),
  );
  if (measured.length) return measured;

  const tokens = segment.text.split(/\s+/u).filter(Boolean);
  const span = Math.max(0.01, segment.end - segment.start);
  return tokens.map((text, index) => ({
    text,
    start: segment.start + (span * index) / tokens.length,
    end: segment.start + (span * (index + 1)) / tokens.length,
    probability: null,
  }));
}

function privateApiUrl(endpoint: string, path: string, token: string) {
  const root = endpoint.endsWith("/") ? endpoint : `${endpoint}/`;
  const url = new URL(path.replace(/^\//, ""), root);
  url.searchParams.set("token", token);
  return url.toString();
}

function candidateTextForRange(
  segments: ReviewSegment[],
  start: number,
  end: number,
) {
  return segments
    .filter((segment) => Math.min(end, segment.end) > Math.max(start, segment.start))
    .map((segment) => segment.text.trim())
    .filter(Boolean)
    .join(" ");
}

function normalizeComparisonToken(value: string) {
  return value
    .toLocaleLowerCase("az")
    .replace(/[^a-zəğıöşüç0-9]+/giu, "")
    .trim();
}

function compareWords(referenceText: string, modelText: string) {
  const reference = referenceText.split(/\s+/u).filter(Boolean);
  const model = modelText.split(/\s+/u).filter(Boolean);
  const rows = reference.length + 1;
  const columns = model.length + 1;
  const lcs = Array.from({ length: rows }, () => Array<number>(columns).fill(0));
  for (let row = 1; row < rows; row += 1) {
    for (let column = 1; column < columns; column += 1) {
      lcs[row][column] = normalizeComparisonToken(reference[row - 1]) === normalizeComparisonToken(model[column - 1])
        ? lcs[row - 1][column - 1] + 1
        : Math.max(lcs[row - 1][column], lcs[row][column - 1]);
    }
  }
  const referenceMatched = Array(reference.length).fill(false) as boolean[];
  const modelMatched = Array(model.length).fill(false) as boolean[];
  let row = reference.length;
  let column = model.length;
  while (row > 0 && column > 0) {
    if (normalizeComparisonToken(reference[row - 1]) === normalizeComparisonToken(model[column - 1])) {
      referenceMatched[row - 1] = true;
      modelMatched[column - 1] = true;
      row -= 1;
      column -= 1;
    } else if (lcs[row - 1][column] >= lcs[row][column - 1]) {
      row -= 1;
    } else {
      column -= 1;
    }
  }
  const matched = referenceMatched.filter(Boolean).length;
  return {
    reference: reference.map((text, index) => ({ text, matched: referenceMatched[index] })),
    model: model.map((text, index) => ({ text, matched: modelMatched[index] })),
    matchRatio: reference.length ? matched / reference.length : model.length ? 0 : 1,
  };
}

function withCalculatedOverlaps(segments: AnnotationSegment[]) {
  const sorted = segments
    .map((segment) => ({ ...segment, start: Number(segment.start), end: Number(segment.end) }))
    .sort((left, right) => left.start - right.start);
  return sorted.map((segment, index) => ({
    ...segment,
    overlap: sorted.some((other, otherIndex) =>
      index !== otherIndex
      && Boolean(segment.role)
      && Boolean(other.role)
      && segment.role !== other.role
      && Math.min(segment.end, other.end) > Math.max(segment.start, other.start)),
  }));
}

function WaveformCanvas({
  audioUrl,
  currentTime,
  duration,
  regions,
  amplitudeScale = 1,
  onSeek,
}: WaveformProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [peaks, setPeaks] = useState<number[]>([]);
  const [hoverTime, setHoverTime] = useState<number | null>(null);
  const scrubbingRef = useRef(false);
  const lastScrubTimeRef = useRef(0);

  useEffect(() => {
    if (!audioUrl) return;
    const abort = new AbortController();
    let cancelled = false;

    async function decode() {
      try {
        const response = await fetch(audioUrl, { signal: abort.signal });
        if (!response.ok) return;
        const data = await response.arrayBuffer();
        const context = new AudioContext();
        try {
          const buffer = await context.decodeAudioData(data);
          const samples = buffer.getChannelData(0);
          const bucketCount = 520;
          const bucketSize = Math.max(1, Math.floor(samples.length / bucketCount));
          const next = Array.from({ length: bucketCount }, (_, index) => {
            const start = index * bucketSize;
            const end = Math.min(samples.length, start + bucketSize);
            let peak = 0;
            for (let sample = start; sample < end; sample += 1) {
              peak = Math.max(peak, Math.abs(samples[sample]));
            }
            return peak;
          });
          const ceiling = Math.max(0.01, ...next);
          if (!cancelled) setPeaks(next.map((value) => value / ceiling));
        } finally {
          void context.close();
        }
      } catch (error) {
        if (error instanceof DOMException && error.name === "AbortError") return;
      }
    }

    void decode();
    return () => {
      cancelled = true;
      abort.abort();
    };
  }, [audioUrl]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    function draw() {
      if (!canvas) return;
      const bounds = canvas.getBoundingClientRect();
      const ratio = window.devicePixelRatio || 1;
      const width = Math.max(1, Math.round(bounds.width * ratio));
      const height = Math.max(1, Math.round(bounds.height * ratio));
      if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width;
        canvas.height = height;
      }
      const context = canvas.getContext("2d");
      if (!context) return;
      context.clearRect(0, 0, width, height);

      for (const region of regions) {
        const start = duration ? (region.start / duration) * width : 0;
        const regionWidth = duration
          ? Math.max(2 * ratio, (region.duration_sec / duration) * width)
          : 0;
        context.fillStyle = "rgba(216, 149, 40, 0.12)";
        context.fillRect(start, 0, regionWidth, height);
      }

      const middle = height / 2;
      const progress = duration ? currentTime / duration : 0;
      const bars = peaks.length ? peaks : Array.from({ length: 180 }, () => 0.08);
      const step = width / bars.length;
      const barWidth = Math.max(1, step * 0.58);
      bars.forEach((peak, index) => {
        const x = index * step;
        const barHeight = Math.min(
          height * 0.94,
          Math.max(2 * ratio, peak * height * 0.72 * amplitudeScale),
        );
        const isPlayed = x / width <= progress;
        context.fillStyle = isPlayed ? "#5847e8" : "#c8c5f4";
        context.fillRect(x, middle - barHeight / 2, barWidth, barHeight);
      });
    }

    draw();
    const observer = new ResizeObserver(draw);
    observer.observe(canvas);
    return () => observer.disconnect();
  }, [amplitudeScale, currentTime, duration, peaks, regions]);

  function timeFromPointer(event: React.PointerEvent<HTMLCanvasElement>) {
    const bounds = event.currentTarget.getBoundingClientRect();
    const ratio = Math.min(1, Math.max(0, (event.clientX - bounds.left) / bounds.width));
    return ratio * duration;
  }

  return (
    <>
      <canvas
        ref={canvasRef}
        className="studio-waveform"
        role="slider"
        tabIndex={0}
        aria-label="Audio waveform zaman xətti"
        aria-valuemin={0}
        aria-valuemax={Math.round(duration)}
        aria-valuenow={Math.round(currentTime)}
        onPointerDown={(event) => {
          scrubbingRef.current = true;
          event.currentTarget.setPointerCapture(event.pointerId);
          const next = timeFromPointer(event);
          lastScrubTimeRef.current = next;
          setHoverTime(next);
          onSeek(next, true);
        }}
        onPointerMove={(event) => {
          const next = timeFromPointer(event);
          setHoverTime(next);
          if (scrubbingRef.current && event.buttons === 1) {
            lastScrubTimeRef.current = next;
            onSeek(next, false);
          }
        }}
        onPointerUp={(event) => {
          const next = lastScrubTimeRef.current;
          scrubbingRef.current = false;
          if (event.currentTarget.hasPointerCapture(event.pointerId)) {
            event.currentTarget.releasePointerCapture(event.pointerId);
          }
          setHoverTime(next);
          onSeek(next, true);
        }}
        onPointerCancel={() => { scrubbingRef.current = false; }}
        onPointerLeave={() => { if (!scrubbingRef.current) setHoverTime(null); }}
        onKeyDown={(event) => {
          if (event.key === "ArrowLeft") onSeek(Math.max(0, currentTime - 2), true);
          if (event.key === "ArrowRight") onSeek(Math.min(duration, currentTime + 2), true);
          if (event.key === "Home") onSeek(0, true);
          if (event.key === "End") onSeek(duration, true);
        }}
      />
      {hoverTime != null ? (
        <span
          className="studio-waveform-hover-time"
          style={{ left: `${duration ? (hoverTime / duration) * 100 : 0}%` }}
          aria-hidden="true"
        >
          {preciseTime(hoverTime)}
        </span>
      ) : null}
    </>
  );
}

export function TranscriptStudio({
  openCallId,
  calls,
  onClose,
  onSelectCall,
  onUpload,
}: {
  openCallId: string | null;
  calls: TranscriptStudioCall[];
  onClose: () => void;
  onSelectCall: (callId: string) => void;
  onUpload?: () => void;
}) {
  const [token, setToken] = useState("");
  const [manifest, setManifest] = useState<ReviewManifest | null>(null);
  const [selectedCallId, setSelectedCallId] = useState(openCallId ?? "");
  const [selectedModel, setSelectedModel] = useState("");
  const [currentTime, setCurrentTime] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [playbackRate, setPlaybackRate] = useState(1);
  const [volume, setVolume] = useState(0.85);
  const [query, setQuery] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [focusMode, setFocusMode] = useState(false);
  const [summaryOpen, setSummaryOpen] = useState(true);
  const [waveScale, setWaveScale] = useState(1);
  const [annotator, setAnnotator] = useState("owner");
  const [annotationRows, setAnnotationRows] = useState<AnnotationSegment[]>([]);
  const [annotationLoading, setAnnotationLoading] = useState(false);
  const [annotationState, setAnnotationState] = useState<"clean" | "dirty" | "saving" | "saved" | "error">("clean");
  const [annotationMessage, setAnnotationMessage] = useState("");
  const [comparisonRevealed, setComparisonRevealed] = useState(false);
  const [savedDraft, setSavedDraft] = useState(false);
  const [reviewProgress, setReviewProgress] = useState<ReviewProgress | null>(null);
  const audioRef = useRef<HTMLAudioElement>(null);
  const playUntilRef = useRef<number | null>(null);
  const transcriptRef = useRef<HTMLDivElement>(null);
  const closeRef = useRef<HTMLButtonElement>(null);

  const refreshReviewProgress = useCallback(async (reviewToken: string) => {
    try {
      const response = await fetch(
        privateApiUrl(defaultReviewEndpoint, "/api/progress", reviewToken),
        { cache: "no-store" },
      );
      if (response.ok) setReviewProgress((await response.json()) as ReviewProgress);
    } catch {
      // Progress is helpful, but annotation can continue if this small request fails.
    }
  }, []);

  const loadManifest = useCallback(
    async (reviewEndpoint: string, reviewToken: string) => {
      setLoading(true);
      setError("");
      try {
        const response = await fetch(
          privateApiUrl(reviewEndpoint, "/api/tasks", reviewToken),
          { cache: "no-store" },
        );
        if (!response.ok) throw new Error(`Review API ${response.status} qaytardı`);
        const next = (await response.json()) as ReviewManifest;
        if (next.private !== true || !next.calls.length || !next.model_names.length) {
          throw new Error("Private review manifest etibarsızdır");
        }
        setToken(reviewToken);
        setManifest(next);
        // Keep an already selected dashboard call. The private Gold manifest is
        // an optional second mode and must never replace the sound the user opened.
        setSelectedCallId((current) => current || next.calls[0].call_id);
        setSelectedModel(preferredReviewModel(next.model_names));
        setCurrentTime(0);
        await refreshReviewProgress(reviewToken);
      } catch (cause) {
        setManifest(null);
        setError(cause instanceof Error ? cause.message : "Review sessiyası açılmadı");
      } finally {
        setLoading(false);
      }
    },
    [refreshReviewProgress],
  );

  const connectLocalReview = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const sessionUrl = new URL("/api/session", defaultReviewEndpoint).toString();
      const response = await fetch(sessionUrl, { cache: "no-store" });
      if (!response.ok) throw new Error("Lokal review serveri cavab vermədi");
      const session = (await response.json()) as { token?: string };
      if (!session.token) throw new Error("Lokal sessiya açıla bilmədi");
      await loadManifest(defaultReviewEndpoint, session.token);
    } catch (cause) {
      setManifest(null);
      setError(
        cause instanceof Error ? cause.message : "Lokal review serveri tapılmadı",
      );
    } finally {
      setLoading(false);
    }
  }, [loadManifest]);

  useEffect(() => {
    const url = new URL(window.location.href);
    if (url.searchParams.has("review_api") || url.searchParams.has("review_token")) {
      url.searchParams.delete("review_api");
      url.searchParams.delete("review_token");
      window.history.replaceState({}, "", `${url.pathname}${url.search}${url.hash}`);
    }
    const timer = window.setTimeout(() => {
      void connectLocalReview();
    }, 0);
    return () => window.clearTimeout(timer);
  }, [connectLocalReview]);

  useEffect(() => {
    if (!openCallId) return;
    const timer = window.setTimeout(() => {
      setSelectedCallId(openCallId);
      setCurrentTime(0);
      setQuery("");
      closeRef.current?.focus();
    }, 0);
    return () => window.clearTimeout(timer);
  }, [openCallId]);

  useEffect(() => {
    if (!openCallId) return;
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    function handleKey(event: KeyboardEvent) {
      if (event.key === "Escape") onClose();
      if (event.code === "Space" && event.target === document.body) {
        event.preventDefault();
        const audio = audioRef.current;
        if (!audio) return;
        if (audio.paused) void audio.play();
        else audio.pause();
      }
    }
    window.addEventListener("keydown", handleKey);
    return () => {
      document.body.style.overflow = previousOverflow;
      window.removeEventListener("keydown", handleKey);
    };
  }, [onClose, openCallId]);

  const reviewCall = useMemo(
    () => manifest?.calls.find((call) => call.call_id === selectedCallId),
    [manifest, selectedCallId],
  );
  const selectedCall = useMemo<TranscriptStudioCall | undefined>(() => {
    const direct = calls.find((call) => call.id === selectedCallId);
    if (direct) return direct;
    if (reviewCall) return {
      id: reviewCall.call_id,
      duration_sec: reviewCall.audio_duration_sec,
      speech_duration_sec: reviewCall.audio_duration_sec,
      sample_rate_hz: 8000,
      overlap_sec: 0,
      overlap_pct: 0,
      selected_pass: "human-review",
      selected_model: "production-anchor",
      selected_quality: {
        decision: "review_required",
        score: 0,
        critical: [],
        warnings: ["ENSEMBLE_REQUIRES_HUMAN_GOLD"],
        metrics: {
          mean_word_probability: null,
          low_confidence_word_ratio: 0,
          word_count: 0,
        },
      },
      uncertainty_regions: [],
    };
    return calls.find((call) => call.id === openCallId) ?? calls[0];
  }, [calls, openCallId, reviewCall, selectedCallId]);
  const availableModels = useMemo(
    () => Object.keys(reviewCall?.candidates ?? {}),
    [reviewCall],
  );
  const effectiveSelectedModel = availableModels.includes(selectedModel)
    ? selectedModel
    : preferredReviewModel(availableModels);
  const selectedRoleIdentity =
    reviewCall?.candidate_role_identity?.[effectiveSelectedModel];
  const selectedCandidateMetadata =
    reviewCall?.candidate_metadata?.[effectiveSelectedModel];
  const roleAuditLabel = selectedRoleIdentity?.verified
    ? "Gold ilə təsdiqlənmiş rol"
    : selectedRoleIdentity?.source?.includes("three_model_text_role_consensus")
      ? `3-model rol konsensusu · ${selectedRoleIdentity.role_review_segment_count ?? 0} review`
      : selectedRoleIdentity?.source?.includes("transferred")
      ? "Hibrid rol hizalaması · review"
      : selectedRoleIdentity?.provider_native_labels_returned
        ? "Provider agent/customer · targeted Gold ölçümü var"
        : "";
  const hasEmbeddedData = useMemo(() => {
    return calls.some((c) => Boolean(c.transcript_segments || c.audio_url));
  }, [calls]);
  const isAnnotationMode = Boolean(reviewCall && manifest);

  useEffect(() => {
    if (!reviewCall || !token || !/^[A-Za-z0-9][A-Za-z0-9._-]{1,63}$/.test(annotator)) return;
    let cancelled = false;
    const localKey = `azcall-gold-draft-v2:${reviewCall.source_id}:${annotator}`;

    async function loadAnnotation() {
      setAnnotationLoading(true);
      setAnnotationMessage("");
      setComparisonRevealed(false);
      let rows: AnnotationSegment[] = (reviewCall?.review_rows ?? []).map((row) => ({
        start: Number(row.start),
        end: Number(row.end),
        role: "",
        text: "",
        overlap: false,
        unintelligible: false,
      }));
      let restoredFromServer = false;
      let revealed = false;
      try {
        const response = await fetch(
          privateApiUrl(
            defaultReviewEndpoint,
            `/api/gold/${reviewCall?.call_id}?annotator=${encodeURIComponent(annotator)}`,
            token,
          ),
          { cache: "no-store" },
        );
        if (response.ok) {
          const draft = (await response.json()) as GoldDraft;
          rows = draft.segments.map((segment) => ({ ...segment }));
          restoredFromServer = true;
          revealed = Boolean(draft.annotation_provenance?.model_candidates_revealed);
        } else if (response.status !== 404) {
          const body = (await response.json()) as { error?: string };
          throw new Error(body.error ?? "Qaralama yüklənmədi");
        }
      } catch (cause) {
        if (!cancelled) {
          setAnnotationMessage(cause instanceof Error ? cause.message : "Qaralama yüklənmədi");
          setAnnotationState("error");
        }
      }

      try {
        const local = JSON.parse(window.localStorage.getItem(localKey) ?? "null") as {
          segments?: AnnotationSegment[];
          model_candidates_revealed?: boolean;
        } | null;
        if (local?.segments?.length) {
          rows = local.segments;
          revealed = Boolean(local.model_candidates_revealed);
          restoredFromServer = false;
        }
      } catch {
        // Browser storage is optional; the server save still works.
      }

      if (cancelled) return;
      setAnnotationRows(withCalculatedOverlaps(rows));
      setComparisonRevealed(revealed);
      setSavedDraft(restoredFromServer);
      setAnnotationState(restoredFromServer ? "saved" : rows.some((row) => row.text || row.role) ? "dirty" : "clean");
      if (restoredFromServer) setAnnotationMessage("Əvvəl saxladığınız mətn açıldı.");
      setAnnotationLoading(false);
    }

    const timer = window.setTimeout(() => { void loadAnnotation(); }, 0);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [annotator, reviewCall, token]);

  const segments = useMemo(() => {
    if (isAnnotationMode) {
      return annotationRows.map((segment) => ({
        start: segment.start,
        end: segment.end,
        role: segment.role || "unknown",
        text: segment.text,
      })) as ReviewSegment[];
    }
    if (reviewCall?.candidates[effectiveSelectedModel]) {
      return reviewCall.candidates[effectiveSelectedModel];
    }
    if (selectedCall?.transcript_segments) {
      return selectedCall.transcript_segments;
    }
    return [];
  }, [annotationRows, effectiveSelectedModel, isAnnotationMode, reviewCall, selectedCall]);
  const displayedSegments = useMemo(() => {
    const normalized = query.trim().toLocaleLowerCase("az");
    return segments
      .map((segment, index) => ({ segment, index }))
      .filter(({ segment }) =>
        normalized ? segment.text.toLocaleLowerCase("az").includes(normalized) : true,
      );
  }, [query, segments]);
  const activeIndex = segments.findIndex(
    (segment) => currentTime >= segment.start && currentTime < segment.end,
  );
  const activeSegment = activeIndex >= 0 ? segments[activeIndex] : segments[0];
  const duration = reviewCall?.audio_duration_sec ?? selectedCall?.duration_sec ?? 0;
  const audioUrl = useMemo(() => {
    if (reviewCall && token) {
      return privateApiUrl(defaultReviewEndpoint, `/api/audio/${reviewCall.call_id}`, token);
    }
    if (selectedCall?.audio_url) {
      return selectedCall.audio_url;
    }
    return "";
  }, [reviewCall, token, selectedCall]);
  const systemSegments = useMemo(
    () => reviewCall?.candidates[effectiveSelectedModel] ?? [],
    [effectiveSelectedModel, reviewCall],
  );
  const comparisonAccuracy = useMemo(() => {
    if (!comparisonRevealed || !annotationRows.length) return null;
    let matched = 0;
    let total = 0;
    for (const row of annotationRows) {
      if (row.unintelligible) continue;
      const comparison = compareWords(
        row.text,
        candidateTextForRange(systemSegments, row.start, row.end),
      );
      matched += comparison.reference.filter((word) => word.matched).length;
      total += comparison.reference.length;
    }
    return total ? matched / total : null;
  }, [annotationRows, comparisonRevealed, systemSegments]);
  const captionsUrl = useMemo(() => {
    const cues = segments.map(
      (segment, index) =>
        `${index + 1}\n${vttTime(segment.start)} --> ${vttTime(segment.end)}\n${segment.text}`,
    );
    return `data:text/vtt;charset=utf-8,${encodeURIComponent(`WEBVTT\n\n${cues.join("\n\n")}`)}`;
  }, [segments]);

  useEffect(() => {
    if (isAnnotationMode || activeIndex < 0 || query) return;
    const container = transcriptRef.current;
    const active = container?.querySelector<HTMLElement>(
      `[data-segment-index="${activeIndex}"]`,
    );
    if (!container || !active) return;
    const top = active.offsetTop;
    const bottom = top + active.offsetHeight;
    const viewportTop = container.scrollTop;
    const viewportBottom = viewportTop + container.clientHeight;
    if (top < viewportTop) container.scrollTo({ top: Math.max(0, top - 12), behavior: "smooth" });
    if (bottom > viewportBottom) container.scrollTo({ top: bottom - container.clientHeight + 12, behavior: "smooth" });
  }, [activeIndex, isAnnotationMode, query]);

  if (!openCallId || !selectedCall) return null;

  const status = decisionMeta[selectedCall.selected_quality.decision];
  const findings = [
    ...selectedCall.selected_quality.critical,
    ...selectedCall.selected_quality.warnings,
  ];

  function changeCall(callId: string) {
    audioRef.current?.pause();
    setIsPlaying(false);
    setSelectedCallId(callId);
    setCurrentTime(0);
    setQuery("");
    if (calls.some((call) => call.id === callId)) onSelectCall(callId);
  }

  function seek(time: number, autoplay = false, stopAt: number | null = null) {
    const next = Math.min(duration, Math.max(0, time));
    const audio = audioRef.current;
    if (!audio) return;
    playUntilRef.current = stopAt;
    const applySeek = () => {
      audio.currentTime = next;
      setCurrentTime(next);
      if (autoplay) {
        void audio.play().catch(() => setIsPlaying(false));
      }
    };
    if (audio.readyState === 0) {
      audio.addEventListener("loadedmetadata", applySeek, { once: true });
      audio.load();
      return;
    }
    applySeek();
  }

  function togglePlayback() {
    const audio = audioRef.current;
    if (!audio) return;
    if (audio.paused) {
      playUntilRef.current = null;
      void audio.play();
    } else {
      playUntilRef.current = null;
      audio.pause();
    }
  }

  function playAnnotationRange(start: number, end: number) {
    const audio = audioRef.current;
    if (!audio) return;
    if (!audio.paused && audio.currentTime >= start && audio.currentTime < end) {
      playUntilRef.current = null;
      audio.pause();
      return;
    }
    seek(start, true, end);
  }

  function persistLocalAnnotation(
    nextRows: AnnotationSegment[],
    revealed = comparisonRevealed,
  ) {
    if (!reviewCall || !annotator) return;
    try {
      window.localStorage.setItem(
        `azcall-gold-draft-v2:${reviewCall.source_id}:${annotator}`,
        JSON.stringify({
          source_id: reviewCall.source_id,
          annotator,
          model_candidates_revealed: revealed,
          segments: nextRows,
        }),
      );
    } catch {
      // A disabled localStorage does not block the explicit server save.
    }
  }

  function changeAnnotationRows(nextRows: AnnotationSegment[]) {
    const normalized = withCalculatedOverlaps(nextRows);
    setAnnotationRows(normalized);
    setAnnotationState("dirty");
    setAnnotationMessage("Dəyişiklik var — saxlayın.");
    persistLocalAnnotation(normalized);
  }

  function updateAnnotationRow(
    index: number,
    patch: Partial<AnnotationSegment>,
  ) {
    changeAnnotationRows(annotationRows.map((row, rowIndex) =>
      rowIndex === index ? { ...row, ...patch } : row));
  }

  function addAnnotationRow(afterIndex: number) {
    const current = annotationRows[afterIndex];
    const nextStart = current?.end ?? 0;
    const nextEnd = Math.min(duration, nextStart + 1.5);
    const next = [...annotationRows];
    next.splice(afterIndex + 1, 0, {
      start: nextStart,
      end: nextEnd > nextStart ? nextEnd : nextStart + 0.5,
      role: current?.role ?? "",
      text: "",
      overlap: false,
      unintelligible: false,
    });
    changeAnnotationRows(next);
  }

  async function saveAnnotation() {
    if (!reviewCall || !token) return;
    if (!/^[A-Za-z0-9][A-Za-z0-9._-]{1,63}$/.test(annotator)) {
      setAnnotationState("error");
      setAnnotationMessage("Ad üçün ən azı 2 hərf yazın. Məsələn: arif");
      return;
    }
    const normalized = withCalculatedOverlaps(annotationRows);
    const invalidIndex = normalized.findIndex((row) =>
      !Number.isFinite(row.start)
      || !Number.isFinite(row.end)
      || row.start < 0
      || row.end <= row.start
      || !row.role
      || (!row.unintelligible && !row.text.trim()));
    if (invalidIndex >= 0) {
      setAnnotationState("error");
      setAnnotationMessage(`Hissə ${invalidIndex + 1}: rol və mətn yazılmalıdır. Eşidilmirsə “Eşidilmir” seçin.`);
      return;
    }

    setAnnotationState("saving");
    setAnnotationMessage("Saxlanır…");
    persistLocalAnnotation(normalized);
    try {
      const response = await fetch(
        privateApiUrl(defaultReviewEndpoint, `/api/gold/${reviewCall.call_id}`, token),
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            annotator,
            model_candidates_revealed: comparisonRevealed,
            segments: normalized,
          }),
        },
      );
      const body = (await response.json()) as { file?: string; error?: string };
      if (!response.ok) throw new Error(body.error ?? "Mətn saxlanmadı");
      try {
        window.localStorage.removeItem(`azcall-gold-draft-v2:${reviewCall.source_id}:${annotator}`);
      } catch {
        // Server copy is already durable.
      }
      setAnnotationRows(normalized);
      setSavedDraft(true);
      setAnnotationState("saved");
      setAnnotationMessage(comparisonRevealed
        ? "Saxlandı. Sistem cavabı görüldüyü üçün bu nüsxə təlim üçündür."
        : "Əla — mətn kor yoxlama kimi təhlükəsiz saxlandı.");
      await refreshReviewProgress(token);
    } catch (cause) {
      setAnnotationState("error");
      setAnnotationMessage(`${cause instanceof Error ? cause.message : "Mətn saxlanmadı"}. Lokal qaralama qorunur.`);
    }
  }

  function revealComparison() {
    if (!savedDraft || annotationState !== "saved") {
      setAnnotationState("error");
      setAnnotationMessage("Əvvəl öz eşitdiyiniz mətni saxlayın, sonra sistemlə müqayisəni açın.");
      return;
    }
    setComparisonRevealed(true);
    setAnnotationMessage("Sistem cavabı açıldı. Yaşıl sözlər uyğun, qırmızı sözlər fərqlidir.");
  }

  const reviewCallIndex = manifest?.calls.findIndex((call) => call.call_id === selectedCallId) ?? -1;
  const savedCount = reviewProgress?.draft_counts?.[annotator] ?? 0;
  const reviewCallCount = reviewProgress?.call_count ?? manifest?.call_count ?? 0;
  const qualityReviewCallIds = reviewProgress?.quality_review_call_ids?.[annotator] ?? [];
  const currentQualityWarnings = reviewProgress?.quality_warnings?.[annotator]?.[selectedCallId] ?? [];

  function moveReviewCall(direction: -1 | 1) {
    if (!manifest?.calls.length) return;
    const nextIndex = (reviewCallIndex + direction + manifest.calls.length) % manifest.calls.length;
    changeCall(manifest.calls[nextIndex].call_id);
  }

  function moveToNextQualityReview() {
    if (!qualityReviewCallIds.length) return;
    const currentIndex = qualityReviewCallIds.indexOf(selectedCallId);
    const nextIndex = currentIndex < 0
      ? 0
      : (currentIndex + 1) % qualityReviewCallIds.length;
    changeCall(qualityReviewCallIds[nextIndex]);
  }

  return (
    <div className="studio-backdrop">
      <section
        className={`transcript-studio studio-v3 ${isAnnotationMode ? "is-annotation" : ""} ${focusMode ? "is-focus" : ""} ${isPlaying ? "is-playing" : ""}`}
        role="dialog"
        aria-modal="true"
        aria-label={`${selectedCall.id.replace("_", " ").toUpperCase()} transkript studiyası`}
      >
        {!manifest && !hasEmbeddedData ? (
          <div className="studio-v3-connect">
            <div className="studio-connect-copy">
              <span><Waveform size={22} weight="duotone" /></span>
              <p className="eyebrow">Lokal audio servisi</p>
              <h2>{loading ? "Audio hazırlanır" : "Servisə bağlantı yoxdur"}</h2>
              <p>Public benchmark transkript və audio saxlamır.</p>
            </div>
            <div className="studio-local-service">
              <span className={loading ? "loading" : ""}>
                <SpinnerGap size={18} />
              </span>
              <div>
                <strong>{loading ? "127.0.0.1:8766 yoxlanılır" : "Review server işləməlidir"}</strong>
                <small>{error || "Dashboard avtomatik qoşulacaq"}</small>
              </div>
              <button type="button" disabled={loading} onClick={() => void connectLocalReview()}>
                <SpinnerGap size={14} /> Yenidən yoxla
              </button>
            </div>
          </div>
        ) : (
          <>
            <div className="studio-v3-frame">
              <nav className="studio-v3-rail" aria-label="Studio naviqasiyası">
                <div className="studio-v3-brand">
                  <span><Waveform size={25} weight="duotone" /></span>
                  <strong>AzCall</strong>
                </div>
                <div className="studio-v3-nav-group">
                  <button type="button" onClick={onClose}>
                    <PhoneCall size={20} /> <span>Zənglər</span>
                  </button>
                  <button
                    type="button"
                    className={summaryOpen ? "subtle-active" : ""}
                    onClick={() => setSummaryOpen((value) => !value)}
                  >
                    <ChartBar size={20} /> <span>Analiz</span>
                  </button>
                  <button type="button" className="active" aria-current="page">
                    <FileText size={20} /> <span>Transkript</span>
                  </button>
                </div>
                <div className="studio-v3-rail-bottom">
                  <button type="button" aria-label="Kömək" title="Kömək"><Question size={20} /></button>
                  <button type="button" aria-label="Ayarlar" title="Ayarlar"><Gear size={20} /></button>
                  <button type="button" aria-label="Çıxış" title="Çıxış"><SignOut size={20} /></button>
                </div>
              </nav>

              <section className="studio-v3-transcript-pane">
                <header className="studio-v3-heading">
                  <div className="studio-v3-heading-row">
                    <button ref={closeRef} type="button" className="studio-v3-back" onClick={onClose}>
                      <ArrowLeft size={17} /> Zənglərə qayıt
                    </button>
                    <div className="studio-v3-heading-actions">
                      {onUpload ? (
                        <button type="button" className="studio-v3-upload" onClick={onUpload}>
                          <UploadSimple size={18} /> Yeni səs
                        </button>
                      ) : null}
                      <button type="button" className="studio-v3-close" aria-label="Studiyanı bağla" title="Bağla" onClick={onClose}>
                        <X size={18} />
                      </button>
                    </div>
                  </div>
                  <h1>{isAnnotationMode ? `Səs ${reviewCallIndex + 1} / ${reviewCallCount}` : selectedCall.id.replaceAll("_", " ").toUpperCase()}</h1>
                  <div className="studio-v3-meta">
                    <span>{shortTime(duration)}</span><i />
                    <span>{selectedCall.sample_rate_hz / 1000} kHz audio</span><i />
                    <span>ID: {selectedCall.id.slice(-8)}</span>
                    <span className={`studio-v3-status ${isAnnotationMode ? "review" : status.className}`}>
                      {isAnnotationMode ? "Sizin yoxlamanız" : status.label}
                    </span>
                  </div>
                  {isAnnotationMode ? (
                    <>
                      <div className="studio-v3-annotation-bar">
                      <label className="studio-v3-annotator">
                        <UserCircle size={18} />
                        <span>Yoxlayan</span>
                        <input
                          value={annotator}
                          maxLength={64}
                          aria-label="Yoxlayan şəxsin adı"
                          onChange={(event) => setAnnotator(event.target.value.replace(/\s+/gu, "-"))}
                        />
                      </label>
                      <span className="studio-v3-progress"><Check size={15} /> {savedCount}/{reviewCallCount} səs saxlanıb</span>
                      {qualityReviewCallIds.length ? (
                        <button
                          type="button"
                          className="studio-v3-quality-queue"
                          onClick={moveToNextQualityReview}
                        >
                          <Warning size={15} /> {qualityReviewCallIds.length} səsi təkrar yoxla
                        </button>
                      ) : savedCount === reviewCallCount && reviewCallCount > 0 ? (
                        <span className="studio-v3-quality-clean"><ShieldCheck size={15} /> Hamısı təmizdir</span>
                      ) : null}
                      <div className="studio-v3-call-nav">
                        <button type="button" onClick={() => moveReviewCall(-1)}>← Əvvəlki</button>
                        <button type="button" onClick={() => moveReviewCall(1)}>Növbəti →</button>
                      </div>
                      <button
                        type="button"
                        className="studio-v3-compare"
                        disabled={!savedDraft || annotationState !== "saved" || comparisonRevealed}
                        onClick={revealComparison}
                      >
                        <Eye size={17} /> {comparisonRevealed ? "Müqayisə açıqdır" : "Sistemlə müqayisə et"}
                      </button>
                      <button
                        type="button"
                        className="studio-v3-save"
                        disabled={annotationLoading || annotationState === "saving"}
                        onClick={() => void saveAnnotation()}
                      >
                        {annotationState === "saving" ? <SpinnerGap className="spin" size={17} /> : <FloppyDisk size={17} />}
                        Saxla
                      </button>
                      </div>
                      <p className="studio-v3-gold-guide">Hər sətirdə yalnız həmin şəxsin eşitdiyiniz bütün sözlərini bir dəfə yazın. Eyni sözü başqa sətirdə təkrarlamayın; eşidilmirsə “Eşidilmir” seçin.</p>
                      {currentQualityWarnings.length ? (
                        <div className="studio-v3-quality-warnings" role="status">
                          <strong><Warning size={16} /> Bu səsdə bunları yenidən yoxlayın</strong>
                          {currentQualityWarnings.map((warning, warningIndex) => {
                            const rows = warning.segment_indices.map((index) => index + 1);
                            const firstRow = annotationRows[warning.segment_indices[0]];
                            return (
                              <button
                                type="button"
                                key={`${warning.code}-${warningIndex}`}
                                onClick={() => {
                                  if (firstRow) playAnnotationRange(firstRow.start, firstRow.end);
                                }}
                              >
                                <span>Sətir {rows.join(" və ")}</span>
                                <p>{warning.message}{warning.shared_phrase ? ` “${warning.shared_phrase}”` : ""}</p>
                              </button>
                            );
                          })}
                        </div>
                      ) : null}
                    </>
                  ) : (
                    <div className="studio-v3-tools">
                      <label className="studio-v3-search">
                        <MagnifyingGlass size={19} />
                        <input
                          type="search"
                          value={query}
                          placeholder="Transkriptdə axtar"
                          onChange={(event) => setQuery(event.target.value)}
                        />
                        <kbd>⌘K</kbd>
                      </label>
                      <button type="button" aria-label="Zəngi yadda saxla" title="Yadda saxla"><BookmarkSimple size={20} /></button>
                      <button type="button" aria-label="Transkript filtrləri" title="Filtrlər"><SlidersHorizontal size={20} /></button>
                    </div>
                  )}
                </header>

                <div
                  className="studio-v3-now-playing"
                  aria-live="polite"
                  style={{
                    "--listen-progress": `${duration ? Math.min(100, Math.max(0, (currentTime / duration) * 100)) : 0}%`,
                  } as CSSProperties}
                >
                  <strong>{isAnnotationMode ? "Dinləyin və yazın" : "İndi səslənir"}</strong>
                  <span className={`role-dot ${activeSegment?.role === "customer" || activeSegment?.role === "speaker_1" ? "customer" : "operator"}`} />
                  <b>{activeSegment ? roleLabels[activeSegment.role] : "Danışan"}</b>
                  <time>{preciseTime(currentTime)} / {preciseTime(duration)}</time>
                  <i />
                  <p>{activeSegment?.text || (isAnnotationMode ? "Bu hissədə eşitdiyiniz bütün sözləri olduğu kimi yazın; eşidilmirsə «Eşidilmir» seçin." : "Səs axınına başlamaq üçün sözə və ya dalğaya klikləyin.")}</p>
                  <Waveform size={19} weight="duotone" />
                </div>

                <div className="studio-v3-transcript" ref={transcriptRef}>
                  {isAnnotationMode ? (
                    annotationLoading ? (
                      <div className="studio-v3-annotation-loading"><SpinnerGap className="spin" size={22} /> Mətn sahələri hazırlanır…</div>
                    ) : annotationRows.length ? annotationRows.map((row, index) => {
                      const modelText = candidateTextForRange(systemSegments, row.start, row.end);
                      const comparison = compareWords(row.text, modelText);
                      const writtenWordCount = row.text.trim().split(/\s+/u).filter(Boolean).length;
                      const needsCompletenessCheck = !row.unintelligible
                        && row.end - row.start >= 4
                        && writtenWordCount / (row.end - row.start) < 0.55;
                      return (
                        <article
                          key={`${row.start}-${row.end}-${index}`}
                          data-segment-index={index}
                          className={`studio-v3-annotation-row ${index === activeIndex ? "active" : ""}`}
                        >
                          <div className="studio-v3-annotation-time">
                            <button type="button" onClick={() => playAnnotationRange(row.start, row.end)} aria-label={`${preciseTime(row.start)}-${preciseTime(row.end)} hissəsini dinlə`}>
                              {index === activeIndex && isPlaying ? <Pause size={15} weight="fill" /> : <Play size={15} weight="fill" />}
                            </button>
                            <label>Başlanğıc<input type="number" min="0" step="0.1" value={row.start} onChange={(event) => updateAnnotationRow(index, { start: Number(event.target.value) })} /></label>
                            <label>Son<input type="number" min="0" step="0.1" value={row.end} onChange={(event) => updateAnnotationRow(index, { end: Number(event.target.value) })} /></label>
                          </div>
                          <div className="studio-v3-annotation-editor">
                            <div className="studio-v3-annotation-fields">
                              <label>
                                <span>Kim danışır?</span>
                                <select value={row.role} onChange={(event) => updateAnnotationRow(index, { role: event.target.value as AnnotationRole })}>
                                  <option value="">Seçin</option>
                                  <option value="operator">Operator</option>
                                  <option value="customer">Müştəri</option>
                                  <option value="system">Avtomatik sistem</option>
                                </select>
                              </label>
                              <label className="studio-v3-unintelligible">
                                <input type="checkbox" checked={row.unintelligible} onChange={(event) => updateAnnotationRow(index, { unintelligible: event.target.checked })} />
                                Eşidilmir
                              </label>
                              {row.overlap ? <span className="studio-v3-overlap">Eyni anda danışırlar</span> : null}
                            </div>
                            <textarea
                              value={row.text}
                              disabled={row.unintelligible}
                              placeholder={row.unintelligible ? "Bu hissə eşidilmir" : "Eşitdiyinizi burada yazın…"}
                              aria-label={`Hissə ${index + 1} üçün düzgün mətn`}
                              onFocus={() => seek(row.start, false)}
                              onChange={(event) => updateAnnotationRow(index, { text: event.target.value })}
                              onKeyDown={(event) => {
                                if ((event.metaKey || event.ctrlKey) && event.key === "Enter") void saveAnnotation();
                              }}
                            />
                            {needsCompletenessCheck ? (
                              <p className="studio-v3-gold-warning"><Warning size={14} /> Bu uzun hissədə az söz var. Tam eşitdiyinizə əminsinizsə saxlayın; yoxsa bir də dinləyin.</p>
                            ) : null}
                            {comparisonRevealed ? (
                              <div className="studio-v3-comparison">
                                <div className="studio-v3-comparison-heading">
                                  <span>Sistemin yazdığı</span>
                                  <strong>{Math.round(comparison.matchRatio * 100)}% söz uyğunluğu</strong>
                                </div>
                                <p className="studio-v3-model-words">
                                  {comparison.model.length ? comparison.model.map((word, wordIndex) => (
                                    <span key={`${word.text}-${wordIndex}`} className={word.matched ? "match" : "wrong"}>{word.text}</span>
                                  )) : <em>Sistem bu hissəni boş buraxıb.</em>}
                                </p>
                                {comparison.reference.some((word) => !word.matched) ? (
                                  <p className="studio-v3-missed-words"><b>Sistemdə çatmayan:</b> {comparison.reference.filter((word) => !word.matched).map((word) => word.text).join(" ")}</p>
                                ) : null}
                              </div>
                            ) : null}
                          </div>
                          <div className="studio-v3-annotation-actions">
                            <button type="button" onClick={() => addAnnotationRow(index)} title="Altına yeni hissə əlavə et" aria-label="Yeni hissə əlavə et"><Plus size={16} /></button>
                            <button type="button" disabled={annotationRows.length === 1} onClick={() => changeAnnotationRows(annotationRows.filter((_, rowIndex) => rowIndex !== index))} title="Bu hissəni sil" aria-label="Bu hissəni sil"><Trash size={16} /></button>
                          </div>
                        </article>
                      );
                    }) : (
                      <div className="studio-empty-search">Bu səs üçün hissə tapılmadı.</div>
                    )
                  ) : displayedSegments.length ? displayedSegments.map(({ segment, index }) => (
                    <article
                      key={`${segment.start}-${segment.end}-${index}`}
                      data-segment-index={index}
                      className={`studio-transcript-row ${index === activeIndex ? "active" : ""}`}
                      aria-current={index === activeIndex ? "true" : undefined}
                    >
                      <span className="studio-segment-time">
                        {preciseTime(segment.start)}<br />{preciseTime(segment.end)}
                      </span>
                      <span className="studio-segment-content">
                        <span className={`studio-segment-role ${segment.role}`}>
                          <i /> {roleLabels[segment.role]}
                        </span>
                        <span className="studio-segment-copy">
                          {timedWords(segment).map((word, wordIndex) => {
                            const wordStart = word.start;
                            const wordEnd = word.end;
                            const activeWord = index === activeIndex && currentTime >= wordStart && currentTime < wordEnd;
                            return (
                              <button
                                type="button"
                                key={`${word.text}-${wordStart}-${wordIndex}`}
                                className={`studio-word ${activeWord ? "active-word" : ""}`}
                                data-word-start={wordStart}
                                title={`${preciseTime(wordStart)}-dan dinlə`}
                                aria-label={`${word.text}, ${preciseTime(wordStart)}-dan dinlə`}
                                onClick={() => seek(wordStart, true)}
                              >
                                {word.text}
                              </button>
                            );
                          })}
                        </span>
                      </span>
                      <button
                        type="button"
                        className="studio-segment-play"
                        aria-label={`${preciseTime(segment.start)}-dan seqmenti dinlə`}
                        onClick={() => seek(segment.start, true)}
                      >
                        {index === activeIndex && isPlaying
                          ? <Pause size={15} weight="fill" />
                          : <Play size={15} weight="fill" />}
                      </button>
                    </article>
                  )) : (
                    <div className="studio-empty-search">Uyğun transkript hissəsi tapılmadı.</div>
                  )}
                </div>

                {isAnnotationMode ? (
                  <div className={`studio-v3-annotation-status ${annotationState}`} role="status" aria-live="polite">
                    <span>
                      {annotationState === "saved" ? <Check size={16} /> : annotationState === "error" ? <Warning size={16} /> : <LockKey size={16} />}
                      {annotationMessage || "Model mətni gizlidir. Əvvəl yalnız eşitdiyinizi yazın."}
                    </span>
                    {comparisonAccuracy != null ? <strong>Bu səsdə söz uyğunluğu: {Math.round(comparisonAccuracy * 100)}%</strong> : null}
                  </div>
                ) : null}

                <section className={`studio-v3-summary ${summaryOpen ? "is-open" : ""}`}>
                  <button type="button" onClick={() => setSummaryOpen((value) => !value)} aria-expanded={summaryOpen}>
                    <span><FileText size={18} weight="duotone" /></span>
                    <div><strong>{isAnnotationMode ? "Yoxlama vəziyyəti" : "Zəng detalları"}</strong><small>{isAnnotationMode ? `${savedCount}/${reviewCallCount} səs hazırdır` : "Keyfiyyət, risk və model məlumatı"}</small></div>
                    <CaretDown size={18} />
                  </button>
                  {summaryOpen ? (
                    <div className="studio-v3-summary-content">
                      <div><span>{isAnnotationMode ? "Saxlanıb" : "Keyfiyyət"}</span><strong>{isAnnotationMode ? `${savedCount}/${reviewCallCount}` : percent(selectedCall.selected_quality.score)}</strong></div>
                      <div><span>{isAnnotationMode ? "Hazırkı səs" : "Risk intervalı"}</span><strong>{isAnnotationMode ? `${reviewCallIndex + 1}` : selectedCall.uncertainty_regions.length}</strong></div>
                      <label>
                        <span>Zəng</span>
                        <select value={selectedCallId} onChange={(event) => changeCall(event.target.value)}>
                          {(isAnnotationMode && manifest
                            ? manifest.calls
                            : calls.map((call) => ({ call_id: call.id }))).map((call) => (
                            <option key={call.call_id} value={call.call_id}>{call.call_id.replaceAll("_", " ").toUpperCase()}</option>
                          ))}
                        </select>
                      </label>
                      <label className={isAnnotationMode && !comparisonRevealed ? "hidden" : ""}>
                        <span>Model çıxışı</span>
                        <select
                          value={effectiveSelectedModel}
                          disabled={!availableModels.length}
                          onChange={(event) => setSelectedModel(event.target.value)}
                        >
                          {(availableModels.length ? availableModels : ["adaptive"]).map((model) => (
                            <option key={model} value={model}>{compactModelName(model)}</option>
                          ))}
                        </select>
                      </label>
                      <span className="studio-v3-private"><LockKey size={14} /> {isAnnotationMode ? "Private Gold API" : "Production audio"}</span>
                    </div>
                  ) : null}
                </section>
              </section>

              <aside className="studio-v3-audio-inspector">
                <header className="studio-v3-audio-header">
                  <button
                    type="button"
                    className="studio-v3-focus-toggle"
                    aria-pressed={focusMode}
                    onClick={() => setFocusMode((value) => !value)}
                  >
                    <Headphones size={19} weight="duotone" /> Fokus
                    <span aria-hidden="true"><i /></span>
                  </button>
                  <button type="button" aria-label="Audio inspectoru yığ" title="Yığ"><CaretDown size={17} /></button>
                </header>

                <div className="studio-v3-audio-clock">
                  <strong>{preciseTime(currentTime)}</strong><span>/ {preciseTime(duration)}</span>
                  <label>
                    Sürət
                    <select
                      value={playbackRate}
                      onChange={(event) => {
                        const next = Number(event.target.value);
                        setPlaybackRate(next);
                        if (audioRef.current) audioRef.current.playbackRate = next;
                      }}
                    >
                      {[0.75, 1, 1.25, 1.5, 2].map((rate) => <option key={rate} value={rate}>{rate}×</option>)}
                    </select>
                  </label>
                </div>

                <section className="studio-v3-timeline" aria-label="Audio timeline">
                  <div className="studio-v3-ruler">
                    {[0, 0.25, 0.5, 0.75, 1].map((mark) => (
                      <span key={mark} style={{ left: `${mark * 100}%` }}>{shortTime(duration * mark)}</span>
                    ))}
                  </div>
                  <div className="studio-v3-moments" aria-label="Zəng anları">
                    {[
                      [0.28, "Maraq", "interest"],
                      [0.58, "Etiraz", "objection"],
                      [0.86, "Nəticə", "result"],
                    ].map(([point, label, tone]) => (
                      <button
                        type="button"
                        key={String(label)}
                        className={String(tone)}
                        style={{ left: `${Number(point) * 100}%` }}
                        onClick={() => seek(duration * Number(point), true)}
                      >
                        {label}<i />
                      </button>
                    ))}
                  </div>
                  <div className="studio-v3-waveform-wrap">
                    <WaveformCanvas
                      audioUrl={audioUrl}
                      currentTime={currentTime}
                      duration={duration}
                      regions={selectedCall.uncertainty_regions}
                      amplitudeScale={waveScale}
                      onSeek={seek}
                    />
                    <i className="studio-playhead" style={{ left: `${duration ? (currentTime / duration) * 100 : 0}%` }} />
                  </div>
                  <div className="studio-v3-track operator">
                    <span>Operator</span>
                    <div>
                      {segments.map((segment, index) => segment.role === "operator" || segment.role === "speaker_0" ? (
                        <button
                          type="button"
                          key={`${segment.start}-${index}-track`}
                          title={`${shortTime(segment.start)} · ${segment.text}`}
                          aria-label={`${shortTime(segment.start)} operator seqmenti`}
                          className={index === activeIndex ? "active" : ""}
                          style={{
                            left: `${duration ? (segment.start / duration) * 100 : 0}%`,
                            width: `${duration ? Math.max(0.7, ((segment.end - segment.start) / duration) * 100) : 0}%`,
                          }}
                          onClick={() => seek(segment.start, true)}
                        />
                      ) : null)}
                    </div>
                  </div>
                  <div className="studio-v3-track customer">
                    <span>Müştəri</span>
                    <div>
                      {segments.map((segment, index) => segment.role === "customer" || segment.role === "speaker_1" ? (
                        <button
                          type="button"
                          key={`${segment.start}-${index}-customer-track`}
                          title={`${shortTime(segment.start)} · ${segment.text}`}
                          aria-label={`${shortTime(segment.start)} müştəri seqmenti`}
                          className={index === activeIndex ? "active" : ""}
                          style={{
                            left: `${duration ? (segment.start / duration) * 100 : 0}%`,
                            width: `${duration ? Math.max(0.7, ((segment.end - segment.start) / duration) * 100) : 0}%`,
                          }}
                          onClick={() => seek(segment.start, true)}
                        />
                      ) : null)}
                    </div>
                  </div>
                </section>

                <div className="studio-v3-zoom">
                  <button type="button" aria-label="Dalğanı kiçilt" onClick={() => setWaveScale((value) => Math.max(0.65, value - 0.15))}><Minus size={17} /></button>
                  <input
                    type="range"
                    min="0.65"
                    max="1.55"
                    step="0.05"
                    value={waveScale}
                    aria-label="Dalğa vizual miqyası"
                    onChange={(event) => setWaveScale(Number(event.target.value))}
                  />
                  <button type="button" aria-label="Dalğanı böyüt" onClick={() => setWaveScale((value) => Math.min(1.55, value + 0.15))}><Plus size={17} /></button>
                  <i />
                  <button type="button" className="fit" onClick={() => setWaveScale(1)}><CornersOut size={17} /> Sığdır</button>
                </div>

                <div className="studio-v3-transport">
                  <button type="button" aria-label="10 saniyə geri" title="10 saniyə geri" onClick={() => seek(currentTime - 10, true)}><ArrowCounterClockwise size={22} /></button>
                  <button type="button" aria-label="Əvvəlki hissə" title="Əvvəlki hissə" onClick={() => seek(currentTime - 5, true)}><SkipBack size={23} weight="fill" /></button>
                  <button type="button" className="play" aria-label={isPlaying ? "Pauza" : "Səsləndir"} onClick={togglePlayback}>
                    {isPlaying ? <Pause size={29} weight="fill" /> : <Play size={29} weight="fill" />}
                  </button>
                  <button type="button" aria-label="Növbəti hissə" title="Növbəti hissə" onClick={() => seek(currentTime + 5, true)}><SkipForward size={23} weight="fill" /></button>
                  <button type="button" aria-label="10 saniyə irəli" title="10 saniyə irəli" onClick={() => seek(currentTime + 10, true)}><ArrowClockwise size={22} /></button>
                </div>

                <label className="studio-v3-volume">
                  <SpeakerHigh size={17} />
                  <input
                    type="range"
                    min="0"
                    max="1"
                    step="0.05"
                    value={volume}
                    aria-label="Səs səviyyəsi"
                    onChange={(event) => {
                      const next = Number(event.target.value);
                      setVolume(next);
                      if (audioRef.current) audioRef.current.volume = next;
                    }}
                  />
                </label>

                <div className="studio-v3-audio-footnote">
                  {roleAuditLabel ? <span><ShieldCheck size={14} /> {roleAuditLabel}</span> : null}
                  {selectedCandidateMetadata?.primary_model ? (
                    <span><Gauge size={14} /> {compactModelName(selectedCandidateMetadata.primary_model)}</span>
                  ) : null}
                  {findings.slice(0, 1).map((finding) => (
                    <span key={finding}><Warning size={14} /> {findingLabels[finding] ?? finding}</span>
                  ))}
                </div>
              </aside>
            </div>

            <audio
              key={audioUrl}
              ref={audioRef}
              className="studio-audio-element"
              preload="metadata"
              src={audioUrl}
              onLoadedMetadata={(event) => {
                event.currentTarget.volume = volume;
                event.currentTarget.playbackRate = playbackRate;
              }}
              onTimeUpdate={(event) => {
                const stopAt = playUntilRef.current;
                if (stopAt != null && event.currentTarget.currentTime >= stopAt - 0.03) {
                  playUntilRef.current = null;
                  event.currentTarget.pause();
                  event.currentTarget.currentTime = stopAt;
                  setCurrentTime(stopAt);
                  return;
                }
                setCurrentTime(event.currentTarget.currentTime);
              }}
              onPlay={() => setIsPlaying(true)}
              onPause={() => setIsPlaying(false)}
              onEnded={() => {
                playUntilRef.current = null;
                setIsPlaying(false);
              }}
            >
              <track default kind="captions" src={captionsUrl} srcLang="az" label="Azərbaycan dili" />
            </audio>
          </>
        )}
      </section>
    </div>
  );
}
