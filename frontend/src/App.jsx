import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  Accessibility,
  Captions,
  Check,
  ChevronLeft,
  ChevronRight,
  Copy,
  Download,
  Eye,
  FileVideo,
  Keyboard,
  Loader2,
  Moon,
  Pause,
  Play,
  RotateCcw,
  Search,
  Sparkles,
  Sun,
  Upload,
  Volume2,
  VolumeX,
  X,
} from "lucide-react";

const API_BASE = import.meta.env.VITE_API_BASE || "http://localhost:8000";

const LANGUAGE_LABELS = {
  auto: "Auto-Detect (English / Hindi / Hinglish)",
  en: "English (en)",
  hi: "Hindi — Devanagari (hi)",
  hinglish: "Hinglish — Romanized (hi-en)",
};

const THEME_OPTIONS = [
  { id: "light", label: "Light" },
  { id: "dark", label: "Dark" },
  { id: "hc-dark", label: "High Contrast Dark" },
  { id: "hc-light", label: "High Contrast Light" },
];

function formatTimestamp(seconds) {
  const safe = Math.max(0, Math.floor(Number(seconds) || 0));
  const hrs = Math.floor(safe / 3600);
  const mins = Math.floor((safe % 3600) / 60);
  const secs = safe % 60;
  if (hrs > 0) {
    return `${hrs}:${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
  }
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

function getReadableLanguage(code) {
  if (code === "en") return "English";
  if (code === "hi") return "Hindi (Devanagari)";
  if (code === "hinglish") return "Hinglish (Romanized)";
  return code || "Unknown";
}

function highlightMatch(text, query) {
  if (!query.trim()) return text;
  const escaped = query.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const regex = new RegExp(`(${escaped})`, "gi");
  const parts = text.split(regex);
  return parts.map((part, idx) =>
    regex.test(part) ? (
      <mark key={idx} className="search-highlight">
        {part}
      </mark>
    ) : (
      <React.Fragment key={idx}>{part}</React.Fragment>
    )
  );
}

export default function App() {
  const [videoFile, setVideoFile] = useState(null);
  const [videoUrl, setVideoUrl] = useState("");
  const [samples, setSamples] = useState([]);
  const [selectedSample, setSelectedSample] = useState("");
  const [cachedModels, setCachedModels] = useState(["base", "small"]);

  const [language, setLanguage] = useState("auto");
  const [modelSize, setModelSize] = useState("base");
  const [loading, setLoading] = useState(false);
  const [jobProgress, setJobProgress] = useState(null);
  const [liveSegments, setLiveSegments] = useState([]);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [isDragging, setIsDragging] = useState(false);

  // Player & transcript interaction state
  const [currentTime, setCurrentTime] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [playbackRate, setPlaybackRate] = useState(1);
  const [autoScroll, setAutoScroll] = useState(true);
  const [searchQuery, setSearchQuery] = useState("");
  const [copied, setCopied] = useState(false);

  // Accessibility & visual preferences (persisted)
  const [theme, setTheme] = useState(() => {
    const saved = localStorage.getItem("dv_theme");
    if (saved) return saved;
    return window.matchMedia?.("(prefers-color-scheme: dark)").matches
      ? "dark"
      : "light";
  });
  const [uiFontSize, setUiFontSize] = useState(() =>
    Number(localStorage.getItem("dv_ui_font") || 16)
  );
  const [captionFontSize, setCaptionFontSize] = useState(() =>
    Number(localStorage.getItem("dv_caption_font") || 24)
  );
  const [wideSpacing, setWideSpacing] = useState(
    () => localStorage.getItem("dv_wide_spacing") === "true"
  );
  const [showOverlayCaptions, setShowOverlayCaptions] = useState(true);
  const [ttsEnabled, setTtsEnabled] = useState(false);
  const [ttsRate, setTtsRate] = useState(1.1);
  const [showShortcuts, setShowShortcuts] = useState(false);
  const [srAnnouncement, setSrAnnouncement] = useState("");

  const videoRef = useRef(null);
  const fileInputRef = useRef(null);
  const searchInputRef = useRef(null);
  const transcriptListRef = useRef(null);
  const segmentRefs = useRef({});
  const pollTimerRef = useRef(null);
  const lastSpokenSegId = useRef(null);
  const objectUrlRef = useRef(null);

  // Apply theme, font scaling, and reading spacing to document root
  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("dv_theme", theme);
  }, [theme]);

  useEffect(() => {
    document.documentElement.style.setProperty("--ui-font-size", `${uiFontSize}px`);
    localStorage.setItem("dv_ui_font", String(uiFontSize));
  }, [uiFontSize]);

  useEffect(() => {
    localStorage.setItem("dv_caption_font", String(captionFontSize));
  }, [captionFontSize]);

  useEffect(() => {
    if (wideSpacing) {
      document.documentElement.setAttribute("data-spacing", "wide");
    } else {
      document.documentElement.removeAttribute("data-spacing");
    }
    localStorage.setItem("dv_wide_spacing", String(wideSpacing));
  }, [wideSpacing]);

  useEffect(() => {
    if (videoRef.current) {
      videoRef.current.playbackRate = playbackRate;
    }
  }, [playbackRate, videoUrl]);

  const stopPolling = () => {
    if (pollTimerRef.current) {
      clearInterval(pollTimerRef.current);
      pollTimerRef.current = null;
    }
  };

  const setMediaObjectUrl = (file) => {
    if (objectUrlRef.current) {
      URL.revokeObjectURL(objectUrlRef.current);
      objectUrlRef.current = null;
    }
    const url = URL.createObjectURL(file);
    objectUrlRef.current = url;
    setVideoUrl(url);
  };

  useEffect(() => {
    return () => {
      stopPolling();
      if (objectUrlRef.current) {
        URL.revokeObjectURL(objectUrlRef.current);
      }
      window.speechSynthesis?.cancel();
    };
  }, []);

  // Load backend health + sample videos + resume saved job
  useEffect(() => {
    fetch(`${API_BASE}/api/health`)
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (data?.cached_models?.length) {
          setCachedModels(data.cached_models);
        }
      })
      .catch(() => {});

    fetch(`${API_BASE}/api/samples`)
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (data?.samples?.length) {
          setSamples(data.samples);
          setSelectedSample(data.samples[0].filename);
        }
      })
      .catch(() => {});

    const savedJobId = localStorage.getItem("drishtivani_active_job");
    if (savedJobId) {
      startPollingJob(savedJobId);
    }
  }, []);

  const startPollingJob = (jobId) => {
    stopPolling();
    setLoading(true);
    localStorage.setItem("drishtivani_active_job", jobId);

    const pollOnce = async () => {
      try {
        const res = await fetch(`${API_BASE}/api/jobs/${jobId}`);
        if (res.status === 404) {
          stopPolling();
          localStorage.removeItem("drishtivani_active_job");
          setJobProgress(null);
          setLoading(false);
          return;
        }
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Failed to check job status.");

        if (data.media_url) {
          setVideoUrl((prev) => prev || `${API_BASE}${data.media_url}`);
        }

        if (Array.isArray(data.partial_segments) && data.partial_segments.length > 0) {
          setLiveSegments(data.partial_segments);
        }

        setJobProgress({
          jobId: data.job_id,
          filename: data.filename,
          stage: data.stage,
          progressPct: data.progress_pct ?? 0,
          elapsedSec: data.elapsed_sec ?? 0,
          detectedLanguage: data.detected_language,
          languageConfidence: data.language_confidence,
        });

        if (data.status === "completed") {
          stopPolling();
          localStorage.removeItem("drishtivani_active_job");
          setResult(data.result);
          setLiveSegments(data.result?.segments || []);
          setJobProgress(null);
          setLoading(false);
          setSrAnnouncement(
            `Transcription complete. ${data.result?.segments?.length || 0} synchronized captions ready.`
          );
        } else if (data.status === "failed") {
          stopPolling();
          localStorage.removeItem("drishtivani_active_job");
          setError(data.error || "Video processing failed.");
          setJobProgress(null);
          setLoading(false);
          setSrAnnouncement(`Transcription failed: ${data.error || "Unknown error"}`);
        }
      } catch (err) {
        stopPolling();
        setError(err.message);
        setJobProgress(null);
        setLoading(false);
      }
    };

    pollOnce();
    pollTimerRef.current = setInterval(pollOnce, 1200);
  };

  const handleSelectedFile = (file) => {
    if (!file) return;
    setVideoFile(file);
    setMediaObjectUrl(file);
    setResult(null);
    setLiveSegments([]);
    setError("");
    setCurrentTime(0);
    setSrAnnouncement(`Selected video file ${file.name}`);
  };

  const handleProcessUpload = async (e) => {
    e.preventDefault();
    if (loading) return;
    if (!videoFile) {
      setError("Please select a video file or run a sample video from the server.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);
    setLiveSegments([]);
    setSrAnnouncement("Uploading video and starting transcription job.");

    const formData = new FormData();
    formData.append("file", videoFile);
    formData.append("language", language);
    formData.append("model_size", modelSize);

    try {
      const res = await fetch(`${API_BASE}/api/jobs`, {
        method: "POST",
        body: formData,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to start transcription job.");
      startPollingJob(data.job_id);
    } catch (err) {
      setError(err.message);
      setLoading(false);
    }
  };

  const handleProcessSample = async () => {
    if (loading || !selectedSample) return;
    setLoading(true);
    setError("");
    setResult(null);
    setLiveSegments([]);
    setVideoFile(null);

    const sampleObj = samples.find((s) => s.filename === selectedSample);
    if (sampleObj) {
      setVideoUrl(`${API_BASE}${sampleObj.media_url}`);
    }
    setSrAnnouncement(`Starting transcription for sample video ${selectedSample}.`);

    const formData = new FormData();
    formData.append("filename", selectedSample);
    formData.append("language", language);
    formData.append("model_size", modelSize);

    try {
      const res = await fetch(`${API_BASE}/api/samples/process`, {
        method: "POST",
        body: formData,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to process sample video.");
      startPollingJob(data.job_id);
    } catch (err) {
      setError(err.message);
      setLoading(false);
    }
  };

  const segments = useMemo(
    () => result?.segments || liveSegments || [],
    [result, liveSegments]
  );

  const activeSegmentIndex = useMemo(
    () =>
      segments.findIndex(
        (seg) => currentTime >= seg.start && currentTime <= seg.end
      ),
    [segments, currentTime]
  );

  const activeSegment =
    activeSegmentIndex >= 0 ? segments[activeSegmentIndex] : null;

  const filteredSegments = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) return segments;
    return segments.filter((s) => s.text.toLowerCase().includes(q));
  }, [segments, searchQuery]);

  // Automatic transcript scrolling strictly inside the transcript container
  const scrollSegmentIntoTranscript = (segId) => {
    const container = transcriptListRef.current;
    const itemEl = segmentRefs.current[segId];
    if (!container || !itemEl) return;

    const itemTop = itemEl.offsetTop - container.offsetTop;
    const targetScroll =
      itemTop - container.clientHeight / 2 + itemEl.clientHeight / 2;
    container.scrollTo({
      top: Math.max(0, targetScroll),
      behavior: "smooth",
    });
  };

  useEffect(() => {
    if (!autoScroll || !activeSegment) return;
    scrollSegmentIntoTranscript(activeSegment.id);
  }, [activeSegment?.id, autoScroll]);

  // Web Speech TTS Audio Readout
  const speakText = (text) => {
    if (!text || !window.speechSynthesis) return;
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(text);
    const activeLang =
      result?.detected_language || jobProgress?.detectedLanguage || language;
    utterance.lang =
      activeLang === "hi" || activeLang === "hinglish" ? "hi-IN" : "en-US";
    utterance.rate = ttsRate;
    window.speechSynthesis.speak(utterance);
  };

  useEffect(() => {
    if (!ttsEnabled || !activeSegment) return;
    if (lastSpokenSegId.current !== activeSegment.id) {
      lastSpokenSegId.current = activeSegment.id;
      speakText(activeSegment.text);
    }
  }, [activeSegment, ttsEnabled, ttsRate, result, jobProgress, language]);

  const seekTo = (seconds, shouldPlay = true) => {
    if (!videoRef.current) return;
    videoRef.current.currentTime = Math.max(0, seconds);
    setCurrentTime(Math.max(0, seconds));
    if (shouldPlay) {
      videoRef.current.play().catch(() => {});
    }
  };

  const stepSentence = (delta) => {
    if (!segments.length) return;
    let nextIdx;
    if (activeSegmentIndex >= 0) {
      nextIdx = Math.min(
        segments.length - 1,
        Math.max(0, activeSegmentIndex + delta)
      );
    } else {
      nextIdx = segments.findIndex((s) => s.start >= currentTime);
      if (nextIdx < 0) nextIdx = segments.length - 1;
    }
    const target = segments[nextIdx];
    if (target) {
      seekTo(target.start, true);
      scrollSegmentIntoTranscript(target.id);
    }
  };

  const togglePlayPause = () => {
    if (!videoRef.current) return;
    if (videoRef.current.paused) {
      videoRef.current.play().catch(() => {});
    } else {
      videoRef.current.pause();
    }
  };

  // Global accessible keyboard shortcuts
  useEffect(() => {
    const onKeyDown = (e) => {
      const tag = e.target?.tagName;
      if (
        tag === "INPUT" ||
        tag === "SELECT" ||
        tag === "TEXTAREA" ||
        e.target?.isContentEditable
      ) {
        if (e.key === "Escape") {
          e.target.blur();
        }
        return;
      }

      if (e.key === " " || e.key.toLowerCase() === "k") {
        if (videoRef.current) {
          e.preventDefault();
          togglePlayPause();
        }
      } else if (e.key === "ArrowRight" || e.key.toLowerCase() === "l") {
        if (videoRef.current) {
          e.preventDefault();
          seekTo((videoRef.current.currentTime || 0) + 5, false);
        }
      } else if (e.key === "ArrowLeft" || e.key.toLowerCase() === "j") {
        if (videoRef.current) {
          e.preventDefault();
          seekTo((videoRef.current.currentTime || 0) - 5, false);
        }
      } else if (e.key.toLowerCase() === "n") {
        e.preventDefault();
        stepSentence(1);
      } else if (e.key.toLowerCase() === "p") {
        e.preventDefault();
        stepSentence(-1);
      } else if (e.key.toLowerCase() === "r" && activeSegment) {
        e.preventDefault();
        seekTo(activeSegment.start, true);
      } else if (e.key.toLowerCase() === "c") {
        e.preventDefault();
        setShowOverlayCaptions((v) => !v);
      } else if (e.key.toLowerCase() === "t") {
        e.preventDefault();
        setTtsEnabled((v) => {
          if (v) window.speechSynthesis?.cancel();
          return !v;
        });
      } else if (e.key === "/") {
        e.preventDefault();
        searchInputRef.current?.focus();
      } else if (e.key === "?") {
        e.preventDefault();
        setShowShortcuts((v) => !v);
      }
    };

    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [activeSegment, activeSegmentIndex, segments, currentTime]);

  const handleCopyTranscript = async () => {
    const text =
      result?.transcript || segments.map((s) => s.text).join(" ").trim();
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      setSrAnnouncement("Full transcript copied to clipboard.");
      setTimeout(() => setCopied(false), 2000);
    } catch {
      setError("Could not copy transcript to clipboard.");
    }
  };

  const activeLangCode =
    result?.detected_language || jobProgress?.detectedLanguage;
  const activeLangConf =
    result?.language_confidence ?? jobProgress?.languageConfidence;

  return (
    <div className="app-shell">
      <a href="#main-workspace" className="skip-link">
        Skip to video player and interactive transcript
      </a>

      <div className="sr-only" aria-live="polite" style={{ position: "absolute", left: "-9999px" }}>
        {srAnnouncement}
      </div>

      <header className="app-header">
        <div>
          <h1 className="brand-title">
            <Accessibility size={28} aria-hidden="true" />
            <span>DrishtiVani</span>
            <span className="brand-badge">Accessible ASR</span>
          </h1>
          <p className="brand-subtitle">
            Fast multilingual transcription (English, Hindi &amp; Hinglish) with
            synchronized clickable captions, auto-scrolling transcript, and
            low-vision assistive controls.
          </p>
        </div>

        <div className="a11y-group">
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => setShowShortcuts((v) => !v)}
            aria-expanded={showShortcuts}
          >
            <Keyboard size={16} aria-hidden="true" />
            Shortcuts (?)
          </button>
        </div>
      </header>

      {/* Low-Vision & Accessibility Control Bar */}
      <section
        aria-label="Visual and Accessibility Preferences"
        className="a11y-toolbar"
      >
        <div className="a11y-group">
          <Eye size={18} aria-hidden="true" />
          <label htmlFor="theme-select" style={{ fontWeight: 700, fontSize: "0.9rem" }}>
            Theme:
          </label>
          <select
            id="theme-select"
            className="control-select"
            style={{ width: "auto", minHeight: "38px", padding: "4px 10px" }}
            value={theme}
            onChange={(e) => setTheme(e.target.value)}
          >
            {THEME_OPTIONS.map((t) => (
              <option key={t.id} value={t.id}>
                {t.label}
              </option>
            ))}
          </select>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() =>
              setTheme((prev) => (prev.includes("dark") ? "light" : "dark"))
            }
            aria-label="Quick toggle Light or Dark mode"
          >
            {theme.includes("dark") ? (
              <Sun size={16} aria-hidden="true" />
            ) : (
              <Moon size={16} aria-hidden="true" />
            )}
          </button>
        </div>

        <div className="a11y-divider" aria-hidden="true" />

        <div className="a11y-group">
          <span style={{ fontWeight: 700, fontSize: "0.9rem" }}>
            Text Size ({uiFontSize}px):
          </span>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => setUiFontSize((s) => Math.max(14, s - 2))}
            aria-label="Decrease interface and transcript text size"
          >
            A-
          </button>
          <input
            type="range"
            min="14"
            max="28"
            step="1"
            value={uiFontSize}
            aria-label="Interface and transcript font size"
            onChange={(e) => setUiFontSize(Number(e.target.value))}
          />
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => setUiFontSize((s) => Math.min(28, s + 2))}
            aria-label="Increase interface and transcript text size"
          >
            A+
          </button>
        </div>

        <div className="a11y-divider" aria-hidden="true" />

        <div className="a11y-group">
          <span style={{ fontWeight: 700, fontSize: "0.9rem" }}>
            Captions ({captionFontSize}px):
          </span>
          <input
            type="range"
            min="16"
            max="42"
            step="2"
            value={captionFontSize}
            aria-label="Caption font size"
            onChange={(e) => setCaptionFontSize(Number(e.target.value))}
          />
        </div>

        <div className="a11y-divider" aria-hidden="true" />

        <div className="a11y-group">
          <button
            type="button"
            className={`btn btn-sm ${wideSpacing ? "btn-active" : ""}`}
            aria-pressed={wideSpacing}
            onClick={() => setWideSpacing((v) => !v)}
          >
            Extra Spacing: {wideSpacing ? "ON" : "OFF"}
          </button>
        </div>
      </section>

      {showShortcuts && (
        <aside className="shortcuts-dialog" aria-label="Keyboard Shortcuts">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "10px" }}>
            <strong>Keyboard Shortcuts (when video/page is focused)</strong>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => setShowShortcuts(false)}
              aria-label="Close shortcuts panel"
            >
              <X size={16} /> Close
            </button>
          </div>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(210px, 1fr))", gap: "8px", fontSize: "0.88rem" }}>
            <div><span className="kbd">Space</span> / <span className="kbd">K</span> Play / Pause</div>
            <div><span className="kbd">J</span> / <span className="kbd">←</span> Seek -5s</div>
            <div><span className="kbd">L</span> / <span className="kbd">→</span> Seek +5s</div>
            <div><span className="kbd">P</span> / <span className="kbd">N</span> Prev / Next Sentence</div>
            <div><span className="kbd">R</span> Replay Current Sentence</div>
            <div><span className="kbd">C</span> Toggle Video Overlay Captions</div>
            <div><span className="kbd">T</span> Toggle Audio Readout (TTS)</div>
            <div><span className="kbd">/</span> Focus Transcript Search</div>
          </div>
        </aside>
      )}

      {/* Step 1: Upload / Sample Selection & Language/Model Config */}
      <section className="card" aria-labelledby="upload-heading">
        <h2 id="upload-heading" className="section-heading">
          <Upload size={20} aria-hidden="true" />
          1. Upload Video or Select Sample Lecture
        </h2>

        <form onSubmit={handleProcessUpload} className="upload-grid">
          <div>
            <label htmlFor="video-input" className="field-label">
              Video / Audio File (MP4, WebM, MOV, MKV, WAV)
            </label>
            <div
              className={`dropzone ${isDragging ? "dragging" : ""}`}
              onClick={() => fileInputRef.current?.click()}
              onDragOver={(e) => {
                e.preventDefault();
                setIsDragging(true);
              }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={(e) => {
                e.preventDefault();
                setIsDragging(false);
                const dropped = e.dataTransfer?.files?.[0];
                if (dropped) handleSelectedFile(dropped);
              }}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") {
                  e.preventDefault();
                  fileInputRef.current?.click();
                }
              }}
            >
              <input
                ref={fileInputRef}
                id="video-input"
                type="file"
                accept="video/*,audio/*"
                style={{ display: "none" }}
                onChange={(e) => handleSelectedFile(e.target.files?.[0])}
              />
              <span style={{ fontWeight: 700, fontSize: "0.9rem" }}>
                {videoFile ? videoFile.name : "Click or drag & drop a video file"}
              </span>
              <span style={{ fontSize: "0.8rem", color: "var(--text-muted)" }}>
                {videoFile
                  ? `${(videoFile.size / (1024 * 1024)).toFixed(1)} MB ready`
                  : "Supports MP4, MKV, MOV, WebM, MP3, WAV"}
              </span>
            </div>
          </div>

          <div>
            <label htmlFor="lang-select" className="field-label">
              Spoken Language / Script
            </label>
            <select
              id="lang-select"
              className="control-select"
              value={language}
              onChange={(e) => setLanguage(e.target.value)}
            >
              <option value="auto">{LANGUAGE_LABELS.auto}</option>
              <option value="en">{LANGUAGE_LABELS.en}</option>
              <option value="hi">{LANGUAGE_LABELS.hi}</option>
              <option value="hinglish">{LANGUAGE_LABELS.hinglish}</option>
            </select>
          </div>

          <div>
            <label htmlFor="model-select" className="field-label">
              Whisper ASR Model
            </label>
            <select
              id="model-select"
              className="control-select"
              value={modelSize}
              onChange={(e) => setModelSize(e.target.value)}
            >
              <option value="base">
                Whisper-Base — Fast &amp; Accurate
                {cachedModels.includes("base") ? " (Ready)" : ""}
              </option>
              <option value="small">
                Whisper-Small — Best for Hindi/Hinglish
                {cachedModels.includes("small") ? " (Ready)" : ""}
              </option>
              <option value="tiny">
                Whisper-Tiny — Ultra-Fast
                {cachedModels.includes("tiny") ? " (Ready)" : " (Downloads)"}
              </option>
            </select>
          </div>

          <button
            type="submit"
            disabled={loading}
            className="btn btn-primary"
          >
            {loading ? (
              <>
                <Loader2 size={18} aria-hidden="true" />
                Transcribing...
              </>
            ) : (
              <>
                <Sparkles size={18} aria-hidden="true" />
                Transcribe Uploaded Video
              </>
            )}
          </button>
        </form>

        {/* Quick-load Sample Video from backend/uploads/ */}
        {samples.length > 0 && (
          <div
            style={{
              marginTop: "14px",
              paddingTop: "14px",
              borderTop: "1px solid var(--border-color)",
              display: "flex",
              flexWrap: "wrap",
              gap: "12px",
              alignItems: "center",
            }}
          >
            <FileVideo size={18} aria-hidden="true" />
            <label htmlFor="sample-select" style={{ fontWeight: 700, fontSize: "0.9rem" }}>
              Sample Video (<code>backend/uploads/</code>):
            </label>
            <select
              id="sample-select"
              className="control-select"
              style={{ width: "auto", minWidth: "210px", minHeight: "40px" }}
              value={selectedSample}
              onChange={(e) => setSelectedSample(e.target.value)}
            >
              {samples.map((s) => (
                <option key={s.filename} value={s.filename}>
                  {s.filename} ({s.size_mb} MB)
                </option>
              ))}
            </select>
            <button
              type="button"
              className="btn btn-sm"
              disabled={loading}
              onClick={handleProcessSample}
            >
              Run Sample Transcription
            </button>
          </div>
        )}

        {/* Live Job Progress / Errors / Completion Metrics */}
        <div role="status" aria-live="polite">
          {error && (
            <div className="status-banner error">
              <strong>Error:</strong> {error}
            </div>
          )}

          {loading && jobProgress && (
            <div className="status-banner">
              <div style={{ display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: "8px", fontWeight: 700 }}>
                <span>
                  Job [{jobProgress.jobId}] —{" "}
                  {jobProgress.stage === "waiting_for_model"
                    ? "Waiting in queue for active transcription"
                    : jobProgress.stage === "extracting_audio"
                    ? "Extracting 16 kHz mono audio"
                    : jobProgress.stage === "analyzing_speech"
                    ? "Running Silero VAD speech segmentation"
                    : jobProgress.stage === "detecting_language"
                    ? "Auto-detecting English / Hindi / Hinglish"
                    : jobProgress.stage === "transcribing"
                    ? `Parallel ASR transcription (${jobProgress.progressPct}%)`
                    : jobProgress.stage === "finalizing"
                    ? "Finalizing SRT & TXT exports"
                    : "Queued"}
                </span>
                <span>
                  {jobProgress.progressPct}% • {jobProgress.elapsedSec}s elapsed
                </span>
              </div>
              <div className="progress-track" role="progressbar" aria-valuenow={jobProgress.progressPct} aria-valuemin={0} aria-valuemax={100}>
                <div
                  className="progress-fill"
                  style={{ width: `${jobProgress.progressPct}%` }}
                />
              </div>
              {activeLangCode && (
                <div style={{ marginTop: "8px", display: "flex", gap: "8px", flexWrap: "wrap" }}>
                  <span className="meta-pill">
                    Detected Language: {getReadableLanguage(activeLangCode)}
                    {activeLangConf ? ` (${Math.round(activeLangConf * 100)}%)` : ""}
                  </span>
                  {liveSegments.length > 0 && (
                    <span className="meta-pill">
                      Live Captions Ready: {liveSegments.length} sentences
                    </span>
                  )}
                </div>
              )}
            </div>
          )}

          {result && (
            <div className="status-banner success">
              <div style={{ display: "flex", flexWrap: "wrap", gap: "10px", alignItems: "center", justifyContent: "space-between" }}>
                <strong>
                  Completed [{result.video_id}] — {result.filename}
                </strong>
                <div style={{ display: "flex", flexWrap: "wrap", gap: "8px" }}>
                  <span className="meta-pill">
                    Language: {getReadableLanguage(result.detected_language)}
                    {result.language_mode === "auto" && result.language_confidence
                      ? ` (Auto • ${Math.round(result.language_confidence * 100)}%)`
                      : ""}
                  </span>
                  <span className="meta-pill">Model: {result.model_size}</span>
                  <span className="meta-pill">
                    Duration: {formatTimestamp(result.metrics.video_duration_sec)}
                  </span>
                  <span className="meta-pill">
                    Time: {result.metrics.processing_time_sec}s (R={result.metrics.realtime_factor_R})
                  </span>
                </div>
              </div>
            </div>
          )}
        </div>
      </section>

      {/* Step 2 & 3: Player + Synchronized Captions + Auto-Scrolling Interactive Transcript */}
      {(videoUrl || segments.length > 0) && (
        <main
          id="main-workspace"
          className={`workspace-grid ${videoUrl ? "" : "single"}`}
        >
          {videoUrl && (
            <section className="card" aria-labelledby="player-heading">
              <h2 id="player-heading" className="section-heading">
                <Captions size={20} aria-hidden="true" />
                2. Accessible Player &amp; Clickable Captions
              </h2>

              <div className="video-wrapper">
                <video
                  ref={videoRef}
                  src={videoUrl}
                  controls
                  className="video-element"
                  onPlay={() => setIsPlaying(true)}
                  onPause={() => setIsPlaying(false)}
                  onTimeUpdate={(e) => setCurrentTime(e.target.currentTime)}
                />

                {showOverlayCaptions && activeSegment && (
                  <div
                    role="button"
                    tabIndex={0}
                    className="video-caption-overlay"
                    style={{ fontSize: `${Math.max(15, captionFontSize - 4)}px` }}
                    onClick={() => seekTo(activeSegment.start, true)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault();
                        seekTo(activeSegment.start, true);
                      }
                    }}
                    title="Click caption to replay this sentence"
                  >
                    {activeSegment.text}
                  </div>
                )}
              </div>

              {/* Dedicated High-Contrast Clickable Caption Stage */}
              <div
                className="caption-stage"
                style={{ fontSize: `${captionFontSize}px` }}
                aria-live="off"
                aria-label="Interactive Synchronized Caption Stage"
                role="region"
                onClick={() => {
                  if (activeSegment) {
                    seekTo(activeSegment.start, true);
                    scrollSegmentIntoTranscript(activeSegment.id);
                  }
                }}
              >
                {activeSegment ? (
                  <>
                    <div
                      style={{
                        display: "flex",
                        justifyContent: "space-between",
                        alignItems: "center",
                        fontSize: "0.78rem",
                        opacity: 0.9,
                      }}
                    >
                      <span>
                        [{formatTimestamp(activeSegment.start)} →{" "}
                        {formatTimestamp(activeSegment.end)}] • Click any word to seek
                      </span>
                      <span>
                        Cue {activeSegmentIndex + 1} / {segments.length}
                      </span>
                    </div>
                    <div>
                      {activeSegment.words?.length > 0
                        ? activeSegment.words.map((w, idx) => {
                            const isWordActive =
                              currentTime >= w.start && currentTime <= w.end;
                            return (
                              <button
                                key={`${activeSegment.id}-w-${idx}`}
                                type="button"
                                className={`caption-word-btn ${
                                  isWordActive ? "active-word" : ""
                                }`}
                                onClick={(e) => {
                                  e.stopPropagation();
                                  seekTo(w.start, true);
                                }}
                                title={`Jump to ${formatTimestamp(w.start)}`}
                              >
                                {w.word}
                              </button>
                            );
                          })
                        : activeSegment.text}
                    </div>
                  </>
                ) : (
                  <span style={{ fontSize: "0.95rem", opacity: 0.9 }}>
                    {segments.length > 0
                      ? "[Music / Pause — Click any transcript sentence to jump]"
                      : "Start transcription above to display synchronized captions."}
                  </span>
                )}
              </div>

              {/* Playback, Sentence Navigation & Assistive Controls */}
              <div className="controls-row">
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={togglePlayPause}
                >
                  {isPlaying ? <Pause size={16} /> : <Play size={16} />}
                  {isPlaying ? "Pause" : "Play"}
                </button>

                <button
                  type="button"
                  className="btn btn-sm"
                  disabled={!segments.length}
                  onClick={() => stepSentence(-1)}
                  aria-label="Previous caption sentence"
                >
                  <ChevronLeft size={16} /> Prev
                </button>

                <button
                  type="button"
                  className="btn btn-sm"
                  disabled={!activeSegment}
                  onClick={() => activeSegment && seekTo(activeSegment.start, true)}
                  aria-label="Replay current caption sentence"
                >
                  <RotateCcw size={16} /> Replay
                </button>

                <button
                  type="button"
                  className="btn btn-sm"
                  disabled={!segments.length}
                  onClick={() => stepSentence(1)}
                  aria-label="Next caption sentence"
                >
                  Next <ChevronRight size={16} />
                </button>

                <label style={{ display: "inline-flex", alignItems: "center", gap: "6px", fontWeight: 700, fontSize: "0.85rem" }}>
                  Speed:
                  <select
                    aria-label="Video playback speed"
                    className="control-select"
                    style={{ width: "auto", minHeight: "36px", padding: "2px 8px" }}
                    value={playbackRate}
                    onChange={(e) => setPlaybackRate(Number(e.target.value))}
                  >
                    {[0.75, 1, 1.25, 1.5, 2].map((r) => (
                      <option key={r} value={r}>
                        {r}x
                      </option>
                    ))}
                  </select>
                </label>

                <button
                  type="button"
                  className={`btn btn-sm ${showOverlayCaptions ? "btn-active" : ""}`}
                  aria-pressed={showOverlayCaptions}
                  onClick={() => setShowOverlayCaptions((v) => !v)}
                >
                  <Captions size={16} />
                  Overlay: {showOverlayCaptions ? "ON" : "OFF"}
                </button>

                <button
                  type="button"
                  className={`btn btn-sm ${ttsEnabled ? "btn-active" : ""}`}
                  aria-pressed={ttsEnabled}
                  onClick={() =>
                    setTtsEnabled((v) => {
                      if (v) window.speechSynthesis?.cancel();
                      return !v;
                    })
                  }
                >
                  {ttsEnabled ? <Volume2 size={16} /> : <VolumeX size={16} />}
                  TTS Readout: {ttsEnabled ? "ON" : "OFF"}
                </button>

                {ttsEnabled && (
                  <select
                    aria-label="TTS voice speed"
                    className="control-select"
                    style={{ width: "auto", minHeight: "36px", padding: "2px 8px" }}
                    value={ttsRate}
                    onChange={(e) => setTtsRate(Number(e.target.value))}
                  >
                    <option value={0.85}>TTS 0.85x</option>
                    <option value={1.1}>TTS 1.1x</option>
                    <option value={1.35}>TTS 1.35x</option>
                    <option value={1.6}>TTS 1.6x</option>
                  </select>
                )}
              </div>

              {result && (
                <div className="controls-row">
                  <a
                    href={`${API_BASE}${result.downloads.srt}`}
                    download
                    className="btn btn-sm"
                  >
                    <Download size={16} /> Download .SRT
                  </a>
                  <a
                    href={`${API_BASE}${result.downloads.txt}`}
                    download
                    className="btn btn-sm"
                  >
                    <Download size={16} /> Download .TXT
                  </a>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={handleCopyTranscript}
                  >
                    {copied ? <Check size={16} /> : <Copy size={16} />}
                    {copied ? "Copied!" : "Copy Transcript"}
                  </button>
                </div>
              )}
            </section>
          )}

          {/* Step 3: Searchable Auto-Scrolling Interactive Transcript */}
          <section
            className="card transcript-card"
            aria-labelledby="transcript-heading"
          >
            <div
              style={{
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                gap: "10px",
                flexWrap: "wrap",
                marginBottom: "8px",
              }}
            >
              <h2 id="transcript-heading" className="section-heading" style={{ margin: 0 }}>
                3. Interactive Transcript ({segments.length})
              </h2>

              <div className="a11y-group">
                <button
                  type="button"
                  className={`btn btn-sm ${autoScroll ? "btn-active" : ""}`}
                  aria-pressed={autoScroll}
                  onClick={() => setAutoScroll((v) => !v)}
                >
                  Auto-Scroll: {autoScroll ? "ON" : "OFF"}
                </button>
                {activeSegment && (
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => scrollSegmentIntoTranscript(activeSegment.id)}
                  >
                    Sync Now
                  </button>
                )}
              </div>
            </div>

            <p style={{ margin: "0 0 12px", fontSize: "0.86rem", color: "var(--text-muted)" }}>
              Click any timestamped sentence to seek video playback. Active sentence
              is highlighted and auto-scrolled.
            </p>

            <div style={{ position: "relative", marginBottom: "12px" }}>
              <Search
                size={16}
                aria-hidden="true"
                style={{
                  position: "absolute",
                  left: "12px",
                  top: "50%",
                  transform: "translateY(-50%)",
                  color: "var(--text-muted)",
                }}
              />
              <input
                ref={searchInputRef}
                type="search"
                aria-label="Search transcript keywords"
                placeholder="Search transcript (press / to focus)..."
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                className="control-input"
                style={{ paddingLeft: "36px" }}
              />
            </div>

            {searchQuery.trim() && (
              <div style={{ fontSize: "0.84rem", marginBottom: "8px", fontWeight: 700 }}>
                Found {filteredSegments.length} matching{" "}
                {filteredSegments.length === 1 ? "sentence" : "sentences"}
              </div>
            )}

            <div
              ref={transcriptListRef}
              className="transcript-list"
              role="region"
              aria-label="Timestamped transcript sentences"
            >
              {filteredSegments.map((seg) => {
                const isActive = activeSegment?.id === seg.id;
                return (
                  <button
                    key={seg.id}
                    ref={(el) => {
                      if (el) segmentRefs.current[seg.id] = el;
                      else delete segmentRefs.current[seg.id];
                    }}
                    type="button"
                    aria-current={isActive ? "true" : undefined}
                    onClick={() => seekTo(seg.start, true)}
                    className={`transcript-item ${isActive ? "active" : ""}`}
                  >
                    <span
                      className="timestamp-pill"
                      title={`Start ${seg.start.toFixed(1)}s — End ${seg.end.toFixed(1)}s`}
                    >
                      {formatTimestamp(seg.start)}
                    </span>
                    <span style={{ flex: 1 }}>
                      {highlightMatch(seg.text, searchQuery)}
                    </span>
                  </button>
                );
              })}

              {segments.length === 0 && (
                <p style={{ color: "var(--text-muted)", margin: "12px 0" }}>
                  {loading
                    ? "Decoding speech chunks — first sentences will appear momentarily..."
                    : "Transcript sentences will appear here once processing starts."}
                </p>
              )}

              {segments.length > 0 && filteredSegments.length === 0 && (
                <p style={{ color: "var(--text-muted)", margin: "12px 0" }}>
                  No captions match "{searchQuery}".
                </p>
              )}
            </div>
          </section>
        </main>
      )}
    </div>
  );
}
