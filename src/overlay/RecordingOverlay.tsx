import { listen } from "@tauri-apps/api/event";
import React, { useEffect, useLayoutEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import "./RecordingOverlay.css";
import { commands, events } from "@/bindings";
import type {
  StreamPhase,
  StreamPhaseEvent,
  StreamTextEvent,
  StreamTranslationEvent,
  StreamWorkKind,
} from "@/bindings";
import i18n, { syncLanguageFromSettings } from "@/i18n";
import { getLanguageDirection } from "@/lib/utils/rtl";
import {
  CaptionDisplay,
  PROVISIONAL,
  revealSteps,
  splitSentences,
  type DisplayState,
  type Span,
} from "./captionDisplay";

type OverlayState =
  | "recording"
  | "streaming"
  | "transcribing"
  | "processing"
  | "caption";

// Number of reactive bars in the waveform (the simple, smoothed style shared by
// every overlay form). Mic levels arrive as 16 FFT buckets; we take the first N.
const WAVE_BARS = 9;

/** Split a committed translation into sentences so the caption card can show
 * the previous line above the active one (WLK caption-display style). */
function splitTranslationSentences(text: string): string[] {
  return text
    .split(/(?<=[.!?])\s+|(?<=[。！？])/u)
    .map((s) => s.trim())
    .filter((s) => s.length > 0);
}

function fmtSeconds(ms: number): string {
  return `${(ms / 1000).toFixed(2)}s`;
}

const RecordingOverlay: React.FC = () => {
  const { t } = useTranslation();
  const [isVisible, setIsVisible] = useState(false);
  const [state, setState] = useState<OverlayState>("recording");
  // `Stream::play()` returning does not mean hardware callbacks are flowing.
  // Stay visually in an arming state until the backend processes the first
  // actual microphone sample chunk.
  const [captureReady, setCaptureReady] = useState(false);
  const [levels, setLevels] = useState<number[]>(Array(WAVE_BARS).fill(0));
  const [streamText, setStreamText] = useState<StreamTextEvent>({
    committed: "",
    tentative: "",
  });
  const [streamTranslation, setStreamTranslation] =
    useState<StreamTranslationEvent>({
      committed: "",
      tentative: "",
      latency: null,
    });
  const [phase, setPhase] = useState<StreamPhase>("listening");
  const [workKind, setWorkKind] = useState<StreamWorkKind>("transcribing");
  const [elapsed, setElapsed] = useState(0);
  // Bumped on each new streaming session so the Live card remounts fresh (replays
  // the pop-in, and never animates in from the previous panel's open size).
  const [session, setSession] = useState(0);
  // Overlay placement (top vs bottom of the screen). The Live panel grows downward
  // from a top overlay (oldest line under the pill) and upward from a bottom one.
  const [position, setPosition] = useState<"top" | "bottom">("bottom");
  // True once live text overflows the cap. A top overlay fades its top edge only
  // while overflowing, so the resting first line stays crisp flush under the pill.
  const [overflowing, setOverflowing] = useState(false);

  // Caption mode: the WLK caption display model (per-sentence hold-drain) is
  // the single source for the two target lines; the overlay only renders it.
  const [captionView, setCaptionView] = useState<DisplayState>({
    current: [],
    prev: [],
    partial: "",
    source: "",
    sourceHistory: [],
  });
  const displayRef = useRef<CaptionDisplay | null>(null);
  const lastTransRef = useRef({ committed: "", tentative: "" });
  const lastSourceRef = useRef({ committed: "", tentative: "" });
  // The line actually on screen: the reveal pacing (WLK reveal_steps) types a
  // grown line unit by unit; anything else appears at once.
  const [shownCurrent, setShownCurrent] = useState<Span[]>([]);
  const shownCurrentRef = useRef<Span[]>([]);
  const revealTimerRef = useRef<number | null>(null);

  const smoothedLevelsRef = useRef<number[]>(Array(16).fill(0));
  // Live-text scroll-back: the text region "sticks" to the newest line while the
  // user is at the bottom; if they scroll up to read history, auto-follow pauses
  // until they scroll back down.
  const capRef = useRef<HTMLDivElement>(null);
  const pinnedRef = useRef(true);
  const direction = getLanguageDirection(i18n.language);

  useEffect(() => {
    const setupEventListeners = async () => {
      const unlistenShow = await listen("show-overlay", async (event) => {
        const overlayState = event.payload as OverlayState;
        // Reset synchronously before settings I/O. A fast microphone can emit
        // recording-ready while the awaits below are in flight; resetting after
        // them would overwrite that event and leave the overlay stuck arming.
        if (overlayState === "recording" || overlayState === "streaming") {
          setCaptureReady(false);
          smoothedLevelsRef.current = Array(16).fill(0);
          setLevels(Array(WAVE_BARS).fill(0));
          setStreamText({ committed: "", tentative: "" });
          setStreamTranslation({ committed: "", tentative: "", latency: null });
          displayRef.current = null;
        }
        if (overlayState === "caption") {
          // Fresh per-sentence caption display for this caption session.
          displayRef.current = new CaptionDisplay(
            3.5,
            () => performance.now() / 1000,
          );
          lastTransRef.current = { committed: "", tentative: "" };
          lastSourceRef.current = { committed: "", tentative: "" };
          shownCurrentRef.current = [];
          setShownCurrent([]);
          if (revealTimerRef.current) {
            clearTimeout(revealTimerRef.current);
            revealTimerRef.current = null;
          }
          setCaptionView({
            current: [],
            prev: [],
            partial: "",
            source: "",
            sourceHistory: [],
          });
          setStreamText({ committed: "", tentative: "" });
          setStreamTranslation({ committed: "", tentative: "", latency: null });
        }

        await syncLanguageFromSettings();
        // The Live panel flows downward from a top overlay and upward from a
        // bottom one; read the placement so the layout can flip to match.
        try {
          const settings = await commands.getAppSettings();
          if (settings.status === "ok") {
            setPosition(
              settings.data.overlay_position === "top" ? "top" : "bottom",
            );
          }
        } catch {
          // Keep the previous/default placement if settings can't be read.
        }
        setState(overlayState);
        if (overlayState === "streaming") {
          setPhase("listening");
          setWorkKind("transcribing");
          setElapsed(0);
          setSession((s) => s + 1); // remount the card fresh for this session
        }
        setIsVisible(true);
      });

      const unlistenHide = await listen("hide-overlay", () => {
        setIsVisible(false);
        setCaptureReady(false);
        displayRef.current = null;
      });

      const unlistenReady = await listen("recording-ready", () => {
        setElapsed(0);
        setCaptureReady(true);
      });

      const unlistenLevel = await listen<number[]>("mic-level", (event) => {
        const newLevels = event.payload as number[];
        // Exponential smoothing across the 16 buckets, then take the first N
        // bars for the shared waveform.
        const smoothed = smoothedLevelsRef.current.map((prev, i) => {
          const target = newLevels[i] || 0;
          return prev * 0.7 + target * 0.3;
        });
        smoothedLevelsRef.current = smoothed;
        setLevels(smoothed.slice(0, WAVE_BARS));
      });

      const unlistenStream = await events.streamTextEvent.listen((event) => {
        const display = displayRef.current;
        if (display) {
          const payload = event.payload;
          const prev = lastSourceRef.current;
          // Newly committed source is a commit to the source row (assembled into
          // sentences by the model); the ASR tail is the live hypothesis.
          if (
            payload.committed !== prev.committed &&
            payload.committed.startsWith(prev.committed)
          ) {
            const delta = payload.committed.slice(prev.committed.length);
            if (delta.trim()) display.finalSource(delta);
          }
          lastSourceRef.current = {
            committed: payload.committed,
            tentative: payload.tentative,
          };
          if (payload.tentative !== prev.tentative) {
            display.setPartial(payload.tentative);
          }
        }
        setStreamText(event.payload);
      });

      const unlistenTranslation = await events.streamTranslationEvent.listen(
        (event) => {
          const payload = event.payload;
          // Feed the caption display model: each newly committed sentence is a
          // final translation (`translation`), the draft of the in-progress
          // sentence is a provisional (`preview`).
          const display = displayRef.current;
          if (display) {
            const prev = lastTransRef.current;
            if (payload.committed !== prev.committed) {
              if (payload.committed.startsWith(prev.committed)) {
                const delta = payload.committed
                  .slice(prev.committed.length)
                  .trim();
                if (delta) {
                  const [sents] = splitSentences(delta);
                  if (sents.length) {
                    for (const s of sents) display.translation(s);
                  } else {
                    display.translation(delta);
                  }
                }
              }
            }
            if (
              payload.tentative.trim() &&
              payload.tentative !== prev.tentative
            ) {
              display.preview(payload.tentative);
            }
            lastTransRef.current = {
              committed: payload.committed,
              tentative: payload.tentative,
            };
          }
          if (!payload.committed && !payload.tentative) return;
          setStreamTranslation(payload);
        },
      );

      const unlistenPhase = await events.streamPhaseEvent.listen((event) => {
        const payload: StreamPhaseEvent = event.payload;
        setPhase(payload.phase);
        if (payload.kind) setWorkKind(payload.kind);
      });

      return () => {
        unlistenShow();
        unlistenHide();
        unlistenReady();
        unlistenLevel();
        unlistenStream();
        unlistenTranslation();
        unlistenPhase();
      };
    };

    setupEventListeners();
  }, []);

  // Caption display frame clock: advance the hold-drain every 100 ms (the WLK
  // view's FRAME_SEC) and reveal the current line with WLK's pacing: a line
  // that only GREW types its delta on unit by unit; anything else appears at
  // once.
  useEffect(() => {
    const id = setInterval(() => {
      const d = displayRef.current;
      if (!d) return;
      const st = d.tick();
      if (!st) return;
      setCaptionView(st);
      const target = st.current;
      if (revealTimerRef.current) {
        clearTimeout(revealTimerRef.current);
        revealTimerRef.current = null;
      }
      const steps = revealSteps(shownCurrentRef.current, target);
      if (steps.length <= 1) {
        shownCurrentRef.current = target;
        setShownCurrent(target);
        return;
      }
      const stepMs = Math.min(0.08, 1.8 / steps.length) * 1000;
      let i = 0;
      const advance = () => {
        if (i < steps.length) {
          shownCurrentRef.current = steps[i];
          setShownCurrent(steps[i]);
          i += 1;
          revealTimerRef.current =
            i < steps.length ? window.setTimeout(advance, stepMs) : null;
        }
      };
      advance();
    }, 100);
    return () => clearInterval(id);
  }, []);

  // Elapsed capture timer starts only once microphone samples are flowing.
  useEffect(() => {
    if (state !== "streaming" || !isVisible || !captureReady) return;
    const id = setInterval(() => setElapsed((e) => e + 1), 1000);
    return () => clearInterval(id);
  }, [state, isVisible, captureReady]);

  // Stick to the bottom as text streams in — but only while pinned, so a user who
  // has scrolled up to read history isn't yanked back down by the next chunk.
  useLayoutEffect(() => {
    const el = capRef.current;
    if (!el) return;
    // Fade the top edge only once text actually overflows the cap.
    setOverflowing(el.scrollHeight > el.clientHeight + 1);
    if (pinnedRef.current) el.scrollTop = el.scrollHeight;
  }, [streamText]);

  // Each fresh streaming session starts pinned to the bottom, fade cleared.
  useEffect(() => {
    pinnedRef.current = true;
    setOverflowing(false);
  }, [session]);

  if (!isVisible) return null;

  // Re-pin when the user is within ~a line of the bottom; unpin otherwise.
  const handleStreamScroll = () => {
    const el = capRef.current;
    if (!el) return;
    pinnedRef.current = el.scrollHeight - el.scrollTop - el.clientHeight <= 16;
  };

  const fmtTime = (s: number) =>
    `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;

  // ---- Shared building blocks (one visual language for every overlay form) ----
  const waveform = (
    <div className={`swave ${captureReady ? "ready" : "arming"}`}>
      {levels.map((v, i) => (
        <i
          key={i}
          style={{
            height: `${Math.max(3, Math.min(18, 3 + Math.pow(v, 0.7) * 15))}px`,
          }}
        />
      ))}
    </div>
  );

  const cancelBtn = (
    <button
      className="sx"
      aria-label="cancel"
      onClick={() => commands.cancelOperation()}
    >
      <svg viewBox="0 0 16 16" aria-hidden="true">
        <path
          d="M4 4 L12 12 M12 4 L4 12"
          stroke="currentColor"
          strokeWidth="1.6"
          strokeLinecap="round"
        />
      </svg>
    </button>
  );

  // dot (left) | waveform (center) | timer + cancel (right) — same structure for
  // pill & panel, so the Live morph is a pure width change.
  const listeningRow = (showTimer: boolean, showCancel: boolean) => (
    <div className="sbase">
      <div className="sbase-l">
        <span className={`sdot ${captureReady ? "ready" : "arming"}`} />
      </div>
      {waveform}
      <div className="sbase-r">
        {showTimer && <span className="stimer">{fmtTime(elapsed)}</span>}
        {showCancel && cancelBtn}
      </div>
    </div>
  );

  // spinner (left) | label (center) | cancel (right) — same 3-zone grid as the
  // listening row, so the label is centered.
  const workingRow = (label: string, showCancel: boolean) => (
    <div className="sbase">
      <div className="sbase-l">
        <span className="sspinner" />
      </div>
      <span className="swork-label">{label}</span>
      <div className="sbase-r">{showCancel && cancelBtn}</div>
    </div>
  );

  // ---- Caption overlay: the WLK caption bar ("both" layout) ----
  // Full-width bottom bar, black 0.85: the 42pt bold white active target line on
  // top, the newest committed source line (19pt muted), and the live ASR tail
  // (16pt dim italic) at the bottom. Drafts dim (opacity .55), committed bright.
  if (state === "caption") {
    const renderSpans = (spans: DisplayState["current"]) =>
      spans.map((sp, i) => (
        <span
          key={i}
          className={sp.style === PROVISIONAL ? "cap-draft" : "cap-final"}
        >
          {sp.text}
        </span>
      ));
    const sourceLine = captionView.sourceHistory.length
      ? captionView.sourceHistory[captionView.sourceHistory.length - 1]
      : "";
    return (
      <div className="caption-bar">
        <div className="caption-row caption-prev">
          {renderSpans(captionView.prev)}
        </div>
        <div className="caption-row caption-cur">{renderSpans(shownCurrent)}</div>
        <div className="caption-row caption-src">{sourceLine}</div>
        <div className="caption-row caption-partial">{captionView.source}</div>
      </div>
    );
  }

  // ---- Live overlay: a pill that sculpts open into a panel ----
  if (state === "streaming") {
    const hasText =
      streamText.committed.length > 0 || streamText.tentative.length > 0;
    const working = phase === "working";
    const done = phase === "done";
    // Keep the panel open whenever there's text — even while finalizing — so the
    // transcript stays put under a working spinner instead of collapsing and
    // squishing the text mid-stream. Only fall back to the small working pill
    // when there was no text to preserve.
    const open = hasText;
    const collapsed = working && !hasText;

    // Caption card: previous committed sentence above the active line; the
    // active line is the latest committed sentence plus the provisional draft.
    const tlSentences = streamTranslation.committed
      ? splitTranslationSentences(streamTranslation.committed)
      : [];
    const tlPrev =
      tlSentences.length > 1 ? tlSentences[tlSentences.length - 2] : "";
    const tlCur =
      tlSentences.length > 0 ? tlSentences[tlSentences.length - 1] : "";
    const tlLatency = streamTranslation.latency;
    const hasTranslation =
      tlPrev.length > 0 ||
      tlCur.length > 0 ||
      streamTranslation.tentative.length > 0;

    return (
      <div dir={direction} className={`ov-stage ${position}`}>
        <div
          key={session}
          className={`scard ${open ? "open" : ""} ${collapsed ? "working" : ""} ${
            isVisible ? "" : "leaving"
          }`}
        >
          <div className="stext">
            <div className="stext-clip">
              <div
                className={`stext-cap ${overflowing ? "overflowing" : ""}`}
                ref={capRef}
                onScroll={handleStreamScroll}
              >
                <p>
                  <span className="committed">
                    {streamText.committed ? streamText.committed + " " : ""}
                  </span>
                  <span className="tentative">{streamText.tentative}</span>
                  {/* Drop the blinking caret once finalizing — it's no longer
                      capturing, and a static spinner conveys the work. */}
                  {!working && <span className="scaret" />}
                </p>
                {hasTranslation && (
                  <div className="stranslation">
                    {tlPrev && <p className="stranslation-prev">{tlPrev}</p>}
                    <p className="stranslation-cur">
                      <span className="committed">
                        {tlCur ? tlCur + " " : ""}
                      </span>
                      <span className="tentative">
                        {streamTranslation.tentative}
                      </span>
                    </p>
                  </div>
                )}
                {hasTranslation && tlLatency && (
                  <div className="slatency">
                    asr {fmtSeconds(tlLatency.asr_ms)} · mt{" "}
                    {fmtSeconds(tlLatency.mt_ms)}
                  </div>
                )}
              </div>
            </div>
          </div>
          {working
            ? workingRow(
                workKind === "polishing"
                  ? t("overlay.processing")
                  : t("overlay.transcribing"),
                true,
              )
            : done
              ? null
              : listeningRow(open, true)}
        </div>
      </div>
    );
  }

  // ---- Minimal overlay: exactly one row at a time — waveform (recording), or a
  // spinner + label (transcribing / processing). Never both. The pill animates its
  // width between them; the cancel button is in both rows so it stays put.
  const working = state === "transcribing" || state === "processing";
  const workLabel =
    state === "processing"
      ? t("overlay.processing")
      : t("overlay.transcribing");

  return (
    <div
      dir={direction}
      className={`ov-stage ${position} ov-fade ${isVisible ? "show" : ""}`}
    >
      <div
        className={`scard compact ${working && isVisible ? "cworking" : ""}`}
      >
        {working ? workingRow(workLabel, true) : listeningRow(false, true)}
      </div>
    </div>
  );
};

export default RecordingOverlay;
