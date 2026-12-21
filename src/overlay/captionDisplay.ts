/**
 * Caption display model for the caption overlay.
 *
 * The source column is the WLK display-stack model: committed ASR chunks
 * assemble into a source row (printed as history lines on a sentence
 * terminator, a 1 s pause, or the 160-char cap) and the live ASR tail sits
 * behind them.
 *
 * The target caption line is deliberately simple and STABLE: only committed
 * (final) sentence translations are shown, one caption per sentence, each held
 * for `hold` seconds (a queued sentence waits at most half the hold before
 * taking over), the previous caption scrolling up to the `prev` line for its
 * own hold. Hy-MT3's provisional drafts retranslate from scratch as the ASR
 * tail grows, so rendering them produced a caption that flickered and
 * "retyped" its own prefix; drafts are not displayed.
 */

export const PROVISIONAL = "provisional"; // dimmed draft (kept for the palette)
export const FINAL_SAME = "same"; // bright committed
export const FINAL_ADD = "add"; // bright correction

export interface Span {
  text: string;
  style: string;
}

export interface DisplayState {
  current: Span[]; // the active caption line (a committed sentence)
  prev: Span[]; // the previous caption line
  partial: string; // the ASR live tail (uncommitted), plain
  /** The source row as the reader sees it: the committed assembly + the live tail. */
  source: string;
  /** The source row's printed lines, oldest first (whole sentences). */
  sourceHistory: string[];
}

/** Hunyuan placeholder artifact: model plumbing, never caption content. */
function stripHyPlaceholder(text: string): string {
  if (!text) return text;
  return text.replace(/<[\|｜][^\|｜]*[\|｜]>/g, "");
}

const SENTENCE_TERMINATORS = new Set([".", "!", "?", "。", "！", "？"]);

/** CJK / fullwidth codepoints: an assembly that crosses one takes no space. */
const CJK_CHAR_RE =
  /[\u3000-\u303f\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef]/;

/** The source row's two bounds: a pause prints the row, and so does a row that
 * reaches SOURCE_MAX_CHARS without a terminator. */
export const SOURCE_PAUSE_SEC = 1.0;
export const SOURCE_MAX_CHARS = 160;

/** Join a committed chunk onto the source text being assembled. */
function joinSource(left: string, right: string): string {
  if (!left) return right.replace(/^\s+/, "");
  if (!right) return left;
  if (/\s$/.test(left) || /^\s/.test(right)) return left + right;
  if (CJK_CHAR_RE.test(left[left.length - 1]) || CJK_CHAR_RE.test(right[0])) {
    return left + right;
  }
  return left + " " + right;
}

/** Split a caption text at sentence terminators: [complete sentences, trailing fragment]. */
export function splitSentences(text: string): [string[], string] {
  const sentences: string[] = [];
  let start = 0;
  for (let i = 0; i < text.length; i++) {
    if (SENTENCE_TERMINATORS.has(text[i])) {
      sentences.push(text.slice(start, i + 1).trimStart());
      start = i + 1;
    }
  }
  return [sentences, text.slice(start).trimStart()];
}

type Clock = () => number;

export class CaptionDisplay {
  private hold: number;
  private clock: Clock;

  // target caption lines (committed sentences only)
  private queue: string[] = [];
  private curText = "";
  private curShownAt: number;
  private prevText = "";
  private prevShownAt = 0;

  // source column: the live tail (the rolling hypothesis) and the row the
  // commits assemble, which the reader keeps as printed lines
  private partial = "";
  private srcCommitted = "";
  private srcHistory: string[] = [];
  private srcCommitAt: number;
  private partialShownAt: number;

  private dirty = false;

  constructor(holdSec: number, clock: Clock = () => performance.now() / 1000) {
    this.hold = holdSec;
    this.clock = clock;
    this.curShownAt = -holdSec;
    this.partialShownAt = clock();
    this.srcCommitAt = clock();
  }

  // ---- target feed: committed sentences only ----

  /** A committed translation (final): split into sentences and queued. */
  translation(text: string): void {
    const plain = stripHyPlaceholder(text || "");
    const [sents, fragment] = splitSentences(plain);
    const items = sents.length ? sents : fragment ? [fragment] : [];
    for (const s of items) {
      const t = s.trim();
      if (t) this.queue.push(t);
    }
    if (items.length) this.dirty = true;
  }

  // ---- source feed (WLK display-stack model) ----

  /** Set the source row's live tail (rolling, uncommitted ASR hypothesis); monotonic. */
  setPartial(text: string): void {
    text = stripHyPlaceholder(text || "");
    const cur = this.partial;
    const tail = this.liveTail(text);
    if (tail && cur && tail.length < cur.length) return;
    this.partial = tail;
    this.partialShownAt = this.clock();
  }

  /** The part of a rolling hypothesis the source row does not already say. */
  private liveTail(text: string): string {
    const committed = this.srcCommitted;
    if (committed && text.startsWith(committed)) {
      return text.slice(committed.length).replace(/^\s+/, "");
    }
    return text;
  }

  clearPartial(): void {
    this.partial = "";
  }

  /** Commit one ASR chunk into the source row (assembled into sentences). */
  finalSource(text: string): void {
    text = stripHyPlaceholder(text || "");
    const commit = text.trim();
    if (!commit) return;
    const tail = this.partial.trim();
    this.partial = tail.startsWith(commit)
      ? tail.slice(commit.length).replace(/^\s+/, "")
      : "";
    this.srcCommitted = joinSource(this.srcCommitted, commit);
    this.partialShownAt = this.clock();
    this.srcCommitAt = this.clock();
    this.promoteSourceRow();
    this.dirty = true;
  }

  private sourceRow(): string {
    return joinSource(this.srcCommitted, this.partial);
  }

  /** Print the assembly's completed sentences; keep the trailing fragment. */
  private promoteSourceRow(): void {
    const [complete, fragment] = splitSentences(this.srcCommitted);
    for (const s of complete) {
      if (s.trim()) this.srcHistory.push(s.trim());
    }
    this.srcCommitted = fragment;
    if (this.srcCommitted.length >= SOURCE_MAX_CHARS) {
      if (this.srcCommitted.trim()) this.srcHistory.push(this.srcCommitted.trim());
      this.srcCommitted = "";
    }
  }

  // ---- the drainer ----

  /** Advance the hold timers; returns the DisplayState to render, or null if unchanged. */
  tick(): DisplayState | null {
    const now = this.clock();
    let changed = false;
    if (this.dirty) {
      this.dirty = false;
      changed = true;
    }

    // source row pause bound: an assembly the ASR never terminates prints.
    if (
      this.srcCommitted &&
      !this.partial &&
      now - this.srcCommitAt >= SOURCE_PAUSE_SEC
    ) {
      this.srcHistory.push(this.srcCommitted.trim());
      this.srcCommitted = "";
      changed = true;
    }

    // caption line: a shown caption holds for `hold`; when sentences are
    // queued it yields after at most half the hold (min 1 s).
    const minShow = Math.max(1.0, this.hold / 2);
    const need = this.queue.length ? Math.min(this.hold, minShow) : this.hold;
    if (!this.curText && this.queue.length) {
      this.curText = this.queue.shift()!;
      this.curShownAt = now;
      changed = true;
    } else if (this.curText && now - this.curShownAt >= need) {
      if (this.queue.length) {
        this.prevText = this.curText;
        this.prevShownAt = now;
        this.curText = this.queue.shift()!;
        this.curShownAt = now;
      } else {
        this.curText = "";
      }
      changed = true;
    }

    // prev line expires on its own timer
    if (this.prevText && now - this.prevShownAt >= this.hold) {
      this.prevText = "";
      changed = true;
    }
    // the live source tail expires after silence
    if (this.partial && now - this.partialShownAt >= this.hold) {
      this.partial = "";
      changed = true;
    }

    if (!changed) return null;
    return this.state();
  }

  state(): DisplayState {
    return {
      current: this.curText ? [{ text: this.curText, style: FINAL_SAME }] : [],
      prev: this.prevText ? [{ text: this.prevText, style: FINAL_SAME }] : [],
      partial: this.partial,
      source: this.sourceRow(),
      sourceHistory: this.srcHistory.slice(),
    };
  }
}
