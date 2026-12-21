/**
 * Caption display model — a TypeScript port of WhisperLiveKit's
 * `whisperlivekit/caption_display.py` (`CaptionDisplay`), the same state
 * machine the terminal view, the native overlay and the replay consumer
 * render. The caption overlay in this app is a view over this model: feed it
 * the caption event stream (provisional drafts and committed sentence
 * translations) and call `tick()` on a frame clock; it returns the styled
 * `DisplayState` to render.
 *
 * Styling: provisional = dimmed draft, final same = bright, final add = bright
 * correction. The window's palette collapses the two bright styles to one tone
 * (dim = draft, bright = committed), matching WLK's OverlayRenderer.
 */

export const PROVISIONAL = "provisional"; // dimmed draft
export const FINAL_SAME = "same"; // bright, unchanged from provisional
export const FINAL_ADD = "add"; // bright correction

export interface Span {
  text: string;
  style: string;
}

export interface DisplayState {
  current: Span[]; // the active caption line
  prev: Span[]; // the scrolled-up history line
  partial: string; // the ASR live tail (uncommitted), plain
  /** The source row as the reader sees it: the committed assembly + the live tail. */
  source: string;
  /** The source row's printed lines, oldest first (whole sentences). */
  sourceHistory: string[];
}

interface Item {
  spans: Span[];
  plain: string;
  isFinal: boolean;
  amend: boolean;
  sentIdx: number;
  provisional: boolean;
}

/** Hunyuan placeholder artifact: model plumbing, never caption content. */
function stripHyPlaceholder(text: string): string {
  if (!text) return text;
  return text.replace(/<[\|｜][^\|｜]*[\|｜]>/g, "");
}

function truncateSpans(spans: Span[], n: number): Span[] {
  const out: Span[] = [];
  let used = 0;
  for (const sp of spans) {
    if (used + sp.text.length <= n) {
      out.push({ text: sp.text, style: sp.style });
      used += sp.text.length;
    } else if (used < n) {
      out.push({ text: sp.text.slice(0, n - used), style: sp.style });
      used = n;
      break;
    } else {
      break;
    }
  }
  return out;
}

function suffixSpan(text: string, n: number, style: string): Span[] {
  return text.length > n ? [{ text: text.slice(n), style }] : [];
}

function splitWords(s: string): string[] {
  const trimmed = s.trim();
  return trimmed ? trimmed.split(/\s+/) : [];
}

type Op = { op: "equal" | "replace"; i1: number; i2: number; j1: number; j2: number };

/** Word-level diff opcodes (equivalent of difflib.SequenceMatcher's opcodes). */
function diffOpcodes(a: string[], b: string[]): Op[] {
  const n = a.length;
  const m = b.length;
  // LCS length table
  const dp: number[][] = Array.from({ length: n + 1 }, () =>
    new Array<number>(m + 1).fill(0),
  );
  for (let i = n - 1; i >= 0; i--) {
    for (let j = m - 1; j >= 0; j--) {
      dp[i][j] =
        a[i] === b[j] ? dp[i + 1][j + 1] + 1 : Math.max(dp[i + 1][j], dp[i][j + 1]);
    }
  }
  const ops: Op[] = [];
  const matches: number[] = []; // indices of a/b matches in order
  let i = 0;
  let j = 0;
  while (i < n && j < m) {
    if (a[i] === b[j]) {
      matches.push(i, j);
      i++;
      j++;
    } else if (dp[i + 1][j] >= dp[i][j + 1]) {
      i++;
    } else {
      j++;
    }
  }
  // Walk matches turning gaps into replace ops and matches into equal ops.
  let ai = 0;
  let bj = 0;
  for (let k = 0; k < matches.length; k += 2) {
    const mi = matches[k];
    const mj = matches[k + 1];
    if (mi > ai || mj > bj) ops.push({ op: "replace", i1: ai, i2: mi, j1: bj, j2: mj });
    ops.push({ op: "equal", i1: mi, i2: mi + 1, j1: mj, j2: mj + 1 });
    ai = mi + 1;
    bj = mj + 1;
  }
  if (ai < n || bj < m) ops.push({ op: "replace", i1: ai, i2: n, j1: bj, j2: m });
  return ops;
}

function diffSpans(oldText: string, newText: string): Span[] {
  const ow = splitWords(oldText);
  const nw = splitWords(newText);
  const spans: Span[] = [];
  for (const op of diffOpcodes(ow, nw)) {
    const words = op.op === "equal" ? ow.slice(op.i1, op.i2) : nw.slice(op.j1, op.j2);
    if (!words.length) continue;
    const style = op.op === "equal" ? FINAL_SAME : FINAL_ADD;
    const tight =
      words.every((w) => w.length <= 1) && !words.some((ch) => /\s/.test(ch));
    let text = tight ? words.join("") : words.join(" ");
    if (spans.length) text = " " + text;
    spans.push({ text, style });
  }
  return spans;
}

function commonPrefixLen(a: string, b: string): number {
  let n = 0;
  const m = Math.min(a.length, b.length);
  while (n < m && a[n] === b[n]) n++;
  if (n < a.length && n > 0) {
    // backtrack to the last space so the kept prefix ends on a word edge
    const cut = a.lastIndexOf(" ", n - 1);
    if (cut > 0) n = cut + 1;
  }
  return n;
}

const SENTENCE_TERMINATORS = new Set([".", "!", "?", "。", "！", "？"]);

/** CJK / fullwidth codepoints: an assembly that crosses one takes no space. */
const CJK_CHAR_RE = /[\u3000-\u303f\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef]/;

/** The source row's two bounds (a commit is one ASR chunk; punctuation may be
 * missing for a whole utterance): pause prints the row, and so does a row that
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

const CJK_CLASS =
  "\\u3000-\\u303f\\u3400-\\u4dbf\\u4e00-\\u9fff\\uf900-\\ufaff\\uff00-\\uffef";
const DIFF_TOKEN_RE = new RegExp(`\\s*(?:[${CJK_CLASS}]|[^\\s${CJK_CLASS}]+)`, "gu");

function isCjkChar(ch: string): boolean {
  return CJK_CHAR_RE.test(ch);
}

/** Merge consecutive single-CJK-char tokens into pairs (2 chars per reveal step). */
function mergeCjkPairs(tokens: string[]): string[] {
  const out: string[] = [];
  let buf = "";
  for (const tok of tokens) {
    if (tok.length === 1 && isCjkChar(tok)) {
      buf += tok;
      if (buf.length >= 2) {
        out.push(buf);
        buf = "";
      }
    } else {
      if (buf) {
        out.push(buf);
        buf = "";
      }
      out.push(tok);
    }
  }
  if (buf) out.push(buf);
  return out;
}

function runsText(spans: Span[]): string {
  return spans.map((s) => s.text).join("");
}

/**
 * The frames the active row is revealed in, from what is on screen to the
 * model's line (WLK overlay.py `reveal_steps`). A line that only GREW types its
 * delta on unit by unit so the reader watches the sentence continue; anything
 * else — a new caption, a rewrite, a draft replaced by its final — appears at
 * once. Each step is a prefix of `target`, so its styles are the model's own.
 */
export function revealSteps(shown: Span[], target: Span[]): Span[][] {
  const shownText = runsText(shown);
  const targetText = runsText(target);
  if (!target.length || !shownText || !targetText.startsWith(shownText)) {
    return target.length ? [target.slice()] : [];
  }
  let cur = shownText;
  const steps: Span[][] = [];
  const delta = targetText.slice(shownText.length);
  const units = mergeCjkPairs(delta.match(DIFF_TOKEN_RE) ?? []);
  for (const unit of units) {
    const needsSpace =
      !!cur && !!unit && !unit.startsWith(" ") && !cur.endsWith(" ") && !isCjkChar(unit[0]);
    cur = needsSpace ? cur + " " + unit : cur + unit;
    steps.push(truncateSpans(target, cur.length));
  }
  return steps.length ? steps : [target.slice()];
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
  private partialShownAt: number;
  // current line
  private enPlain = "";
  private enSpans: Span[] = [];
  private enIsFinal = false;
  private enShownAt: number;
  // prev (history) line
  private enPrevPlain = "";
  private enPrevSpans: Span[] = [];
  private enPrevAt = 0;
  // the reader's backlog (uncapped: never evict a caption the reader has not seen)
  private queue: Item[] = [];
  // sentence-partitioned state
  private enDraftFull = "";
  private enSentTexts: string[] = [];
  private enCurrentSent = -1;
  private enLineProv = false;
  private enFrag = "";
  private queuedDraft: Item | null = null;
  private enPrevSentIdx = -1;
  private enLineSent = -1;
  // source column: the live tail (the rolling hypothesis) and the row the
  // commits assemble, which the reader keeps as printed lines
  private partial = "";
  private srcCommitted = ""; // committed text not yet promoted
  private srcHistory: string[] = []; // promoted (printed) source lines
  private srcCommitAt: number; // the last commit, for the pause bound
  private lastPartial = "";
  private lastState: DisplayState | null = null;
  private dirty = false;

  constructor(holdSec: number, clock: Clock = () => performance.now() / 1000) {
    this.hold = holdSec;
    this.clock = clock;
    this.partialShownAt = clock();
    this.srcCommitAt = clock();
    this.enShownAt = -holdSec;
  }

  // ---- feed methods ----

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

  /** Provisional (draft) translation — with the append effect + sentence routing. */
  preview(text: string): void {
    const plain = stripHyPlaceholder(text || "");
    if (plain === this.enDraftFull) return;
    const appended = !!this.enDraftFull && plain.startsWith(this.enDraftFull);
    const prevDraft = this.enDraftFull;
    const [completed, fragment] = splitSentences(plain);

    if (!this.enSentTexts.length && completed.length === 0) {
      this.enDraftFull = plain;
      this.previewLegacy(plain);
      return;
    }
    if (!this.enSentTexts.length && !fragment && completed.length <= 1) {
      this.enDraftFull = plain;
      this.previewLegacy(plain);
      return;
    }

    // sentence-aware routing
    const prevTexts = this.enSentTexts;
    const newCompleted = completed.filter((_, i) => i >= prevTexts.length);
    let remaining: string | null =
      !this.enIsFinal && this.enPlain ? this.enPlain : null;
    for (let i = 0; i < completed.length; i++) {
      const s = completed[i];
      if (i < prevTexts.length) {
        if (s !== prevTexts[i]) this.amendRoutedSentence(i, s);
        continue;
      }
      if (
        newCompleted.length &&
        remaining &&
        (remaining.startsWith(s) || s.startsWith(remaining))
      ) {
        this.enPrevPlain = s;
        this.enPrevSpans = [{ text: s, style: FINAL_SAME }];
        this.enPrevAt = this.clock();
        this.enPrevSentIdx = i;
        remaining = remaining.startsWith(s) ? remaining.slice(s.length).trimStart() : "";
      } else {
        this.enqueueSentence(s, i, false);
      }
    }
    this.enSentTexts = completed;
    this.enDraftFull = plain;
    if (this.enPrevSentIdx >= 0 && remaining !== null) {
      this.enPlain = fragment;
      this.enSpans = fragment ? [{ text: fragment, style: PROVISIONAL }] : [];
      this.enFrag = fragment;
      this.enIsFinal = false;
      this.enCurrentSent = -1;
      this.enLineProv = false;
      this.enLineSent = fragment ? completed.length : -1;
      this.enShownAt = this.clock() - this.hold;
      this.dirty = true;
    } else {
      this.enLineSent = fragment ? completed.length : -1;
      this.updateFragment(fragment, plain, appended, prevDraft);
    }
    this.dirty = true;
  }

  private keepCommitted(): void {
    if (this.queue.some((it) => !it.isFinal)) {
      this.queue = this.queue.filter((it) => it.isFinal);
    }
  }

  private previewLegacy(plain: string): void {
    const shown = this.enPlain;
    if (shown && !this.enIsFinal && plain.startsWith(shown)) {
      this.enPlain = plain;
      this.enSpans = [{ text: plain, style: PROVISIONAL }];
      this.enIsFinal = false;
      this.enShownAt = this.clock() - this.hold;
      this.keepCommitted();
      this.dirty = true;
      return;
    }
    if (shown && !this.enIsFinal) {
      const cpl = commonPrefixLen(shown, plain);
      if (cpl > 0) {
        this.enPlain = shown.slice(0, cpl);
        this.enSpans = truncateSpans(this.enSpans, cpl);
        const deltaSpans = suffixSpan(plain, cpl, PROVISIONAL);
        this.enqueueItem(
          {
            spans: deltaSpans,
            plain: plain.slice(cpl),
            isFinal: false,
            amend: true,
            sentIdx: -1,
            provisional: false,
          },
          false,
        );
        this.enShownAt = this.clock() - this.hold;
        this.dirty = true;
        return;
      }
      this.enPlain = "";
      this.enSpans = [];
    }
    const spans: Span[] = [{ text: plain, style: PROVISIONAL }];
    this.enqueueItem(
      {
        spans,
        plain,
        isFinal: false,
        amend: false,
        sentIdx: -1,
        provisional: false,
      },
      !!(shown && this.enIsFinal),
    );
  }

  private enqueueSentence(text: string, sentIdx: number, authoritative: boolean): void {
    const item: Item = {
      spans: [{ text, style: FINAL_SAME }],
      plain: text,
      isFinal: true,
      amend: false,
      sentIdx,
      provisional: !authoritative,
    };
    let cut = this.queue.length;
    while (cut > 0 && this.queue[cut - 1] === this.queuedDraft) cut -= 1;
    this.queue.splice(cut, 0, item);
  }

  private amendRoutedSentence(idx: number, text: string): void {
    if (idx === this.enPrevSentIdx && this.enPrevPlain) {
      this.enPrevPlain = text;
      this.enPrevSpans = [{ text, style: FINAL_SAME }];
      this.dirty = true;
      return;
    }
    if (idx === this.enCurrentSent && this.enPlain) {
      this.enSpans = diffSpans(this.enPlain, text);
      this.enPlain = text;
      this.enShownAt = this.clock();
      this.dirty = true;
      return;
    }
    for (const q of this.queue) {
      if (q.sentIdx === idx && q.provisional) {
        q.plain = text;
        q.spans = [{ text, style: FINAL_SAME }];
        return;
      }
    }
  }

  private updateFragment(
    fragment: string,
    plain: string,
    appended: boolean,
    prevDraft: string,
  ): void {
    if (fragment === this.enFrag && !this.queuedDraft) return;
    if (this.enCurrentSent >= 0) {
      this.queuedDraft = fragment
        ? {
            spans: [{ text: fragment, style: PROVISIONAL }],
            plain: fragment,
            isFinal: false,
            amend: false,
            sentIdx: -1,
            provisional: false,
          }
        : null;
      return;
    }
    const shown = this.enPlain;
    if (shown && this.enFrag && appended && fragment.startsWith(this.enFrag)) {
      const delta = suffixSpan(plain, prevDraft.length, PROVISIONAL);
      this.enPlain = fragment;
      this.enSpans = this.enSpans.concat(delta);
      this.enFrag = fragment;
      this.enIsFinal = false;
      this.enShownAt = this.clock() - this.hold;
      this.dirty = true;
      return;
    }
    if (shown && this.enFrag) {
      const cpl = commonPrefixLen(this.enFrag, fragment);
      if (cpl > 0) {
        this.enPlain = this.enFrag.slice(0, cpl);
        this.enSpans = truncateSpans(this.enSpans, cpl);
        const delta: Item = {
          spans: [{ text: fragment.slice(cpl), style: PROVISIONAL }],
          plain: fragment.slice(cpl),
          isFinal: false,
          amend: true,
          sentIdx: -1,
          provisional: false,
        };
        this.enqueueItem(delta, false);
        this.enFrag = fragment;
        this.enShownAt = this.clock() - this.hold;
        this.dirty = true;
        return;
      }
    }
    this.enPlain = fragment;
    this.enSpans = fragment ? [{ text: fragment, style: PROVISIONAL }] : [];
    this.enFrag = fragment;
    this.enCurrentSent = -1;
    this.enIsFinal = false;
    this.enShownAt = this.clock() - this.hold;
    this.dirty = true;
  }

  /** Final (committed) translation of an utterance/sentence, partitioned by sentence. */
  translation(text: string): void {
    const plain = stripHyPlaceholder(text || "");
    let [sents, fragment] = splitSentences(plain);
    if (!sents.length && fragment) {
      sents = [fragment];
      fragment = "";
    }
    const kept = this.queue.filter((it) => !it.provisional);
    if (sents.length <= 1 && !this.enSentTexts.length) {
      this.translationLegacy(plain);
      this.enDraftFull = plain;
      this.enFrag = "";
      this.queuedDraft = null;
      this.endUtteranceRouting();
      return;
    }

    if (this.enPrevSentIdx >= 0 && this.enPrevSentIdx < sents.length) {
      const auth = sents[this.enPrevSentIdx];
      if (auth !== this.enPrevPlain) {
        this.enPrevPlain = auth;
        this.enPrevSpans = [{ text: auth, style: FINAL_SAME }];
        this.dirty = true;
      }
    }
    let lineJ = -1;
    if (this.enPlain && !this.enIsFinal && this.enLineSent >= 0) {
      lineJ = Math.min(this.enLineSent, sents.length - 1);
    }
    const curI =
      this.enIsFinal && this.enLineProv ? this.enCurrentSent : -1;
    let start = 0;
    if (lineJ >= 0) {
      const auth = sents[lineJ];
      this.enSpans = diffSpans(this.enPlain, auth);
      this.enPlain = auth;
      this.enIsFinal = true;
      this.enLineProv = true;
      this.enCurrentSent = lineJ;
      this.enFrag = "";
      this.enShownAt = this.clock();
      this.dirty = true;
      start = lineJ + 1;
    } else if (curI >= 0 && curI < sents.length) {
      if (sents[curI] !== this.enPlain) {
        this.enSpans = diffSpans(this.enPlain, sents[curI]);
        this.enPlain = sents[curI];
        this.enIsFinal = true;
        this.enShownAt = this.clock();
        this.dirty = true;
      }
      start = curI + 1;
    } else if (this.enPlain && this.enIsFinal) {
      start = 0;
    }
    const newItems: Item[] = [];
    for (let i = 0; i < sents.length; i++) {
      if (i >= start) {
        newItems.push({
          spans: [{ text: sents[i], style: FINAL_SAME }],
          plain: sents[i],
          isFinal: true,
          amend: false,
          sentIdx: i,
          provisional: false,
        });
      }
    }
    this.queue = kept.concat(newItems);
    if (!this.enPlain && this.queue.length) this.enShownAt = -this.hold;
    this.endUtteranceRouting();
    this.enDraftFull = plain;
    this.enFrag = fragment;
    this.dirty = true;
  }

  private endUtteranceRouting(): void {
    this.enSentTexts = [];
    this.enPrevSentIdx = -1;
    this.enLineSent = -1;
    this.enCurrentSent = -1;
    this.enLineProv = false;
  }

  private translationLegacy(plain: string): void {
    const shown = this.enPlain;
    if (shown) {
      let cpl = 0;
      const n = Math.min(shown.length, plain.length);
      while (cpl < n && shown[cpl] === plain[cpl]) cpl++;
      if (cpl < shown.length) {
        const cut = shown.lastIndexOf(" ", cpl);
        cpl = cut >= 0 ? cut + 1 : 0;
      }
      const committed = plain.slice(0, cpl);
      if (!committed && shown) {
        if (this.enIsFinal) {
          this.enqueue([{ text: plain, style: FINAL_SAME }], plain, true, true);
          return;
        }
      }
      if (committed) {
        this.enPlain = plain;
        this.enSpans = [{ text: plain, style: FINAL_SAME }];
        this.enIsFinal = true;
        this.enShownAt = this.clock();
        this.keepCommitted();
        this.dirty = true;
        return;
      }
      this.enPlain = "";
      this.enSpans = [];
    }
    const spans: Span[] = [{ text: plain, style: FINAL_SAME }];
    const respect = this.queue.some((it) => it.isFinal);
    this.enqueue(spans, plain, true, respect);
  }

  private enqueue(
    spans: Span[],
    plain: string,
    isFinal: boolean,
    respectHold = false,
    amend = false,
    sentIdx = -1,
  ): void {
    this.enqueueItem(
      { spans, plain, isFinal, amend, sentIdx, provisional: false },
      respectHold,
    );
  }

  private enqueueItem(item: Item, respectHold = false): void {
    if (item.isFinal && this.enPlain && !this.enIsFinal) {
      this.enPlain = "";
      this.enSpans = [];
    }
    if (item.isFinal) {
      this.queue.push(item);
    } else {
      this.keepCommitted();
      this.queue.push(item);
    }
    if (!respectHold) this.enShownAt = -this.hold;
  }

  // ---- the drainer ----

  /** Advance the hold timers; returns the DisplayState to render, or null if unchanged. */
  tick(): DisplayState | null {
    const now = this.clock();
    const minShow = Math.max(1.0, this.hold / 2);
    let curChanged = false;
    let prevChanged = false;
    // the source row's pause bound: an assembly the ASR never terminates must
    // still become a printed line (a live tail means the ASR is still rolling).
    if (
      this.srcCommitted &&
      !this.partial &&
      now - this.srcCommitAt >= SOURCE_PAUSE_SEC
    ) {
      this.srcHistory.push(this.srcCommitted.trim());
      this.srcCommitted = "";
      curChanged = true;
    }
    // How long the shown line holds before a queued item takes over. A shown
    // FINAL holds for the full `hold` before a queued DRAFT can displace it (the
    // reader keeps the committed caption; drafts never preempt committed
    // content); back-to-back finals keep the shorter min-show for pacing.
    const nextIsDraft = this.queue.length > 0 && !this.queue[0].isFinal;
    const releaseAfter =
      this.enIsFinal && nextIsDraft ? this.hold : Math.min(this.hold, minShow);
    if (this.queue.length && now - this.enShownAt >= releaseAfter) {
      const item = this.queue.shift()!;
      const { spans, plain, isFinal, amend } = item;
      this.enCurrentSent = item.sentIdx;
      this.enLineProv = item.provisional && item.sentIdx >= 0;
      this.enFrag = "";
      if (amend) {
        const joiner =
          !this.enPlain || /^\s/.test(plain) || /\s$/.test(this.enPlain) ? "" : " ";
        if (joiner) this.enSpans.push({ text: joiner, style: FINAL_SAME });
        this.enPlain += joiner + plain;
        this.enSpans = this.enSpans.concat(spans);
        this.enIsFinal = isFinal;
        this.enShownAt = now;
        curChanged = true;
      } else {
        const scrollUp =
          !!this.enPlain && plain !== this.enPlain && this.enIsFinal;
        if (scrollUp) {
          this.enPrevPlain = this.enPlain;
          this.enPrevSpans = this.enSpans;
          this.enPrevAt = now;
          prevChanged = true;
        }
        this.enPlain = plain;
        this.enSpans = spans;
        this.enIsFinal = isFinal;
        this.enShownAt = now;
        curChanged = true;
      }
    } else {
      if (
        this.queuedDraft &&
        this.enIsFinal &&
        now - this.enShownAt >= this.hold
      ) {
        const d = this.queuedDraft;
        this.queuedDraft = null;
        this.enPlain = d.plain;
        this.enSpans = d.spans.slice();
        this.enIsFinal = false;
        this.enCurrentSent = -1;
        this.enFrag = d.plain;
        this.enShownAt = now - this.hold;
        curChanged = true;
      } else if (
        this.enPlain &&
        this.enIsFinal &&
        now - this.enShownAt >= this.hold
      ) {
        this.enPlain = "";
        this.enSpans = [];
        this.enIsFinal = false;
        this.enCurrentSent = -1;
        curChanged = true;
      }
      if (this.partial && now - this.partialShownAt >= this.hold) {
        this.partial = "";
        curChanged = true;
      }
      if (this.enPrevPlain && now - this.enPrevAt >= this.hold) {
        this.enPrevPlain = "";
        this.enPrevSpans = [];
        prevChanged = true;
      }
    }
    if (this.dirty) {
      curChanged = true;
      this.dirty = false;
    }
    if (
      !curChanged &&
      !prevChanged &&
      this.partial === this.lastPartial
    ) {
      return null;
    }
    this.lastPartial = this.partial;
    const state: DisplayState = {
      current: this.enSpans.slice(),
      prev: this.enPrevSpans.slice(),
      partial: this.partial,
      source: this.sourceRow(),
      sourceHistory: this.srcHistory.slice(),
    };
    if (
      this.lastState &&
      state.current.length === this.lastState.current.length &&
      state.prev.length === this.lastState.prev.length &&
      state.partial === this.lastState.partial &&
      state.source === this.lastState.source &&
      state.sourceHistory.length === this.lastState.sourceHistory.length &&
      state.sourceHistory.every(
        (s, i) => s === this.lastState!.sourceHistory[i],
      ) &&
      state.current.every(
        (s, i) =>
          s.text === this.lastState!.current[i].text &&
          s.style === this.lastState!.current[i].style,
      ) &&
      state.prev.every(
        (s, i) =>
          s.text === this.lastState!.prev[i].text &&
          s.style === this.lastState!.prev[i].style,
      )
    ) {
      return null;
    }
    this.lastState = state;
    return state;
  }

  state(): DisplayState {
    return {
      current: this.enSpans.slice(),
      prev: this.enPrevSpans.slice(),
      partial: this.partial,
      source: this.sourceRow(),
      sourceHistory: this.srcHistory.slice(),
    };
  }
}
