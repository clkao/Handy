//! Live caption translation for the streaming overlay.
//!
//! While the ASR stream commits source text, a background thread translates
//! each completed sentence with a local OpenAI-compatible server
//! (`lunatic-local serve` running Hy-MT3-1.8B) and emits
//! [`StreamTranslationEvent`]s that the overlay renders under the source line.
//!
//! Two levels of output, both in the same event:
//! - `committed`: translations of sentences the ASR has committed;
//! - `tentative`: a draft translation of the current, still-uncommitted
//!   sentence (the ASR `partial` tail plus any committed-but-unpunctuated
//!   remainder), refreshed at most every [`DRAFT_MIN_INTERVAL`].
//!
//! The event also carries EWMA latencies: `asr_ms` (from the first appearance
//! of a sentence's words as partial text to the moment it commits) and `mt_ms`
//! (one translation request).
//!
//! The prompt is built so the instruction (+ optional glossary) is a fixed
//! prefix and the source text comes last: the server reuses the matching
//! token prefix from the previous request (`cached_tokens`), which makes
//! per-sentence requests cheap.
//!
//! Commit granularity is a sentence boundary today. A simultaneous-MT
//! (AlignAtt) implementation would drive the same event with a word-level
//! commit boundary and an alignment table; see
//! `_work/lunatic-alignatt-requirement.md` for the attention API that needs.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::Mutex;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use futures_util::StreamExt;
use log::{debug, warn};
use serde::Deserialize;
use serde_json::json;
use tauri::AppHandle;
use tauri_specta::Event;

use crate::managers::transcription::{CaptionLatency, StreamTranslationEvent};

/// Upper bound for a single sentence translation (connect fails fast when the
/// server is not running; a slow sentence is abandoned rather than blocking
/// the caption line forever).
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
const CONNECT_TIMEOUT: Duration = Duration::from_secs(2);
const MAX_TOKENS: u32 = 256;
const FINALIZE_TIMEOUT: Duration = Duration::from_secs(20);
/// Minimum spacing between two draft (tentative) translation requests.
const DRAFT_MIN_INTERVAL: Duration = Duration::from_millis(250);
/// Drafts shorter than this (trimmed) are skipped.
const DRAFT_MIN_CHARS: usize = 4;
/// EWMA smoothing factor for the latency readout (same as the WLK captioning).
const EWMA_ALPHA: f64 = 0.3;

/// Runtime-only override from the `--caption-translate` CLI flags (same
/// runtime-only semantics as `--debug`: not persisted to settings).
static CLI_OVERRIDE: Mutex<Option<TranslateConfig>> = Mutex::new(None);

/// Whether the current session was started as a caption session (the
/// `caption` shortcut binding): continuous listening, caption card,
/// translation on, no paste.
static SESSION_CAPTION: AtomicBool = AtomicBool::new(false);

#[derive(Clone, Debug, Default)]
pub struct TranslateConfig {
    /// Base URL of the OpenAI-compatible translation server, e.g.
    /// `http://127.0.0.1:18090`.
    pub base_url: String,
    /// Target language name as written in the instruction ("English").
    pub target_lang: String,
    /// Optional glossary text (e.g. `半導體 = semiconductor; 台積電 = TSMC`).
    /// Kept identical across requests in a stream so the prefix cache hits.
    pub glossary: String,
    /// handy's custom words: used for the glossary prompt and for the
    /// post-hoc source correction (apply_custom_words).
    pub custom_words: Vec<String>,
    /// Word correction threshold (handy's `word_correction_threshold`).
    pub word_correction_threshold: f64,
}

/// Build the glossary text from the free-form glossary setting and handy's
/// custom words: entries containing `=` are `source = target` term pairs;
/// bare entries are terms that must stay unchanged (proper nouns etc.).
/// The result goes into the fixed instruction prefix, so it must be identical
/// across the sentences of a stream (it is — built once at translator start).
pub fn build_glossary(extra: &str, custom_words: &[String]) -> String {
    let mut pairs: Vec<String> = Vec::new();
    let mut keep: Vec<String> = Vec::new();
    let mut push = |item: &str| {
        let item = item.trim();
        if item.is_empty() {
            return;
        }
        if item.contains('=') {
            if !pairs.iter().any(|p| p == item) {
                pairs.push(item.to_string());
            }
        } else if !keep.iter().any(|k| k == item) {
            keep.push(item.to_string());
        }
    };
    for item in extra.split([';', '\n']) {
        push(item);
    }
    for item in custom_words {
        push(item);
    }
    let mut out = String::new();
    if !pairs.is_empty() {
        out.push_str("Glossary (use exactly these translations): ");
        out.push_str(&pairs.join("; "));
    }
    if !keep.is_empty() {
        if !out.is_empty() {
            out.push_str(". ");
        }
        out.push_str("Keep these terms unchanged: ");
        out.push_str(&keep.join(", "));
    }
    out
}

impl TranslateConfig {
    /// The fixed prefix: instruction (and glossary when set). Identical for
    /// every sentence of a stream.
    fn instruction(&self) -> String {
        let mut p = format!(
            "Translate the following text into {}. Note that you should only output the translated result without any additional explanation:",
            self.target_lang
        );
        let glossary = self.glossary.trim();
        if !glossary.is_empty() {
            p.push('\n');
            p.push_str(glossary);
        }
        p
    }

    fn prompt(&self, source: &str) -> String {
        format!("{}\n\n{}", self.instruction(), source)
    }
}

pub fn set_cli_override(cfg: TranslateConfig) {
    *CLI_OVERRIDE.lock().unwrap() = Some(cfg);
}

pub fn cli_override() -> Option<TranslateConfig> {
    CLI_OVERRIDE.lock().unwrap().clone()
}

pub fn set_session_caption(on: bool) {
    SESSION_CAPTION.store(on, Ordering::Relaxed);
}

pub fn session_caption() -> bool {
    SESSION_CAPTION.load(Ordering::Relaxed)
}

#[derive(Deserialize)]
struct ChatChunk {
    #[serde(default)]
    choices: Vec<ChunkChoice>,
}

#[derive(Deserialize)]
struct ChunkChoice {
    #[serde(default)]
    delta: ChunkDelta,
}

#[derive(Deserialize, Default)]
struct ChunkDelta {
    #[serde(default)]
    content: Option<String>,
}

/// Translate one segment, calling `on_delta(accumulated)` for every streamed
/// chunk. Returns the trimmed final translation.
async fn translate_streaming_async<F: FnMut(&str)>(
    client: &reqwest::Client,
    cfg: &TranslateConfig,
    source: &str,
    mut on_delta: F,
) -> Result<String, String> {
    let url = format!("{}/v1/chat/completions", cfg.base_url.trim_end_matches('/'));
    let body = json!({
        "model": "default",
        "temperature": 0,
        "max_tokens": MAX_TOKENS,
        "stream": true,
        "messages": [{ "role": "user", "content": cfg.prompt(source) }],
    });
    let resp = client
        .post(&url)
        .json(&body)
        .send()
        .await
        .map_err(|e| format!("request failed: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("HTTP {}", resp.status()));
    }

    let mut stream = resp.bytes_stream();
    let mut buf = String::new();
    let mut out = String::new();
    while let Some(chunk) = stream.next().await {
        let bytes = chunk.map_err(|e| format!("stream error: {e}"))?;
        buf.push_str(&String::from_utf8_lossy(&bytes));
        while let Some(pos) = buf.find('\n') {
            let line: String = buf.drain(..pos + 1).collect();
            let line = line.trim();
            let Some(data) = line.strip_prefix("data:") else {
                continue;
            };
            let data = data.trim();
            if data.is_empty() || data == "[DONE]" {
                continue;
            }
            if let Ok(parsed) = serde_json::from_str::<ChatChunk>(data) {
                if let Some(content) = parsed
                    .choices
                    .first()
                    .and_then(|c| c.delta.content.as_deref())
                {
                    out.push_str(content);
                    on_delta(out.as_str());
                }
            }
        }
    }
    Ok(out.trim().to_string())
}

#[derive(Default, Clone, Copy)]
struct LatencyEwma {
    asr_s: Option<f64>,
    mt_s: Option<f64>,
}

impl LatencyEwma {
    fn record(prev: Option<f64>, sample: f64) -> Option<f64> {
        Some(match prev {
            None => sample,
            Some(p) => p + EWMA_ALPHA * (sample - p),
        })
    }

    fn record_asr(&mut self, sample: f64) {
        self.asr_s = Self::record(self.asr_s, sample);
    }

    fn record_mt(&mut self, sample: f64) {
        self.mt_s = Self::record(self.mt_s, sample);
    }

    fn snapshot(&self) -> CaptionLatency {
        CaptionLatency {
            asr_ms: self.asr_s.unwrap_or(0.0) * 1000.0,
            mt_ms: self.mt_s.unwrap_or(0.0) * 1000.0,
        }
    }
}

fn emit_translation(app: &AppHandle, committed: &str, tentative: &str, latency: &LatencyEwma) {
    let _ = StreamTranslationEvent {
        committed: committed.to_string(),
        tentative: tentative.to_string(),
        latency: Some(latency.snapshot()),
    }
    .emit(app);
}

/// Translate one segment on the calling thread (blocking), streaming the
/// tentative text into the event bus. Returns `(text, elapsed)` or `None` on
/// failure (logged).
fn translate_segment(
    client: &reqwest::Client,
    cfg: &TranslateConfig,
    app: &AppHandle,
    source: &str,
    committed_so_far: &str,
    latency: &LatencyEwma,
) -> Option<(String, Duration)> {
    let started = Instant::now();
    // Source-side hot-word correction (handy's fuzzy custom-word matcher on the
    // committed source before it reaches the MT).
    let corrected;
    let source = if cfg.custom_words.is_empty() {
        source
    } else {
        corrected = crate::audio_toolkit::apply_custom_words(
            source,
            &cfg.custom_words,
            cfg.word_correction_threshold,
        );
        corrected.as_str()
    };
    let result = tauri::async_runtime::block_on(translate_streaming_async(
        client, cfg, source, |acc| {
            emit_translation(app, committed_so_far, acc, latency);
        },
    ));
    let elapsed = started.elapsed();
    match result {
        Ok(text) => {
            debug!(
                "caption-translate: {} chars in {} ms -> {} chars",
                source.chars().count(),
                elapsed.as_millis(),
                text.chars().count()
            );
            Some((text, elapsed))
        }
        Err(e) => {
            warn!("caption translate failed: {}", e);
            None
        }
    }
}

/// Split off the first complete sentence from `s`: a terminator at a sentence
/// boundary, or a CJK terminator / newline. `None` when `s` has no complete
/// sentence yet (the caller keeps it pending for the next update).
fn split_first_sentence(s: &str) -> Option<(String, String)> {
    let chars: Vec<char> = s.chars().collect();
    for (i, c) in chars.iter().enumerate() {
        match *c {
            '。' | '！' | '？' | '；' | '…' | '\n' => {
                let end = i + 1;
                return Some((
                    chars[..end].iter().collect(),
                    chars[end..].iter().collect(),
                ));
            }
            '.' | '!' | '?' => {
                // A Latin terminator at the very end may still be continued by
                // the next update (e.g. an abbreviation); require a following
                // whitespace to call it complete.
                match chars.get(i + 1) {
                    Some(next) if next.is_whitespace() => {
                        let end = i + 1;
                        return Some((
                            chars[..end].iter().collect(),
                            chars[end..].iter().collect(),
                        ));
                    }
                    _ => continue,
                }
            }
            _ => {}
        }
    }
    None
}

/// The source text of the in-progress sentence: the committed-but-unfinished
/// remainder followed by the ASR's tentative tail.
fn draft_source(pending: &str, tentative: &str) -> String {
    let mut s = String::with_capacity(pending.len() + tentative.len());
    s.push_str(pending);
    s.push_str(tentative);
    s.trim().to_string()
}

enum CaptionCmd {
    /// Append-only snapshot of the ASR committed text plus the tentative tail.
    Update { committed: String, tentative: String },
    /// Dynamic glossary fragment (slide OCR text), appended to the static one.
    SetGlossary(String),
    /// Flush the remaining source and reply with the final translation.
    Finalize(mpsc::Sender<String>),
    Cancel,
}

/// Handle to the background caption-translation thread.
pub struct CaptionTranslator {
    tx: mpsc::Sender<CaptionCmd>,
    handle: Option<JoinHandle<()>>,
}

impl CaptionTranslator {
    pub fn start(app: AppHandle, cfg: TranslateConfig) -> Self {
        let (tx, rx) = mpsc::channel();
        let handle = thread::Builder::new()
            .name("caption-translator".into())
            .spawn(move || translator_thread(app, cfg, rx))
            .ok();
        Self { tx, handle }
    }

    /// Feed the current committed ASR text (append-only snapshot) and the
    /// tentative tail.
    pub fn update(&self, committed: &str, tentative: &str) {
        let _ = self.tx.send(CaptionCmd::Update {
            committed: committed.to_string(),
            tentative: tentative.to_string(),
        });
    }

    /// Replace the dynamic (slide OCR) glossary fragment. Empty clears it.
    pub fn set_glossary(&self, glossary: String) {
        let _ = self.tx.send(CaptionCmd::SetGlossary(glossary));
    }

    /// Translate whatever is left and return the full translation.
    pub fn finalize(mut self) -> String {
        let (reply_tx, reply_rx) = mpsc::channel();
        let out = if self.tx.send(CaptionCmd::Finalize(reply_tx)).is_ok() {
            reply_rx.recv_timeout(FINALIZE_TIMEOUT).unwrap_or_default()
        } else {
            String::new()
        };
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
        out
    }

    pub fn cancel(mut self) {
        let _ = self.tx.send(CaptionCmd::Cancel);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn translator_thread(app: AppHandle, mut cfg: TranslateConfig, rx: mpsc::Receiver<CaptionCmd>) {
    let client = tauri::async_runtime::block_on(async {
        reqwest::Client::builder()
            .connect_timeout(CONNECT_TIMEOUT)
            .timeout(REQUEST_TIMEOUT)
            .build()
    });
    let client = match client {
        Ok(c) => c,
        Err(e) => {
            warn!("caption translate: failed to build HTTP client: {}", e);
            return;
        }
    };

    // The static glossary (custom words) and the dynamic one (slide OCR): the
    // instruction prefix is their combination, rebuilt on each slide change.
    let static_glossary = cfg.glossary.clone();

    // Source text already consumed (the append-only prefix of the snapshots).
    let mut consumed = String::new();
    // Committed source text after the last complete sentence.
    let mut pending = String::new();
    // Latest tentative tail (the ASR partial, uncommitted).
    let mut tentative = String::new();
    // Committed translation so far.
    let mut translated = String::new();
    // The draft (tentative) translation: source it was made from and its text.
    let mut draft_src = String::new();
    let mut last_draft_at: Option<Instant> = None;
    // When the current sentence's words first showed up as tentative text.
    let mut asr_started: Option<Instant> = None;
    let mut latency = LatencyEwma::default();

    /// Handle one Update: append newly committed text, translate any complete
    /// sentences, then (if due) refresh the draft of the in-progress sentence.
    macro_rules! handle_update {
        ($committed:expr, $tentative:expr) => {{
            let snapshot: String = $committed;
            let tail: String = $tentative;
            let new_text = if let Some(rest) = snapshot.strip_prefix(consumed.as_str()) {
                rest.to_string()
            } else {
                // Not an append-only snapshot (should not happen): resync.
                consumed.clear();
                pending.clear();
                translated.clear();
                draft_src.clear();
                snapshot.clone()
            };
            if !new_text.is_empty() {
                consumed.push_str(&new_text);
                pending.push_str(&new_text);
            }
            tentative = tail;
            if asr_started.is_none()
                && (!pending.trim().is_empty() || !tentative.trim().is_empty())
            {
                asr_started = Some(Instant::now());
            }
            let mut changed = false;
            while let Some((sentence, rest)) = split_first_sentence(&pending) {
                pending = rest;
                let sentence = sentence.trim().to_string();
                if sentence.is_empty() {
                    continue;
                }
                if let Some((t, elapsed)) = translate_segment(
                    &client,
                    &cfg,
                    &app,
                    &sentence,
                    &translated,
                    &latency,
                ) {
                    append_translation(&mut translated, &t);
                    latency.record_mt(elapsed.as_secs_f64());
                    if let Some(started) = asr_started.take() {
                        latency.record_asr(started.elapsed().as_secs_f64());
                    }
                    changed = true;
                    // The sentence that turned into a committed translation is
                    // no longer the draft; force a fresh draft for the rest.
                    draft_src.clear();
                }
            }
            if changed {
                emit_translation(&app, &translated, "", &latency);
            }

            // Draft translation of the in-progress sentence (provisional
            // caption), refreshed at most every DRAFT_MIN_INTERVAL.
            let src = draft_source(&pending, &tentative);
            let due = src != draft_src
                && src.chars().count() >= DRAFT_MIN_CHARS
                && last_draft_at.map_or(true, |t| t.elapsed() >= DRAFT_MIN_INTERVAL);
            if due {
                last_draft_at = Some(Instant::now());
                if let Some((t, elapsed)) =
                    translate_segment(&client, &cfg, &app, &src, &translated, &latency)
                {
                    latency.record_mt(elapsed.as_secs_f64());
                    draft_src = src;
                    emit_translation(&app, &translated, &t, &latency);
                }
            } else if src.is_empty() && !draft_src.is_empty() {
                draft_src.clear();
                emit_translation(&app, &translated, "", &latency);
            }
        }};
    }

    loop {
        // Wait for a command, waking early when a throttled draft is due.
        let wait = {
            let src = draft_source(&pending, &tentative);
            let draft_due = src != draft_src && src.chars().count() >= DRAFT_MIN_CHARS;
            if draft_due {
                last_draft_at
                    .map(|t| DRAFT_MIN_INTERVAL.saturating_sub(t.elapsed()))
                    .unwrap_or(Duration::ZERO)
            } else {
                Duration::from_millis(250)
            }
        };
        match rx.recv_timeout(wait) {
            Ok(CaptionCmd::Update {
                committed,
                tentative: tail,
            }) => {
                handle_update!(committed, tail);
            }
            Ok(CaptionCmd::SetGlossary(glossary)) => {
                cfg.glossary = combine_glossary(&static_glossary, &glossary);
            }
            Ok(CaptionCmd::Finalize(reply)) => {
                let tail = draft_source(&pending, &tentative);
                pending.clear();
                tentative.clear();
                if !tail.is_empty() {
                    if let Some((t, elapsed)) =
                        translate_segment(&client, &cfg, &app, &tail, &translated, &latency)
                    {
                        append_translation(&mut translated, &t);
                        latency.record_mt(elapsed.as_secs_f64());
                    }
                }
                emit_translation(&app, &translated, "", &latency);
                let _ = reply.send(translated.clone());
                break;
            }
            Ok(CaptionCmd::Cancel) | Err(mpsc::RecvTimeoutError::Disconnected) => break,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                // No new input: refresh a due draft (throttled).
                let src = draft_source(&pending, &tentative);
                let due = src != draft_src
                    && src.chars().count() >= DRAFT_MIN_CHARS
                    && last_draft_at.map_or(true, |t| t.elapsed() >= DRAFT_MIN_INTERVAL);
                if due {
                    last_draft_at = Some(Instant::now());
                    if let Some((t, elapsed)) =
                        translate_segment(&client, &cfg, &app, &src, &translated, &latency)
                    {
                        latency.record_mt(elapsed.as_secs_f64());
                        draft_src = src;
                        emit_translation(&app, &translated, &t, &latency);
                    }
                }
            }
        }
    }
}

/// The full glossary: the static (custom words) part plus the dynamic (slide
/// OCR) fragment, one per line.
fn combine_glossary(static_part: &str, dynamic_part: &str) -> String {
    let s = static_part.trim();
    let d = dynamic_part.trim();
    match (s.is_empty(), d.is_empty()) {
        (true, true) => String::new(),
        (true, false) => d.to_string(),
        (false, true) => s.to_string(),
        (false, false) => format!("{s}\n{d}"),
    }
}

fn append_translation(translated: &mut String, text: &str) {
    if text.is_empty() {
        return;
    }
    if !translated.is_empty() {
        translated.push(' ');
    }
    translated.push_str(text);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_keeps_instruction_and_glossary_first() {
        let cfg = TranslateConfig {
            base_url: "http://127.0.0.1:18090".into(),
            target_lang: "English".into(),
            glossary: "Glossary (use exactly these translations): 台積電 = TSMC".into(),
            ..Default::default()
        };
        let p = cfg.prompt("今天天氣很好。");
        assert!(p.starts_with(
            "Translate the following text into English. Note that you should only output the translated result without any additional explanation:"
        ));
        assert!(p.contains("台積電 = TSMC"));
        assert!(p.ends_with("\n\n今天天氣很好。"));
    }

    #[test]
    fn sentence_split_latin_and_cjk() {
        let (s, rest) = split_first_sentence("Hello world. Next one").unwrap();
        assert_eq!(s, "Hello world.");
        assert_eq!(rest, " Next one");

        // No terminator yet -> pending.
        assert!(split_first_sentence("Hello world").is_none());
        // Trailing '.' at the end of a snapshot waits for more text.
        assert!(split_first_sentence("Hello world.").is_none());

        let (s, rest) = split_first_sentence("今天天氣很好。明天會下雨").unwrap();
        assert_eq!(s, "今天天氣很好。");
        assert_eq!(rest, "明天會下雨");
    }

    #[test]
    fn glossary_from_custom_words() {
        let g = build_glossary(
            "半導體 = semiconductor",
            &[
                "台積電 = TSMC".to_string(),
                "Earendil".to_string(),
                "半導體 = semiconductor".to_string(),
            ],
        );
        assert_eq!(
            g,
            "Glossary (use exactly these translations): 半導體 = semiconductor; 台積電 = TSMC. Keep these terms unchanged: Earendil"
        );
        assert_eq!(build_glossary("", &[]), "");
    }

    #[test]
    fn draft_source_joins_pending_and_tail() {
        assert_eq!(draft_source("今天天氣", "很好。"), "今天天氣很好。");
        assert_eq!(draft_source("Hello", " world"), "Hello world");
        assert_eq!(draft_source("", "   "), "");
    }
}
