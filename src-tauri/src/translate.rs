//! Live caption translation for the streaming overlay.
//!
//! While the ASR stream commits source text, a background thread translates
//! each completed sentence with a local OpenAI-compatible server
//! (`lunatic-local serve` running Hy-MT3-1.8B) and emits
//! [`StreamTranslationEvent`]s that the overlay renders under the source line.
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

use std::sync::mpsc;
use std::sync::Mutex;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use log::{debug, warn};
use futures_util::StreamExt;
use serde::Deserialize;
use serde_json::json;
use tauri::AppHandle;
use tauri_specta::Event;

use crate::managers::transcription::StreamTranslationEvent;

/// Upper bound for a single sentence translation (connect fails fast when the
/// server is not running; a slow sentence is abandoned rather than blocking
/// the caption line forever).
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
const CONNECT_TIMEOUT: Duration = Duration::from_secs(2);
const MAX_TOKENS: u32 = 256;
const FINALIZE_TIMEOUT: Duration = Duration::from_secs(20);

/// Runtime-only override from the `--caption-translate` CLI flags (same
/// runtime-only semantics as `--debug`: not persisted to settings).
static CLI_OVERRIDE: Mutex<Option<TranslateConfig>> = Mutex::new(None);

#[derive(Clone, Debug)]
pub struct TranslateConfig {
    /// Base URL of the OpenAI-compatible translation server, e.g.
    /// `http://127.0.0.1:18090`.
    pub base_url: String,
    /// Target language name as written in the instruction ("English").
    pub target_lang: String,
    /// Optional glossary text (e.g. `半導體 = semiconductor; 台積電 = TSMC`).
    /// Kept identical across requests in a stream so the prefix cache hits.
    pub glossary: String,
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
            p.push_str("\nGlossary (use exactly these translations): ");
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

fn emit_translation(app: &AppHandle, committed: &str, tentative: &str) {
    let _ = StreamTranslationEvent {
        committed: committed.to_string(),
        tentative: tentative.to_string(),
    }
    .emit(app);
}

/// Translate one segment on the calling thread (blocking), streaming the
/// tentative text into the event bus. Returns `None` on failure (logged).
fn translate_segment(
    client: &reqwest::Client,
    cfg: &TranslateConfig,
    app: &AppHandle,
    source: &str,
    committed_so_far: &str,
) -> Option<String> {
    let started = Instant::now();
    let result = tauri::async_runtime::block_on(translate_streaming_async(
        client, cfg, source, |acc| {
            emit_translation(app, committed_so_far, acc);
        },
    ));
    match result {
        Ok(text) => {
            debug!(
                "caption-translate: {} chars in {} ms -> {} chars",
                source.chars().count(),
                started.elapsed().as_millis(),
                text.chars().count()
            );
            Some(text)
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

enum CaptionCmd {
    /// Append-only snapshot of the ASR committed text.
    Committed(String),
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

    /// Feed the current committed ASR text (append-only snapshots).
    pub fn update(&self, committed: &str) {
        let _ = self
            .tx
            .send(CaptionCmd::Committed(committed.to_string()));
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

fn translator_thread(app: AppHandle, cfg: TranslateConfig, rx: mpsc::Receiver<CaptionCmd>) {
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

    // Source text already consumed (the append-only prefix of the snapshots).
    let mut consumed = String::new();
    // Source text after the last complete sentence (translated at finalize).
    let mut pending = String::new();
    // Committed translation so far.
    let mut translated = String::new();

    loop {
        match rx.recv() {
            Ok(CaptionCmd::Committed(snapshot)) => {
                let new_text = if let Some(rest) = snapshot.strip_prefix(consumed.as_str()) {
                    rest.to_string()
                } else {
                    // Not an append-only snapshot (should not happen): resync.
                    consumed.clear();
                    pending.clear();
                    translated.clear();
                    snapshot.clone()
                };
                if !new_text.is_empty() {
                    consumed.push_str(&new_text);
                    pending.push_str(&new_text);
                }
                let mut changed = false;
                while let Some((sentence, rest)) = split_first_sentence(&pending) {
                    pending = rest;
                    let sentence = sentence.trim();
                    if sentence.is_empty() {
                        continue;
                    }
                    if let Some(t) =
                        translate_segment(&client, &cfg, &app, sentence, &translated)
                    {
                        append_translation(&mut translated, &t);
                        changed = true;
                    }
                }
                if changed {
                    emit_translation(&app, &translated, "");
                }
            }
            Ok(CaptionCmd::Finalize(reply)) => {
                let tail = pending.trim().to_string();
                pending.clear();
                if !tail.is_empty() {
                    if let Some(t) = translate_segment(&client, &cfg, &app, &tail, &translated) {
                        append_translation(&mut translated, &t);
                    }
                }
                emit_translation(&app, &translated, "");
                let _ = reply.send(translated.clone());
                break;
            }
            Ok(CaptionCmd::Cancel) | Err(_) => break,
        }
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
            glossary: "台積電 = TSMC".into(),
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
}
