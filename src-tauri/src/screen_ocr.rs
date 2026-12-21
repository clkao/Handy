//! Caption-mode dynamic hot words from the slide on screen (macOS).
//!
//! While a caption session runs, a background thread captures the screen on an
//! interval, OCRs it with Vision, and turns the slide's text into a glossary
//! fragment that the caption translator puts in the fixed prompt prefix:
//!
//!   Presentation slide text (use its terminology and exact spellings): ...
//!   . Keep these terms unchanged: TSMC, Cohere, ...
//!
//! The translator's glossary updates live (`CaptionTranslator::set_glossary`);
//! the prompt-cache prefix invalidates once per slide change.
//!
//! Notes:
//! - The bottom `OVERLAY_CAPTION_HEIGHT` strip of the capture is excluded so
//!   the OCR never reads our own caption bar back as "slide text".
//! - Screen Recording permission is required (System Settings → Privacy &
//!   Security → Screen Recording). When it is missing `screencapture` fails
//!   and the loop logs a warning and keeps trying at the same interval.
//! - This is a macOS-only module; other platforms get a no-op stub.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

#[cfg(target_os = "macos")]
use log::{debug, warn};
use log::info;
use tauri::{AppHandle, Manager};

/// Runtime-only `--caption-ocr` flag (same semantics as the other caption CLI
/// overrides: not persisted).
static CLI_ENABLED: AtomicBool = AtomicBool::new(false);

pub fn set_cli_enabled(on: bool) {
    CLI_ENABLED.store(on, Ordering::Relaxed);
}

pub fn cli_enabled() -> bool {
    CLI_ENABLED.load(Ordering::Relaxed)
}

struct LoopHandle {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

static LOOP: Mutex<Option<LoopHandle>> = Mutex::new(None);

/// Start the screen-OCR loop for a caption session (replaces a running loop).
pub fn start(app: AppHandle, interval_ms: u64) {
    stop();
    #[cfg(target_os = "macos")]
    {
        let stop = Arc::new(AtomicBool::new(false));
        let stop_clone = stop.clone();
        let app_clone = app.clone();
        let handle = thread::Builder::new()
            .name("caption-screen-ocr".into())
            .spawn(move || run_loop(app_clone, stop_clone, interval_ms))
            .ok();
        info!(
            "Caption screen OCR started (interval {} ms)",
            interval_ms
        );
        *LOOP.lock().unwrap() = Some(LoopHandle {
            stop,
            handle,
        });
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (app, interval_ms);
        info!("Caption screen OCR is macOS-only; not started");
    }
}

/// Stop the screen-OCR loop, if running.
pub fn stop() {
    let handle = LOOP.lock().unwrap().take();
    if let Some(mut h) = handle {
        h.stop.store(true, Ordering::Relaxed);
        if let Some(thread) = h.handle.take() {
            let _ = thread.join();
        }
    }
}

#[cfg(target_os = "macos")]
fn run_loop(app: AppHandle, stop: Arc<AtomicBool>, interval_ms: u64) {
    let mut last_slide = String::new();
    let interval = Duration::from_millis(interval_ms.max(500));
    loop {
        if stop.load(Ordering::Relaxed) {
            break;
        }
        // Top of the primary display, excluding our own caption bar strip.
        let (region_w, region_h) = primary_display_size(&app);
        let region = if region_h > 260.0 {
            format!("0,0,{},{}", region_w as u32, (region_h - 200.0) as u32)
        } else {
            String::new()
        };
        match capture_and_ocr(&region) {
            Ok(lines) => {
                let slide = slide_context(&lines);
                if slide != last_slide {
                    last_slide = slide.clone();
                    let terms = keep_terms(&lines);
                    let glossary = slide_glossary(&slide, &terms);
                    if let Some(tm) = app.try_state::<Arc<crate::managers::transcription::TranscriptionManager>>() {
                        tm.set_caption_slide_glossary(glossary);
                    }
                    debug!("caption-screen-ocr: slide glossary updated ({} chars)", slide.len());
                }
            }
            Err(e) => {
                warn!("caption-screen-ocr: {}", e);
            }
        }
        // sleep in small steps so stop() is responsive
        let mut slept = Duration::ZERO;
        while slept < interval {
            if stop.load(Ordering::Relaxed) {
                return;
            }
            thread::sleep(Duration::from_millis(100).min(interval - slept));
            slept += Duration::from_millis(100).min(interval - slept);
        }
    }
}

/// Logical size (points) of the primary display (monitor at origin).
#[cfg(target_os = "macos")]
fn primary_display_size(app: &AppHandle) -> (f64, f64) {
    let monitors = app.available_monitors().unwrap_or_default();
    let monitor = monitors
        .iter()
        .find(|m| m.position().x == 0 && m.position().y == 0)
        .or_else(|| monitors.first());
    match monitor {
        Some(m) => {
            let scale = m.scale_factor();
            (
                m.size().width as f64 / scale,
                m.size().height as f64 / scale,
            )
        }
        None => (0.0, 0.0),
    }
}

#[cfg(target_os = "macos")]
fn capture_and_ocr(region: &str) -> Result<Vec<String>, String> {
    let path = std::env::temp_dir().join(format!("handy-caption-ocr-{}.png", std::process::id()));
    let mut cmd = std::process::Command::new("/usr/sbin/screencapture");
    cmd.arg("-x").arg("-t").arg("png");
    if !region.is_empty() {
        cmd.arg("-R").arg(region);
    }
    cmd.arg(&path);
    let out = cmd.output().map_err(|e| format!("screencapture failed to run: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "screencapture exited {}: {}",
            out.status.code().unwrap_or(-1),
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let bytes = std::fs::read(&path).map_err(|e| format!("cannot read capture: {e}"))?;
    let _ = std::fs::remove_file(&path);
    ocr_png(&bytes)
}

#[cfg(target_os = "macos")]
fn ocr_png(bytes: &[u8]) -> Result<Vec<String>, String> {
    use objc2::rc::Retained;
    use objc2::runtime::AnyObject;
    use objc2::AnyThread;
    use objc2_foundation::{ns_string, NSArray, NSData, NSDictionary};
    use objc2_image_io::CGImagePropertyOrientation;
    use objc2_vision::{
        VNImageOption, VNImageRequestHandler, VNRecognizeTextRequest, VNRequest,
        VNRequestTextRecognitionLevel,
    };

    unsafe {
        let data = NSData::with_bytes(bytes);
        let options = NSDictionary::<VNImageOption, AnyObject>::new();
        let handler = VNImageRequestHandler::initWithData_orientation_options(
            VNImageRequestHandler::alloc(),
            &data,
            CGImagePropertyOrientation::Up,
            &options,
        );
        let request: Retained<VNRecognizeTextRequest> = VNRecognizeTextRequest::new();
        request.setRecognitionLevel(VNRequestTextRecognitionLevel::Accurate);
        let languages = NSArray::from_slice(&[ns_string!("zh-Hant"), ns_string!("en-US")]);
        request.setRecognitionLanguages(&languages);
        let req: &VNRequest = &request;
        let requests = NSArray::from_slice(&[req]);
        handler
            .performRequests_error(&requests)
            .map_err(|e| e.localizedDescription().to_string())?;

        let mut lines = Vec::new();
        if let Some(observations) = request.results() {
            for obs in observations.iter() {
                let cands = obs.topCandidates(1);
                if let Some(cand) = cands.firstObject() {
                    let text = cand.string().to_string();
                    let text = text.trim().to_string();
                    if !text.is_empty() {
                        lines.push(text);
                    }
                }
            }
        }
        Ok(lines)
    }
}

/// The slide text as one context line (lines joined, capped).
fn slide_context(lines: &[String]) -> String {
    const MAX_CHARS: usize = 600;
    let mut out = String::new();
    for line in lines {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if !out.is_empty() {
            out.push_str(" | ");
        }
        out.push_str(line);
        if out.chars().count() >= MAX_CHARS {
            break;
        }
    }
    out.chars().take(MAX_CHARS).collect()
}

/// Latin terms that look like proper nouns / acronyms (kept unchanged).
fn keep_terms(lines: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for line in lines {
        for raw in line.split(|c: char| c.is_whitespace() || "，。、；：（）()《》".contains(c)) {
            let tok: String = raw
                .trim_matches(|c: char| !c.is_alphanumeric() && c != '+' && c != '&')
                .to_string();
            let len = tok.chars().count();
            if len < 2 || len > 24 || !tok.chars().next().is_some_and(|c| c.is_ascii_alphabetic())
            {
                continue;
            }
            let has_digit = tok.chars().any(|c| c.is_ascii_digit());
            let all_present = tok.chars().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '+' || c == '&');
            let camel = tok.chars().skip(1).any(|c| c.is_ascii_uppercase());
            if (all_present && !has_digit) || camel {
                if !out.iter().any(|o| o == &tok) {
                    out.push(tok);
                }
            }
        }
        if out.len() >= 20 {
            break;
        }
    }
    out
}

/// Build the glossary fragment from the slide text + kept terms.
fn slide_glossary(slide: &str, terms: &[String]) -> String {
    if slide.is_empty() {
        return String::new();
    }
    let mut out = format!(
        "Presentation slide text (use its terminology and exact spellings): {}",
        slide
    );
    if !terms.is_empty() {
        out.push_str(". Keep these terms unchanged: ");
        out.push_str(&terms.join(", "));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keep_terms_picks_acronyms_and_camelcase() {
        let lines = vec![
            "Cohere Transcribe 2.0 與 TSMC 的合作".to_string(),
            "使用 iPhone 與 WhisperLiveKit 做即時翻譯".to_string(),
        ];
        let terms = keep_terms(&lines);
        assert!(terms.iter().any(|t| t == "TSMC"), "{terms:?}");
        assert!(terms.iter().any(|t| t == "WhisperLiveKit"), "{terms:?}");
        assert!(terms.iter().any(|t| t == "iPhone"), "{terms:?}");
        assert!(!terms.iter().any(|t| t == "Cohere"), "{terms:?}");
    }

    #[test]
    fn slide_glossary_has_context_and_terms() {
        let g = slide_glossary("TSMC 先進製程", &["TSMC".to_string()]);
        assert!(g.starts_with("Presentation slide text"));
        assert!(g.contains("TSMC 先進製程"));
        assert!(g.contains("Keep these terms unchanged: TSMC"));
        assert_eq!(slide_glossary("", &[]), "");
    }
}
