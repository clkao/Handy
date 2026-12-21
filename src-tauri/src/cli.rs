use clap::Parser;
use std::path::PathBuf;

#[derive(Parser, Debug, Clone, Default)]
#[command(name = "handy", about = "Handy - Speech to Text")]
pub struct CliArgs {
    /// Start with the main window hidden
    #[arg(long)]
    pub start_hidden: bool,

    /// Disable the system tray icon
    #[arg(long)]
    pub no_tray: bool,

    /// Toggle transcription on/off (sent to running instance)
    #[arg(long)]
    pub toggle_transcription: bool,

    /// Toggle transcription with post-processing on/off (sent to running instance)
    #[arg(long)]
    pub toggle_post_process: bool,

    /// Cancel the current operation (sent to running instance)
    #[arg(long)]
    pub cancel: bool,

    /// Toggle caption mode on/off (sent to running instance): the live
    /// translated-caption session (same as the `caption` shortcut binding).
    #[arg(long)]
    pub toggle_caption: bool,

    /// Enable debug mode with verbose logging
    #[arg(long)]
    pub debug: bool,

    /// Transcribe this WAV (16 kHz mono) headlessly and exit. Runs the same
    /// batch transcription path as the app — no mic, no VAD, no download
    /// (the model must already be installed).
    #[arg(short = 'f', long, value_name = "WAV")]
    pub transcribe_file: Option<PathBuf>,

    /// Stream this WAV (16 kHz mono) through the live-preview path headlessly
    /// and exit: feeds 0.5 s chunks to the streaming worker (Lunatic AsrStream),
    /// prints each stream-text update as a JSON line, then the final text.
    #[arg(long, value_name = "WAV")]
    pub stream_file: Option<PathBuf>,

    /// Model id to load for --transcribe-file (default: the selected model).
    #[arg(long)]
    pub model: Option<String>,

    /// Hard-select the compute device for --transcribe-file by its registry
    /// index (see --list-devices). Omit to use the persisted accelerator
    /// setting. transcribe-cpp (whisper-family) models only.
    #[arg(long, value_name = "N")]
    pub device_index: Option<usize>,

    /// List the transcribe-cpp compute devices (with indices) and exit.
    #[arg(long)]
    pub list_devices: bool,

    /// List the available models (with ids) and exit. Pass an id to --model.
    /// Honors --json for machine-readable output.
    #[arg(long)]
    pub list_models: bool,

    /// Repeat the transcription N times (best_ms reports the fastest run).
    #[arg(long, value_name = "N")]
    pub repeat: Option<usize>,

    /// Emit --transcribe-file results as JSON.
    #[arg(long)]
    pub json: bool,

    /// Enable live caption translation for this run: translate the streaming
    /// transcript with the local Hy-MT3 server (`lunatic-local serve`) and
    /// emit `stream-translation-event`s. Runtime-only (not persisted).
    #[arg(long)]
    pub caption_translate: bool,

    /// Target language for --caption-translate (default: English).
    #[arg(long, value_name = "LANG")]
    pub caption_translate_lang: Option<String>,

    /// Glossary for --caption-translate, e.g. "台積電 = TSMC; 半導體 = semiconductor".
    #[arg(long, value_name = "TEXT")]
    pub caption_translate_glossary: Option<String>,

    /// Base URL of the OpenAI-compatible translation server
    /// (default: http://127.0.0.1:18090).
    #[arg(long, value_name = "URL")]
    pub caption_translate_url: Option<String>,

    /// Caption mode: OCR the slide on screen and feed its text into the
    /// translation glossary (dynamic hot words). Runtime-only (not persisted).
    #[arg(long)]
    pub caption_ocr: bool,
}
