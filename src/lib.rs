//! Voice Core - the parts any voice app needs
//!
//! Microphone capture, playback, speech and transcription, model downloads, the model catalogue,
//! hardware detection and the admin lock. Nothing here knows about coding work: no Claude sessions, workspaces, terminal
//! or GitHub. Apps build their screens and conversations on top, and say who they are in [`app`].

pub mod app;
pub mod audio;
pub mod audio_processing;
pub mod biometrics;
pub mod catalogue;
pub mod devices;
pub mod download;
pub mod endpoints;
pub mod eval;
pub mod hardware;
pub mod http;
pub mod message;
pub mod numeric;
pub mod pipeline;
pub mod playback;
pub mod speech;
pub mod storage;
pub mod theme;
pub mod transcribe;
pub mod warmup;

#[cfg(any(test, feature = "test-support"))]
pub mod test_support;
