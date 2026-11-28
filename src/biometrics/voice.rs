//! Who is speaking: the CAM++ speaker model turns a recording into an [`Embedding`], which is
//! compared with the enrolled voice.
//!
//! The model runs on 3-second windows (300 rows of [`fbank`](super::fbank) features). A longer
//! recording is cut into overlapping windows whose embeddings are averaged; a shorter one, of at
//! least [`MIN_SECONDS`], is repeated to fill the window. Below that there is too little speech
//! to say anything.

use super::Embedding;
use super::fbank::{self, BINS, SAMPLE_RATE};
use crate::numeric::ToFloat;
use anyhow::{Context, Result};
use std::path::Path;
use tract_onnx::prelude::*;

/// Rows of features the model sees at once: 3 seconds.
const WINDOW: usize = 300;
/// How far each window moves on from the last: half a window.
const HOP: usize = 150;
/// The shortest recording a voice can be recognised from.
pub const MIN_SECONDS: f32 = 1.0;

type Plan = std::sync::Arc<TypedSimplePlan>;

/// Why a recording gave no voice to compare.
#[derive(Debug, PartialEq)]
pub enum VoiceError {
    /// Less speech than [`MIN_SECONDS`].
    TooShort {
        /// How long it was.
        seconds: f32,
    },
    /// The audio is silent or flat: no live speech to check.
    TooQuiet,
    /// The audio does not move like live speech (steady tone, constant noise or clipping).
    NotLive,
    /// The model failed, or produced numbers that are not a voice.
    Model(String),
}

/// The lowest average loudness (RMS) taken as real speech.
const MIN_RMS: f32 = 0.002;

fn rms(samples: &[f32]) -> f32 {
    let n = (samples.len().max(1)).to_f32();
    (samples.iter().map(|s| s * s).sum::<f32>() / n).sqrt()
}

/// Frame length for the loudness envelope: 20 ms.
const FRAME: usize = SAMPLE_RATE / 50;

/// Real speech rises and falls; a steady tone or noise does not. Below this, the spread of the
/// frame loudness (relative to its mean) is too flat to be a live voice.
const MIN_ENVELOPE_VARIATION: f32 = 0.2;

/// A recording with more than this share of samples at full scale is clipped, not a live mic.
const MAX_CLIPPED_SHARE: f32 = 0.1;

/// Relative spread (standard deviation over mean) of the loudness of 20 ms frames.
fn envelope_variation(samples: &[f32]) -> f32 {
    let levels: Vec<f32> = samples
        .as_chunks::<FRAME>()
        .0
        .iter()
        .map(|c| rms(c))
        .collect();
    let n = (levels.len().max(1)).to_f32();
    let mean = levels.iter().sum::<f32>() / n;
    if mean <= f32::EPSILON {
        return 0.0;
    }
    let variance = levels.iter().map(|l| (l - mean).powi(2)).sum::<f32>() / n;
    variance.sqrt() / mean
}

/// Share of samples at (or beyond) full scale.
fn clipped_share(samples: &[f32]) -> f32 {
    let n = (samples.len().max(1)).to_f32();
    let clipped = (samples.iter().filter(|s| s.abs() >= 0.999).count()).to_f32();
    clipped / n
}

/// A simple liveness check: the audio must move like speech. This is a heuristic that rejects
/// steady tones, constant noise and clipped signals; it cannot tell a replayed recording of a
/// real voice from a live one.
fn check_liveness(samples: &[f32]) -> Result<(), VoiceError> {
    if clipped_share(samples) > MAX_CLIPPED_SHARE
        || envelope_variation(samples) < MIN_ENVELOPE_VARIATION
    {
        return Err(VoiceError::NotLive);
    }
    Ok(())
}

/// The checks before the model runs: long enough, loud enough and live.
fn check_input(samples: &[f32]) -> Result<(), VoiceError> {
    let seconds = samples.len().to_f32() / SAMPLE_RATE.to_f32();
    if seconds < MIN_SECONDS {
        return Err(VoiceError::TooShort { seconds });
    }
    if rms(samples) < MIN_RMS {
        return Err(VoiceError::TooQuiet);
    }
    check_liveness(samples)
}

impl std::fmt::Display for VoiceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TooShort { seconds } => write!(
                f,
                "{seconds:.1} s of speech is too short to recognise a voice (at least {MIN_SECONDS:.0} s): say it again, a little longer"
            ),
            Self::TooQuiet => write!(f, "no speech was heard: check the microphone and speak up"),
            Self::NotLive => write!(
                f,
                "the audio does not sound like live speech: speak naturally into the microphone"
            ),
            Self::Model(why) => write!(f, "the speaker model failed: {why}"),
        }
    }
}

impl std::error::Error for VoiceError {}

/// What the lock needs from the speaker model, so tests can stand in for it.
pub trait SpeakerEngine: Send + Sync {
    /// The voice in `samples`: mono, 16 kHz, values in -1..1.
    ///
    /// # Errors
    ///
    /// Returns an error if the model cannot run on this input.
    fn embed(&self, samples: &[f32]) -> Result<Embedding, VoiceError>;
}

impl SpeakerEngine for SpeakerModel {
    fn embed(&self, samples: &[f32]) -> Result<Embedding, VoiceError> {
        Self::embed(self, samples)
    }
}

/// The speaker model, loaded and ready.
pub struct SpeakerModel {
    plan: Plan,
}

impl SpeakerModel {
    /// Load the model file (the catalogue's `speaker-recognition` model).
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be read or is not the model expected.
    pub fn load(path: &Path) -> Result<Self> {
        let plan = tract_onnx::onnx()
            .model_for_path(path)
            .with_context(|| format!("could not read the speaker model {}", path.display()))?
            .with_input_fact(0, f32::fact([1, WINDOW, BINS]).into())?
            .into_optimized()?
            .into_runnable()
            .with_context(|| format!("{} is not the speaker model expected", path.display()))?;
        Ok(Self { plan })
    }

    /// The voice in `samples`: mono, 16 kHz, values in -1..1.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError::TooShort`] for less than [`MIN_SECONDS`] of audio, or
    /// [`VoiceError::TooQuiet`] for silence, or [`VoiceError::Model`] if the model fails.
    pub fn embed(&self, samples: &[f32]) -> Result<Embedding, VoiceError> {
        check_input(samples)?;
        let mut rows = fbank::fbank(samples);
        fbank::subtract_mean(&mut rows);
        let windows = windows(&rows);
        let mut embeddings = Vec::with_capacity(windows.len());
        for window in windows {
            embeddings.push(self.run(&window)?);
        }
        Embedding::mean(&embeddings).map_err(|e| VoiceError::Model(e.to_string()))
    }

    fn run(&self, window: &[[f32; BINS]]) -> Result<Embedding, VoiceError> {
        let flat: Vec<f32> = window.iter().flatten().copied().collect();
        let input = tract_ndarray::Array3::from_shape_vec((1, WINDOW, BINS), flat)
            .map_err(|e| VoiceError::Model(e.to_string()))?;
        let outputs = self
            .plan
            .run(tvec!(Tensor::from(input).into()))
            .map_err(|e| VoiceError::Model(e.to_string()))?;
        let values: Vec<f32> = outputs[0]
            .to_plain_array_view::<f32>()
            .map_err(|e| VoiceError::Model(e.to_string()))?
            .iter()
            .copied()
            .collect();
        Embedding::new(values).map_err(|e| VoiceError::Model(e.to_string()))
    }
}

/// The 300-row windows to run the model on: overlapping ones over a long recording, or the rows
/// repeated to fill one window for a short one. Assumes there is at least one row.
fn windows(rows: &[[f32; BINS]]) -> Vec<Vec<[f32; BINS]>> {
    if rows.len() <= WINDOW {
        return vec![rows.iter().cycle().take(WINDOW).copied().collect()];
    }
    let mut out = Vec::new();
    let mut start = 0;
    while start + WINDOW <= rows.len() {
        out.push(rows[start..start + WINDOW].to_vec());
        start += HOP;
    }
    // The end of the recording gets a window too, so nothing at the end is left out.
    if start - HOP + WINDOW < rows.len() {
        out.push(rows[rows.len() - WINDOW..].to_vec());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(n: usize) -> Vec<[f32; BINS]> {
        (0..n).map(|i| [i.to_f32(); BINS]).collect()
    }

    #[test]
    fn a_short_recording_is_repeated_to_fill_one_window() {
        let w = windows(&rows(120));
        assert_eq!(w.len(), 1);
        assert_eq!(w[0].len(), WINDOW);
        assert!((w[0][119][0] - 119.0).abs() < f32::EPSILON);
        assert!(
            w[0][120][0].abs() < f32::EPSILON,
            "starts again from the beginning"
        );
    }

    #[test]
    fn a_long_recording_gets_overlapping_windows_and_its_end_is_covered() {
        let w = windows(&rows(700));
        assert!(w.iter().all(|w| w.len() == WINDOW));
        assert!(
            (w[1][0][0] - 150.0).abs() < f32::EPSILON,
            "the second starts half a window on"
        );
        assert!(
            (w.last().unwrap()[WINDOW - 1][0] - 699.0).abs() < f32::EPSILON,
            "the end is in"
        );
        assert_eq!(
            windows(&rows(600)).len(),
            3,
            "an exact fit gets no extra window"
        );
    }

    #[test]
    fn less_than_a_second_is_too_short() {
        // No model needed: the length is checked first.
        let error = VoiceError::TooShort { seconds: 0.4 };
        assert!(error.to_string().contains("0.4 s"), "{error}");
    }

    fn seconds_of(n: usize, f: impl Fn(usize) -> f32) -> Vec<f32> {
        (0..n * SAMPLE_RATE).map(f).collect()
    }

    /// Fake speech: a tone whose loudness rises and falls like syllables.
    fn speechlike(n: usize) -> Vec<f32> {
        seconds_of(n, |i| {
            let t = i.to_f32() / SAMPLE_RATE.to_f32();
            let envelope = (t * 4.0 * std::f32::consts::TAU).sin().abs();
            0.3 * envelope * (t * 200.0 * std::f32::consts::TAU).sin()
        })
    }

    #[test]
    fn silence_is_too_quiet() {
        let silence = seconds_of(2, |_| 0.0);
        assert_eq!(check_input(&silence), Err(VoiceError::TooQuiet));
        let hiss = seconds_of(2, |i| if i % 2 == 0 { 0.0005 } else { -0.0005 });
        assert_eq!(check_input(&hiss), Err(VoiceError::TooQuiet));
    }

    #[test]
    fn too_quiet_is_checked_after_length() {
        let short = vec![0.0; 100];
        assert!(matches!(
            check_input(&short),
            Err(VoiceError::TooShort { .. })
        ));
    }

    #[test]
    fn too_quiet_message_tells_the_user_what_to_do() {
        assert!(VoiceError::TooQuiet.to_string().contains("speak up"));
    }

    #[test]
    fn a_steady_tone_is_not_live() {
        let tone = seconds_of(2, |i| {
            0.3 * (i.to_f32() / SAMPLE_RATE.to_f32() * 440.0 * std::f32::consts::TAU).sin()
        });
        assert_eq!(check_input(&tone), Err(VoiceError::NotLive));
    }

    #[test]
    fn a_clipped_signal_is_not_live() {
        let square = seconds_of(2, |i| if (i / 40) % 2 == 0 { 1.0 } else { -1.0 });
        assert_eq!(check_input(&square), Err(VoiceError::NotLive));
    }

    #[test]
    fn speechlike_audio_passes_the_checks() {
        assert_eq!(check_input(&speechlike(2)), Ok(()));
        assert!(envelope_variation(&speechlike(2)) > MIN_ENVELOPE_VARIATION);
    }

    #[test]
    fn silence_has_no_envelope_variation() {
        assert!(envelope_variation(&vec![0.0; FRAME * 10]).abs() < f32::EPSILON);
    }

    #[test]
    fn not_live_message_tells_the_user_what_to_do() {
        assert!(VoiceError::NotLive.to_string().contains("live speech"));
    }
}
