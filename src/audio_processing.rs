//! Validated capture settings and conservative, optional speech-gate adaptation.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// Detection policy. Legacy preserves the original fixed calibrated gate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Processing {
    #[default]
    Legacy,
    Adaptive,
}

/// The longest pause that ends an utterance in a dialogue note, in milliseconds: the gap
/// between two people taking turns is shorter than the one inside one person's dictation.
pub const DIALOGUE_SILENCE_MS: usize = 250;

/// Audio settings are validated when constructed or deserialized.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "SavedSettings")]
pub struct AudioSettings {
    processing: Processing,
    silence_ms: usize,
    noise_margin: f32,
}

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct SavedSettings {
    processing: Processing,
    silence_ms: usize,
    noise_margin: f32,
}

impl Default for SavedSettings {
    fn default() -> Self {
        Self {
            processing: Processing::Legacy,
            silence_ms: 600,
            noise_margin: 2.0,
        }
    }
}

impl Default for AudioSettings {
    fn default() -> Self {
        let saved = SavedSettings::default();
        Self {
            processing: saved.processing,
            silence_ms: saved.silence_ms,
            noise_margin: saved.noise_margin,
        }
    }
}

impl TryFrom<SavedSettings> for AudioSettings {
    type Error = String;

    fn try_from(saved: SavedSettings) -> Result<Self, Self::Error> {
        Self::new(saved.processing, saved.silence_ms, saved.noise_margin)
    }
}

impl AudioSettings {
    /// Construct settings without allowing unbounded buffers or invalid thresholds.
    ///
    /// # Errors
    /// Silence must be 100–2000 ms and the noise margin must be finite and within 1.1–6.
    pub fn new(
        processing: Processing,
        silence_ms: usize,
        noise_margin: f32,
    ) -> Result<Self, String> {
        if !(100..=2000).contains(&silence_ms) {
            return Err("audio.silence_ms must be between 100 and 2000".into());
        }
        if !noise_margin.is_finite() || !(1.1..=6.0).contains(&noise_margin) {
            return Err("audio.noise_margin must be finite and between 1.1 and 6.0".into());
        }
        Ok(Self {
            processing,
            silence_ms,
            noise_margin,
        })
    }

    /// The selected detection policy.
    #[must_use]
    pub fn processing(self) -> Processing {
        self.processing
    }

    /// Pause duration that ends an utterance, in milliseconds.
    #[must_use]
    pub fn silence_ms(self) -> usize {
        self.silence_ms
    }

    /// These settings for a dialogue note: the pause is at most [`DIALOGUE_SILENCE_MS`], so
    /// people taking turns quickly are cut into separate utterances. A shorter configured
    /// pause is kept.
    #[must_use]
    pub fn for_dialogue(self) -> Self {
        Self {
            silence_ms: self.silence_ms.min(DIALOGUE_SILENCE_MS),
            ..self
        }
    }

    /// Multiplier over quiet-frame RMS when determining the onset gate.
    #[must_use]
    pub fn noise_margin(self) -> f32 {
        self.noise_margin
    }
}

const NOISE_FRAMES: usize = 100;
const UPDATE_FRAMES: usize = 10;

/// Tracks only frames classified as nonspeech, and never learns from an active utterance.
pub(crate) struct SpeechGate {
    threshold: f32,
    minimum: f32,
    settings: AudioSettings,
    noise: VecDeque<f32>,
    since_update: usize,
}

impl SpeechGate {
    pub(crate) fn new(threshold: f32, minimum: f32, settings: AudioSettings) -> Self {
        Self {
            threshold,
            minimum,
            settings,
            noise: VecDeque::with_capacity(if settings.processing() == Processing::Adaptive {
                NOISE_FRAMES
            } else {
                0
            }),
            since_update: 0,
        }
    }

    pub(crate) fn threshold(&self) -> f32 {
        self.threshold
    }

    pub(crate) fn speech(&mut self, rms: f32, active: bool) -> bool {
        let threshold = if active && self.settings.processing == Processing::Adaptive {
            (self.threshold * 0.75).max(self.minimum)
        } else {
            self.threshold
        };
        let speech = rms > threshold;
        if !active && !speech && self.settings.processing == Processing::Adaptive && rms.is_finite()
        {
            if self.noise.len() == NOISE_FRAMES {
                self.noise.pop_front();
            }
            self.noise.push_back(rms);
            self.since_update += 1;
            if self.since_update == UPDATE_FRAMES {
                self.update();
                self.since_update = 0;
            }
        }
        speech
    }

    fn update(&mut self) {
        // Sorting stack scratch avoids allocating on each update. Match calibration's quiet
        // tenth percentile; a bounded window forgets old ambient conditions gradually.
        let mut levels = [0.0; NOISE_FRAMES];
        for (slot, level) in levels.iter_mut().zip(&self.noise) {
            *slot = *level;
        }
        let levels = &mut levels[..self.noise.len()];
        levels.sort_by(f32::total_cmp);
        let floor = levels[levels.len() / 10];
        let target = (floor * self.settings.noise_margin).max(self.minimum);
        // Limit movement to 2% of the current gate per 200 ms of quiet frames.
        let step = self.threshold * 0.02;
        self.threshold =
            (self.threshold + (target - self.threshold).clamp(-step, step)).max(self.minimum);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn adaptive() -> AudioSettings {
        AudioSettings::new(Processing::Adaptive, 600, 2.0).unwrap()
    }

    #[test]
    fn a_dialogue_shortens_the_pause_but_never_lengthens_it() {
        let dialogue = adaptive().for_dialogue();
        assert_eq!(dialogue.silence_ms(), DIALOGUE_SILENCE_MS);
        assert_eq!(dialogue.processing(), Processing::Adaptive);
        assert!((dialogue.noise_margin() - 2.0).abs() < f32::EPSILON);
        let quick = AudioSettings::new(Processing::Legacy, 150, 2.0).unwrap();
        assert_eq!(quick.for_dialogue(), quick);
    }

    #[test]
    fn legacy_gate_is_fixed_and_never_allocates_a_noise_window() {
        let mut gate = SpeechGate::new(0.02, 0.001, AudioSettings::default());
        for _ in 0..2000 {
            assert!(!gate.speech(0.001, false));
        }
        assert!((gate.threshold() - 0.02).abs() < f32::EPSILON);
        assert_eq!(gate.noise, VecDeque::new());
        assert_eq!(gate.noise.capacity(), 0);
        assert!(
            !gate.speech(0.016, true),
            "legacy has no continuation hysteresis"
        );
    }

    #[test]
    fn adaptation_moves_gradually_in_quiet_and_never_below_the_minimum() {
        let mut gate = SpeechGate::new(0.02, 0.01, adaptive());
        for _ in 0..UPDATE_FRAMES - 1 {
            assert!(!gate.speech(0.001, false));
        }
        assert!((gate.threshold() - 0.02).abs() < f32::EPSILON);
        gate.speech(0.001, false);
        assert!((gate.threshold() - 0.0196).abs() < 1e-7);
        for _ in 0..2000 {
            gate.speech(0.001, false);
        }
        assert!((gate.threshold() - 0.01).abs() < 1e-7);
        assert_eq!(gate.noise.len(), NOISE_FRAMES);
        assert_eq!(gate.noise.capacity(), NOISE_FRAMES);
    }

    #[test]
    fn slowly_rising_nonspeech_raises_the_gate_without_becoming_speech() {
        let mut gate = SpeechGate::new(0.02, 0.001, adaptive());
        for level in [0.01, 0.011, 0.012, 0.013] {
            for _ in 0..200 {
                assert!(!gate.speech(level, false));
            }
        }
        assert!(gate.threshold() > 0.024 && gate.threshold() <= 0.026);
    }

    #[test]
    fn speech_and_its_pause_never_change_the_noise_estimate() {
        let mut gate = SpeechGate::new(0.02, 0.01, adaptive());
        for _ in 0..500 {
            assert!(gate.speech(0.3, true));
            assert!(!gate.speech(0.0, true));
        }
        assert!((gate.threshold() - 0.02).abs() < f32::EPSILON);
        assert_eq!(gate.noise, VecDeque::new());
        assert!(
            gate.speech(0.016, true),
            "a quiet ending continues active speech"
        );
        assert!(
            !gate.speech(0.016, false),
            "the same level does not start speech"
        );
        assert!(
            !gate.speech(0.009, true),
            "continuation respects the minimum"
        );
    }

    #[test]
    fn transients_and_invalid_levels_do_not_poison_the_noise_window() {
        let mut gate = SpeechGate::new(0.02, 0.001, adaptive());
        for _ in 0..50 {
            gate.speech(0.005, false);
            gate.speech(0.3, false);
            gate.speech(f32::NAN, false);
            gate.speech(f32::INFINITY, false);
        }
        assert!(gate.threshold().is_finite());
        assert!(gate.threshold() <= 0.02);
        assert_eq!(gate.noise.len(), 50);
    }
}
