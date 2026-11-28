//! Calibration and segmentation: measure the room's noise floor, then cut speech into segments
//! with pre-roll, a minimum length and a maximum length.

#[allow(clippy::wildcard_imports)]
use super::*;
use crate::numeric::ToFloat;

/// Audio discarded right after the stream opens.
pub(super) const STARTUP_SKIP_MS: usize = 300;
/// Ambient noise is measured for this long before segmenting starts.
pub(super) const CALIBRATION_MS: usize = 1000;
/// The noise level is the level of the quietest frames, this percentile of them: speech in the
/// rest of the calibration second (someone who starts talking at once) does not count as noise.
pub(super) const NOISE_PERCENTILE: usize = 10;
pub(super) const FRAME_MS: usize = 20;
/// Utterances with less speech than this are treated as noise and dropped.
pub(super) const MIN_SPEECH_MS: usize = 250;
/// Audio kept from before speech starts so the first word isn't clipped.
pub(super) const PREROLL_MS: usize = 200;
/// Force a cut if someone talks without pausing for this long.
pub(super) const MAX_SEGMENT_MS: usize = 20_000;

/// RMS of a frame with its DC offset removed.
pub(super) fn ac_rms(frame: &[f32]) -> f32 {
    let n = frame.len().to_f32();
    let mean = frame.iter().sum::<f32>() / n;
    (frame.iter().map(|s| (s - mean) * (s - mean)).sum::<f32>() / n).sqrt()
}

/// Gate level derived from ambient audio: margin over the quiet tenth-percentile frame level.
pub(super) fn noise_threshold(
    ambient: &[f32],
    sample_rate: u32,
    min_threshold: f32,
    margin: f32,
) -> f32 {
    let frame_len = (sample_rate as usize * FRAME_MS / 1000).max(1);
    let mut levels: Vec<f32> = ambient.chunks_exact(frame_len).map(ac_rms).collect();
    if levels.is_empty() {
        return min_threshold;
    }
    levels.sort_by(f32::total_cmp);
    let floor = levels[(levels.len() * NOISE_PERCENTILE / 100).min(levels.len() - 1)];
    (floor * margin).max(min_threshold)
}

/// A segment's loudest frame must exceed the gate by this factor, or it is treated as noise.
pub(super) const PEAK_MARGIN: f32 = 1.5;

/// Splits a continuous mono stream into utterances using an RMS energy gate.
pub(super) struct Segmenter {
    pub(super) gate: SpeechGate,
    pub(super) frame_len: usize,
    pub(super) silence_limit: usize,
    pub(super) min_speech: usize,
    pub(super) preroll: usize,
    pub(super) max_len: usize,
    pub(super) partial: Vec<f32>,
    pub(super) buf: Vec<f32>,
    pub(super) speech: usize,
    pub(super) max_rms: f32,
    pub(super) silence_run: usize,
    pub(super) in_speech: bool,
}

impl Segmenter {
    #[cfg(test)]
    pub(super) fn new(sample_rate: u32, threshold: f32) -> Self {
        Self::configured(sample_rate, threshold, threshold, AudioSettings::default())
    }

    pub(super) fn configured(
        sample_rate: u32,
        threshold: f32,
        minimum: f32,
        settings: AudioSettings,
    ) -> Self {
        let ms = |m: usize| sample_rate as usize * m / 1000;
        Self {
            gate: SpeechGate::new(threshold, minimum, settings),
            frame_len: ms(FRAME_MS).max(1),
            silence_limit: ms(settings.silence_ms()),
            min_speech: ms(MIN_SPEECH_MS),
            preroll: ms(PREROLL_MS),
            max_len: ms(MAX_SEGMENT_MS),
            partial: Vec::with_capacity(ms(FRAME_MS).max(1)),
            buf: Vec::new(),
            speech: 0,
            max_rms: 0.0,
            silence_run: 0,
            in_speech: false,
        }
    }

    pub(super) fn reset(&mut self) {
        self.buf.clear();
        self.speech = 0;
        self.max_rms = 0.0;
        self.silence_run = 0;
        self.in_speech = false;
    }

    pub(super) fn take_segment(&mut self) -> Option<Vec<f32>> {
        let keep =
            self.speech >= self.min_speech && self.max_rms >= self.gate.threshold() * PEAK_MARGIN;
        let seg = std::mem::take(&mut self.buf);
        self.reset();
        keep.then_some(seg)
    }

    pub(super) fn push(&mut self, samples: &[f32]) -> Vec<Vec<f32>> {
        let mut out = Vec::new();
        let mut remaining = samples;
        if !self.partial.is_empty() {
            let used = (self.frame_len - self.partial.len()).min(remaining.len());
            self.partial.extend_from_slice(&remaining[..used]);
            remaining = &remaining[used..];
            if self.partial.len() < self.frame_len {
                return out;
            }
            let mut frame = std::mem::take(&mut self.partial);
            if self.frame(&frame) {
                out.extend(self.take_segment());
            }
            frame.clear();
            self.partial = frame;
        }
        let mut frames = remaining.chunks_exact(self.frame_len);
        for frame in &mut frames {
            if self.frame(frame) {
                out.extend(self.take_segment());
            }
        }
        self.partial.extend_from_slice(frames.remainder());
        out
    }

    pub(super) fn frame(&mut self, frame: &[f32]) -> bool {
        let rms = ac_rms(frame);
        self.buf.extend_from_slice(frame);
        self.max_rms = self.max_rms.max(rms);
        if self.gate.speech(rms, self.in_speech) {
            self.speech += frame.len();
            self.silence_run = 0;
            self.in_speech = true;
        } else {
            self.silence_run += frame.len();
            if !self.in_speech && self.buf.len() > self.preroll {
                self.buf.drain(..self.buf.len() - self.preroll);
            }
        }
        self.in_speech && (self.silence_run >= self.silence_limit || self.buf.len() >= self.max_len)
    }

    /// Flush whatever is buffered at the end of a recording.
    pub(super) fn finish(&mut self) -> Option<Vec<f32>> {
        let rest = std::mem::take(&mut self.partial);
        if !rest.is_empty() {
            self.frame(&rest);
        }
        self.take_segment()
    }
}
