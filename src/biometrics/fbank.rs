//! Kaldi-style log mel filterbank features ("fbank"), which the speaker model was trained on.
//!
//! The settings are Kaldi's defaults, as used by 3D-Speaker and by sherpa-onnx (and by
//! `torchaudio.compliance.kaldi.fbank`): 16 kHz audio, 25 ms frames every 10 ms, pre-emphasis
//! 0.97 after removing the DC offset, a Povey window, a 512-point FFT, the power spectrum, 80
//! triangular mel bins from 20 Hz to 8 kHz, and the logarithm. No dither, so the result is the
//! same every time. Samples are expected in -1..1.

use crate::numeric::ToFloat;
use rustfft::{FftPlanner, num_complex::Complex};

/// Samples per second the features are computed for.
pub const SAMPLE_RATE: usize = 16_000;
/// Mel bins per frame.
pub const BINS: usize = 80;
const FRAME: usize = 400; // 25 ms
const SHIFT: usize = 160; // 10 ms
const FFT: usize = 512;
const PREEMPHASIS: f32 = 0.97;
const LOW_HZ: f32 = 20.0;

/// Kaldi's mel scale.
fn mel(hz: f32) -> f32 {
    1127.0 * (1.0 + hz / 700.0).ln()
}

/// The weight of each FFT bin in each mel bin: `BINS` rows of `FFT / 2` columns. Kaldi leaves out
/// the bin at the Nyquist frequency.
fn mel_banks() -> Vec<Vec<f32>> {
    let (rate, fft) = (SAMPLE_RATE.to_f32(), FFT.to_f32());
    let (low, high) = (mel(LOW_HZ), mel(rate / 2.0));
    let delta = (high - low) / (BINS.to_f32() + 1.0);
    (0..BINS)
        .map(|m| {
            let left = low + m.to_f32() * delta;
            let (centre, right) = (left + delta, left + 2.0 * delta);
            (0..FFT / 2)
                .map(|i| {
                    let at = mel(i.to_f32() * rate / fft);
                    if at <= left || at >= right {
                        0.0
                    } else if at <= centre {
                        (at - left) / (centre - left)
                    } else {
                        (right - at) / (right - centre)
                    }
                })
                .collect()
        })
        .collect()
}

/// The Povey window: like a Hann window raised to 0.85, Kaldi's default.
fn povey_window() -> Vec<f32> {
    let last = (FRAME - 1).to_f32();
    (0..FRAME)
        .map(|i| {
            let x = i.to_f32();
            (0.5 - 0.5 * (2.0 * std::f32::consts::PI * x / last).cos()).powf(0.85)
        })
        .collect()
}

/// The log mel features of `samples`: one row of [`BINS`] numbers per 10 ms, for every whole
/// 25 ms frame (none if there is less than 25 ms).
#[must_use]
pub fn fbank(samples: &[f32]) -> Vec<[f32; BINS]> {
    if samples.len() < FRAME {
        return Vec::new();
    }
    let frames = 1 + (samples.len() - FRAME) / SHIFT;
    let window = povey_window();
    let banks = mel_banks();
    let fft = FftPlanner::<f32>::new().plan_fft_forward(FFT);
    let mut buffer = vec![Complex::new(0.0, 0.0); FFT];
    let mut out = Vec::with_capacity(frames);
    for f in 0..frames {
        let mut frame: Vec<f32> = samples[f * SHIFT..f * SHIFT + FRAME].to_vec();
        let mean = frame.iter().sum::<f32>() / FRAME.to_f32();
        for x in &mut frame {
            *x -= mean;
        }
        for i in (1..FRAME).rev() {
            frame[i] -= PREEMPHASIS * frame[i - 1];
        }
        frame[0] -= PREEMPHASIS * frame[0];
        for (slot, (x, w)) in buffer.iter_mut().zip(frame.iter().zip(&window)) {
            *slot = Complex::new(x * w, 0.0);
        }
        for slot in &mut buffer[FRAME..] {
            *slot = Complex::new(0.0, 0.0);
        }
        fft.process(&mut buffer);
        let power: Vec<f32> = buffer[..FFT / 2].iter().map(Complex::norm_sqr).collect();
        let mut row = [0.0; BINS];
        for (value, bank) in row.iter_mut().zip(&banks) {
            let energy: f32 = bank.iter().zip(&power).map(|(w, p)| w * p).sum();
            *value = energy.max(f32::EPSILON).ln();
        }
        out.push(row);
    }
    out
}

/// Subtract each bin's mean over time, which is how the speaker model wants its input
/// (`feature_normalize_type = global-mean` in the model file). It also removes the effect of the
/// microphone's overall loudness and colour.
pub fn subtract_mean(rows: &mut [[f32; BINS]]) {
    if rows.is_empty() {
        return;
    }
    let n = rows.len().to_f32();
    for bin in 0..BINS {
        let mean = rows.iter().map(|r| r[bin]).sum::<f32>() / n;
        for row in rows.iter_mut() {
            row[bin] -= mean;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(hz: f32, seconds: f32) -> Vec<f32> {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let n = (seconds * SAMPLE_RATE.to_f32()) as usize;
        (0..n)
            .map(|i| {
                let t = i.to_f32() / SAMPLE_RATE.to_f32();
                0.5 * (2.0 * std::f32::consts::PI * hz * t).sin()
            })
            .collect()
    }

    #[test]
    fn one_row_every_10_ms_for_whole_frames_only() {
        assert!(fbank(&[0.0; 399]).is_empty(), "less than 25 ms");
        assert_eq!(fbank(&[0.0; 400]).len(), 1);
        assert_eq!(fbank(&[0.0; 559]).len(), 1);
        assert_eq!(fbank(&[0.0; 560]).len(), 2);
        assert_eq!(fbank(&tone(440.0, 1.0)).len(), 98, "one second");
    }

    #[test]
    fn silence_is_the_floor_and_never_minus_infinity() {
        let rows = fbank(&[0.0; 1600]);
        assert!(rows.iter().flatten().all(|v| v.is_finite()));
        assert!(
            rows.iter()
                .flatten()
                .all(|v| (*v - f32::EPSILON.ln()).abs() < 1e-3)
        );
    }

    /// A pure tone puts its energy in the mel bin of its frequency, higher tones in higher bins.
    #[test]
    fn a_tone_lights_up_its_own_bin() {
        let loudest = |hz: f32| {
            let rows = fbank(&tone(hz, 0.5));
            let row = rows[rows.len() / 2];
            (0..BINS)
                .max_by(|a, b| row[*a].total_cmp(&row[*b]))
                .unwrap()
        };
        let (low, mid, high) = (loudest(300.0), loudest(1000.0), loudest(4000.0));
        assert!(low < mid && mid < high, "{low} {mid} {high}");
        let banks = mel_banks();
        // The FFT bin of 1 kHz is 32 (1000 * 512 / 16000); the loudest mel bin must cover it.
        assert!(banks[mid][32] > 0.0, "bin {mid} does not cover 1 kHz");
    }

    #[test]
    fn subtracting_the_mean_centres_every_bin() {
        let mut rows = fbank(&tone(1000.0, 1.0));
        subtract_mean(&mut rows);
        for bin in 0..BINS {
            let mean = rows.iter().map(|r| r[bin]).sum::<f32>() / rows.len().to_f32();
            assert!(mean.abs() < 1e-3, "bin {bin}: {mean}");
        }
    }

    /// The overall volume only shifts the log energies, which the mean subtraction removes: a
    /// quiet and a loud recording of the same sound look the same to the model. That holds for
    /// every bin above Kaldi's energy floor; a few of the lowest mel bins are narrower than one
    /// FFT bin and catch almost nothing at any volume (as in Kaldi itself), so they are left out.
    #[test]
    fn loudness_does_not_matter_after_the_mean_is_removed() {
        let mut seed: u32 = 12345;
        let signal: Vec<f32> = tone(700.0, 1.0)
            .into_iter()
            .map(|s| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let noise = (seed >> 8).to_f32() / (1u32 << 24).to_f32() - 0.5;
                s + 0.05 * noise
            })
            .collect();
        let quiet: Vec<f32> = signal.iter().map(|s| s * 0.25).collect();
        let raw = fbank(&quiet);
        let floor = f32::EPSILON.ln();
        let above_floor: Vec<usize> = (0..BINS)
            .filter(|bin| raw.iter().all(|r| r[*bin] > floor + 1.0))
            .collect();
        assert!(
            above_floor.len() >= 70,
            "{} bins above the floor",
            above_floor.len()
        );
        let (mut a, mut b) = (raw, fbank(&signal));
        subtract_mean(&mut a);
        subtract_mean(&mut b);
        for bin in above_floor {
            for (ra, rb) in a.iter().zip(&b) {
                assert!(
                    (ra[bin] - rb[bin]).abs() < 1e-2,
                    "bin {bin}: {} {}",
                    ra[bin],
                    rb[bin]
                );
            }
        }
    }
}
