//! WAV encoding, normalising and repair, and the windowed-sinc resampler to 16 kHz.

#[allow(clippy::wildcard_imports)]
use super::*;
use crate::numeric::ToFloat;

/// Turn any WAV file (mono or stereo, any sample rate, integer or float samples) into what the
/// microphone path produces: 16 kHz, mono, 16-bit. Lets a recording stand in for the microphone.
///
/// # Errors
///
/// Returns an error if `data` is not a readable WAV file, or contains no audio.
///
/// # Examples
///
/// ```
/// use voice_core::audio::normalize_wav;
///
/// assert!(normalize_wav(b"definitely not a wav file").is_err());
/// ```
pub fn normalize_wav(data: &[u8]) -> Result<Vec<u8>> {
    // Files streamed from a speech service declare an unknown length; repair those.
    let repaired: Vec<u8>;
    let mut reader = match hound::WavReader::new(Cursor::new(data)) {
        Ok(reader) => reader,
        Err(first) => {
            repaired = repair_wav(data)
                .ok_or(first)
                .context("not a readable WAV file")?;
            hound::WavReader::new(Cursor::new(repaired.as_slice()))
                .context("not a readable WAV file")?
        }
    };
    let spec = reader.spec();
    let channels = usize::from(spec.channels).max(1);
    let samples: Vec<f32> = match (spec.sample_format, spec.bits_per_sample) {
        (hound::SampleFormat::Float, _) => reader
            .samples::<f32>()
            .collect::<Result<_, _>>()
            .context("could not read the WAV samples")?,
        (hound::SampleFormat::Int, bits) if (1..=32).contains(&bits) => {
            let scale = 2f64.powi(i32::from(bits) - 1);
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| int_to_unit(v, scale)))
                .collect::<Result<_, _>>()
                .context("could not read the WAV samples")?
        }
        (_, bits) => bail!("unsupported WAV sample size: {bits} bits"),
    };
    let mono: Vec<f32> = samples
        .chunks(channels)
        .map(|frame| frame.iter().sum::<f32>() / frame.len().to_f32())
        .collect();
    if mono.is_empty() {
        bail!("the WAV file contains no audio");
    }
    encode_wav(&resample(&mono, spec.sample_rate, TARGET_RATE))
}

/// Rebuild a WAV file whose `data` chunk declares a length that does not match the file, as
/// streamed files do (`0xFFFFFFFF` means "unknown, read to the end"). Everything after the header is
/// taken as audio, cut to a whole number of samples; other chunks are dropped. `None` if the
/// bytes are not a RIFF/WAVE file with a format chunk and a data chunk.
pub(crate) fn repair_wav(data: &[u8]) -> Option<Vec<u8>> {
    if data.get(..4)? != b"RIFF" || data.get(8..12)? != b"WAVE" {
        return None;
    }
    let mut pos = 12;
    let mut format: Option<[u8; 16]> = None;
    while pos + 8 <= data.len() {
        let id = &data[pos..pos + 4];
        let size =
            usize::try_from(u32::from_le_bytes(data[pos + 4..pos + 8].try_into().ok()?)).ok()?;
        let body = pos + 8;
        if id == b"fmt " {
            format = Some(data.get(body..body + 16)?.try_into().ok()?);
        } else if id == b"data" {
            let format = format?;
            let block = usize::from(u16::from_le_bytes([format[12], format[13]]));
            if block == 0 {
                return None;
            }
            let available = data.len() - body;
            let length = size.min(available);
            let length = length - length % block;
            let length_field = u32::try_from(length).ok()?;
            let mut fixed = Vec::with_capacity(44 + length);
            fixed.extend_from_slice(b"RIFF");
            fixed.extend_from_slice(&(36 + length_field).to_le_bytes());
            fixed.extend_from_slice(b"WAVEfmt ");
            fixed.extend_from_slice(&16u32.to_le_bytes());
            fixed.extend_from_slice(&format);
            fixed.extend_from_slice(b"data");
            fixed.extend_from_slice(&length_field.to_le_bytes());
            fixed.extend_from_slice(&data[body..body + length]);
            return Some(fixed);
        }
        pos = body.checked_add(size)?.checked_add(size & 1)?;
    }
    None
}

/// An integer sample as a number between -1 and 1.
#[allow(clippy::cast_possible_truncation)]
pub(super) fn int_to_unit(value: i32, scale: f64) -> f32 {
    (f64::from(value) / scale) as f32
}

/// Zero crossings of the filter on each side of a sample: more makes a sharper cut-off.
pub(super) const SINC_ZEROS: f64 = 16.0;
/// Points per input sample at which the filter is tabulated; between them it is interpolated.
pub(super) const TABLE_STEPS: usize = 256;

/// Band-limited resampler (windowed sinc), for any pair of rates.
///
/// Going down (a 48 kHz microphone to the 16 kHz that Whisper and the speaker model expect),
/// everything above the new Nyquist frequency is filtered out first. A plain interpolation would
/// fold it back into the speech band as noise, which blurs both transcription and the voice check.
/// The filter is a Blackman-windowed sinc a little below the lower rate's Nyquist frequency, and
/// each output sample is normalised by its filter weights, so a constant level stays constant,
/// at the ends too.
///
/// Indices stay well inside f64's exact integer range and are never negative, so the
/// float/integer casts below cannot lose information.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub(crate) fn resample(input: &[f32], from: u32, to: u32) -> Vec<f32> {
    if input.is_empty() {
        return Vec::new();
    }
    Resampler::new(from, to).process(input)
}

/// Immutable rate-pair kernel, reused across utterances and same-rate reopens.
pub(super) struct Resampler {
    pub(super) from: u32,
    pub(super) to: u32,
    pub(super) bypass: bool,
    pub(super) ratio: f64,
    pub(super) half: f64,
    pub(super) table: Vec<f64>,
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
impl Resampler {
    pub(super) fn new(from: u32, to: u32) -> Self {
        if from == to || from == 0 || to == 0 {
            return Self {
                from,
                to,
                bypass: true,
                ratio: 1.0,
                half: 0.0,
                table: Vec::new(),
            };
        }
        // Input samples per output sample.
        let ratio = f64::from(from) / f64::from(to);
        // The cut-off, in cycles per input sample: half the lower rate, 5% under it to leave room
        // for the filter's slope.
        let cutoff = 0.5 * (f64::from(to) / f64::from(from)).min(1.0) * 0.95;
        // How many input samples on each side of an output sample the filter reaches.
        let half = SINC_ZEROS / (2.0 * cutoff);
        // The filter, computed once at TABLE_STEPS points per input sample (it is symmetric, so only
        // its right half), and read by interpolation: no trigonometry for each of the ~100 taps of
        // every output sample.
        let steps = TABLE_STEPS.to_f64();
        let table: Vec<f64> = (0..=(half * steps).ceil() as usize + 1)
            .map(|j| {
                let x = j.to_f64() / steps;
                sinc(2.0 * cutoff * x) * blackman(x / half)
            })
            .collect();
        Self {
            from,
            to,
            bypass: false,
            ratio,
            half,
            table,
        }
    }

    pub(super) fn filter(&self, x: f64) -> f64 {
        let steps = TABLE_STEPS.to_f64();
        let pos = x.abs() * steps;
        let j = pos as usize;
        match (self.table.get(j), self.table.get(j + 1)) {
            (Some(a), Some(b)) => a + (b - a) * (pos - j.to_f64()),
            _ => 0.0,
        }
    }

    pub(super) fn process(&self, input: &[f32]) -> Vec<f32> {
        if self.bypass || input.is_empty() {
            return input.to_vec();
        }
        let ratio = self.ratio;
        let half = self.half;
        let last = input.len() - 1;
        let out_len = (input.len().to_f64() / ratio) as usize;
        (0..out_len)
            .map(|i| {
                let t = i.to_f64() * ratio;
                let first = (t - half).ceil().max(0.0) as usize;
                let end = ((t + half).floor() as usize).min(last);
                let (mut sum, mut weights) = (0.0f64, 0.0f64);
                for (offset, sample) in input[first..=end].iter().enumerate() {
                    let w = self.filter(t - (first + offset).to_f64());
                    sum += w * f64::from(*sample);
                    weights += w;
                }
                if weights.abs() > 1e-9 {
                    (sum / weights) as f32
                } else {
                    0.0
                }
            })
            .collect()
    }
}

/// sin(πx) / (πx), and 1 at 0.
pub(super) fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-12 {
        1.0
    } else {
        let px = std::f64::consts::PI * x;
        px.sin() / px
    }
}

/// The Blackman window over -1..1: 1 in the middle, 0 at the ends.
pub(super) fn blackman(r: f64) -> f64 {
    if r.abs() >= 1.0 {
        return 0.0;
    }
    let pr = std::f64::consts::PI * r;
    0.42 + 0.5 * pr.cos() + 0.08 * (2.0 * pr).cos()
}

pub(super) fn encode_wav(samples: &[f32]) -> Result<Vec<u8>> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: TARGET_RATE,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };

    let mut wav_buffer = Vec::new();
    {
        let mut writer = hound::WavWriter::new(Cursor::new(&mut wav_buffer), spec)?;
        for &s in samples {
            writer.write_sample(i16::from_sample(s))?;
        }
        writer.finalize()?;
    }
    Ok(wav_buffer)
}
