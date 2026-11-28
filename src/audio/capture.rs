//! Capture: open the input stream, downmix into the bounded ingress buffer, and record stream
//! errors for the recorder to report.

#[allow(clippy::wildcard_imports)]
use super::*;
use crate::numeric::ToFloat;

/// Mono sample budget for capture waiting on the UI poll loop: about ten seconds at the
/// device rate. Beyond this the recording fails instead of growing without bound or dropping.
pub(super) const INGRESS_SECONDS: usize = 10;
pub(super) type Ready = Result<(u32, Option<String>)>;

/// Maximum mono samples retained between the capture callback and the next poll.
#[must_use]
pub(crate) fn ingress_capacity(sample_rate: u32) -> usize {
    (sample_rate as usize)
        .saturating_mul(INGRESS_SECONDS)
        .max(1)
}

/// Downmix complete interleaved frames. Invalid float samples cannot poison calibration.
pub(super) fn downmix<T: Copy>(data: &[T], channels: usize, out: &mut Vec<f32>)
where
    f32: FromSample<T>,
{
    for frame in data.chunks_exact(channels.max(1)) {
        let sum: f32 = frame
            .iter()
            .map(|&sample| {
                let sample = f32::from_sample(sample);
                if sample.is_finite() {
                    sample.clamp(-1.0, 1.0)
                } else {
                    0.0
                }
            })
            .sum();
        out.push(sum / frame.len().to_f32());
    }
}

/// Whether a stream error ends the recording. Glitches (`Xrun`), a route change that the stream
/// follows by itself, and a refused real-time priority all leave the stream working.
pub(super) fn ends_recording(kind: cpal::ErrorKind) -> bool {
    use cpal::ErrorKind;
    !matches!(
        kind,
        ErrorKind::Xrun | ErrorKind::DeviceChanged | ErrorKind::RealtimeDenied
    )
}

/// Remember an error reported by the microphone stream. Only the first is kept, since later ones
/// are usually consequences of it. This runs on the audio thread, so it never blocks or prints:
/// printing would scribble over the screen while the interface is open.
pub(super) fn record_stream_error(slot: &Mutex<Option<MicError>>, error: &cpal::Error) {
    if !ends_recording(error.kind()) {
        return;
    }
    if let Ok(mut slot) = slot.lock() {
        slot.get_or_insert_with(|| MicError::from_cpal(error));
    }
}

/// Capture ingress hit the ten-second cap before the UI drained it. Fail visibly; do not drop.
pub(super) fn record_ingress_overflow(slot: &Mutex<Option<MicError>>) {
    if let Ok(mut slot) = slot.lock() {
        slot.get_or_insert_with(|| {
            MicError::new(
                MicProblem::Other,
                "capture buffer full (10s); speak less or try again",
            )
        });
    }
}

/// The recorded stream error, if any, clearing it.
pub(super) fn take_stream_error(slot: &Mutex<Option<MicError>>) -> Option<MicError> {
    slot.lock().ok().and_then(|mut slot| slot.take())
}

/// Preallocate the mono ingress buffer for ten seconds at `sample_rate`, without shrinking.
pub(super) fn prepare_ingress_buffer(buf: &mut Vec<f32>, sample_rate: u32) {
    let capacity = ingress_capacity(sample_rate);
    if buf.capacity() < capacity {
        // reserve(n) guarantees capacity >= len + n, so ask for the remaining slots to `capacity`.
        buf.reserve(capacity - buf.len());
    }
}

pub(super) fn capture(
    device: Option<&str>,
    stop: &AtomicBool,
    ready: &mpsc::Sender<Result<(u32, Option<String>)>>,
    samples: &Arc<Mutex<Vec<f32>>>,
    errors: &Arc<Mutex<Option<MicError>>>,
) {
    let (stream, sample_rate, notice) = match open_stream(device, samples, errors) {
        Ok(v) => v,
        Err(e) => {
            let _ = ready.send(Err(e));
            return;
        }
    };
    let _ = ready.send(Ok((sample_rate, notice)));

    while !stop.load(Ordering::Relaxed) {
        std::thread::sleep(Duration::from_millis(20));
    }
    std::thread::sleep(CAPTURE_TAIL);
    drop(stream);
}

pub(super) fn open_stream(
    wanted: Option<&str>,
    samples: &Arc<Mutex<Vec<f32>>>,
    errors: &Arc<Mutex<Option<MicError>>>,
) -> Result<(cpal::Stream, u32, Option<String>)> {
    let resolved = devices::resolve(Direction::Input, wanted)
        .map_err(|e| MicError::new(MicProblem::Other, format!("{e:#}")))?
        .ok_or_else(|| MicError::new(MicProblem::NoDevice, ""))?;
    let (device, notice) = (resolved.device, resolved.notice);
    let (stream, sample_rate) = stream_for_device(&device, samples, errors)?;
    Ok((stream, sample_rate, notice))
}

/// Configure the supplied backend, so fake CPAL devices exercise the actual capture callbacks.
pub(super) fn stream_for_device<D: DeviceTrait>(
    device: &D,
    samples: &Arc<Mutex<Vec<f32>>>,
    errors: &Arc<Mutex<Option<MicError>>>,
) -> Result<(D::Stream, u32)> {
    let config = device
        .default_input_config()
        .map_err(|e| MicError::from_cpal(&e))?;

    let sample_rate = config.sample_rate();
    let channels = config.channels() as usize;
    let format = config.sample_format();
    let buffer = capture_buffer(sample_rate, *config.buffer_size());
    let mut config: cpal::StreamConfig = config.into();
    config.buffer_size = buffer;
    let capacity = ingress_capacity(sample_rate);
    if let Ok(mut buf) = samples.lock() {
        buf.clear();
        prepare_ingress_buffer(&mut buf, sample_rate);
    }

    let stream = match format {
        SampleFormat::I16 => build::<i16, D>(device, config, channels, capacity, samples, errors)?,
        SampleFormat::U16 => build::<u16, D>(device, config, channels, capacity, samples, errors)?,
        SampleFormat::I32 => build::<i32, D>(device, config, channels, capacity, samples, errors)?,
        SampleFormat::F32 => build::<f32, D>(device, config, channels, capacity, samples, errors)?,
        SampleFormat::F64 => build::<f64, D>(device, config, channels, capacity, samples, errors)?,
        other => bail!("unsupported microphone sample format: {other}"),
    };
    stream.play().map_err(|e| MicError::from_cpal(&e))?;
    Ok((stream, sample_rate))
}

pub(crate) fn capture_buffer(rate: u32, supported: cpal::SupportedBufferSize) -> cpal::BufferSize {
    match supported {
        cpal::SupportedBufferSize::Range { min, max } if max >= min && max > 0 => {
            cpal::BufferSize::Fixed((rate / 50).max(1).clamp(min.max(1), max))
        }
        _ => cpal::BufferSize::Default,
    }
}

pub(super) fn build<T, D: DeviceTrait>(
    device: &D,
    config: cpal::StreamConfig,
    channels: usize,
    capacity: usize,
    samples: &Arc<Mutex<Vec<f32>>>,
    errors: &Arc<Mutex<Option<MicError>>>,
) -> Result<D::Stream>
where
    T: SizedSample,
    f32: FromSample<T>,
{
    let samples = Arc::clone(samples);
    let overflow_errors = Arc::clone(errors);
    let stream_errors = Arc::clone(errors);
    device
        .build_input_stream(
            config,
            move |data: &[T], _: &_| {
                if let Ok(mut buf) = samples.lock()
                    && !append_downmix(data, channels, &mut buf, capacity)
                {
                    record_ingress_overflow(&overflow_errors);
                }
            },
            move |err| record_stream_error(&stream_errors, &err),
            None,
        )
        .map_err(|e| MicError::from_cpal(&e).into())
}

/// Downmix into `buf` only when the whole callback fits under the ingress cap.
/// Returns `false` on overflow so the caller can fail the recording without silent drops.
pub(super) fn append_downmix<T: Copy>(
    data: &[T],
    channels: usize,
    buf: &mut Vec<f32>,
    capacity: usize,
) -> bool
where
    f32: FromSample<T>,
{
    let frames = data.chunks_exact(channels.max(1)).len();
    if buf.len().saturating_add(frames) > capacity {
        return false;
    }
    // Stay inside the preallocated ingress budget even if reserve was skipped.
    let want = (buf.len() + frames).min(capacity);
    if buf.capacity() < want {
        buf.reserve(want - buf.len());
    }
    downmix(data, channels, buf);
    debug_assert!(buf.len() <= capacity);
    true
}
