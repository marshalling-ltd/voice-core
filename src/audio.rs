use crate::audio_processing::{AudioSettings, SpeechGate};
use crate::devices::{self, Direction};
use anyhow::{Context, Result, anyhow, bail};
use cpal::traits::{DeviceTrait, StreamTrait};
use cpal::{FromSample, Sample, SampleFormat, SizedSample};
use std::io::Cursor;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

mod capture;
mod segment;
mod wav;
#[allow(clippy::wildcard_imports)]
pub(crate) use capture::*;
#[allow(clippy::wildcard_imports)]
use segment::*;
#[allow(clippy::wildcard_imports)]
pub use wav::*;

const TARGET_RATE: u32 = 16_000;
const CAPTURE_TAIL: Duration = Duration::from_millis(200);
/// Completion of a non-blocking stop, including the last utterance when there is one.
#[derive(Debug)]
pub enum RecordingStop {
    Pending,
    Finished(Option<Vec<u8>>),
}

/// Records from the default microphone and splits the audio into utterances on silence.
///
/// After [`start_recording`](Self::start_recording) the recorder measures about a second of
/// ambient noise to set its speech gate, then [`poll_segments`](Self::poll_segments) returns
/// each finished utterance as 16 kHz mono WAV bytes while recording continues.
///
/// # Examples
///
/// ```no_run
/// use voice_core::audio::AudioRecorder;
///
/// # fn main() -> anyhow::Result<()> {
/// let mut recorder = AudioRecorder::new(0.01, false);
/// recorder.start_recording()?;
///
/// // Call this regularly (the app polls every 100 ms).
/// for wav in recorder.poll_segments()? {
///     println!("utterance of {} bytes", wav.len());
/// }
///
/// // Stopping returns any speech still in progress.
/// if let Some(wav) = recorder.stop_recording()? {
///     println!("trailing utterance of {} bytes", wav.len());
/// }
/// # Ok(())
/// # }
/// ```
pub struct AudioRecorder {
    min_threshold: f32,
    processing: AudioSettings,
    /// The next recording is a dialogue: a shorter pause ends an utterance.
    dialogue: bool,
    threshold: Option<f32>,
    ambient: Vec<f32>,
    verbose: bool,
    level: f32,
    skip_remaining: usize,
    stop_flag: Arc<AtomicBool>,
    samples: Arc<Mutex<Vec<f32>>>,
    drain_buffer: Vec<f32>,
    /// The first error the microphone stream reported while recording, until it is polled.
    stream_error: Arc<Mutex<Option<MicError>>>,
    /// The microphone to use: an id or a name, or `None` for the system default.
    device: Option<String>,
    /// A message from the last start, e.g. that the chosen microphone was not found.
    notice: Option<String>,
    worker: Option<JoinHandle<()>>,
    ready: Option<mpsc::Receiver<Ready>>,
    opening_since: Option<Instant>,
    segmenter: Option<Segmenter>,
    sample_rate: u32,
    resampler: Option<Resampler>,
}

impl AudioRecorder {
    /// `min_threshold` is the lowest RMS level (0.0-1.0) ever treated as speech; the real
    /// gate is calibrated from ambient noise after recording starts. With `verbose`, the live
    /// input level is printed to stderr while polling.
    ///
    /// # Examples
    ///
    /// Creating a recorder does not touch the microphone, so no gate exists yet:
    ///
    /// ```
    /// use voice_core::audio::AudioRecorder;
    ///
    /// let recorder = AudioRecorder::new(0.01, false);
    /// assert_eq!(recorder.calibrated_threshold(), None);
    /// ```
    #[must_use]
    pub fn new(min_threshold: f32, verbose: bool) -> Self {
        Self {
            min_threshold,
            processing: AudioSettings::default(),
            dialogue: false,
            threshold: None,
            ambient: Vec::new(),
            verbose,
            level: 0.0,
            skip_remaining: 0,
            stop_flag: Arc::new(AtomicBool::new(false)),
            samples: Arc::new(Mutex::new(Vec::new())),
            drain_buffer: Vec::new(),
            stream_error: Arc::new(Mutex::new(None)),
            device: None,
            notice: None,
            worker: None,
            ready: None,
            opening_since: None,
            segmenter: None,
            sample_rate: TARGET_RATE,
            resampler: None,
        }
    }

    /// Record from this microphone (an id from [`crate::devices::list`], or a name) instead of
    /// the system default. `None` is the default. If the chosen microphone is not there when
    /// recording starts, the default is used and [`take_notice`](Self::take_notice) says so.
    #[must_use]
    pub fn with_device(mut self, device: Option<String>) -> Self {
        self.device = device;
        self
    }

    /// Select validated processing settings before the next recording.
    #[must_use]
    pub fn with_processing(mut self, settings: AudioSettings) -> Self {
        self.set_processing(settings);
        self
    }

    /// Update settings for the next recording, without changing an active speech gate.
    pub fn set_processing(&mut self, settings: AudioSettings) {
        self.processing = settings;
    }

    /// Record the next recording as a dialogue: an utterance ends after a shorter pause
    /// ([`AudioSettings::for_dialogue`]), so people taking turns quickly are split apart.
    pub fn set_dialogue(&mut self, on: bool) {
        self.dialogue = on;
    }

    /// The settings utterances are cut with: the configured ones, or their dialogue form.
    fn segment_settings(&self) -> AudioSettings {
        if self.dialogue {
            self.processing.for_dialogue()
        } else {
            self.processing
        }
    }

    /// Change the microphone for the next recording (see [`with_device`](Self::with_device)).
    pub fn set_device(&mut self, device: Option<String>) {
        self.device = device;
    }

    /// A message from the last [`start_recording`](Self::start_recording), once: that the chosen
    /// microphone was not found and the default is used instead.
    pub fn take_notice(&mut self) -> Option<String> {
        self.notice.take()
    }

    /// Open the chosen (or default) input device and start capturing in a background thread.
    ///
    /// # Errors
    ///
    /// Returns an error immediately if already recording, or if the input device cannot be
    /// found, configured or started.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use voice_core::audio::AudioRecorder;
    ///
    /// # fn main() -> anyhow::Result<()> {
    /// let mut recorder = AudioRecorder::new(0.01, false);
    /// recorder.start_recording()?;
    /// // Starting twice is rejected.
    /// assert!(recorder.start_recording().is_err());
    /// # Ok(())
    /// # }
    /// ```
    pub fn start_recording(&mut self) -> Result<()> {
        self.begin_recording()?;
        let result = self
            .ready
            .take()
            .context("missing microphone startup")?
            .recv_timeout(Duration::from_secs(10))
            .map_err(|_| anyhow!("microphone startup timed out or disconnected"));
        match result {
            Ok(result) => self.opened(result),
            Err(error) => {
                self.stop_flag.store(true, Ordering::Relaxed);
                self.worker.take();
                Err(error)
            }
        }
    }

    /// Open the microphone in the background; polling advances readiness and calibration.
    ///
    /// # Errors
    /// Returns an error if already recording. Device errors are returned by polling.
    pub fn begin_recording(&mut self) -> Result<()> {
        if self.worker.is_some() {
            bail!("already recording");
        }
        // A timed-out device open may still return later; never give it a new run's signals.
        self.stop_flag.store(true, Ordering::Relaxed);
        self.stop_flag = Arc::new(AtomicBool::new(false));
        self.samples = Arc::new(Mutex::new(Vec::new()));
        self.drain_buffer.clear();
        self.stream_error = Arc::new(Mutex::new(None));

        let stop = Arc::clone(&self.stop_flag);
        let samples = Arc::clone(&self.samples);
        let errors = Arc::clone(&self.stream_error);
        let device = self.device.clone();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<(u32, Option<String>)>>();

        // cpal streams are not `Send`, so the stream lives entirely on this thread.
        let handle = std::thread::spawn(move || {
            capture(device.as_deref(), &stop, &ready_tx, &samples, &errors);
        });

        self.worker = Some(handle);
        self.ready = Some(ready_rx);
        self.opening_since = Some(Instant::now());
        self.threshold = None;
        self.segmenter = None;
        self.ambient.clear();
        self.level = 0.0;
        Ok(())
    }

    fn opened(&mut self, result: Ready) -> Result<()> {
        self.opening_since = None;
        match result {
            Ok((rate, notice)) => {
                self.drain_buffer.clear();
                // Keep the cached kernel across recordings at the same rate; rebuild only when
                // the device rate changes (or the previous open never encoded anything).
                if self.sample_rate != rate
                    || self
                        .resampler
                        .as_ref()
                        .is_some_and(|r| r.from != rate || r.to != TARGET_RATE)
                {
                    self.resampler = None;
                }
                self.sample_rate = rate;
                prepare_ingress_buffer(&mut self.drain_buffer, rate);
                self.notice = notice;
                // The device emits a loud start-up burst; ignore it.
                self.skip_remaining = rate as usize * STARTUP_SKIP_MS / 1000;
                self.segmenter = None;
                self.threshold = None;
                self.ambient.clear();
                Ok(())
            }
            Err(e) => {
                self.stop_flag.store(true, Ordering::Relaxed);
                self.worker.take();
                Err(e)
            }
        }
    }

    fn poll_ready(&mut self) -> Result<bool> {
        let Some(ready) = &self.ready else {
            return Ok(true);
        };
        let result = match ready.try_recv() {
            Ok(result) => result,
            Err(mpsc::TryRecvError::Empty)
                if self
                    .opening_since
                    .is_none_or(|at| at.elapsed() < Duration::from_secs(10)) =>
            {
                return Ok(false);
            }
            Err(mpsc::TryRecvError::Empty) => Err(anyhow!("microphone startup timed out")),
            Err(mpsc::TryRecvError::Disconnected) => {
                Err(anyhow!("audio thread exited unexpectedly"))
            }
        };
        self.ready = None;
        self.opened(result)?;
        Ok(true)
    }

    fn drain(&mut self) -> Result<Vec<f32>> {
        let mut guard = self.samples.lock().map_err(|_| anyhow!("poisoned lock"))?;
        let mut out = std::mem::take(&mut self.drain_buffer);
        std::mem::swap(&mut out, &mut *guard);
        drop(guard);
        let cut = self.skip_remaining.min(out.len());
        out.drain(..cut);
        self.skip_remaining -= cut;
        Ok(out)
    }

    /// RMS input level (0.0-1.0) of the audio received by the most recent poll.
    ///
    /// # Examples
    ///
    /// ```
    /// use voice_core::audio::AudioRecorder;
    ///
    /// let recorder = AudioRecorder::new(0.01, false);
    /// assert!(recorder.level().abs() < f32::EPSILON); // nothing recorded yet
    /// ```
    #[must_use]
    pub fn level(&self) -> f32 {
        self.level
    }

    /// Whether speech is currently in progress (the gate has been crossed and no pause ended it).
    ///
    /// # Examples
    ///
    /// ```
    /// use voice_core::audio::AudioRecorder;
    ///
    /// assert!(!AudioRecorder::new(0.01, false).is_speaking());
    /// ```
    #[must_use]
    pub fn is_speaking(&self) -> bool {
        self.segmenter.as_ref().is_some_and(|s| s.in_speech)
    }

    /// The calibrated speech gate, or `None` while still measuring ambient noise.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use voice_core::audio::AudioRecorder;
    ///
    /// # fn main() -> anyhow::Result<()> {
    /// let mut recorder = AudioRecorder::new(0.01, false);
    /// recorder.start_recording()?;
    /// while recorder.calibrated_threshold().is_none() {
    ///     recorder.poll_segments()?; // calibration advances as audio is polled
    ///     std::thread::sleep(std::time::Duration::from_millis(100));
    /// }
    /// println!("speech gate: {:.3}", recorder.calibrated_threshold().unwrap());
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn calibrated_threshold(&self) -> Option<f32> {
        self.threshold
    }

    /// Feed new audio to the calibrator, then to the segmenter once calibrated.
    fn process(&mut self, new: &[f32]) -> Vec<Vec<f32>> {
        if self.segmenter.is_none() {
            self.ambient.extend_from_slice(new);
            let needed = self.sample_rate as usize * CALIBRATION_MS / 1000;
            if self.ambient.len() < needed {
                return Vec::new();
            }
            let th = noise_threshold(
                &self.ambient,
                self.sample_rate,
                self.min_threshold,
                self.processing.noise_margin(),
            );
            self.threshold = Some(th);
            let mut segmenter = Segmenter::configured(
                self.sample_rate,
                th,
                self.min_threshold,
                self.segment_settings(),
            );
            // The calibration second goes to the segmenter too: background noise stays under
            // the gate, but someone who started talking at once is not cut off.
            let calibration = std::mem::take(&mut self.ambient);
            let finished = segmenter.push(&calibration);
            self.segmenter = Some(segmenter);
            return finished;
        }
        let finished = self
            .segmenter
            .as_mut()
            .map_or_else(Vec::new, |s| s.push(new));
        self.threshold = self.segmenter.as_ref().map(|s| s.gate.threshold());
        finished
    }

    /// Return WAV bytes (16 kHz mono 16-bit) for each utterance finished since the last call.
    ///
    /// # Errors
    ///
    /// Returns an error if not recording, if the microphone stream reported an error (for
    /// example the device was unplugged; the error is then a [`MicError`]), or if the capture
    /// buffer or WAV encoding fails.
    ///
    /// # Examples
    ///
    /// Polling a recorder that was never started is an error:
    ///
    /// ```
    /// use voice_core::audio::AudioRecorder;
    ///
    /// let mut recorder = AudioRecorder::new(0.01, false);
    /// assert!(recorder.poll_segments().is_err());
    /// ```
    pub fn poll_segments(&mut self) -> Result<Vec<Vec<u8>>> {
        if self.worker.is_none() {
            bail!("not recording");
        }
        if !self.poll_ready()? {
            return Ok(Vec::new());
        }
        if let Some(error) = take_stream_error(&self.stream_error) {
            return Err(error.into());
        }
        let mut new = self.drain()?;
        if !new.is_empty() {
            self.level = ac_rms(&new);
        }
        if self.verbose && !new.is_empty() {
            let level = self.level;
            eprint!(
                "\r[ac-level {level:.4} / gate {}]   ",
                self.threshold
                    .map_or_else(|| "calibrating".to_string(), |t| format!("{t:.4}"))
            );
        }
        let segments = self.process(&new);
        new.clear();
        self.drain_buffer = new;
        segments.iter().map(|s| self.encode_segment(s)).collect()
    }

    /// Stop capturing and return the trailing utterance, if it contained speech.
    ///
    /// # Errors
    ///
    /// Returns an error if not recording, the audio thread panicked, or WAV encoding fails.
    ///
    /// # Examples
    ///
    /// Stopping a recorder that was never started is an error:
    ///
    /// ```
    /// use voice_core::audio::AudioRecorder;
    ///
    /// let mut recorder = AudioRecorder::new(0.01, false);
    /// assert!(recorder.stop_recording().is_err());
    /// ```
    pub fn stop_recording(&mut self) -> Result<Option<Vec<u8>>> {
        self.request_stop()?;
        let worker = self.worker.take().context("not recording")?;
        worker
            .join()
            .map_err(|_| anyhow!("audio thread panicked"))?;

        self.poll_ready()?;
        self.finish_audio()
    }

    /// Request a stop without waiting for the final capture tail or device teardown.
    ///
    /// # Errors
    /// Returns an error when not recording.
    pub fn request_stop(&mut self) -> Result<()> {
        if self.worker.is_none() {
            bail!("not recording");
        }
        self.stop_flag.store(true, Ordering::Relaxed);
        Ok(())
    }

    #[must_use]
    pub fn is_stopping(&self) -> bool {
        self.worker.is_some() && self.stop_flag.load(Ordering::Relaxed)
    }

    /// Poll for final audio. Never joins a capture thread until it has already exited.
    ///
    /// # Errors
    /// Returns an error for capture startup failure, thread panic or WAV encoding failure.
    pub fn poll_stop(&mut self) -> Result<RecordingStop> {
        if !self.poll_ready()? {
            return Ok(RecordingStop::Pending);
        }
        if !self.worker.as_ref().is_some_and(JoinHandle::is_finished) {
            return Ok(RecordingStop::Pending);
        }
        let worker = self.worker.take().context("not recording")?;
        worker
            .join()
            .map_err(|_| anyhow!("audio thread panicked"))?;
        self.poll_ready()?;
        self.finish_audio().map(RecordingStop::Finished)
    }

    fn finish_audio(&mut self) -> Result<Option<Vec<u8>>> {
        let mut rest = self.drain()?;
        if let Some(error) = take_stream_error(&self.stream_error) {
            rest.clear();
            self.drain_buffer = rest;
            return Err(error.into());
        }
        let rate = self.sample_rate;
        let mut last = self.process(&rest);
        rest.clear();
        self.drain_buffer = rest;
        if self.segmenter.is_none() && !self.ambient.is_empty() {
            // On an explicit early stop, retain speech using the configured minimum gate
            // rather than discarding the whole clip before calibration has completed.
            let mut segmenter = Segmenter::configured(
                rate,
                self.min_threshold,
                self.min_threshold,
                self.segment_settings(),
            );
            last.extend(segmenter.push(&std::mem::take(&mut self.ambient)));
            self.segmenter = Some(segmenter);
        }
        let Some(mut seg) = self.segmenter.take() else {
            return Ok(None);
        };
        last.extend(seg.finish());
        // Anything beyond the first leftover is merged: stopping yields one trailing clip.
        let merged: Vec<f32> = last.into_iter().flatten().collect();
        if merged.is_empty() {
            return Ok(None);
        }
        self.encode_segment(&merged).map(Some)
    }

    fn encode_segment(&mut self, samples: &[f32]) -> Result<Vec<u8>> {
        let rate = self.sample_rate;
        if self
            .resampler
            .as_ref()
            .is_some_and(|r| r.from != rate || r.to != TARGET_RATE)
        {
            self.resampler = None;
        }
        let resampler = self
            .resampler
            .get_or_insert_with(|| Resampler::new(rate, TARGET_RATE));
        encode_wav(&resampler.process(samples))
    }
}

impl Drop for AudioRecorder {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::Relaxed);
    }
}

/// What is wrong with the microphone, as far as the person using the app can tell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MicProblem {
    /// There is no input device at all.
    NoDevice,
    /// The operating system refuses this program access to the microphone.
    PermissionDenied,
    /// The device was there but is gone: unplugged, or switched off.
    Disconnected,
    /// Another program is using the device.
    Busy,
    /// The sound server (or the audio subsystem) is not running.
    NoSoundServer,
    /// Anything else; the message carries the system's own words.
    Other,
}

impl MicProblem {
    fn from_kind(kind: cpal::ErrorKind) -> Self {
        use cpal::ErrorKind;
        match kind {
            ErrorKind::PermissionDenied => Self::PermissionDenied,
            ErrorKind::DeviceNotAvailable => Self::Disconnected,
            ErrorKind::DeviceBusy => Self::Busy,
            ErrorKind::HostUnavailable => Self::NoSoundServer,
            _ => Self::Other,
        }
    }
}

/// A microphone problem, with a message that says what to do about it. The message fits on the
/// interface's one-line warnings area (about 78 columns) and names the place to fix it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MicError {
    problem: MicProblem,
    detail: String,
}

impl MicError {
    /// A problem with the system's own description of it, used only for [`MicProblem::Other`].
    #[must_use]
    pub fn new(problem: MicProblem, detail: impl Into<String>) -> Self {
        Self {
            problem,
            detail: detail.into(),
        }
    }

    fn from_cpal(error: &cpal::Error) -> Self {
        Self::new(MicProblem::from_kind(error.kind()), error.to_string())
    }

    /// What kind of problem it is.
    #[must_use]
    pub fn problem(&self) -> MicProblem {
        self.problem
    }

    /// The message for `problem`, for macOS if `macos` is set (it names the Settings page where
    /// microphone access is granted) and for Linux otherwise.
    #[must_use]
    pub fn message(&self, macos: bool) -> String {
        match (self.problem, macos) {
            (MicProblem::NoDevice, _) => {
                "No microphone found. Connect one and check that it is not disabled.".to_string()
            }
            (MicProblem::PermissionDenied, true) => {
                "Mic access denied: System Settings > Privacy & Security > Microphone".to_string()
            }
            (MicProblem::PermissionDenied, false) => {
                "Mic access denied. Check sound server (PipeWire/PulseAudio) permissions."
                    .to_string()
            }
            (MicProblem::Disconnected, _) => {
                "Microphone disconnected or unavailable. Reconnect it and press Enter.".to_string()
            }
            (MicProblem::Busy, _) => "Microphone is busy: another program is using it.".to_string(),
            (MicProblem::NoSoundServer, true) => {
                "Audio system unavailable. Check System Settings > Sound.".to_string()
            }
            (MicProblem::NoSoundServer, false) => {
                "No sound server found. Start PipeWire or PulseAudio.".to_string()
            }
            (MicProblem::Other, _) => format!("Microphone error: {}", self.detail),
        }
    }
}

impl std::fmt::Display for MicError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message(cfg!(target_os = "macos")))
    }
}

impl std::error::Error for MicError {}

#[cfg(test)]
#[path = "audio_tests.rs"]
mod processing_tests;

#[cfg(test)]
#[path = "audio_device_tests.rs"]
mod device_tests;

/// Unit tests for the silence-based [`Segmenter`].
#[cfg(test)]
mod tests {
    use super::*;
    use crate::numeric::ToFloat;

    /// Generate a sine tone of `ms` milliseconds at amplitude `amp`, standing in for speech.
    fn tone(rate: u32, ms: usize, amp: f32) -> Vec<f32> {
        (0..rate as usize * ms / 1000)
            .map(|i| amp * (i.to_f32() * 0.3).sin())
            .collect()
    }

    /// A recorder that looks as if it were recording, without opening a microphone.
    fn pretend_recording() -> AudioRecorder {
        let mut recorder = AudioRecorder::new(0.01, false);
        recorder.worker = Some(std::thread::spawn(|| {}));
        recorder
    }

    /// A dialogue recording cuts utterances after the shorter pause; a plain one after the
    /// configured pause, also once dialogue is turned off again.
    #[test]
    fn a_dialogue_recording_ends_an_utterance_after_a_shorter_pause() {
        let mut recorder = AudioRecorder::new(0.01, false);
        assert_eq!(recorder.segment_settings().silence_ms(), 600);
        recorder.set_dialogue(true);
        assert_eq!(
            recorder.segment_settings().silence_ms(),
            crate::audio_processing::DIALOGUE_SILENCE_MS
        );
        recorder.set_dialogue(false);
        assert_eq!(recorder.segment_settings().silence_ms(), 600);
    }

    /// An error from the microphone stream (a device unplugged mid-recording) must reach the
    /// caller through `poll_segments`, where the interface shows it; it must not be printed.
    #[test]
    fn a_stream_error_is_reported_by_the_next_poll() {
        let mut recorder = pretend_recording();
        assert!(recorder.poll_segments().is_ok(), "no error yet");
        record_stream_error(
            &recorder.stream_error,
            &cpal::Error::new(cpal::ErrorKind::DeviceNotAvailable),
        );
        let error = recorder.poll_segments().unwrap_err();
        let mic = error
            .downcast_ref::<MicError>()
            .expect("a typed microphone error");
        assert_eq!(mic.problem(), MicProblem::Disconnected);
    }

    /// The error is delivered once: after it was reported polling works as before.
    #[test]
    fn a_stream_error_is_reported_once() {
        let mut recorder = pretend_recording();
        record_stream_error(
            &recorder.stream_error,
            &cpal::Error::new(cpal::ErrorKind::DeviceNotAvailable),
        );
        assert!(recorder.poll_segments().is_err());
        assert!(recorder.poll_segments().is_ok());
    }

    /// Only the first error is kept: later ones are usually consequences of it.
    #[test]
    fn the_first_stream_error_wins() {
        let slot = Mutex::new(None);
        record_stream_error(
            &slot,
            &cpal::Error::new(cpal::ErrorKind::DeviceNotAvailable),
        );
        record_stream_error(&slot, &cpal::Error::new(cpal::ErrorKind::PermissionDenied));
        assert_eq!(
            take_stream_error(&slot).map(|e| e.problem()),
            Some(MicProblem::Disconnected)
        );
        assert_eq!(take_stream_error(&slot), None);
    }

    /// The operating system's reasons map to what a person can act on.
    #[test]
    fn cpal_error_kinds_become_microphone_problems() {
        use cpal::ErrorKind as K;
        let problem = |kind| MicError::from_cpal(&cpal::Error::new(kind)).problem();
        assert_eq!(problem(K::PermissionDenied), MicProblem::PermissionDenied);
        assert_eq!(problem(K::DeviceNotAvailable), MicProblem::Disconnected);
        assert_eq!(problem(K::DeviceBusy), MicProblem::Busy);
        assert_eq!(problem(K::HostUnavailable), MicProblem::NoSoundServer);
        assert_eq!(problem(K::BackendError), MicProblem::Other);
    }

    /// On macOS the message says where microphone access is switched on.
    #[test]
    fn the_macos_permission_message_names_the_settings_page() {
        let message = MicError::new(MicProblem::PermissionDenied, "").message(true);
        for part in ["System Settings", "Privacy & Security", "Microphone"] {
            assert!(message.contains(part), "{part} missing in {message:?}");
        }
        let linux = MicError::new(MicProblem::PermissionDenied, "").message(false);
        assert!(!linux.contains("System Settings"), "{linux:?}");
    }

    /// Every message has to fit the interface's one-line warnings area (80 columns, minus the
    /// margin and the warning sign), or the end of it, where the advice is, would be cut off.
    #[test]
    fn every_message_fits_on_the_warnings_line() {
        use MicProblem::{Busy, Disconnected, NoDevice, NoSoundServer, Other, PermissionDenied};
        for problem in [
            NoDevice,
            PermissionDenied,
            Disconnected,
            Busy,
            NoSoundServer,
            Other,
        ] {
            for macos in [true, false] {
                let message = MicError::new(problem, "stream failed").message(macos);
                assert!(
                    message.chars().count() <= 75,
                    "{problem:?} (macos: {macos}) is {} characters: {message}",
                    message.chars().count()
                );
            }
        }
    }

    /// Each kind of problem tells the person something different to do.
    #[test]
    fn each_problem_has_its_own_message() {
        use MicProblem::{Busy, Disconnected, NoDevice, NoSoundServer, Other, PermissionDenied};
        let mut seen = std::collections::HashSet::new();
        for problem in [
            NoDevice,
            PermissionDenied,
            Disconnected,
            Busy,
            NoSoundServer,
            Other,
        ] {
            assert!(seen.insert(MicError::new(problem, "x").message(false)));
        }
        assert!(
            MicError::new(Other, "disk on fire")
                .message(false)
                .contains("disk on fire")
        );
        let overflow = MicError::new(Other, "capture buffer full (10s); speak less or try again")
            .message(false);
        assert!(overflow.contains("capture buffer full"));
        assert!(overflow.chars().count() <= 75, "{overflow}");
    }

    /// A glitch or a route change leaves the stream working, so it must not end the recording.
    #[test]
    fn harmless_stream_errors_do_not_end_the_recording() {
        use cpal::ErrorKind as K;
        let slot = Mutex::new(None);
        for kind in [K::Xrun, K::DeviceChanged, K::RealtimeDenied] {
            record_stream_error(&slot, &cpal::Error::new(kind));
        }
        assert_eq!(take_stream_error(&slot), None);
        for kind in [
            K::DeviceNotAvailable,
            K::PermissionDenied,
            K::HostUnavailable,
            K::StreamInvalidated,
            K::BackendError,
        ] {
            assert!(ends_recording(kind), "{kind:?}");
        }
    }

    /// The typed error survives being returned as an `anyhow::Error`, so callers can recognise it.
    #[test]
    fn a_microphone_error_can_be_recognised_in_an_anyhow_error() {
        let error: anyhow::Error = MicError::new(MicProblem::NoDevice, "").into();
        assert_eq!(
            error.downcast_ref::<MicError>().map(MicError::problem),
            Some(MicProblem::NoDevice)
        );
        assert_eq!(
            error.to_string(),
            MicError::new(MicProblem::NoDevice, "").message(cfg!(target_os = "macos"))
        );
    }

    /// Two bursts of speech separated by a pause longer than the silence limit must come out
    /// as two separate segments, with nothing left buffered afterwards.
    #[test]
    fn splits_on_silence() {
        let mut seg = Segmenter::new(16_000, 0.01);
        let mut audio = tone(16_000, 500, 0.3);
        audio.extend(vec![0.0; 16_000]);
        audio.extend(tone(16_000, 500, 0.3));
        audio.extend(vec![0.0; 16_000]);
        let out = seg.push(&audio);
        assert_eq!(out.len(), 2);
        assert!(seg.finish().is_none());
    }

    /// Pure silence and a click shorter than the minimum speech length are treated as noise,
    /// so no segment is emitted and nothing is flushed at the end.
    #[test]
    fn drops_noise_blips_and_silence() {
        let mut seg = Segmenter::new(16_000, 0.01);
        let mut audio = vec![0.0; 16_000];
        audio.extend(tone(16_000, 60, 0.3));
        audio.extend(vec![0.0; 16_000]);
        assert_eq!(seg.push(&audio), [] as [std::vec::Vec<f32>; 0]);
        assert!(seg.finish().is_none());
    }

    /// Speech that is still in progress when recording stops has no trailing pause, so it is
    /// not emitted by `push` but must be returned by `finish`.
    #[test]
    fn finish_flushes_trailing_speech() {
        let mut seg = Segmenter::new(16_000, 0.01);
        assert_eq!(
            seg.push(&tone(16_000, 800, 0.3)),
            [] as [std::vec::Vec<f32>; 0]
        );
        assert!(seg.finish().is_some());
    }
}

/// Unit tests for the ambient-noise calibration.
#[cfg(test)]
mod calibration_tests {
    use super::*;
    use crate::numeric::ToFloat;

    #[test]
    fn stopping_before_calibration_keeps_short_speech_and_its_partial_frame() {
        let mut recorder = AudioRecorder::new(0.01, false);
        recorder.samples.lock().unwrap().extend(tone(0.3, 4_000));
        let wav = recorder.finish_audio().unwrap().expect("250 ms of speech");
        let reader = hound::WavReader::new(Cursor::new(wav)).unwrap();
        assert_eq!(reader.duration(), 4_000);
        assert!(recorder.calibrated_threshold().is_none());
    }

    #[test]
    fn stopping_early_still_discards_silence_and_short_noise() {
        for samples in [vec![0.0; 8_000], tone(0.3, 960)] {
            let mut recorder = AudioRecorder::new(0.01, false);
            *recorder.samples.lock().unwrap() = samples;
            assert!(recorder.finish_audio().unwrap().is_none());
        }
    }

    #[test]
    fn pending_stop_does_not_join_and_delivers_final_audio_once() {
        let mut recorder = AudioRecorder::new(0.01, false);
        let (finish, wait) = mpsc::channel();
        let samples = Arc::clone(&recorder.samples);
        recorder.worker = Some(std::thread::spawn(move || {
            let _ = wait.recv();
            samples.lock().unwrap().extend(tone(0.3, 4_000));
        }));
        recorder.request_stop().unwrap();
        assert!(recorder.is_stopping());
        assert!(matches!(
            recorder.poll_stop().unwrap(),
            RecordingStop::Pending
        ));
        finish.send(()).unwrap();
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            match recorder.poll_stop().unwrap() {
                RecordingStop::Pending => {
                    assert!(Instant::now() < deadline, "mock capture did not exit");
                    std::thread::yield_now();
                }
                RecordingStop::Finished(wav) => {
                    assert!(wav.is_some());
                    break;
                }
            }
        }
        assert!(!recorder.is_stopping());
        assert!(recorder.worker.is_none());
        assert!(recorder.finish_audio().unwrap().is_none());
    }

    #[test]
    fn stopping_while_device_setup_is_pending_still_checks_the_startup_timeout() {
        let mut recorder = AudioRecorder::new(0.01, false);
        let (_ready_tx, ready) = mpsc::channel();
        let (_finish, wait) = mpsc::channel::<()>();
        recorder.ready = Some(ready);
        recorder.worker = Some(std::thread::spawn(move || {
            let _ = wait.recv();
        }));
        recorder.opening_since = Some(Instant::now());
        recorder.request_stop().unwrap();
        assert!(matches!(
            recorder.poll_stop().unwrap(),
            RecordingStop::Pending
        ));
        recorder.opening_since = Instant::now().checked_sub(Duration::from_secs(11));
        assert!(
            recorder
                .poll_stop()
                .unwrap_err()
                .to_string()
                .contains("timed out")
        );
        assert!(recorder.worker.is_none());
    }

    #[test]
    fn audio_buffers_request_twenty_ms_within_device_limits() {
        use cpal::{BufferSize, SupportedBufferSize as Supported};
        for (min, max, expected) in [(1, 4_096, 960), (1_024, 4_096, 1_024), (64, 256, 256)] {
            assert_eq!(
                capture_buffer(48_000, Supported::Range { min, max }),
                BufferSize::Fixed(expected)
            );
        }
        assert_eq!(
            capture_buffer(48_000, Supported::Unknown),
            BufferSize::Default
        );
        assert_eq!(
            capture_buffer(48_000, Supported::Range { min: 0, max: 0 }),
            BufferSize::Default
        );
    }

    /// A very quiet room keeps the configured minimum gate, while a noisy room raises the gate
    /// to just above the measured noise (twice the level of its quiet frames, about 0.1 to 0.2
    /// here).
    #[test]
    fn gate_scales_with_ambient_noise() {
        let quiet = vec![0.0005_f32; 16_000];
        assert_eq!(noise_threshold(&quiet, 16_000, 0.01, 2.0), 0.01);

        let noisy: Vec<f32> = (0..16_000)
            .map(|i| 0.1 * (i.to_f32() * 0.7).sin())
            .collect();
        let gate = noise_threshold(&noisy, 16_000, 0.01, 2.0);
        assert!(gate > 0.1 && gate < 0.2, "gate was {gate}");
    }

    fn tone(amplitude: f32, samples: usize) -> Vec<f32> {
        (0..samples)
            .map(|i| amplitude * (i.to_f32() * 0.07).sin())
            .collect()
    }

    fn hiss(samples: usize) -> Vec<f32> {
        (0..samples)
            .map(|i| 0.002 * (i.to_f32() * 1.3).sin())
            .collect()
    }

    /// Talking during most of the calibration second does not make the voice the "background":
    /// the gate stays near the room's noise, far below the voice.
    #[test]
    fn speaking_at_once_does_not_raise_the_gate_to_the_voice() {
        let mut second = hiss(3_200); // 0.2 s of room
        second.extend(tone(0.3, 12_800)); // 0.8 s of talking
        let gate = noise_threshold(&second, 16_000, 0.001, 2.0);
        assert!(gate < 0.02, "the gate was {gate}, the voice is about 0.2");
    }

    /// Words said during calibration are not thrown away: a sentence started at once comes out
    /// as a segment, after the pause that ends it.
    #[test]
    fn a_sentence_started_during_calibration_is_kept() {
        let mut recorder = AudioRecorder::new(0.001, false);
        let mut audio = hiss(4_800); // 0.3 s of room
        audio.extend(tone(0.3, 11_200)); // talking from 0.3 s, inside the calibration second ...
        audio.extend(tone(0.3, 8_000)); // ... and on after it
        audio.extend(hiss(32_000)); // then a long pause
        let segments: Vec<Vec<f32>> = audio
            .chunks(1_600)
            .flat_map(|c| recorder.process(c))
            .collect();
        assert_eq!(segments.len(), 1, "one sentence");
        let seconds = (segments[0].len()).to_f32() / 16_000.0;
        assert!(
            seconds > 1.0,
            "it starts in the calibration second: {seconds:.2} s"
        );
    }
}

/// Tests for turning any WAV file into the microphone format.
#[cfg(test)]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]
mod wav_tests {
    use super::*;
    use crate::numeric::ToFloat;

    /// Write a WAV file in memory: `seconds` of a 440 Hz tone at the given format.
    fn tone_wav(channels: u16, rate: u32, bits: u16, float: bool, seconds: f32) -> Vec<u8> {
        let spec = hound::WavSpec {
            channels,
            sample_rate: rate,
            bits_per_sample: bits,
            sample_format: if float {
                hound::SampleFormat::Float
            } else {
                hound::SampleFormat::Int
            },
        };
        let mut bytes = Vec::new();
        {
            let mut writer = hound::WavWriter::new(Cursor::new(&mut bytes), spec).unwrap();
            let frames = (rate.to_f32() * seconds) as u32;
            for i in 0..frames {
                let v = (i.to_f32() * 440.0 * std::f32::consts::TAU / rate.to_f32()).sin() * 0.5;
                for _ in 0..channels {
                    if float {
                        writer.write_sample(v).unwrap();
                    } else {
                        let max = 2f32.powi(i32::from(bits) - 1) - 1.0;
                        writer.write_sample((v * max) as i32).unwrap();
                    }
                }
            }
            writer.finalize().unwrap();
        }
        bytes
    }

    fn read_back(wav: &[u8]) -> (hound::WavSpec, Vec<i16>) {
        let reader = hound::WavReader::new(Cursor::new(wav)).unwrap();
        let spec = reader.spec();
        (
            spec,
            reader.into_samples::<i16>().map(Result::unwrap).collect(),
        )
    }

    #[test]
    fn captured_samples_are_encoded_as_whisper_ready_pcm_without_server_resampling() {
        let input = [-1.0, -0.25, 0.0, 0.25, 1.0];
        let wav = encode_wav(&input).unwrap();
        let (spec, samples) = read_back(&wav);
        assert_eq!(
            (spec.sample_rate, spec.bits_per_sample, spec.channels),
            (16_000, 16, 1)
        );
        assert_eq!(spec.sample_format, hound::SampleFormat::Int);
        assert_eq!(samples.len(), input.len());
        assert_eq!(samples[2], 0);
        assert!(samples[0] < samples[1] && samples[1] < 0);
        assert!(samples[4] > samples[3] && samples[3] > 0);
    }

    /// Whatever the input format, the result is 16 kHz mono 16-bit of the same duration.
    #[test]
    fn normalizes_any_wav_to_16k_mono() {
        for (channels, rate, bits, float) in [
            (1, 16_000, 16, false), // already right
            (2, 44_100, 16, false), // CD quality stereo
            (1, 48_000, 24, false), // studio mono
            (2, 8_000, 32, false),  // telephone-rate, wide samples
            (1, 22_050, 32, true),  // floating point
            (1, 16_000, 8, false),  // 8-bit
        ] {
            let out = normalize_wav(&tone_wav(channels, rate, bits, float, 1.0)).unwrap();
            let (spec, samples) = read_back(&out);
            assert_eq!(
                (spec.channels, spec.sample_rate, spec.bits_per_sample),
                (1, 16_000, 16),
                "{channels}ch {rate}Hz {bits}bit"
            );
            assert!(
                (samples.len() as i64 - 16_000).abs() <= 2,
                "{channels}ch {rate}Hz {bits}bit gave {} samples",
                samples.len()
            );
            assert!(
                samples.iter().any(|s| s.abs() > 8_000),
                "the tone survives ({channels}ch {rate}Hz {bits}bit)"
            );
        }
    }

    /// Stereo channels are averaged, so a tone in both channels keeps its level.
    #[test]
    fn stereo_is_downmixed_not_summed() {
        let out = normalize_wav(&tone_wav(2, 16_000, 16, false, 0.5)).unwrap();
        let (_, samples) = read_back(&out);
        let peak = samples.iter().map(|s| s.abs()).max().unwrap();
        assert!(
            (15_000..=17_500).contains(&peak),
            "a 0.5 amplitude tone peaks near 16384, got {peak}"
        );
    }

    /// Make a WAV the way a streaming speech server does: an extra metadata chunk, a `data` chunk
    /// of unknown length (`0xFFFFFFFF`) and an unknown overall length.
    fn streamed(standard: &[u8]) -> Vec<u8> {
        let mut out = standard[..36].to_vec(); // the header up to the `data` chunk
        out[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
        out.extend_from_slice(b"LIST");
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(b"INFO");
        out.extend_from_slice(b"data");
        out.extend_from_slice(&u32::MAX.to_le_bytes());
        out.extend_from_slice(&standard[44..]);
        out
    }

    /// Kokoro's real files look like this: a length of `0xFFFFFFFF` and an extra chunk. They
    /// are read in full instead of being rejected.
    #[test]
    fn reads_streamed_wav_with_unknown_length() {
        let standard = tone_wav(1, 24_000, 16, false, 1.0);
        let file = streamed(&standard);
        assert!(
            hound::WavReader::new(Cursor::new(file.as_slice())).is_err(),
            "the plain reader refuses it"
        );
        let out = normalize_wav(&file).unwrap();
        let (spec, samples) = read_back(&out);
        assert_eq!((spec.channels, spec.sample_rate), (1, 16_000));
        assert!(
            (samples.len() as i64 - 16_000).abs() <= 2,
            "all of the audio is kept, got {}",
            samples.len()
        );
        assert!(samples.iter().any(|s| s.abs() > 8_000));
    }

    /// A streamed file cut in the middle of a sample loses only that half sample.
    #[test]
    fn streamed_wav_cut_mid_sample() {
        let mut file = streamed(&tone_wav(1, 16_000, 16, false, 0.5));
        file.push(0x7f); // a stray odd byte at the end
        let out = normalize_wav(&file).unwrap();
        assert_eq!(read_back(&out).1.len(), 8_000);
    }

    /// Repair only applies to real WAV layouts: other bytes, and WAV files missing a part, are
    /// still rejected.
    #[test]
    fn repair_does_not_accept_junk() {
        assert!(repair_wav(b"").is_none());
        assert!(repair_wav(b"RIFF....WAVE").is_none(), "no chunks");
        let standard = tone_wav(1, 16_000, 16, false, 0.1);
        assert!(repair_wav(&standard[..36]).is_none(), "no data chunk");
        let mut no_fmt = b"RIFF\0\0\0\0WAVE".to_vec();
        no_fmt.extend_from_slice(b"data");
        no_fmt.extend_from_slice(&4u32.to_le_bytes());
        no_fmt.extend_from_slice(&[1, 2, 3, 4]);
        assert!(repair_wav(&no_fmt).is_none(), "data before any format");
        assert!(normalize_wav(b"RIFF....WAVEjunkjunkjunk").is_err());
    }

    /// Garbage, an empty file and a WAV with no audio are all rejected with a reason.
    #[test]
    fn rejects_bad_input() {
        assert!(
            normalize_wav(b"not a wav")
                .unwrap_err()
                .to_string()
                .contains("WAV")
        );
        assert!(normalize_wav(b"").is_err());
        let empty = tone_wav(1, 16_000, 16, false, 0.0);
        assert!(
            normalize_wav(&empty)
                .unwrap_err()
                .to_string()
                .contains("no audio")
        );
    }
}

#[cfg(test)]
mod resample_tests {
    use super::resample;
    use crate::numeric::ToFloat;

    /// The resampler this one replaced: plain linear interpolation, no filter. Kept to show
    /// what it did wrong.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    fn linear(input: &[f32], from: u32, to: u32) -> Vec<f32> {
        let ratio = f64::from(from) / f64::from(to);
        let out_len = (input.len().to_f64() / ratio) as usize;
        (0..out_len)
            .map(|i| {
                let pos = i.to_f64() * ratio;
                let idx = pos as usize;
                let frac = (pos - idx.to_f64()) as f32;
                let a = input[idx];
                let b = input.get(idx + 1).copied().unwrap_or(a);
                a + (b - a) * frac
            })
            .collect()
    }

    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    fn tone(hz: f32, rate: u32, seconds: f32) -> Vec<f32> {
        let n = (seconds * rate.to_f32()) as usize;
        (0..n)
            .map(|i| 0.5 * (2.0 * std::f32::consts::PI * hz * i.to_f32() / rate.to_f32()).sin())
            .collect()
    }

    /// Root mean square of the middle, away from the ends.
    fn rms(samples: &[f32]) -> f32 {
        let middle = &samples[samples.len() / 4..samples.len() * 3 / 4];
        (middle.iter().map(|s| s * s).sum::<f32>() / middle.len().to_f32()).sqrt()
    }

    /// The frequency of a tone, from how often it crosses zero.
    fn frequency(samples: &[f32], rate: u32) -> f32 {
        let middle = &samples[samples.len() / 4..samples.len() * 3 / 4];
        let crossings = middle
            .windows(2)
            .filter(|w| (w[0] < 0.0) != (w[1] < 0.0))
            .count();
        crossings.to_f32() / 2.0 / (middle.len().to_f32() / rate.to_f32())
    }

    #[test]
    fn lengths_and_the_trivial_cases() {
        assert_eq!(resample(&vec![0.0; 48_000], 48_000, 16_000).len(), 16_000);
        assert_eq!(resample(&vec![0.0; 44_100], 44_100, 16_000).len(), 16_000);
        assert_eq!(resample(&vec![0.0; 24_000], 24_000, 48_000).len(), 48_000);
        assert_eq!(resample(&[], 48_000, 16_000).len(), 0);
        let same = vec![0.1, 0.2, 0.3];
        assert_eq!(resample(&same, 16_000, 16_000), same);
        assert_eq!(
            resample(&[0.7; 3], 48_000, 16_000).len(),
            1,
            "a tiny input still gives a sample"
        );
    }

    #[test]
    fn a_constant_level_stays_constant_even_at_the_ends() {
        let out = resample(&vec![0.25; 9_600], 48_000, 16_000);
        assert!(
            out.iter().all(|s| (s - 0.25).abs() < 1e-4),
            "{:?}",
            &out[..4]
        );
    }

    /// Speech frequencies come through with their pitch and their loudness.
    #[test]
    fn a_tone_in_the_speech_band_keeps_its_pitch_and_level() {
        for from in [48_000, 44_100] {
            let input = tone(1_000.0, from, 0.5);
            let out = resample(&input, from, 16_000);
            let hz = frequency(&out, 16_000);
            assert!((hz - 1_000.0).abs() < 10.0, "{from}: {hz} Hz");
            let level = rms(&out) / rms(&input);
            assert!((level - 1.0).abs() < 0.02, "{from}: level {level}");
        }
    }

    /// The point of the filter: a 12 kHz tone cannot exist at 16 kHz (whose limit is 8 kHz).
    /// The old interpolation folded it back as a loud 4 kHz tone, right in the speech band; the
    /// filter removes it.
    #[test]
    fn what_is_above_the_new_limit_is_removed_not_folded_back() {
        let high = tone(12_000.0, 48_000, 0.5);
        let input_level = rms(&high);
        let old = rms(&linear(&high, 48_000, 16_000)) / input_level;
        assert!(old > 0.3, "the old way kept {old:.2} of it, as noise");
        let new = rms(&resample(&high, 48_000, 16_000)) / input_level;
        assert!(new < 0.02, "the filter kept {new:.3} of it");
    }

    /// Kokoro's 24 kHz up to a 48 kHz speaker: the voice is unchanged.
    #[test]
    fn going_up_keeps_the_sound() {
        let input = tone(440.0, 24_000, 0.5);
        let out = resample(&input, 24_000, 48_000);
        assert!((frequency(&out, 48_000) - 440.0).abs() < 5.0);
        let level = rms(&out) / rms(&input);
        assert!((level - 1.0).abs() < 0.02, "level {level}");
    }
}
