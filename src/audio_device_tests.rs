//! Exercise the real capture configuration/callback path without querying a host or device.

use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Failure {
    None,
    Config,
    Build,
    Play,
}

#[derive(Debug, PartialEq, Eq, Hash)]
struct Device {
    format: SampleFormat,
    failure: Failure,
}

impl std::fmt::Display for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("synthetic microphone")
    }
}

#[derive(Debug)]
struct Stream(Failure);

impl StreamTrait for Stream {
    fn play(&self) -> std::result::Result<(), cpal::Error> {
        if self.0 == Failure::Play {
            Err(cpal::Error::new(cpal::ErrorKind::DeviceBusy))
        } else {
            Ok(())
        }
    }
    fn pause(&self) -> std::result::Result<(), cpal::Error> {
        Ok(())
    }
    fn buffer_size(&self) -> std::result::Result<cpal::FrameCount, cpal::Error> {
        Ok(960)
    }
    fn now(&self) -> cpal::StreamInstant {
        cpal::StreamInstant::ZERO
    }
}

impl DeviceTrait for Device {
    type SupportedInputConfigs = std::iter::Empty<cpal::SupportedStreamConfigRange>;
    type SupportedOutputConfigs = std::iter::Empty<cpal::SupportedStreamConfigRange>;
    type Stream = Stream;

    fn description(&self) -> std::result::Result<cpal::DeviceDescription, cpal::Error> {
        Err(cpal::Error::new(cpal::ErrorKind::UnsupportedOperation))
    }
    fn id(&self) -> std::result::Result<cpal::DeviceId, cpal::Error> {
        Err(cpal::Error::new(cpal::ErrorKind::UnsupportedOperation))
    }
    fn supported_input_configs(
        &self,
    ) -> std::result::Result<Self::SupportedInputConfigs, cpal::Error> {
        Ok(std::iter::empty())
    }
    fn supported_output_configs(
        &self,
    ) -> std::result::Result<Self::SupportedOutputConfigs, cpal::Error> {
        Ok(std::iter::empty())
    }
    fn default_input_config(
        &self,
    ) -> std::result::Result<cpal::SupportedStreamConfig, cpal::Error> {
        if self.failure == Failure::Config {
            return Err(cpal::Error::new(cpal::ErrorKind::PermissionDenied));
        }
        Ok(cpal::SupportedStreamConfig::new(
            2,
            48_000,
            cpal::SupportedBufferSize::Range {
                min: 128,
                max: 2048,
            },
            self.format,
        ))
    }
    fn default_output_config(
        &self,
    ) -> std::result::Result<cpal::SupportedStreamConfig, cpal::Error> {
        Err(cpal::Error::new(cpal::ErrorKind::UnsupportedOperation))
    }

    fn build_input_stream<T, D, E>(
        &self,
        config: cpal::StreamConfig,
        mut data: D,
        mut error: E,
        timeout: Option<Duration>,
    ) -> std::result::Result<Self::Stream, cpal::Error>
    where
        T: SizedSample,
        D: FnMut(&[T], &cpal::InputCallbackInfo) + Send + 'static,
        E: FnMut(cpal::Error) + Send + 'static,
    {
        assert_eq!(
            T::FORMAT,
            self.format,
            "the dispatch must select the matching sample type"
        );
        assert_eq!(config.channels, 2);
        assert_eq!(config.sample_rate, 48_000);
        assert_eq!(config.buffer_size, cpal::BufferSize::Fixed(960));
        assert_eq!(timeout, None);
        if self.failure == Failure::Build {
            return Err(cpal::Error::new(cpal::ErrorKind::DeviceNotAvailable));
        }
        let timestamp = cpal::InputStreamTimestamp {
            callback: cpal::StreamInstant::ZERO,
            capture: cpal::StreamInstant::ZERO,
        };
        data(
            &[T::EQUILIBRIUM; 4],
            &cpal::InputCallbackInfo::new(timestamp),
        );
        error(cpal::Error::new(cpal::ErrorKind::DeviceNotAvailable));
        Ok(Stream(self.failure))
    }

    fn build_input_stream_raw<D, E>(
        &self,
        _: cpal::StreamConfig,
        _: SampleFormat,
        _: D,
        _: E,
        _: Option<Duration>,
    ) -> std::result::Result<Self::Stream, cpal::Error>
    where
        D: FnMut(&cpal::Data, &cpal::InputCallbackInfo) + Send + 'static,
        E: FnMut(cpal::Error) + Send + 'static,
    {
        panic!("typed stream construction must be used");
    }
    fn build_output_stream_raw<D, E>(
        &self,
        _: cpal::StreamConfig,
        _: SampleFormat,
        _: D,
        _: E,
        _: Option<Duration>,
    ) -> std::result::Result<Self::Stream, cpal::Error>
    where
        D: FnMut(&mut cpal::Data, &cpal::OutputCallbackInfo) + Send + 'static,
        E: FnMut(cpal::Error) + Send + 'static,
    {
        panic!("input capture must not open an output stream");
    }
}

#[test]
fn every_supported_capture_format_delivers_mono_audio_and_reports_callback_errors() {
    for format in [
        SampleFormat::I16,
        SampleFormat::U16,
        SampleFormat::I32,
        SampleFormat::F32,
        SampleFormat::F64,
    ] {
        let device = Device {
            format,
            failure: Failure::None,
        };
        let samples = Arc::new(Mutex::new(Vec::new()));
        let errors = Arc::new(Mutex::new(None));
        let (_stream, rate) = stream_for_device(&device, &samples, &errors).unwrap();
        assert_eq!(rate, 48_000);
        assert_eq!(*samples.lock().unwrap(), [0.0, 0.0]);
        assert_eq!(
            take_stream_error(&errors).unwrap().problem(),
            MicProblem::Disconnected
        );
    }
}

#[test]
fn stream_config_build_and_play_errors_keep_their_microphone_problem() {
    for (failure, problem) in [
        (Failure::Config, MicProblem::PermissionDenied),
        (Failure::Build, MicProblem::Disconnected),
        (Failure::Play, MicProblem::Busy),
    ] {
        let device = Device {
            format: SampleFormat::F64,
            failure,
        };
        let error = stream_for_device(&device, &Arc::default(), &Arc::default()).unwrap_err();
        assert_eq!(error.downcast_ref::<MicError>().unwrap().problem(), problem);
    }
    let unsupported = Device {
        format: SampleFormat::U8,
        failure: Failure::None,
    };
    let error = stream_for_device(&unsupported, &Arc::default(), &Arc::default()).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("unsupported microphone sample format")
    );
}

#[test]
fn opening_a_recording_discards_stale_drain_samples_without_discarding_capacity() {
    let mut recorder = AudioRecorder::new(0.01, false);
    recorder.drain_buffer.extend([0.2, 0.3, 0.4]);
    let capacity = recorder.drain_buffer.capacity();
    recorder.opened(Ok((48_000, None))).unwrap();
    assert_eq!(recorder.drain_buffer, [] as [f32; 0]);
    // Opening preallocates ten seconds at the device rate; never shrinks existing capacity.
    assert!(recorder.drain_buffer.capacity() >= capacity.max(ingress_capacity(48_000)));
}

// Sustained mono input through the real capture callback: fill the 10s cap, then overflow.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct OverflowDevice;

impl std::fmt::Display for OverflowDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("overflow microphone")
    }
}

#[derive(Debug)]
struct OkStream;
impl StreamTrait for OkStream {
    fn play(&self) -> std::result::Result<(), cpal::Error> {
        Ok(())
    }
    fn pause(&self) -> std::result::Result<(), cpal::Error> {
        Ok(())
    }
    fn buffer_size(&self) -> std::result::Result<cpal::FrameCount, cpal::Error> {
        Ok(320)
    }
    fn now(&self) -> cpal::StreamInstant {
        cpal::StreamInstant::ZERO
    }
}

impl DeviceTrait for OverflowDevice {
    type SupportedInputConfigs = std::iter::Empty<cpal::SupportedStreamConfigRange>;
    type SupportedOutputConfigs = std::iter::Empty<cpal::SupportedStreamConfigRange>;
    type Stream = OkStream;

    fn description(&self) -> std::result::Result<cpal::DeviceDescription, cpal::Error> {
        Err(cpal::Error::new(cpal::ErrorKind::UnsupportedOperation))
    }
    fn id(&self) -> std::result::Result<cpal::DeviceId, cpal::Error> {
        Err(cpal::Error::new(cpal::ErrorKind::UnsupportedOperation))
    }
    fn supported_input_configs(
        &self,
    ) -> std::result::Result<Self::SupportedInputConfigs, cpal::Error> {
        Ok(std::iter::empty())
    }
    fn supported_output_configs(
        &self,
    ) -> std::result::Result<Self::SupportedOutputConfigs, cpal::Error> {
        Ok(std::iter::empty())
    }
    fn default_input_config(
        &self,
    ) -> std::result::Result<cpal::SupportedStreamConfig, cpal::Error> {
        Ok(cpal::SupportedStreamConfig::new(
            1,
            16_000,
            cpal::SupportedBufferSize::Range { min: 64, max: 512 },
            SampleFormat::F32,
        ))
    }
    fn default_output_config(
        &self,
    ) -> std::result::Result<cpal::SupportedStreamConfig, cpal::Error> {
        Err(cpal::Error::new(cpal::ErrorKind::UnsupportedOperation))
    }

    fn build_input_stream<T, D, E>(
        &self,
        config: cpal::StreamConfig,
        mut data: D,
        _error: E,
        timeout: Option<Duration>,
    ) -> std::result::Result<Self::Stream, cpal::Error>
    where
        T: SizedSample,
        D: FnMut(&[T], &cpal::InputCallbackInfo) + Send + 'static,
        E: FnMut(cpal::Error) + Send + 'static,
    {
        assert_eq!(T::FORMAT, SampleFormat::F32);
        assert_eq!(config.channels, 1);
        assert_eq!(config.sample_rate, 16_000);
        assert_eq!(config.buffer_size, cpal::BufferSize::Fixed(320));
        assert_eq!(timeout, None);
        let timestamp = cpal::InputStreamTimestamp {
            callback: cpal::StreamInstant::ZERO,
            capture: cpal::StreamInstant::ZERO,
        };
        let info = cpal::InputCallbackInfo::new(timestamp);
        let capacity = ingress_capacity(16_000);
        // Fill the ten-second mono budget, then one extra frame that must be rejected.
        let full = vec![T::EQUILIBRIUM; capacity];
        data(&full, &info);
        data(&[T::EQUILIBRIUM], &info);
        Ok(OkStream)
    }

    fn build_input_stream_raw<D, E>(
        &self,
        _: cpal::StreamConfig,
        _: SampleFormat,
        _: D,
        _: E,
        _: Option<Duration>,
    ) -> std::result::Result<Self::Stream, cpal::Error>
    where
        D: FnMut(&cpal::Data, &cpal::InputCallbackInfo) + Send + 'static,
        E: FnMut(cpal::Error) + Send + 'static,
    {
        panic!("typed stream construction must be used");
    }
    fn build_output_stream_raw<D, E>(
        &self,
        _: cpal::StreamConfig,
        _: SampleFormat,
        _: D,
        _: E,
        _: Option<Duration>,
    ) -> std::result::Result<Self::Stream, cpal::Error>
    where
        D: FnMut(&mut cpal::Data, &cpal::OutputCallbackInfo) + Send + 'static,
        E: FnMut(cpal::Error) + Send + 'static,
    {
        panic!("input capture must not open an output stream");
    }
}

#[test]
fn stream_open_preallocates_ten_second_ingress_and_reports_overflow() {
    // Existing stereo fake device: open path preallocates ten seconds at 48 kHz.
    let samples = Arc::new(Mutex::new(Vec::new()));
    let errors = Arc::new(Mutex::new(None));
    let device = Device {
        format: SampleFormat::F32,
        failure: Failure::None,
    };
    let (_stream, rate) = stream_for_device(&device, &samples, &errors).unwrap();
    assert_eq!(rate, 48_000);
    let guard = samples.lock().unwrap();
    assert!(guard.capacity() >= ingress_capacity(48_000));
    // The synthetic callback still delivered its two mono frames; capacity stayed bounded.
    assert_eq!(guard.len(), 2);
    drop(guard);
    assert_eq!(
        take_stream_error(&errors).unwrap().problem(),
        MicProblem::Disconnected
    );

    let samples = Arc::new(Mutex::new(Vec::new()));
    let errors = Arc::new(Mutex::new(None));
    let (_stream, rate) = stream_for_device(&OverflowDevice, &samples, &errors).unwrap();
    assert_eq!(rate, 16_000);
    let guard = samples.lock().unwrap();
    assert_eq!(guard.len(), ingress_capacity(16_000));
    assert!(guard.capacity() >= ingress_capacity(16_000));
    // Overflow must not grow past the cap (the extra equilibrium frame was refused).
    drop(guard);
    let overflow = take_stream_error(&errors).unwrap();
    assert_eq!(overflow.problem(), MicProblem::Other);
    assert!(overflow.message(false).contains("capture buffer full"));
    assert!(overflow.message(false).chars().count() <= 75);
}

#[test]
fn zero_weight_resampling_returns_finite_silence_instead_of_dividing_by_zero() {
    let mut kernel = Resampler::new(48_000, 16_000);
    // Exercise the defensive arithmetic path with a deliberately zeroed kernel.
    kernel.table.fill(0.0);
    assert_eq!(kernel.process(&[0.25; 300]), vec![0.0; 100]);
}

#[test]
fn interfaces_share_device_free_recorder_construction_with_saved_audio_options() {
    let audio =
        AudioSettings::new(crate::audio_processing::Processing::Adaptive, 400, 2.5).unwrap();
    let min_threshold = 0.025;
    let input_device = Some("synthetic chosen microphone".to_string());
    for verbose in [false, true] {
        let recorder = AudioRecorder::new(min_threshold, verbose)
            .with_processing(audio)
            .with_device(input_device.clone());
        assert_eq!(recorder.processing, audio);
        assert_eq!(recorder.device, input_device);
        assert!((recorder.min_threshold - min_threshold).abs() < f32::EPSILON);
        assert_eq!(recorder.verbose, verbose);
        assert!(recorder.worker.is_none());
        assert!(recorder.calibrated_threshold().is_none());
    }
}

#[test]
fn stream_open_skips_preallocation_and_callback_writes_if_ingress_is_poisoned() {
    let samples = Arc::new(Mutex::new(vec![1.0_f32, 2.0]));
    let poisoned = Arc::clone(&samples);
    let _ = std::thread::spawn(move || {
        let _guard = poisoned.lock().unwrap();
        panic!("synthetic poisoned ingress");
    })
    .join();
    let errors = Arc::new(Mutex::new(None));
    let device = Device {
        format: SampleFormat::F32,
        failure: Failure::None,
    };
    let (_stream, rate) = stream_for_device(&device, &samples, &errors).unwrap();
    assert_eq!(rate, 48_000);
    let original = samples.lock().unwrap_err().into_inner();
    assert_eq!(*original, [1.0, 2.0]);
    assert!(
        take_stream_error(&errors).is_some(),
        "backend still reports its stream error"
    );
}
