//! Synthetic VN-52 regressions. None of these tests opens an audio device.

use super::*;
use crate::audio_processing::Processing;

fn settings(mode: Processing, silence_ms: usize) -> AudioSettings {
    AudioSettings::new(mode, silence_ms, 2.0).unwrap()
}

#[test]
fn speech_mixed_with_noise_and_dc_offset_is_kept_without_changing_the_waveform() {
    let mut input: Vec<_> = square(16_000, 0.003).into_iter().map(|s| s + 0.1).collect();
    input.extend((0..8_000).map(|i| {
        let speech = if i % 16 < 8 { 0.2 } else { -0.2 };
        let noise = if i % 2 == 0 { 0.003 } else { -0.003 };
        speech + noise + 0.1
    }));
    input.extend(square(16_000, 0.003).into_iter().map(|s| s + 0.1));
    let mut seg = Segmenter::configured(16_000, 0.01, 0.001, settings(Processing::Adaptive, 600));
    let out = seg.push(&input);
    assert_eq!(out.len(), 1);
    assert_eq!(out[0], input[12_800..33_600]);
    assert!(seg.finish().is_none());
}

fn square(samples: usize, amplitude: f32) -> Vec<f32> {
    (0..samples)
        .map(|i| if i % 2 == 0 { amplitude } else { -amplitude })
        .collect()
}

/// The original copying frame feeder, retained as a legacy-equivalence reference.
fn copying_push(segmenter: &mut Segmenter, samples: &[f32]) -> Vec<Vec<f32>> {
    segmenter.partial.extend_from_slice(samples);
    let mut out = Vec::new();
    let frames = segmenter.partial.len() / segmenter.frame_len;
    let data = std::mem::take(&mut segmenter.partial);
    for frame in data.chunks_exact(segmenter.frame_len).take(frames) {
        if segmenter.frame(frame) {
            out.extend(segmenter.take_segment());
        }
    }
    segmenter.partial = data[frames * segmenter.frame_len..].to_vec();
    out
}

#[test]
fn legacy_matches_original_feeder_across_rates_and_arbitrary_chunking() {
    for rate in [16_000, 44_100, 48_000] {
        let n = rate as usize;
        let mut input = vec![0.0; n / 3];
        input.extend(square(n / 2, 0.3));
        input.extend(vec![0.0; n]);
        input.extend(square(n / 3 + 17, 0.2));
        for chunk in [1, 137, n / 50, n / 10, input.len()] {
            let mut original = Segmenter::new(rate, 0.01);
            let mut current = Segmenter::new(rate, 0.01);
            let mut expected = Vec::new();
            let mut actual = Vec::new();
            for part in input.chunks(chunk) {
                expected.extend(copying_push(&mut original, part));
                actual.extend(current.push(part));
                assert!(current.partial.len() < current.frame_len);
            }
            expected.extend(original.finish());
            actual.extend(current.finish());
            assert_eq!(actual, expected, "rate={rate}, chunk={chunk}");
        }
    }
}

#[test]
fn adaptive_segmentation_is_independent_of_callback_chunking() {
    let mut input = square(16_000, 0.003);
    input.extend(square(8_000, 0.2));
    input.extend(square(20_000, 0.004));
    input.extend(square(8_113, 0.2));
    let collect = |chunk| {
        let mut seg =
            Segmenter::configured(16_000, 0.01, 0.001, settings(Processing::Adaptive, 600));
        let mut out: Vec<_> = input.chunks(chunk).flat_map(|p| seg.push(p)).collect();
        out.extend(seg.finish());
        out
    };
    let expected = collect(input.len());
    assert_eq!(expected.len(), 2);
    for chunk in [1, 97, 319, 320, 1001] {
        assert_eq!(collect(chunk), expected, "chunk={chunk}");
    }
}

#[test]
fn hysteresis_preserves_a_quiet_ending_but_does_not_start_on_noise() {
    let options = settings(Processing::Adaptive, 600);
    let mut adaptive = Segmenter::configured(16_000, 0.02, 0.01, options);
    assert_eq!(
        adaptive.push(&square(8_000, 0.016)),
        [] as [std::vec::Vec<f32>; 0]
    );
    assert!(!adaptive.in_speech);
    // A fresh gate avoids changing the threshold in the idle/noise setup above.
    let mut adaptive = Segmenter::configured(16_000, 0.02, 0.01, options);
    assert_eq!(
        adaptive.push(&square(8_000, 0.1)),
        [] as [std::vec::Vec<f32>; 0]
    );
    assert_eq!(
        adaptive.push(&square(16_000, 0.016)),
        [] as [std::vec::Vec<f32>; 0]
    );
    assert!(adaptive.in_speech);
    assert_eq!(adaptive.finish().unwrap().len(), 24_000);
    let mut legacy = Segmenter::new(16_000, 0.02);
    legacy.push(&square(8_000, 0.1));
    assert_eq!(legacy.push(&square(16_000, 0.016)).len(), 1);
}

#[test]
fn configured_silence_changes_only_the_end_pause() {
    for (silence_ms, silence_samples) in [(100, 1600), (400, 6400), (2000, 32_000)] {
        let mut seg =
            Segmenter::configured(16_000, 0.01, 0.01, settings(Processing::Legacy, silence_ms));
        assert_eq!(seg.push(&square(8_000, 0.3)), [] as [std::vec::Vec<f32>; 0]);
        assert_eq!(
            seg.push(&vec![0.0; silence_samples - 1]),
            [] as [std::vec::Vec<f32>; 0]
        );
        let out = seg.push(&[0.0]);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].len(), 8_000 + silence_samples);
    }
}

#[test]
fn adaptive_keeps_preroll_drops_clicks_and_enforces_the_maximum_segment() {
    let options = settings(Processing::Adaptive, 600);
    let mut seg = Segmenter::configured(16_000, 0.01, 0.01, options);
    seg.push(&vec![0.0; 16_000]);
    seg.push(&square(8_000, 0.3));
    assert_eq!(seg.finish().unwrap().len(), 3_200 + 8_000);
    let mut seg = Segmenter::configured(16_000, 0.01, 0.01, options);
    seg.push(&square(960, 0.3));
    assert_eq!(seg.push(&vec![0.0; 16_000]), [] as [std::vec::Vec<f32>; 0]);
    assert!(seg.finish().is_none());
    let mut seg = Segmenter::configured(16_000, 0.01, 0.01, options);
    let out = seg.push(&square(16_000 * 21, 0.3));
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].len(), 16_000 * 20);
    assert_eq!(seg.finish().unwrap().len(), 16_000);
}

#[test]
fn calibration_honors_the_configured_margin_and_preserves_dc_rejection() {
    let ambient = square(16_000, 0.02);
    let offset: Vec<_> = ambient.iter().map(|s| s + 0.3).collect();
    let normal = noise_threshold(&ambient, 16_000, 0.001, 3.0);
    assert!((normal - 0.06).abs() < 1e-6);
    assert!((noise_threshold(&offset, 16_000, 0.001, 3.0) - normal).abs() < 1e-6);
    assert!((noise_threshold(&[], 16_000, 0.01, 2.0) - 0.01).abs() < f32::EPSILON);
}

#[test]
fn recorder_publishes_updated_gate_and_resets_it_when_reopened() {
    let options = settings(Processing::Adaptive, 400);
    let mut recorder = AudioRecorder::new(0.001, false).with_processing(options);
    recorder.process(&square(16_000, 0.01));
    let initial = recorder.calibrated_threshold().unwrap();
    recorder.process(&square(48_000, 0.001));
    assert!(recorder.calibrated_threshold().unwrap() < initial);
    recorder.opened(Ok((48_000, None))).unwrap();
    assert!(recorder.calibrated_threshold().is_none());
    assert!(recorder.segmenter.is_none());
    recorder.skip_remaining = 0;
    recorder.process(&square(48_000, 0.02));
    assert!(recorder.calibrated_threshold().unwrap() > initial);
    assert_eq!(recorder.processing, options);
}

#[test]
fn capture_buffers_alternate_allocations_and_processing_does_not_hold_the_lock() {
    let mut recorder = AudioRecorder::new(0.01, false);
    *recorder.samples.lock().unwrap() = Vec::with_capacity(1000);
    recorder.drain_buffer = Vec::with_capacity(1000);
    let a = recorder.samples.lock().unwrap().as_ptr();
    let b = recorder.drain_buffer.as_ptr();
    for i in 0..4 {
        recorder.samples.lock().unwrap().extend(square(320, 0.1));
        let mut drained = recorder.drain().unwrap();
        assert_eq!(drained.as_ptr(), if i % 2 == 0 { a } else { b });
        assert!(recorder.samples.try_lock().is_ok());
        recorder.process(&drained);
        drained.clear();
        recorder.drain_buffer = drained;
    }
}

#[test]
fn partial_frame_storage_is_reused_and_startup_skip_spans_callbacks() {
    let mut seg = Segmenter::new(16_000, 0.01);
    let ptr = seg.partial.as_ptr();
    for _ in 0..100 {
        seg.push(&square(137, 0.3));
        assert_eq!(seg.partial.as_ptr(), ptr);
    }
    let mut recorder = AudioRecorder::new(0.01, false);
    recorder.skip_remaining = 5;
    recorder.samples.lock().unwrap().extend([1.0, 2.0, 3.0]);
    assert_eq!(recorder.drain().unwrap(), [] as [f32; 0]);
    recorder
        .samples
        .lock()
        .unwrap()
        .extend([4.0, 5.0, 6.0, 7.0]);
    assert_eq!(recorder.drain().unwrap(), [6.0, 7.0]);
}

#[test]
fn sample_conversions_handle_unsigned_float64_stereo_and_invalid_samples() {
    let mut mono = Vec::new();
    downmix(&[0_u16, 32_768, 65_535], 1, &mut mono);
    assert!((mono[0] + 1.0).abs() < f32::EPSILON);
    assert!(mono[1].abs() < f32::EPSILON);
    assert!(mono[2] > 0.99 && mono[2] <= 1.0);
    mono.clear();
    downmix(
        &[
            0.5_f64,
            0.5,
            -0.25,
            0.25,
            f64::NAN,
            f64::INFINITY,
            2.0,
            -2.0,
        ],
        2,
        &mut mono,
    );
    assert_eq!(mono, [0.5, 0.0, 0.0, 0.0]);
    mono.clear();
    downmix(&[i16::MIN, i16::MAX, 0, 0], 2, &mut mono);
    assert!(mono[0].abs() < 0.001);
    assert!(mono[1].abs() < f32::EPSILON);
    mono.clear();
    downmix(&[0.25_f32, -0.25, 0.5], 2, &mut mono);
    assert_eq!(
        mono,
        [0.0],
        "an incomplete interleaved frame is not a mono frame"
    );
}

#[test]
fn cached_resampling_matches_fresh_kernels_and_resets_on_rate_changes() {
    for from in [16_000, 44_100, 48_000] {
        let mut recorder = AudioRecorder::new(0.01, false);
        recorder.sample_rate = from;
        let source = square(from as usize / 10, 0.25);
        let expected = encode_wav(&resample(&source, from, TARGET_RATE)).unwrap();
        assert_eq!(recorder.encode_segment(&source).unwrap(), expected);
        let table = recorder.resampler.as_ref().unwrap().table.as_ptr();
        assert_eq!(recorder.encode_segment(&source).unwrap(), expected);
        assert_eq!(recorder.resampler.as_ref().unwrap().table.as_ptr(), table);
        // Same device rate keeps the cached kernel across recordings.
        recorder.opened(Ok((from, None))).unwrap();
        assert_eq!(recorder.resampler.as_ref().unwrap().table.as_ptr(), table);
        assert_eq!(recorder.encode_segment(&source).unwrap(), expected);
        assert_eq!(recorder.resampler.as_ref().unwrap().table.as_ptr(), table);
        // A different rate invalidates the kernel.
        recorder.opened(Ok((24_000, None))).unwrap();
        assert!(recorder.resampler.is_none());
        let wav = recorder.encode_segment(&vec![0.2; 2400]).unwrap();
        let reader = hound::WavReader::new(Cursor::new(wav)).unwrap();
        assert_eq!(reader.duration(), 1600);
        assert_eq!(
            (reader.spec().sample_rate, reader.spec().channels),
            (16_000, 1)
        );
    }
}

#[test]
fn ingress_capacity_is_ten_seconds_mono_at_the_device_rate() {
    assert_eq!(ingress_capacity(16_000), 160_000);
    assert_eq!(ingress_capacity(48_000), 480_000);
    assert_eq!(ingress_capacity(0), 1);
}

#[test]
fn append_downmix_caps_ingress_without_silent_drops() {
    let capacity = 8;
    let mut buf = Vec::with_capacity(capacity);
    // Two stereo frames -> two mono samples.
    assert!(append_downmix(
        &[0.5_f32, -0.5, 0.25, -0.25],
        2,
        &mut buf,
        capacity
    ));
    assert_eq!(buf, [0.0, 0.0]);
    // Six more mono samples fill the cap exactly.
    assert!(append_downmix(&[0.5_f32; 6], 1, &mut buf, capacity));
    assert_eq!(buf.len(), capacity);
    assert_eq!(buf.capacity(), capacity);
    // One more frame would exceed the cap: refuse the whole callback and leave the buffer intact.
    let before = buf.clone();
    assert!(!append_downmix(&[0.9_f32, 0.9], 1, &mut buf, capacity));
    assert_eq!(buf, before);
    assert_eq!(buf.capacity(), capacity);
}

#[test]
fn append_downmix_reserves_when_ingress_was_not_preallocated() {
    // Capture may skip prepare_ingress_buffer if the samples lock fails; still stay under cap.
    let capacity = 64;
    let mut buf = Vec::new();
    assert_eq!(buf.capacity(), 0);
    assert!(append_downmix(&[0.25_f32; 16], 1, &mut buf, capacity));
    assert_eq!(buf.len(), 16);
    assert!(buf.capacity() >= 16);
    assert!(append_downmix(&[0.5_f32; 32], 1, &mut buf, capacity));
    assert_eq!(buf.len(), 48);
    assert!(buf.capacity() >= 48);
    assert!(buf.capacity() <= capacity.max(48));
}

#[test]
fn encode_segment_discards_stale_kernel_when_sample_rate_diverges() {
    let mut recorder = AudioRecorder::new(0.01, false);
    recorder.sample_rate = 48_000;
    let first = square(4_800, 0.2);
    let wav48 = recorder.encode_segment(&first).unwrap();
    assert!(recorder.resampler.is_some());
    assert_eq!(recorder.resampler.as_ref().unwrap().from, 48_000);
    // Rate changed without opened(): encode must drop the stale kernel, not reuse 48 kHz taps.
    recorder.sample_rate = 16_000;
    let source = square(1_600, 0.2);
    let expected = encode_wav(&resample(&source, 16_000, TARGET_RATE)).unwrap();
    assert_eq!(recorder.encode_segment(&source).unwrap(), expected);
    assert_eq!(recorder.resampler.as_ref().unwrap().from, 16_000);
    assert_ne!(wav48.len(), 0);
}

#[test]
fn poisoned_stream_error_mutex_is_skipped_not_panicked() {
    fn poison_slot() -> Mutex<Option<MicError>> {
        let slot = Arc::new(Mutex::new(None::<MicError>));
        let cloned = Arc::clone(&slot);
        let _ = std::thread::spawn(move || {
            let _guard = cloned.lock().unwrap();
            panic!("poison");
        })
        .join();
        Arc::try_unwrap(slot).expect("poisoned mutex")
    }

    let overflow = poison_slot();
    assert!(overflow.is_poisoned());
    record_ingress_overflow(&overflow);
    assert!(overflow.lock().is_err(), "overflow must not clear poison");

    let stream = poison_slot();
    assert!(stream.is_poisoned());
    record_stream_error(
        &stream,
        &cpal::Error::new(cpal::ErrorKind::DeviceNotAvailable),
    );
    assert!(
        stream.lock().is_err(),
        "stream recorder must not clear poison"
    );
}

#[test]
fn delayed_polling_overflow_fails_visibly_and_finish_surfaces_it() {
    let mut recorder = AudioRecorder::new(0.01, false);
    recorder.worker = Some(std::thread::spawn(|| {}));
    recorder.sample_rate = 16_000;
    let capacity = ingress_capacity(16_000);
    prepare_ingress_buffer(&mut recorder.drain_buffer, 16_000);
    {
        let mut samples = recorder.samples.lock().unwrap();
        prepare_ingress_buffer(&mut samples, 16_000);
        assert!(samples.capacity() >= capacity);
        // Fill exactly to the cap via the same path the capture callback uses.
        assert!(append_downmix(
            &vec![0.1_f32; capacity],
            1,
            &mut samples,
            capacity
        ));
        assert_eq!(samples.len(), capacity);
        assert!(!append_downmix(&[0.2_f32], 1, &mut samples, capacity));
        assert_eq!(samples.len(), capacity);
        record_ingress_overflow(&recorder.stream_error);
    }
    let error = recorder.poll_segments().unwrap_err();
    let mic = error.downcast_ref::<MicError>().expect("typed overflow");
    assert_eq!(mic.problem(), MicProblem::Other);
    assert!(mic.message(false).contains("capture buffer full"));
    assert!(mic.message(false).chars().count() <= 75);

    // A later overflow still fails on stop/finish rather than returning partial audio quietly.
    recorder.worker = Some(std::thread::spawn(|| {}));
    record_ingress_overflow(&recorder.stream_error);
    let error = recorder.finish_audio().unwrap_err();
    assert!(
        error
            .downcast_ref::<MicError>()
            .unwrap()
            .message(false)
            .contains("10s")
    );
}

#[test]
fn sustained_synthetic_input_drains_within_ingress_budget() {
    let rate = 16_000_u32;
    let capacity = ingress_capacity(rate);
    let mut recorder = AudioRecorder::new(0.01, false);
    recorder.worker = Some(std::thread::spawn(|| {}));
    recorder.sample_rate = rate;
    recorder.skip_remaining = 0;
    prepare_ingress_buffer(&mut recorder.drain_buffer, rate);

    // Fifteen seconds of 100 ms callbacks: quiet room, speech, pause, speech… drained every
    // 200 ms so ingress stays well under the ten-second cap and still yields utterances.
    let chunk = rate as usize / 10;
    let mut produced = 0usize;
    for i in 0..150 {
        // 0–1.0s quiet calibration, then 0.5s speech / 1.0s pause cycles.
        let amp = if i < 10 {
            0.002
        } else if (i - 10) % 15 < 5 {
            0.25
        } else {
            0.002
        };
        {
            let mut samples = recorder.samples.lock().unwrap();
            if samples.capacity() < capacity {
                prepare_ingress_buffer(&mut samples, rate);
            }
            assert!(
                append_downmix(&square(chunk, amp), 1, &mut samples, capacity),
                "callback {i} overflowed with only {} pending",
                samples.len()
            );
            assert!(samples.len() <= capacity);
        }
        if i % 2 == 1 {
            let wavs = recorder.poll_segments().unwrap();
            produced += wavs.len();
        }
    }
    let trailing = recorder.finish_audio().unwrap();
    assert!(
        produced > 0 || trailing.is_some(),
        "speech must still segment"
    );
    assert!(recorder.samples.lock().unwrap().len() <= capacity);
}

#[test]
fn adaptive_early_stop_keeps_the_final_partial_frame_in_pcm16() {
    let mut recorder =
        AudioRecorder::new(0.01, false).with_processing(settings(Processing::Adaptive, 400));
    recorder.samples.lock().unwrap().extend(square(4_113, 0.3));
    let wav = recorder.finish_audio().unwrap().unwrap();
    let reader = hound::WavReader::new(Cursor::new(wav)).unwrap();
    assert_eq!(reader.duration(), 4_113);
    assert_eq!(reader.spec().bits_per_sample, 16);
    assert!(recorder.finish_audio().unwrap().is_none());
}

#[test]
#[ignore = "synthetic timing benchmark; run explicitly with --ignored --nocapture"]
fn benchmark_audio_processing() {
    use std::hint::black_box;
    for rate in [44_100_u32, 48_000] {
        let source = square(rate as usize, 0.25);
        let cached = Resampler::new(rate, TARGET_RATE);
        let fresh_start = Instant::now();
        for _ in 0..8 {
            black_box(resample(black_box(&source), rate, TARGET_RATE));
        }
        let fresh = fresh_start.elapsed();
        let cached_start = Instant::now();
        for _ in 0..8 {
            black_box(cached.process(black_box(&source)));
        }
        let cached_elapsed = cached_start.elapsed();
        println!("{rate}Hz, 8 x 1s resampling: fresh={fresh:?}, cached={cached_elapsed:?}");

        // Same-rate reopen retention: encode path should reuse one kernel (before/after evidence).
        let mut recorder = AudioRecorder::new(0.01, false);
        recorder.sample_rate = rate;
        let retain_start = Instant::now();
        for _ in 0..8 {
            black_box(recorder.encode_segment(black_box(&source)).unwrap());
            recorder.opened(Ok((rate, None))).unwrap();
        }
        println!(
            "{rate}Hz, 8 x encode+same-rate reopen (retained kernel): {:?}",
            retain_start.elapsed()
        );

        // Bounded ingress fill/drain under delayed polling pressure.
        let capacity = ingress_capacity(rate);
        let chunk = rate as usize / 50;
        let mut buf = Vec::with_capacity(capacity);
        let ingress_start = Instant::now();
        for _ in 0..500 {
            if buf.len() + chunk > capacity {
                buf.clear();
            }
            assert!(append_downmix(
                black_box(&square(chunk, 0.2)),
                1,
                &mut buf,
                capacity
            ));
            if buf.len() >= capacity / 2 {
                buf.clear();
            }
        }
        println!(
            "{rate}Hz, 500 x ~20ms capped ingress append/clear (cap={capacity}): {:?}",
            ingress_start.elapsed()
        );

        for (mode, copying) in [
            (Processing::Legacy, true),
            (Processing::Legacy, false),
            (Processing::Adaptive, false),
        ] {
            let mut input = vec![0.0; rate as usize];
            input.extend_from_slice(&source);
            let started = Instant::now();
            for _ in 0..50 {
                let mut seg = Segmenter::configured(rate, 0.01, 0.001, settings(mode, 600));
                for chunk in input.chunks(rate as usize / 20) {
                    if copying {
                        black_box(copying_push(&mut seg, black_box(chunk)));
                    } else {
                        black_box(seg.push(black_box(chunk)));
                    }
                }
                black_box(seg.finish());
            }
            println!(
                "{rate}Hz, {mode:?}, copying={copying}, 50 x 2s segmentation: {:?}",
                started.elapsed()
            );
        }
    }
}
