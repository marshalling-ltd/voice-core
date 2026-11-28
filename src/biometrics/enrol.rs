//! Enrolment: takes the admin's face and voice and a PIN, and saves them (see [`super::store`]).
//! The app offers it as a command and names that command in [`crate::app`].
//!
//! It downloads the lock's models first, showing each licence and waiting for a yes, like the
//! models screen. Then three pictures, three spoken samples and the PIN. The samples of each kind
//! must agree with each other, so a blurred picture or someone else talking is caught now rather
//! than leaving a lock that nobody can open.

use super::camera::{self, Source};
use super::face::{self, FaceModels};
use super::lock::{FACE_THRESHOLD, VOICE_THRESHOLD};
use super::store::{Enrolled, Enrolment};
use super::voice::SpeakerModel;
use super::{Embedding, pin};
use crate::audio::AudioRecorder;
use crate::catalogue::{Catalogue, Model};
use crate::numeric::ToFloat;
use anyhow::{Context, Result, bail};
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Samples of each kind.
const SAMPLES: usize = 3;
/// Tries per sample before giving up.
const TRIES: usize = 3;
/// Spoken samples for the voice.
const VOICE_SAMPLES: usize = 5;
/// Speech per voice sample, at least.
const VOICE_SECONDS: f32 = 1.2;
/// What to say for each voice sample: short questions, the way the app is talked to. Enrolling
/// from them fits the check better than long sentences do: on synthetic voices the weakest
/// genuine question rose from 0.64 to 0.69 and the closest other voice fell from 0.61 to 0.55.
const SENTENCES: [&str; VOICE_SAMPLES] = [
    "What is on my list for today?",
    "Open the project and run the tests.",
    "Show me what changed since yesterday.",
    "How do I list the files in a folder?",
    "Read me the last answer again, please.",
];

/// A download size people can read: the lock's models run from 233 kB to 39 MB.
fn size(bytes: u64) -> String {
    let b = bytes.to_f64();
    if b >= 1e9 {
        format!("{:.1} GB", b / 1e9)
    } else if b >= 1e6 {
        format!("{:.0} MB", b / 1e6)
    } else {
        format!("{:.0} kB", b / 1e3)
    }
}

/// The lock's models that are not downloaded yet.
#[must_use]
pub fn missing_models(models_dir: &Path) -> Vec<&'static Model> {
    Catalogue::builtin()
        .models()
        .iter()
        .filter(|m| m.role.runs_in_the_program())
        .filter(|m| !models_dir.join(m.file_name()).is_file())
        .collect()
}

/// What to keep from the samples of one kind: their average, if every sample is close enough to
/// it. A sample that is not is a bad picture, a noisy recording or another person.
///
/// # Errors
///
/// Returns a message saying which sample did not fit.
pub fn combine(model: &str, samples: &[Embedding], threshold: f32) -> Result<Enrolled, String> {
    let mean = Embedding::mean(samples).map_err(|e| e.to_string())?;
    for (n, sample) in samples.iter().enumerate() {
        let score = sample.similarity(&mean);
        if score < threshold {
            return Err(format!(
                "sample {} does not look like the others ({score:.2}); try again, alone, in steady light and quiet",
                n + 1
            ));
        }
    }
    Ok(Enrolled {
        model: model.to_string(),
        embedding: mean,
        samples: samples.len(),
        profiles: Vec::new(),
    })
}

fn ask(question: &str) -> Result<String> {
    print!("{question}");
    io::stdout().flush()?;
    let mut line = String::new();
    io::stdin().lock().read_line(&mut line)?;
    Ok(line.trim().to_string())
}

fn yes(question: &str) -> Result<bool> {
    Ok(matches!(
        ask(question)?.to_lowercase().as_str(),
        "y" | "yes"
    ))
}

/// Read a line without showing it, for the PIN.
fn hidden(prompt: &str) -> Result<String> {
    use crossterm::event::{Event, KeyCode, KeyEventKind, read};
    print!("{prompt}");
    io::stdout().flush()?;
    crossterm::terminal::enable_raw_mode()?;
    let mut text = String::new();
    let result = loop {
        match read() {
            Ok(Event::Key(key)) if key.kind == KeyEventKind::Press => match key.code {
                KeyCode::Enter => break Ok(()),
                KeyCode::Backspace => {
                    text.pop();
                }
                KeyCode::Esc => break Err(anyhow::anyhow!("cancelled")),
                KeyCode::Char('c')
                    if key
                        .modifiers
                        .contains(crossterm::event::KeyModifiers::CONTROL) =>
                {
                    break Err(anyhow::anyhow!("cancelled"));
                }
                KeyCode::Char(c) => text.push(c),
                _ => {}
            },
            Ok(_) => {}
            Err(e) => break Err(e.into()),
        }
    };
    crossterm::terminal::disable_raw_mode()?;
    println!();
    result.map(|()| text)
}

/// Download the lock's missing models, asking first.
async fn download_models(models_dir: &Path) -> Result<()> {
    let missing = missing_models(models_dir);
    if missing.is_empty() {
        return Ok(());
    }
    println!(
        "The lock needs {} model(s), which run on this machine:\n",
        missing.len()
    );
    for m in &missing {
        println!("  {}  ({})", m.name, size(m.size_bytes));
        println!(
            "    licence: {}{}",
            m.licence,
            m.licence_url
                .as_deref()
                .map_or_else(String::new, |u| format!("  {u}"))
        );
    }
    if !yes("\nAccept these licences and download? [y/N] ")? {
        bail!("nothing was downloaded, so the lock cannot be set up");
    }
    // The key for your own servers is not for the host the models come from.
    let client = crate::http::plain_client();
    for m in missing {
        print!("  downloading {}... ", m.name);
        io::stdout().flush()?;
        let mut report = |_p: crate::download::Progress| {};
        crate::download::fetch(
            &client,
            m,
            models_dir,
            &crate::download::Options::default(),
            &mut report,
        )
        .await
        .map_err(|e| anyhow::anyhow!("{}: {e}", m.name))?;
        println!("done");
    }
    Ok(())
}

fn enrol_face(models: &FaceModels, source: &Source) -> Result<Enrolled> {
    println!("\nFace: three pictures. Sit in front of the camera, alone, in good light.");
    println!("Tip: Make sure you're well-lit and looking directly at the camera.");
    let mut samples = Vec::new();
    while samples.len() < SAMPLES {
        let mut tries = 0;
        loop {
            ask(&format!(
                "  Picture {} of {SAMPLES}: look at the camera and press Enter ",
                samples.len() + 1
            ))?;
            let embedding = camera::capture(source)
                .map_err(|e| e.to_string())
                .and_then(|image| {
                    save_frame_if_asked(&image);
                    let faces = models.detect(&image).map_err(|e| e.to_string())?;
                    let one = match face::only(&faces) {
                        Ok(one) => one.clone(),
                        Err(face::FaceError::NoFace) => return Err(models.why_no_face(&image)),
                        Err(e) => return Err(e.to_string()),
                    };
                    face::check_live(&image, &one).map_err(|e| e.to_string())?;
                    models.embed(&image, &one).map_err(|e| e.to_string())
                });
            match embedding {
                Ok(e) => {
                    samples.push(e);
                    println!(
                        "    got it - picture {} captured successfully",
                        samples.len()
                    );
                    break;
                }
                Err(why) if tries + 1 < TRIES => {
                    tries += 1;
                    println!("    {why}");
                    println!("    Try again - make sure you're clearly visible and well-lit");
                }
                Err(why) => bail!("no picture of your face: {why}"),
            }
        }
    }
    let model = model_id(crate::catalogue::Role::FaceRecognition);
    combine(&model, &samples, FACE_THRESHOLD).map_err(|e| anyhow::anyhow!(e))
}

/// Set to a file path, enrolment saves each picture it takes there (overwriting), so you can see
/// what the camera sees when no face is found. It is your face: the file is readable by you only,
/// and nothing is saved unless you set this.
/// The variable is the app's prefix and `LOCK_SAVE_FRAME`.
#[must_use]
pub fn save_frame_variable() -> String {
    crate::app::variable("LOCK_SAVE_FRAME")
}

/// `image` as a binary PPM, which any image viewer opens.
fn ppm(image: &face::Image) -> Vec<u8> {
    let mut out = format!("P6\n{} {}\n255\n", image.width, image.height).into_bytes();
    out.extend_from_slice(&image.rgb);
    out
}

fn save_frame_if_asked(image: &face::Image) {
    let Ok(path) = std::env::var(save_frame_variable()) else {
        return;
    };
    let path = PathBuf::from(path);
    match crate::storage::write_private_bytes(&path, &ppm(image)) {
        Ok(()) => println!("    saved what the camera saw to {}", path.display()),
        Err(e) => println!("    could not save the picture to {}: {e}", path.display()),
    }
}

/// Longest wait for the recorder to measure the room's noise before listening.
const CALIBRATION_LIMIT: Duration = Duration::from_secs(5);

/// Record until Enter, and return the speech as samples (16 kHz, -1..1). The recorder first
/// measures the room's noise, to tell speech from silence; speaking during that would set the
/// gate too high and cut parts of the sample, so it says when to stay quiet and when to speak,
/// as the app does.
fn record(recorder: &mut AudioRecorder) -> Result<Vec<f32>> {
    recorder.start_recording()?;
    print!("    \u{25d0} calibrating, stay quiet\u{2026}");
    io::stdout().flush()?;
    let mut wavs = Vec::new();
    let started = std::time::Instant::now();
    while recorder.calibrated_threshold().is_none() {
        if started.elapsed() > CALIBRATION_LIMIT {
            let _ = recorder.stop_recording();
            println!();
            bail!(
                "the microphone did not settle within {} s; is it muted?",
                CALIBRATION_LIMIT.as_secs()
            );
        }
        wavs.extend(recorder.poll_segments()?);
        std::thread::sleep(Duration::from_millis(50));
    }
    println!("\r    \u{25cf} listening: say it now, then press Enter      ");
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = io::stdin().lock().read_line(&mut String::new());
        let _ = tx.send(());
    });
    while rx.try_recv().is_err() {
        wavs.extend(recorder.poll_segments()?);
        std::thread::sleep(Duration::from_millis(100));
    }
    wavs.extend(recorder.stop_recording()?);
    let mut samples = Vec::new();
    for wav in wavs {
        let (s, rate) = crate::playback::decode_wav(&wav)?;
        if rate != 16_000 {
            bail!("the recording is {rate} Hz, not 16 kHz");
        }
        samples.extend(s);
    }
    Ok(samples)
}

fn enrol_voice(model: &SpeakerModel, recorder: &mut AudioRecorder) -> Result<Enrolled> {
    println!("\nVoice: five short questions. Say them as you normally talk to the app.");
    println!("Tip: Speak clearly and at a normal pace - don't rush or whisper.");
    let mut samples = Vec::new();
    for (i, sentence) in SENTENCES.iter().enumerate() {
        let mut tries = 0;
        loop {
            ask(&format!(
                "  Sample {} of {VOICE_SAMPLES}: \"{sentence}\"\n    press Enter to start ",
                i + 1
            ))?;
            let speech = record(recorder)?;
            let seconds = speech.len().to_f32() / 16_000.0;
            let result = if seconds < VOICE_SECONDS {
                Err(format!(
                    "only {seconds:.1} s of speech was heard; say the whole question"
                ))
            } else {
                model.embed(&speech).map_err(|e| e.to_string())
            };
            match result {
                Ok(e) => {
                    samples.push(e);
                    println!(
                        "    got it - sample {} captured successfully",
                        samples.len()
                    );
                    break;
                }
                Err(why) if tries + 1 < TRIES => {
                    tries += 1;
                    println!("    {why}");
                    println!(
                        "    Try again - make sure you're speaking clearly into the microphone"
                    );
                }
                Err(why) => bail!("no sample of your voice: {why}"),
            }
        }
    }
    let id = model_id(crate::catalogue::Role::SpeakerRecognition);
    combine(&id, &samples, VOICE_THRESHOLD).map_err(|e| anyhow::anyhow!(e))
}

fn enrol_pin() -> Result<String> {
    println!("\nPIN: the way in when the camera or the microphone cannot help.");
    loop {
        let first = hidden(&format!(
            "  New PIN ({} to {} digits): ",
            pin::MIN_DIGITS,
            pin::MAX_DIGITS
        ))?;
        if let Err(e) = pin::hash(&first) {
            println!("    {e}");
            continue;
        }
        if hidden("  Again: ")? != first {
            println!("    the two do not match");
            continue;
        }
        return pin::hash(&first).map_err(|e| anyhow::anyhow!(e));
    }
}

fn model_id(role: crate::catalogue::Role) -> String {
    Catalogue::builtin()
        .models()
        .iter()
        .find(|m| m.role == role)
        .map_or_else(String::new, |m| m.id.clone())
}

fn model_path(models_dir: &Path, role: crate::catalogue::Role) -> Result<PathBuf> {
    let model = Catalogue::builtin()
        .models()
        .iter()
        .find(|m| m.role == role)
        .context("the lock's model is not in the catalogue")?;
    Ok(models_dir.join(model.file_name()))
}

/// Run the whole enrolment and save it.
///
/// # Errors
///
/// Returns an error if a step fails or is cancelled; nothing is saved then.
pub async fn run(
    models_dir: &Path,
    camera_device: Option<String>,
    input_device: Option<String>,
    min_threshold: f32,
) -> Result<()> {
    use crate::catalogue::Role;
    let path =
        Enrolment::path().context("cannot work out where to save the enrolment (no HOME)")?;
    println!("Admin lock: enrol your face, your voice and a PIN.");
    println!(
        "They stay on this machine, in {} (readable by you only).\n",
        path.display()
    );
    download_models(models_dir).await?;

    let faces = FaceModels::load(
        &model_path(models_dir, Role::FaceDetection)?,
        &model_path(models_dir, Role::FaceRecognition)?,
    )?;
    let face = enrol_face(&faces, &Source::Camera(camera_device))?;

    let speaker = SpeakerModel::load(&model_path(models_dir, Role::SpeakerRecognition)?)?;
    let mut recorder = AudioRecorder::new(min_threshold, false).with_device(input_device);
    let voice = enrol_voice(&speaker, &mut recorder)?;

    let pin_hash = enrol_pin()?;
    let enrolment = Enrolment {
        face: Some(face),
        voice: Some(voice),
        pin_hash: Some(pin_hash),
        ..Enrolment::default()
    };
    enrolment.save_to(&path)?;
    println!("\nSaved. Lock a profile with `require_admin = true` in its [profiles.NAME] table.");
    Ok(())
}

/// Delete the enrolment.
///
/// # Errors
///
/// Returns an error if the file is there but cannot be deleted.
pub fn forget() -> Result<()> {
    let path = Enrolment::path().context("cannot work out where the enrolment is (no HOME)")?;
    if Enrolment::forget_at(&path)? {
        println!(
            "Deleted {}. Locked profiles stay closed until you enrol again.",
            path.display()
        );
    } else {
        println!("Nothing was enrolled ({} does not exist).", path.display());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn samples_that_agree_are_kept_as_their_average() {
        let samples = [
            Embedding::new(vec![1.0, 0.1]).unwrap(),
            Embedding::new(vec![1.0, -0.1]).unwrap(),
            Embedding::new(vec![1.0, 0.0]).unwrap(),
        ];
        let kept = combine("sface-2021dec", &samples, 0.9).unwrap();
        assert_eq!((kept.model.as_str(), kept.samples), ("sface-2021dec", 3));
        assert!(
            kept.embedding
                .similarity(&Embedding::new(vec![1.0, 0.0]).unwrap())
                > 0.999
        );
    }

    #[test]
    fn a_sample_that_does_not_fit_is_named() {
        let samples = [
            Embedding::new(vec![1.0, 0.0]).unwrap(),
            Embedding::new(vec![1.0, 0.05]).unwrap(),
            Embedding::new(vec![0.0, 1.0]).unwrap(), // someone else
        ];
        let error = combine("x", &samples, 0.75).unwrap_err();
        assert!(error.contains("sample 3"), "{error}");
    }

    #[test]
    fn every_lock_model_is_missing_from_an_empty_folder_and_none_from_a_full_one() {
        let dir = std::env::temp_dir().join(format!("voice-core-enrol-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let missing = missing_models(&dir);
        assert_eq!(missing.len(), 3);
        assert!(missing.iter().all(|m| m.role.runs_in_the_program()));
        std::fs::create_dir_all(&dir).unwrap();
        for m in missing {
            std::fs::write(dir.join(m.file_name()), b"x").unwrap();
        }
        assert_eq!(missing_models(&dir).len(), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sizes_read_naturally() {
        assert_eq!(size(232_589), "233 kB");
        assert_eq!(size(38_696_353), "39 MB");
        assert_eq!(size(2_500_000_000), "2.5 GB");
    }

    #[test]
    fn a_saved_frame_is_a_ppm_any_viewer_opens() {
        let image = face::Image {
            width: 2,
            height: 1,
            rgb: vec![1, 2, 3, 4, 5, 6],
        };
        assert_eq!(
            ppm(&image),
            b"P6\n2 1\n255\n\x01\x02\x03\x04\x05\x06".to_vec()
        );
    }
}
