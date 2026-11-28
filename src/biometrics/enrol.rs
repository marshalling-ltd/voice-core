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

/// What enrolment asks of the person at the terminal, so each step can be tested without one.
trait Prompt {
    /// Ask and read a line, trimmed.
    fn ask(&mut self, question: &str) -> Result<String>;
    /// Ask and read a line without showing it, for the PIN.
    fn hidden(&mut self, prompt: &str) -> Result<String>;
}

/// The real terminal.
struct Terminal;

impl Prompt for Terminal {
    fn ask(&mut self, question: &str) -> Result<String> {
        print!("{question}");
        io::stdout().flush()?;
        read_answer(&mut io::stdin().lock())
    }
    fn hidden(&mut self, prompt: &str) -> Result<String> {
        hidden(prompt)
    }
}

/// One answer line from `input`, trimmed. A closed input is an error, not an empty answer, so
/// enrolment stops instead of looping when nobody is there to type.
fn read_answer(input: &mut impl BufRead) -> Result<String> {
    let mut line = String::new();
    if input.read_line(&mut line)? == 0 {
        bail!("the input was closed");
    }
    Ok(line.trim().to_string())
}

/// Whether an answer means yes.
fn is_yes(answer: &str) -> bool {
    matches!(answer.to_lowercase().as_str(), "y" | "yes")
}

fn yes(prompt: &mut impl Prompt, question: &str) -> Result<bool> {
    Ok(is_yes(&prompt.ask(question)?))
}

/// Where a hidden line stands after a key.
#[derive(Debug, PartialEq, Eq)]
enum Typed {
    More,
    Done,
    Cancelled,
}

/// Apply one key to a hidden line: type, erase, finish or cancel.
fn type_key(text: &mut String, key: &crossterm::event::KeyEvent) -> Typed {
    use crossterm::event::{KeyCode, KeyEventKind, KeyModifiers};
    if key.kind != KeyEventKind::Press {
        return Typed::More;
    }
    match key.code {
        KeyCode::Enter => Typed::Done,
        KeyCode::Backspace => {
            text.pop();
            Typed::More
        }
        KeyCode::Esc => Typed::Cancelled,
        KeyCode::Char('c') if key.modifiers.contains(KeyModifiers::CONTROL) => Typed::Cancelled,
        KeyCode::Char(c) => {
            text.push(c);
            Typed::More
        }
        _ => Typed::More,
    }
}

/// Read a line without showing it, for the PIN.
fn hidden(prompt: &str) -> Result<String> {
    print!("{prompt}");
    io::stdout().flush()?;
    crossterm::terminal::enable_raw_mode()?;
    let result = read_hidden(crossterm::event::read);
    crossterm::terminal::disable_raw_mode()?;
    println!();
    result
}

/// Type the events from `next` into a hidden line until Enter; Escape or Ctrl-C cancel.
fn read_hidden(mut next: impl FnMut() -> io::Result<crossterm::event::Event>) -> Result<String> {
    use crossterm::event::Event;
    let mut text = String::new();
    loop {
        if let Event::Key(key) = next()? {
            match type_key(&mut text, &key) {
                Typed::More => {}
                Typed::Done => return Ok(text),
                Typed::Cancelled => bail!("cancelled"),
            }
        }
    }
}

/// Download the lock's missing models, asking first.
async fn download_models(models_dir: &Path, prompt: &mut (impl Prompt + Send)) -> Result<()> {
    let missing = missing_models(models_dir);
    if missing.is_empty() {
        return Ok(());
    }
    accept_licences(&missing, prompt)?;
    fetch_models(&missing, models_dir).await
}

/// Show the models' sizes and licences and ask to accept them; no is an error.
fn accept_licences(missing: &[&Model], prompt: &mut impl Prompt) -> Result<()> {
    println!(
        "The lock needs {} model(s), which run on this machine:\n",
        missing.len()
    );
    for m in missing {
        println!("  {}  ({})", m.name, size(m.size_bytes));
        println!(
            "    licence: {}{}",
            m.licence,
            m.licence_url
                .as_deref()
                .map_or_else(String::new, |u| format!("  {u}"))
        );
    }
    if !yes(prompt, "\nAccept these licences and download? [y/N] ")? {
        bail!("nothing was downloaded, so the lock cannot be set up");
    }
    Ok(())
}

/// Download `missing` into `models_dir`. Needs the network, so it is not unit tested.
async fn fetch_models(missing: &[&Model], models_dir: &Path) -> Result<()> {
    // The key for your own servers is not for the host the models come from.
    let client = crate::http::plain_client();
    for &m in missing {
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

/// How one kind of sample is named while collecting it.
struct Wording {
    /// One sample: "picture".
    noun: &'static str,
    /// Said after a bad try.
    tip: &'static str,
    /// Starts the error when every try failed.
    failure: &'static str,
}

/// Take `count` samples, each with up to [`TRIES`] tries. `take(n)` makes one try at sample `n`
/// (from 1): an outer error stops at once (the terminal or a device failed), an inner one is a
/// bad try, which is said and tried again.
fn collect(
    count: usize,
    wording: &Wording,
    mut take: impl FnMut(usize) -> Result<Result<Embedding, String>>,
) -> Result<Vec<Embedding>> {
    let mut samples = Vec::new();
    while samples.len() < count {
        let mut tries = 0;
        loop {
            match take(samples.len() + 1)? {
                Ok(e) => {
                    samples.push(e);
                    println!(
                        "    got it - {} {} captured successfully",
                        wording.noun,
                        samples.len()
                    );
                    break;
                }
                Err(why) if tries + 1 < TRIES => {
                    tries += 1;
                    println!("    {why}");
                    println!("    {}", wording.tip);
                }
                Err(why) => bail!("{}: {why}", wording.failure),
            }
        }
    }
    Ok(samples)
}

/// Take the face's pictures, asking before each; `shoot` takes one, and its error is a bad try.
fn enrol_face(
    prompt: &mut impl Prompt,
    mut shoot: impl FnMut() -> Result<Embedding, String>,
) -> Result<Enrolled> {
    println!("\nFace: three pictures. Sit in front of the camera, alone, in good light.");
    println!("Tip: Make sure you're well-lit and looking directly at the camera.");
    let wording = Wording {
        noun: "picture",
        tip: "Try again - make sure you're clearly visible and well-lit",
        failure: "no picture of your face",
    };
    let samples = collect(SAMPLES, &wording, |n| {
        prompt.ask(&format!(
            "  Picture {n} of {SAMPLES}: look at the camera and press Enter "
        ))?;
        Ok(shoot())
    })?;
    let model = model_id(crate::catalogue::Role::FaceRecognition);
    combine(&model, &samples, FACE_THRESHOLD).map_err(|e| anyhow::anyhow!(e))
}

/// One picture from the camera, as the embedding of the one live face in it. Needs a camera and
/// the face models, so it is not unit tested.
fn face_sample(models: &FaceModels, source: &Source) -> Result<Embedding, String> {
    let image = camera::capture(source).map_err(|e| e.to_string())?;
    save_frame_if_asked(&image);
    let faces = models.detect(&image).map_err(|e| e.to_string())?;
    let one = match face::only(&faces) {
        Ok(one) => one.clone(),
        Err(face::FaceError::NoFace) => return Err(models.why_no_face(&image)),
        Err(e) => return Err(e.to_string()),
    };
    face::check_live(&image, &one).map_err(|e| e.to_string())?;
    models.embed(&image, &one).map_err(|e| e.to_string())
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
    if let Some(path) = frame_path(std::env::var_os(save_frame_variable())) {
        save_frame(image, &path);
    }
}

/// Where to save pictures, from the setting's value: nowhere when it is unset or empty.
fn frame_path(setting: Option<std::ffi::OsString>) -> Option<PathBuf> {
    setting.filter(|s| !s.is_empty()).map(PathBuf::from)
}

fn save_frame(image: &face::Image, path: &Path) {
    match crate::storage::write_private_bytes(path, &ppm(image)) {
        Ok(()) => println!("    saved what the camera saw to {}", path.display()),
        Err(e) => println!("    could not save the picture to {}: {e}", path.display()),
    }
}

/// What recording a sample needs from the microphone, so it can be tested without one.
trait Mic {
    fn start(&mut self) -> Result<()>;
    fn calibrated(&self) -> bool;
    fn poll(&mut self) -> Result<Vec<Vec<u8>>>;
    fn stop(&mut self) -> Result<Option<Vec<u8>>>;
}

impl Mic for AudioRecorder {
    fn start(&mut self) -> Result<()> {
        self.start_recording()
    }
    fn calibrated(&self) -> bool {
        self.calibrated_threshold().is_some()
    }
    fn poll(&mut self) -> Result<Vec<Vec<u8>>> {
        self.poll_segments()
    }
    fn stop(&mut self) -> Result<Option<Vec<u8>>> {
        self.stop_recording()
    }
}

/// How long recording waits for calibration, and how often it looks at the microphone.
struct Pace {
    calibration_limit: Duration,
    calibrating: Duration,
    listening: Duration,
}

const PACE: Pace = Pace {
    calibration_limit: Duration::from_secs(5),
    calibrating: Duration::from_millis(50),
    listening: Duration::from_millis(100),
};

/// Record until Enter, and return the speech as samples (16 kHz, -1..1).
fn record(recorder: &mut AudioRecorder) -> Result<Vec<f32>> {
    capture(recorder, &PACE, enter_watch(|| io::stdin().lock()))
}

/// Whether Enter has been pressed on the input `open` gives. The input is opened and read on its
/// own thread from the first question on, so a key pressed before then does not count and asking
/// never blocks. A closed input counts as Enter, so recording still ends.
fn enter_watch<R: BufRead>(open: impl FnOnce() -> R + Send + 'static) -> impl FnMut() -> bool {
    let mut open = Some(open);
    let mut pressed = None;
    move || {
        let rx = pressed.get_or_insert_with(|| {
            let open = open.take().expect("opened only once");
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                let _ = open().read_line(&mut String::new());
                let _ = tx.send(());
            });
            rx
        });
        rx.try_recv().is_ok()
    }
}

/// Record until `finished`, which is asked only once listening has begun. The microphone first
/// measures the room's noise, to tell speech from silence; speaking during that would set the
/// gate too high and cut parts of the sample, so it says when to stay quiet and when to speak,
/// as the app does.
fn capture(
    mic: &mut impl Mic,
    pace: &Pace,
    mut finished: impl FnMut() -> bool,
) -> Result<Vec<f32>> {
    mic.start()?;
    print!("    \u{25d0} calibrating, stay quiet\u{2026}");
    io::stdout().flush()?;
    let mut wavs = Vec::new();
    let started = std::time::Instant::now();
    while !mic.calibrated() {
        if started.elapsed() > pace.calibration_limit {
            let _ = mic.stop();
            println!();
            bail!(
                "the microphone did not settle within {} s; is it muted?",
                pace.calibration_limit.as_secs()
            );
        }
        wavs.extend(mic.poll()?);
        std::thread::sleep(pace.calibrating);
    }
    println!("\r    \u{25cf} listening: say it now, then press Enter      ");
    while !finished() {
        wavs.extend(mic.poll()?);
        std::thread::sleep(pace.listening);
    }
    wavs.extend(mic.stop()?);
    join_wavs(&wavs)
}

/// The recorder's segments as one run of samples; they must all be 16 kHz.
fn join_wavs(wavs: &[Vec<u8>]) -> Result<Vec<f32>> {
    let mut samples = Vec::new();
    for wav in wavs {
        let (s, rate) = crate::playback::decode_wav(wav)?;
        if rate != 16_000 {
            bail!("the recording is {rate} Hz, not 16 kHz");
        }
        samples.extend(s);
    }
    Ok(samples)
}

/// Whether `samples` at 16 kHz hold enough speech for a voice sample.
fn heard_enough(samples: usize) -> Result<(), String> {
    let seconds = samples.to_f32() / 16_000.0;
    if seconds < VOICE_SECONDS {
        Err(format!(
            "only {seconds:.1} s of speech was heard; say the whole question"
        ))
    } else {
        Ok(())
    }
}

/// Record the voice's samples, asking before each. `record` takes one (its error stops
/// enrolment: the microphone failed) and `embed` turns enough speech into a sample.
fn enrol_voice(
    prompt: &mut impl Prompt,
    mut record: impl FnMut() -> Result<Vec<f32>>,
    embed: impl Fn(&[f32]) -> Result<Embedding, String>,
) -> Result<Enrolled> {
    println!("\nVoice: five short questions. Say them as you normally talk to the app.");
    println!("Tip: Speak clearly and at a normal pace - don't rush or whisper.");
    let wording = Wording {
        noun: "sample",
        tip: "Try again - make sure you're speaking clearly into the microphone",
        failure: "no sample of your voice",
    };
    let samples = collect(VOICE_SAMPLES, &wording, |n| {
        let sentence = SENTENCES[n - 1];
        prompt.ask(&format!(
            "  Sample {n} of {VOICE_SAMPLES}: \"{sentence}\"\n    press Enter to start "
        ))?;
        let speech = record()?;
        Ok(heard_enough(speech.len()).and_then(|()| embed(&speech)))
    })?;
    let id = model_id(crate::catalogue::Role::SpeakerRecognition);
    combine(&id, &samples, VOICE_THRESHOLD).map_err(|e| anyhow::anyhow!(e))
}

fn enrol_pin(prompt: &mut impl Prompt) -> Result<String> {
    println!("\nPIN: the way in when the camera or the microphone cannot help.");
    loop {
        let first = prompt.hidden(&format!(
            "  New PIN ({} to {} digits): ",
            pin::MIN_DIGITS,
            pin::MAX_DIGITS
        ))?;
        if let Err(e) = pin::hash(&first) {
            println!("    {e}");
            continue;
        }
        let again = prompt.hidden("  Again: ")?;
        match confirmed_pin(&first, &again) {
            Ok(hash) => return Ok(hash),
            Err(why) => println!("    {why}"),
        }
    }
}

/// The hash of a PIN typed twice, or why it cannot be kept.
fn confirmed_pin(first: &str, again: &str) -> Result<String, String> {
    if again != first {
        return Err("the two do not match".to_string());
    }
    pin::hash(first).map_err(|e| e.to_string())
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
    let mut terminal = Terminal;
    download_models(models_dir, &mut terminal).await?;
    let source = Source::Camera(camera_device);
    enrol_and_save(
        &mut terminal,
        &path,
        |p| {
            let faces = FaceModels::load(
                &model_path(models_dir, Role::FaceDetection)?,
                &model_path(models_dir, Role::FaceRecognition)?,
            )?;
            enrol_face(p, || face_sample(&faces, &source))
        },
        |p| {
            let speaker = SpeakerModel::load(&model_path(models_dir, Role::SpeakerRecognition)?)?;
            let mut recorder = AudioRecorder::new(min_threshold, false).with_device(input_device);
            enrol_voice(
                p,
                || record(&mut recorder),
                |speech| speaker.embed(speech).map_err(|e| e.to_string()),
            )
        },
    )
}

/// Enrol the face, then the voice, then the PIN, and save them to `path`. Nothing is saved
/// unless every step succeeds, and a step is not started once one before it failed.
fn enrol_and_save<P: Prompt>(
    prompt: &mut P,
    path: &Path,
    face: impl FnOnce(&mut P) -> Result<Enrolled>,
    voice: impl FnOnce(&mut P) -> Result<Enrolled>,
) -> Result<()> {
    let face = face(prompt)?;
    let voice = voice(prompt)?;
    let pin_hash = enrol_pin(prompt)?;
    let enrolment = Enrolment {
        face: Some(face),
        voice: Some(voice),
        pin_hash: Some(pin_hash),
        ..Enrolment::default()
    };
    enrolment.save_to(path)?;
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
    println!("{}", forget_at(&path)?);
    Ok(())
}

/// Delete the enrolment at `path` and say what happened.
fn forget_at(path: &Path) -> Result<String> {
    Ok(if Enrolment::forget_at(path)? {
        format!(
            "Deleted {}. Locked profiles stay closed until you enrol again.",
            path.display()
        )
    } else {
        format!("Nothing was enrolled ({} does not exist).", path.display())
    })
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

    #[test]
    fn sizes_round_up_into_the_next_unit_only_at_its_boundary() {
        assert_eq!(size(0), "0 kB");
        assert_eq!(size(999_999), "1000 kB");
        assert_eq!(size(1_000_000), "1 MB");
        assert_eq!(size(1_000_000_000), "1.0 GB");
    }

    #[test]
    fn no_samples_cannot_be_combined() {
        assert!(combine("x", &[], 0.5).is_err());
    }

    #[test]
    fn samples_of_different_lengths_cannot_be_combined() {
        let samples = [
            Embedding::new(vec![1.0, 0.0]).unwrap(),
            Embedding::new(vec![1.0, 0.0, 0.0]).unwrap(),
        ];
        assert!(combine("x", &samples, 0.5).is_err());
    }

    mod keys {
        use super::super::{Typed, type_key};
        use crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers};

        fn press(code: KeyCode) -> KeyEvent {
            KeyEvent::new(code, KeyModifiers::NONE)
        }

        fn typed(keys: &[KeyEvent]) -> (String, Typed) {
            let mut text = String::new();
            let mut last = Typed::More;
            for key in keys {
                last = type_key(&mut text, key);
                if last != Typed::More {
                    break;
                }
            }
            (text, last)
        }

        #[test]
        fn digits_are_typed_and_enter_finishes() {
            let keys = [
                press(KeyCode::Char('1')),
                press(KeyCode::Char('2')),
                press(KeyCode::Enter),
                press(KeyCode::Char('3')),
            ];
            assert_eq!(typed(&keys), ("12".to_string(), Typed::Done));
        }

        #[test]
        fn backspace_erases_the_last_digit_and_does_nothing_on_an_empty_line() {
            let keys = [
                press(KeyCode::Backspace),
                press(KeyCode::Char('1')),
                press(KeyCode::Char('2')),
                press(KeyCode::Backspace),
                press(KeyCode::Enter),
            ];
            assert_eq!(typed(&keys), ("1".to_string(), Typed::Done));
        }

        #[test]
        fn escape_and_control_c_cancel_but_a_plain_c_is_typed() {
            assert_eq!(typed(&[press(KeyCode::Esc)]).1, Typed::Cancelled);
            let ctrl_c = KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL);
            assert_eq!(typed(&[ctrl_c]).1, Typed::Cancelled);
            let plain = [press(KeyCode::Char('c')), press(KeyCode::Enter)];
            assert_eq!(typed(&plain), ("c".to_string(), Typed::Done));
        }

        #[test]
        fn releases_and_other_keys_change_nothing() {
            let release = KeyEvent::new_with_kind(
                KeyCode::Char('9'),
                KeyModifiers::NONE,
                KeyEventKind::Release,
            );
            let release_enter =
                KeyEvent::new_with_kind(KeyCode::Enter, KeyModifiers::NONE, KeyEventKind::Release);
            let keys = [
                release,
                release_enter,
                press(KeyCode::Left),
                press(KeyCode::F(1)),
            ];
            assert_eq!(typed(&keys), (String::new(), Typed::More));
        }
    }

    const WORDING: Wording = Wording {
        noun: "sample",
        tip: "try again",
        failure: "no sample",
    };

    fn unit(x: f32) -> Embedding {
        Embedding::new(vec![1.0, x]).unwrap()
    }

    #[test]
    fn every_sample_is_collected_in_order_when_each_first_try_works() {
        let mut asked = Vec::new();
        let samples = collect(3, &WORDING, |n| {
            asked.push(n);
            Ok(Ok(unit(n.to_f32())))
        })
        .unwrap();
        assert_eq!(asked, [1, 2, 3]);
        assert_eq!(samples.len(), 3);
        assert!(samples[2].similarity(&unit(3.0)) > 0.999);
    }

    #[test]
    fn a_bad_try_is_tried_again_for_the_same_sample() {
        let mut asked = Vec::new();
        let samples = collect(2, &WORDING, |n| {
            asked.push(n);
            Ok(if asked.len() == 2 {
                Err("blurred".to_string())
            } else {
                Ok(unit(0.0))
            })
        })
        .unwrap();
        assert_eq!(asked, [1, 2, 2]);
        assert_eq!(samples.len(), 2);
    }

    #[test]
    fn a_sample_gives_up_after_its_tries_and_says_the_last_reason() {
        let mut tries = 0;
        let error = collect(3, &WORDING, |_| {
            tries += 1;
            Ok(Err(format!("bad try {tries}")))
        })
        .unwrap_err()
        .to_string();
        assert_eq!(tries, TRIES);
        assert_eq!(error, format!("no sample: bad try {TRIES}"));
    }

    #[test]
    fn tries_are_counted_per_sample_not_overall() {
        // Two bad tries on every sample stays within the limit.
        let mut calls = 0;
        let samples = collect(3, &WORDING, |_| {
            calls += 1;
            Ok(if calls % TRIES == 0 {
                Ok(unit(0.0))
            } else {
                Err("noise".to_string())
            })
        })
        .unwrap();
        assert_eq!((samples.len(), calls), (3, 3 * TRIES));
    }

    #[test]
    fn a_device_failure_stops_without_trying_again() {
        let mut calls = 0;
        let error = collect(3, &WORDING, |_| {
            calls += 1;
            anyhow::bail!("camera unplugged")
        })
        .unwrap_err();
        assert_eq!(calls, 1);
        assert_eq!(error.to_string(), "camera unplugged");
    }

    #[test]
    fn no_samples_asked_means_nothing_is_taken() {
        let samples = collect(0, &WORDING, |_| panic!("nothing should be taken")).unwrap();
        assert_eq!(samples.len(), 0);
    }

    #[test]
    fn a_voice_sample_needs_enough_speech() {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "a few seconds of samples"
        )]
        let enough = (VOICE_SECONDS * 16_000.0).ceil() as usize;
        assert!(heard_enough(enough).is_ok());
        let error = heard_enough(8_000).unwrap_err();
        assert!(error.contains("only 0.5 s"), "{error}");
        assert!(heard_enough(0).is_err());
    }

    fn wav(samples: &[i16], rate: u32) -> Vec<u8> {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut cursor = std::io::Cursor::new(Vec::new());
        let mut writer = hound::WavWriter::new(&mut cursor, spec).unwrap();
        for &s in samples {
            writer.write_sample(s).unwrap();
        }
        writer.finalize().unwrap();
        cursor.into_inner()
    }

    #[test]
    fn recorded_segments_are_joined_in_order() {
        let joined = join_wavs(&[wav(&[0, 16_384], 16_000), wav(&[-16_384], 16_000)]).unwrap();
        assert_eq!(joined.len(), 3);
        assert!(joined[0].abs() < 1e-6);
        assert!(joined[1] > 0.4 && joined[2] < -0.4, "{joined:?}");
        assert_eq!(join_wavs(&[]).unwrap().len(), 0);
    }

    #[test]
    fn a_segment_at_another_rate_or_not_a_wav_is_refused() {
        let error = join_wavs(&[wav(&[0], 16_000), wav(&[0], 8_000)]).unwrap_err();
        assert!(error.to_string().contains("8000 Hz"), "{error}");
        assert!(join_wavs(&[b"not a wav".to_vec()]).is_err());
    }

    #[test]
    fn a_pin_typed_twice_alike_is_kept_as_its_hash() {
        let hash = confirmed_pin("482913", "482913").unwrap();
        assert_ne!(hash, "482913");
        assert!(pin::matches("482913", &hash));
        assert!(!pin::matches("482914", &hash));
    }

    #[test]
    fn a_pin_typed_differently_or_too_short_is_refused() {
        assert_eq!(
            confirmed_pin("482913", "482931").unwrap_err(),
            "the two do not match"
        );
        let short = "1".repeat(pin::MIN_DIGITS - 1);
        assert!(confirmed_pin(&short, &short).is_err());
        let long = "1".repeat(pin::MAX_DIGITS + 1);
        assert!(confirmed_pin(&long, &long).is_err());
    }

    #[test]
    fn each_lock_model_has_an_id_and_a_path_in_the_models_folder() {
        use crate::catalogue::Role;
        let dir = Path::new("/models");
        for role in [
            Role::FaceDetection,
            Role::FaceRecognition,
            Role::SpeakerRecognition,
        ] {
            assert!(!model_id(role).is_empty(), "{role:?}");
            let path = model_path(dir, role).unwrap();
            assert_eq!(path.parent(), Some(dir), "{role:?}");
        }
        assert_ne!(
            model_id(Role::FaceRecognition),
            model_id(Role::SpeakerRecognition)
        );
    }

    #[test]
    fn the_saved_frame_variable_names_the_setting() {
        assert!(save_frame_variable().ends_with("LOCK_SAVE_FRAME"));
    }

    #[test]
    fn a_saved_frame_is_written_where_asked() {
        let image = face::Image {
            width: 1,
            height: 1,
            rgb: vec![7, 8, 9],
        };
        let path = std::env::temp_dir().join(format!("enrol-frame-{}.ppm", std::process::id()));
        save_frame(&image, &path);
        let written = std::fs::read(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(written, ppm(&image));
    }

    mod microphone {
        use super::super::*;
        use super::wav;

        /// A microphone that settles after some polls and hands out the segments it was given.
        #[derive(Default)]
        struct FakeMic {
            settles_after: Option<usize>,
            polls: usize,
            segments: Vec<Vec<u8>>,
            last: Option<Vec<u8>>,
            started: bool,
            stopped: bool,
            poll_fails: bool,
        }

        impl Mic for FakeMic {
            fn start(&mut self) -> Result<()> {
                self.started = true;
                Ok(())
            }
            fn calibrated(&self) -> bool {
                self.settles_after.is_some_and(|n| self.polls >= n)
            }
            fn poll(&mut self) -> Result<Vec<Vec<u8>>> {
                if self.poll_fails {
                    bail!("the device went away");
                }
                self.polls += 1;
                Ok(if self.segments.is_empty() {
                    Vec::new()
                } else {
                    vec![self.segments.remove(0)]
                })
            }
            fn stop(&mut self) -> Result<Option<Vec<u8>>> {
                self.stopped = true;
                Ok(self.last.take())
            }
        }

        const QUICK: Pace = Pace {
            calibration_limit: Duration::from_millis(30),
            calibrating: Duration::ZERO,
            listening: Duration::ZERO,
        };

        #[test]
        fn speech_from_calibration_listening_and_stop_is_kept_in_order() {
            let mut mic = FakeMic {
                settles_after: Some(1),
                segments: vec![wav(&[100], 16_000), wav(&[200], 16_000)],
                last: Some(wav(&[300], 16_000)),
                ..FakeMic::default()
            };
            let mut asks = 0;
            let speech = capture(&mut mic, &QUICK, || {
                asks += 1;
                asks > 1
            })
            .unwrap();
            assert!(mic.started && mic.stopped);
            assert_eq!(speech.len(), 3);
            assert!(speech[0] < speech[1] && speech[1] < speech[2], "{speech:?}");
        }

        #[test]
        fn enter_is_not_asked_for_until_the_microphone_settles() {
            let mut mic = FakeMic {
                settles_after: Some(3),
                ..FakeMic::default()
            };
            let mut asks = 0;
            let speech = capture(&mut mic, &QUICK, || {
                asks += 1;
                true
            });
            assert_eq!(speech.unwrap().len(), 0);
            // Three polls while calibrating, none after: Enter was asked once, only then.
            assert_eq!((mic.polls, asks), (3, 1));
        }

        #[test]
        fn a_microphone_that_never_settles_is_stopped_and_named() {
            let mut mic = FakeMic::default();
            let error =
                capture(&mut mic, &QUICK, || panic!("listened before settling")).unwrap_err();
            assert!(error.to_string().contains("did not settle"), "{error}");
            assert!(mic.stopped);
        }

        #[test]
        fn a_device_failure_while_recording_is_reported() {
            let mut mic = FakeMic {
                settles_after: Some(0),
                poll_fails: true,
                ..FakeMic::default()
            };
            let error = capture(&mut mic, &QUICK, || false).unwrap_err();
            assert!(error.to_string().contains("went away"), "{error}");
        }
    }

    /// The steps that talk to the person, driven by a scripted terminal.
    mod steps {
        use super::super::*;
        use super::unit;
        use std::collections::VecDeque;

        /// A terminal that gives the answers it was given, in order, for plain and hidden
        /// questions alike. `None` is a cancel; running out is a closed input.
        #[derive(Default)]
        struct Script {
            answers: VecDeque<Option<&'static str>>,
            asked: Vec<String>,
        }

        impl Script {
            fn new(answers: &[Option<&'static str>]) -> Self {
                Self {
                    answers: answers.iter().copied().collect(),
                    asked: Vec::new(),
                }
            }
            fn answer(&mut self, question: &str) -> Result<String> {
                self.asked.push(question.to_string());
                match self.answers.pop_front() {
                    Some(Some(a)) => Ok(a.to_string()),
                    Some(None) => bail!("cancelled"),
                    None => bail!("the input was closed"),
                }
            }
        }

        impl Prompt for Script {
            fn ask(&mut self, question: &str) -> Result<String> {
                self.answer(question)
            }
            fn hidden(&mut self, prompt: &str) -> Result<String> {
                self.answer(&format!("(hidden) {prompt}"))
            }
        }

        /// Enter, `n` times: each picture or sample is asked for with one.
        fn enters(n: usize) -> Vec<Option<&'static str>> {
            vec![Some(""); n]
        }

        /// A fresh, empty folder for one test.
        fn scratch(name: &str) -> PathBuf {
            let dir = std::env::temp_dir()
                .join(format!("voice-core-enrol-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            dir
        }

        fn enrolled() -> Enrolled {
            combine("m", &[unit(0.0)], 0.0).unwrap()
        }

        // --- answers ---

        #[test]
        fn an_answer_is_one_trimmed_line() {
            let mut input = io::Cursor::new("  yes \nnext\n");
            assert_eq!(read_answer(&mut input).unwrap(), "yes");
            assert_eq!(read_answer(&mut input).unwrap(), "next");
        }

        #[test]
        fn a_closed_input_is_an_error_not_an_empty_answer() {
            let mut input = io::Cursor::new("");
            let error = read_answer(&mut input).unwrap_err();
            assert!(error.to_string().contains("closed"), "{error}");
            assert_eq!(read_answer(&mut io::Cursor::new("\n")).unwrap(), "");
        }

        #[test]
        fn only_y_and_yes_in_any_case_mean_yes() {
            for answer in ["y", "Y", "yes", "YES", "Yes"] {
                assert!(is_yes(answer), "{answer}");
            }
            for answer in ["", "n", "no", "yeah", "yes please", "ok"] {
                assert!(!is_yes(answer), "{answer}");
            }
        }

        #[test]
        fn yes_asks_the_question_once() {
            let mut script = Script::new(&[Some("y")]);
            assert!(yes(&mut script, "sure? ").unwrap());
            assert_eq!(script.asked, ["sure? "]);
        }

        // --- hidden lines ---

        mod hidden_line {
            use super::super::super::*;
            use crossterm::event::{Event, KeyCode, KeyEvent, KeyModifiers};

            fn keys(events: Vec<io::Result<Event>>) -> Result<String> {
                let mut events = events.into_iter();
                read_hidden(|| events.next().expect("read past the last event"))
            }

            fn key(code: KeyCode) -> Event {
                Event::Key(KeyEvent::new(code, KeyModifiers::NONE))
            }

            #[test]
            fn keys_are_typed_until_enter_and_erased_by_backspace() {
                let typed = keys(vec![
                    Ok(key(KeyCode::Char('1'))),
                    Ok(key(KeyCode::Char('2'))),
                    Ok(key(KeyCode::Backspace)),
                    Ok(key(KeyCode::Char('3'))),
                    Ok(key(KeyCode::Enter)),
                ]);
                assert_eq!(typed.unwrap(), "13");
            }

            #[test]
            fn events_that_are_not_keys_are_ignored() {
                let typed = keys(vec![
                    Ok(Event::FocusLost),
                    Ok(key(KeyCode::Char('7'))),
                    Ok(Event::Resize(80, 24)),
                    Ok(key(KeyCode::Enter)),
                ]);
                assert_eq!(typed.unwrap(), "7");
            }

            #[test]
            fn escape_cancels_and_drops_what_was_typed() {
                let error =
                    keys(vec![Ok(key(KeyCode::Char('1'))), Ok(key(KeyCode::Esc))]).unwrap_err();
                assert_eq!(error.to_string(), "cancelled");
            }

            #[test]
            fn a_terminal_error_is_passed_on() {
                let error = keys(vec![
                    Ok(key(KeyCode::Char('1'))),
                    Err(io::Error::other("terminal gone")),
                ])
                .unwrap_err();
                assert!(error.to_string().contains("terminal gone"), "{error}");
            }
        }

        // --- downloads ---

        #[tokio::test]
        async fn nothing_is_asked_when_every_model_is_there() {
            let dir = scratch("full");
            for m in missing_models(&dir) {
                std::fs::write(dir.join(m.file_name()), b"x").unwrap();
            }
            let mut script = Script::default();
            download_models(&dir, &mut script).await.unwrap();
            let _ = std::fs::remove_dir_all(&dir);
            assert_eq!(script.asked, Vec::<String>::new());
        }

        #[tokio::test]
        async fn declining_the_licences_downloads_nothing() {
            let dir = scratch("decline");
            let mut script = Script::new(&[Some("n")]);
            let error = download_models(&dir, &mut script).await.unwrap_err();
            let left = std::fs::read_dir(&dir).unwrap().count();
            let _ = std::fs::remove_dir_all(&dir);
            assert!(
                error.to_string().contains("nothing was downloaded"),
                "{error}"
            );
            assert_eq!(script.asked.len(), 1);
            assert!(script.asked[0].contains("[y/N]"));
            assert_eq!(left, 0);
        }

        #[test]
        fn accepting_the_licences_lets_the_download_go_on() {
            let dir = scratch("accept");
            let missing = missing_models(&dir);
            let _ = std::fs::remove_dir_all(&dir);
            accept_licences(&missing, &mut Script::new(&[Some("yes")])).unwrap();
        }

        #[test]
        fn a_closed_input_at_the_licences_is_an_error() {
            let dir = scratch("closed");
            let missing = missing_models(&dir);
            let _ = std::fs::remove_dir_all(&dir);
            let error = accept_licences(&missing, &mut Script::default()).unwrap_err();
            assert!(error.to_string().contains("closed"), "{error}");
        }

        // --- face ---

        #[test]
        fn three_pictures_that_agree_make_the_face() {
            let mut script = Script::new(&enters(SAMPLES));
            let mut shots = 0;
            let face = enrol_face(&mut script, || {
                shots += 1;
                Ok(unit(0.0))
            })
            .unwrap();
            assert_eq!(shots, SAMPLES);
            assert_eq!(face.samples, SAMPLES);
            assert_eq!(
                face.model,
                model_id(crate::catalogue::Role::FaceRecognition)
            );
            for (n, question) in script.asked.iter().enumerate() {
                assert!(question.contains(&format!("Picture {} of {SAMPLES}", n + 1)));
            }
        }

        #[test]
        fn a_bad_picture_is_asked_for_again() {
            let mut script = Script::new(&enters(SAMPLES + 1));
            let mut results = vec![Err("no face".to_string()), Ok(unit(0.0))].into_iter();
            let face = enrol_face(&mut script, || results.next().unwrap_or(Ok(unit(0.0))));
            assert_eq!(face.unwrap().samples, SAMPLES);
            assert!(script.asked[0].contains("Picture 1"));
            assert!(script.asked[1].contains("Picture 1"));
            assert!(script.asked[2].contains("Picture 2"));
        }

        #[test]
        fn a_picture_unlike_the_others_spoils_the_face() {
            let mut script = Script::new(&enters(SAMPLES));
            let mut results = vec![
                unit(0.0),
                unit(0.0),
                Embedding::new(vec![-1.0, 0.0]).unwrap(),
            ]
            .into_iter();
            let error = enrol_face(&mut script, || Ok(results.next().unwrap())).unwrap_err();
            assert!(error.to_string().contains("sample 3"), "{error}");
        }

        #[test]
        fn a_closed_terminal_stops_the_face_before_any_picture() {
            let mut shots = 0;
            let result = enrol_face(&mut Script::default(), || {
                shots += 1;
                Ok(unit(0.0))
            });
            assert!(result.is_err());
            assert_eq!(shots, 0);
        }

        #[test]
        fn a_picture_that_cannot_be_saved_does_not_stop_enrolment() {
            let dir = scratch("frame-into-folder");
            let image = face::Image {
                width: 1,
                height: 1,
                rgb: vec![1, 2, 3],
            };
            save_frame(&image, &dir);
            let still_a_folder = dir.is_dir();
            let _ = std::fs::remove_dir_all(&dir);
            assert!(still_a_folder);
        }

        #[test]
        fn pictures_are_saved_only_when_the_setting_names_a_file() {
            assert_eq!(frame_path(None), None);
            assert_eq!(frame_path(Some("".into())), None);
            assert_eq!(
                frame_path(Some("/tmp/me.ppm".into())),
                Some(PathBuf::from("/tmp/me.ppm"))
            );
        }

        // --- Enter while recording ---

        fn eventually(mut done: impl FnMut() -> bool) -> bool {
            let until = std::time::Instant::now() + Duration::from_secs(5);
            while std::time::Instant::now() < until {
                if done() {
                    return true;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            false
        }

        #[test]
        fn the_input_is_not_opened_until_enter_is_first_asked_about() {
            use std::sync::Arc;
            use std::sync::atomic::{AtomicBool, Ordering};
            let opened = Arc::new(AtomicBool::new(false));
            let flag = Arc::clone(&opened);
            let mut pressed = enter_watch(move || {
                flag.store(true, Ordering::SeqCst);
                io::Cursor::new("\n")
            });
            std::thread::sleep(Duration::from_millis(20));
            assert!(!opened.load(Ordering::SeqCst));
            assert!(eventually(&mut pressed));
            assert!(opened.load(Ordering::SeqCst));
        }

        #[test]
        fn enter_counts_only_once_it_is_pressed() {
            let (reader, mut writer) = io::pipe().unwrap();
            let mut pressed = enter_watch(move || io::BufReader::new(reader));
            assert!(!pressed());
            std::thread::sleep(Duration::from_millis(20));
            assert!(!pressed());
            writer.write_all(b"\n").unwrap();
            assert!(eventually(&mut pressed));
        }

        #[test]
        fn a_closed_input_ends_recording_like_enter() {
            let mut pressed = enter_watch(|| io::Cursor::new(""));
            assert!(eventually(&mut pressed));
        }

        // --- voice ---

        /// Enough speech for one sample.
        fn speech() -> Vec<f32> {
            vec![0.1; 16_000 * 2]
        }

        #[test]
        fn each_question_is_asked_in_turn_and_makes_a_sample() {
            let mut script = Script::new(&enters(VOICE_SAMPLES));
            let mut recorded = 0;
            let voice = enrol_voice(
                &mut script,
                || {
                    recorded += 1;
                    Ok(speech())
                },
                |_| Ok(unit(0.0)),
            )
            .unwrap();
            assert_eq!(recorded, VOICE_SAMPLES);
            assert_eq!(voice.samples, VOICE_SAMPLES);
            assert_eq!(
                voice.model,
                model_id(crate::catalogue::Role::SpeakerRecognition)
            );
            for (question, sentence) in script.asked.iter().zip(SENTENCES) {
                assert!(question.contains(sentence), "{question}");
            }
        }

        #[test]
        fn too_little_speech_is_asked_for_again_without_embedding_it() {
            let mut script = Script::new(&enters(VOICE_SAMPLES + 1));
            let mut takes = vec![vec![0.1; 100]].into_iter();
            let embedded = std::cell::Cell::new(0);
            let voice = enrol_voice(
                &mut script,
                || Ok(takes.next().unwrap_or_else(speech)),
                |s| {
                    assert!(heard_enough(s.len()).is_ok());
                    embedded.set(embedded.get() + 1);
                    Ok(unit(0.0))
                },
            );
            assert_eq!(voice.unwrap().samples, VOICE_SAMPLES);
            assert_eq!(embedded.get(), VOICE_SAMPLES);
            assert!(script.asked[0].contains(SENTENCES[0]));
            assert!(script.asked[1].contains(SENTENCES[0]));
        }

        #[test]
        fn a_sample_the_model_cannot_use_is_a_bad_try() {
            let mut script = Script::new(&enters(TRIES));
            let error = enrol_voice(&mut script, || Ok(speech()), |_| Err("model failed".into()))
                .unwrap_err();
            assert!(
                error.to_string().contains("no sample of your voice"),
                "{error}"
            );
            assert!(error.to_string().contains("model failed"), "{error}");
            assert_eq!(script.asked.len(), TRIES);
        }

        #[test]
        fn a_microphone_failure_stops_the_voice_at_once() {
            let mut script = Script::new(&enters(VOICE_SAMPLES));
            let error = enrol_voice(
                &mut script,
                || bail!("microphone unplugged"),
                |_| Ok(unit(0.0)),
            )
            .unwrap_err();
            assert!(error.to_string().contains("unplugged"), "{error}");
            assert_eq!(script.asked.len(), 1);
        }

        // --- PIN ---

        #[test]
        fn a_pin_typed_twice_is_kept() {
            let mut script = Script::new(&[Some("2468"), Some("2468")]);
            let hash = enrol_pin(&mut script).unwrap();
            assert!(pin::matches("2468", &hash));
            assert!(script.asked[0].contains("New PIN"));
            assert!(script.asked[1].contains("Again"));
        }

        #[test]
        fn a_bad_pin_is_asked_for_again_without_a_second_typing() {
            let mut script = Script::new(&[Some("12"), Some("2468"), Some("2468")]);
            let hash = enrol_pin(&mut script).unwrap();
            assert!(pin::matches("2468", &hash));
            assert!(script.asked[1].contains("New PIN"));
        }

        #[test]
        fn pins_that_differ_start_over() {
            let mut script = Script::new(&[Some("2468"), Some("1357"), Some("9999"), Some("9999")]);
            let hash = enrol_pin(&mut script).unwrap();
            assert!(pin::matches("9999", &hash));
            assert!(!pin::matches("2468", &hash));
            assert_eq!(script.asked.len(), 4);
        }

        #[test]
        fn cancelling_the_pin_stops_enrolment() {
            let mut script = Script::new(&[Some("2468"), None]);
            assert_eq!(enrol_pin(&mut script).unwrap_err().to_string(), "cancelled");
        }

        // --- the whole enrolment ---

        #[test]
        fn every_step_done_saves_the_enrolment() {
            let dir = scratch("save");
            let path = dir.join("enrolment.toml");
            let mut script = Script::new(&[Some("2468"), Some("2468")]);
            enrol_and_save(&mut script, &path, |_| Ok(enrolled()), |_| Ok(enrolled())).unwrap();
            let saved = Enrolment::load_from(&path).unwrap();
            let _ = std::fs::remove_dir_all(&dir);
            assert_eq!(saved.face, Some(enrolled()));
            assert_eq!(saved.voice, Some(enrolled()));
            assert!(pin::matches("2468", saved.pin_hash.as_deref().unwrap()));
        }

        #[test]
        fn a_failed_face_saves_nothing_and_goes_no_further() {
            let dir = scratch("face-fails");
            let path = dir.join("enrolment.toml");
            let mut script = Script::default();
            let mut voice_asked = false;
            let result = enrol_and_save(
                &mut script,
                &path,
                |_| bail!("no camera"),
                |_| {
                    voice_asked = true;
                    Ok(enrolled())
                },
            );
            let saved = path.exists();
            let _ = std::fs::remove_dir_all(&dir);
            assert!(result.unwrap_err().to_string().contains("no camera"));
            assert!(!voice_asked);
            assert_eq!(script.asked, Vec::<String>::new());
            assert!(!saved);
        }

        #[test]
        fn a_failed_voice_saves_nothing_and_asks_no_pin() {
            let dir = scratch("voice-fails");
            let path = dir.join("enrolment.toml");
            let mut script = Script::default();
            let result =
                enrol_and_save(&mut script, &path, |_| Ok(enrolled()), |_| bail!("no mic"));
            let saved = path.exists();
            let _ = std::fs::remove_dir_all(&dir);
            assert!(result.is_err());
            assert_eq!(script.asked, Vec::<String>::new());
            assert!(!saved);
        }

        #[test]
        fn a_cancelled_pin_saves_nothing() {
            let dir = scratch("pin-cancelled");
            let path = dir.join("enrolment.toml");
            let mut script = Script::new(&[None]);
            let result = enrol_and_save(&mut script, &path, |_| Ok(enrolled()), |_| Ok(enrolled()));
            let saved = path.exists();
            let _ = std::fs::remove_dir_all(&dir);
            assert!(result.is_err());
            assert!(!saved);
        }

        #[test]
        fn the_steps_share_the_one_terminal_in_order() {
            let dir = scratch("order");
            let path = dir.join("enrolment.toml");
            let mut script = Script::new(&[Some("f"), Some("v"), Some("2468"), Some("2468")]);
            enrol_and_save(
                &mut script,
                &path,
                |p| {
                    assert_eq!(p.ask("face? ").unwrap(), "f");
                    Ok(enrolled())
                },
                |p| {
                    assert_eq!(p.ask("voice? ").unwrap(), "v");
                    Ok(enrolled())
                },
            )
            .unwrap();
            let _ = std::fs::remove_dir_all(&dir);
            assert_eq!(script.asked[..2], ["face? ", "voice? "]);
        }

        // --- forgetting ---

        #[test]
        fn forgetting_deletes_the_enrolment_and_says_so() {
            let dir = scratch("forget");
            let path = dir.join("enrolment.toml");
            std::fs::write(&path, "x").unwrap();
            let said = forget_at(&path).unwrap();
            let gone = !path.exists();
            let again = forget_at(&path).unwrap();
            let _ = std::fs::remove_dir_all(&dir);
            assert!(said.starts_with("Deleted"), "{said}");
            assert!(gone);
            assert!(again.starts_with("Nothing was enrolled"), "{again}");
        }

        #[test]
        fn a_folder_in_the_enrolments_place_cannot_be_forgotten() {
            let dir = scratch("forget-dir");
            let error = forget_at(&dir).unwrap_err();
            let _ = std::fs::remove_dir_all(&dir);
            assert!(error.to_string().contains("could not delete"), "{error}");
        }
    }
}
