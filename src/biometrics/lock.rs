//! The lock itself: is this the enrolled admin? Asked with a face, a voice or a PIN, it answers
//! with a [`Verdict`]. Only [`Verdict::Allowed`] opens anything: a lock that cannot check (no
//! camera, a model not downloaded, nothing enrolled) stays closed and says why.

use super::camera::{self, Source};
use super::face::{self, FaceEngine, FaceModels, Image};
use super::store::{Enrolled, Enrolment};
use super::voice::{SpeakerEngine, SpeakerModel};
use super::{Embedding, pin};
use crate::catalogue::{Catalogue, Model, Role};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock, PoisonError, RwLock, RwLockReadGuard};

/// How alike two faces must be to be the same person: `OpenCV`'s recommended cosine threshold for
/// `SFace`. On public portraits the same person scored 0.73 to 0.82 and different people 0.29 at
/// most.
pub const FACE_THRESHOLD: f32 = 0.363;
/// How alike a turn's voice must be to the enrolled one. Measured on the app's own path (audio at
/// 48 kHz through its band-limited resampler, enrolment from short questions): other short
/// questions by the same speaker scored 0.69 at least (mean 0.74), other speakers 0.55 at most,
/// the two closest of four synthetic voices. A real person at a desk microphone scored 0.52, so
/// the default sits below that; `voice_threshold` in the config overrides it.
pub const VOICE_THRESHOLD: f32 = 0.50;
/// How far below its threshold a face or voice may score and still be learned, once another check
/// confirmed the admin. Further off it is more likely someone else than the admin on a bad day.
pub const LEARN_MARGIN: f32 = 0.15;

/// What opened the lock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Factor {
    Face,
    Voice,
    Pin,
}

/// The near misses of the unlock under way, kept until it opens or ends.
#[derive(Default)]
struct Missed {
    face: Option<Embedding>,
    voice: Option<Embedding>,
}

/// The answer of a check.
#[derive(Clone, Debug, PartialEq)]
pub enum Verdict {
    /// It is the admin; `score` is how alike, for the curious.
    Allowed { score: f32 },
    /// It is someone else, or nobody: the message says which.
    Denied(String),
    /// The check could not be made: the message says what to fix. The lock stays closed.
    Unavailable(String),
}

impl Verdict {
    /// Whether this opens the lock.
    #[must_use]
    #[cfg(test)]
    pub fn allowed(&self) -> bool {
        matches!(self, Self::Allowed { .. })
    }
}

type Loaded<T> = OnceLock<Result<T, String>>;

/// The lock, with what was enrolled and where the models are.
pub struct Lock {
    enrolment: RwLock<Enrolment>,
    missed: Mutex<Missed>,
    models_dir: PathBuf,
    camera: Source,
    face_threshold: f32,
    voice_threshold: f32,
    faces: Loaded<Box<dyn FaceEngine>>,
    voices: Loaded<Box<dyn SpeakerEngine>>,
}

/// The catalogue's model for `role`.
fn model_for(role: Role) -> Option<&'static Model> {
    Catalogue::builtin()
        .models()
        .iter()
        .find(|m| m.role == role)
}

/// The command that enrols the admin in this app.
fn enrol_command() -> &'static str {
    crate::app::current().enrol_command
}

/// Where the model for `role` is, if it has been downloaded.
fn model_file(models_dir: &Path, role: Role) -> Result<PathBuf, String> {
    let model =
        model_for(role).ok_or_else(|| format!("no {} model in the catalogue", role.label()))?;
    let path = models_dir.join(model.file_name());
    if path.is_file() {
        Ok(path)
    } else {
        Err(format!(
            "the {} model is not downloaded: run `{}`",
            role.label(),
            enrol_command()
        ))
    }
}

/// `threshold` if it is a usable cosine similarity (above zero, at most one), else `default`.
/// A threshold at or below zero would let any face or voice in, so a bad config value must not
/// weaken the lock; one above one would lock everyone out.
fn valid_threshold(threshold: Option<f32>, default: f32) -> f32 {
    threshold
        .filter(|t| t.is_finite() && *t > 0.0 && *t <= 1.0)
        .unwrap_or(default)
}

impl Lock {
    /// A lock for `enrolment`, with the models in `models_dir` and the camera `camera`.
    /// `None` thresholds, and any outside (0, 1], use the defaults.
    #[must_use]
    pub fn new(
        enrolment: Enrolment,
        models_dir: PathBuf,
        camera: Option<String>,
        face_threshold: Option<f32>,
        voice_threshold: Option<f32>,
    ) -> Self {
        Self {
            enrolment: RwLock::new(enrolment),
            missed: Mutex::new(Missed::default()),
            models_dir,
            camera: Source::Camera(camera),
            face_threshold: valid_threshold(face_threshold, FACE_THRESHOLD),
            voice_threshold: valid_threshold(voice_threshold, VOICE_THRESHOLD),
            faces: OnceLock::new(),
            voices: OnceLock::new(),
        }
    }

    /// What was enrolled, with what was learned since.
    pub fn enrolment(&self) -> RwLockReadGuard<'_, Enrolment> {
        self.enrolment
            .read()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Start a new unlock: forget the near misses of an earlier one.
    pub fn forget_missed(&self) {
        *self.missed.lock().unwrap_or_else(PoisonError::into_inner) = Missed::default();
    }

    /// The unlock was opened by `by`: keep this unlock's near misses of the other checks as
    /// learned profiles, so they match next time. Returns the enrolment to save and what was
    /// learned, or `None` when there was nothing to learn.
    pub fn learn_missed(&self, by: Factor) -> Option<(Enrolment, Vec<&'static str>)> {
        let missed =
            std::mem::take(&mut *self.missed.lock().unwrap_or_else(PoisonError::into_inner));
        let mut enrolment = self
            .enrolment
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        let mut learned = Vec::new();
        if by != Factor::Face
            && let (Some(e), Some(face)) = (missed.face, enrolment.face.as_mut())
        {
            face.learn(e);
            learned.push("face");
        }
        if by != Factor::Voice
            && let (Some(e), Some(voice)) = (missed.voice, enrolment.voice.as_mut())
        {
            voice.learn(e);
            learned.push("voice");
        }
        (!learned.is_empty()).then(|| (enrolment.clone(), learned))
    }

    /// Remember `embedding` if `verdict` is a near miss of `enrolled`.
    fn note_miss(
        &self,
        verdict: &Verdict,
        enrolled: &Enrolled,
        embedding: &Embedding,
        threshold: f32,
        slot: fn(&mut Missed) -> &mut Option<Embedding>,
    ) {
        if matches!(verdict, Verdict::Denied(_))
            && enrolled.best_similarity(embedding) >= threshold - LEARN_MARGIN
        {
            let mut missed = self.missed.lock().unwrap_or_else(PoisonError::into_inner);
            *slot(&mut missed) = Some(embedding.clone());
        }
    }

    fn face_models(&self) -> Result<&dyn FaceEngine, String> {
        self.faces
            .get_or_init(|| {
                let detector = model_file(&self.models_dir, Role::FaceDetection)?;
                let recogniser = model_file(&self.models_dir, Role::FaceRecognition)?;
                FaceModels::load(&detector, &recogniser)
                    .map(|m| Box::new(m) as Box<dyn FaceEngine>)
                    .map_err(|e| format!("{e:#}"))
            })
            .as_ref()
            .map(|m| &**m)
            .map_err(Clone::clone)
    }

    fn speaker_model(&self) -> Result<&dyn SpeakerEngine, String> {
        self.voices
            .get_or_init(|| {
                let path = model_file(&self.models_dir, Role::SpeakerRecognition)?;
                SpeakerModel::load(&path)
                    .map(|m| Box::new(m) as Box<dyn SpeakerEngine>)
                    .map_err(|e| format!("{e:#}"))
            })
            .as_ref()
            .map(|m| &**m)
            .map_err(Clone::clone)
    }

    /// A lock whose models are `faces` and `voices`, for tests.
    #[cfg(test)]
    fn with_engines(
        enrolment: Enrolment,
        faces: Box<dyn FaceEngine>,
        voices: Box<dyn SpeakerEngine>,
    ) -> Self {
        let lock = Self::new(enrolment, PathBuf::new(), None, None, None);
        lock.faces.set(Ok(faces)).ok();
        lock.voices.set(Ok(voices)).ok();
        lock
    }

    /// Take a picture and check the face in it.
    #[must_use]
    pub fn check_face(&self) -> Verdict {
        if self.enrolment().face.is_none() {
            return Verdict::Unavailable(format!("no face is enrolled: run `{}`", enrol_command()));
        }
        match camera::capture(&self.camera) {
            Ok(image) => self.verify_face(&image),
            Err(e) => Verdict::Unavailable(e.to_string()),
        }
    }

    /// Check the face in `image` against the enrolled one. A near miss is remembered for
    /// [`Self::learn_missed`].
    #[must_use]
    pub fn verify_face(&self, image: &Image) -> Verdict {
        let enrolment = self.enrolment();
        let Some(enrolled) = &enrolment.face else {
            return Verdict::Unavailable(format!("no face is enrolled: run `{}`", enrol_command()));
        };
        let models = match self.face_models() {
            Ok(m) => m,
            Err(e) => return Verdict::Unavailable(e),
        };
        let found = models
            .detect(image)
            .and_then(|faces| face::nearest(&faces).cloned())
            .and_then(|f| face::check_live(image, &f).map(|()| f))
            .and_then(|f| models.embed(image, &f));
        match found {
            Ok(embedding) => {
                let verdict = judge(
                    enrolled,
                    Role::FaceRecognition,
                    &embedding,
                    self.face_threshold,
                    "face",
                );
                self.note_miss(&verdict, enrolled, &embedding, self.face_threshold, |m| {
                    &mut m.face
                });
                verdict
            }
            Err(face::FaceError::NoFace) => Verdict::Denied(format!(
                "{} - make sure you're well-lit and facing the camera directly",
                models.why_no_face(image)
            )),
            Err(e @ face::FaceError::NotLive(_)) => Verdict::Denied(e.to_string()),
            Err(e) => Verdict::Unavailable(e.to_string()),
        }
    }

    /// Check the voice in a recording (mono, 16 kHz, -1..1) against the enrolled one.
    #[must_use]
    pub fn verify_voice(&self, samples: &[f32]) -> Verdict {
        self.check_voice(samples, false)
    }

    /// [`Self::verify_voice`] on the unlock screen: a near miss is remembered for
    /// [`Self::learn_missed`].
    #[must_use]
    pub fn verify_voice_unlocking(&self, samples: &[f32]) -> Verdict {
        self.check_voice(samples, true)
    }

    fn check_voice(&self, samples: &[f32], remember: bool) -> Verdict {
        let enrolment = self.enrolment();
        let Some(enrolled) = &enrolment.voice else {
            return Verdict::Unavailable(format!(
                "no voice is enrolled: run `{}`",
                enrol_command()
            ));
        };
        let model = match self.speaker_model() {
            Ok(m) => m,
            Err(e) => return Verdict::Unavailable(e),
        };
        match model.embed(samples) {
            Ok(embedding) => {
                let verdict = judge(
                    enrolled,
                    Role::SpeakerRecognition,
                    &embedding,
                    self.voice_threshold,
                    "voice",
                );
                if remember {
                    self.note_miss(&verdict, enrolled, &embedding, self.voice_threshold, |m| {
                        &mut m.voice
                    });
                }
                verdict
            }
            // Too little speech to tell: not allowed, and the message says to say more.
            Err(e) => Verdict::Denied(format!(
                "{e} - make sure you're speaking clearly into the microphone"
            )),
        }
    }

    /// Check a PIN.
    #[must_use]
    pub fn verify_pin(&self, entered: &str) -> Verdict {
        match &self.enrolment().pin_hash {
            None => Verdict::Unavailable(format!("no PIN is set: run `{}`", enrol_command())),
            Some(hash) if pin::matches(entered, hash) => Verdict::Allowed { score: 1.0 },
            Some(_) => Verdict::Denied("wrong PIN".into()),
        }
    }
}

/// Compare `embedding` with what was enrolled, made by the catalogue's model for `role`.
fn judge(
    enrolled: &Enrolled,
    role: Role,
    embedding: &Embedding,
    threshold: f32,
    what: &str,
) -> Verdict {
    let current = model_for(role).map(|m| m.id.as_str());
    if current != Some(enrolled.model.as_str()) {
        // Lists from different models cannot be compared, whatever the numbers say.
        return Verdict::Unavailable(format!(
            "the {what} was enrolled with another model ({}): enrol again with `{}`",
            enrolled.model,
            enrol_command()
        ));
    }
    let score = enrolled.best_similarity(embedding);
    if score >= threshold {
        Verdict::Allowed { score }
    } else {
        // The score says how close it was: a near miss and a stranger look alike otherwise.
        Verdict::Denied(format!(
            "the {what} does not match the admin's ({score:.2}, needs {threshold:.2})"
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn enrolled(role: Role, values: Vec<f32>) -> Enrolled {
        Enrolled {
            model: model_for(role).unwrap().id.clone(),
            embedding: Embedding::new(values).unwrap(),
            samples: 3,
            profiles: Vec::new(),
        }
    }

    fn lock(enrolment: Enrolment) -> Lock {
        Lock::new(
            enrolment,
            PathBuf::from("/nonexistent/models"),
            None,
            None,
            None,
        )
    }

    #[test]
    fn nothing_enrolled_opens_nothing() {
        let l = lock(Enrolment::default());
        let image = Image {
            width: 4,
            height: 4,
            rgb: vec![0; 48],
        };
        assert!(matches!(l.verify_face(&image), Verdict::Unavailable(_)));
        assert!(matches!(
            l.verify_voice(&vec![0.0; 32_000]),
            Verdict::Unavailable(_)
        ));
        assert!(matches!(l.verify_pin("1234"), Verdict::Unavailable(_)));
        assert!(
            matches!(l.check_face(), Verdict::Unavailable(_)),
            "no camera is opened either"
        );
    }

    #[test]
    fn the_pin_opens_only_with_the_right_digits() {
        let l = lock(Enrolment {
            pin_hash: Some(pin::hash("4711").unwrap()),
            ..Enrolment::default()
        });
        assert!(l.verify_pin("4711").allowed());
        assert_eq!(l.verify_pin("4712"), Verdict::Denied("wrong PIN".into()));
    }

    #[test]
    fn a_missing_model_says_how_to_get_it() {
        let l = lock(Enrolment {
            face: Some(enrolled(Role::FaceRecognition, vec![1.0; 128])),
            ..Enrolment::default()
        });
        let image = Image {
            width: 4,
            height: 4,
            rgb: vec![0; 48],
        };
        match l.verify_face(&image) {
            Verdict::Unavailable(why) => assert!(why.contains("setup --enrol"), "{why}"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_match_opens_and_anything_below_the_threshold_does_not() {
        let e = enrolled(Role::SpeakerRecognition, vec![1.0, 0.0]);
        let near = Embedding::new(vec![0.9, 0.1]).unwrap();
        let far = Embedding::new(vec![0.2, 0.9]).unwrap();
        assert!(judge(&e, Role::SpeakerRecognition, &near, 0.75, "voice").allowed());
        // 0.2 x 1 + 0.9 x 0 over the length of (0.2, 0.9): about 0.22.
        assert_eq!(
            judge(&e, Role::SpeakerRecognition, &far, 0.75, "voice"),
            Verdict::Denied("the voice does not match the admin's (0.22, needs 0.75)".into())
        );
    }

    /// The threshold from the config is the one used: a voice at 0.65 is refused at the old
    /// 0.75, let in at the default (0.50).
    #[test]
    fn the_voice_threshold_can_be_set() {
        let enrolled_voice = enrolled(Role::SpeakerRecognition, vec![1.0, 0.0]);
        // cos = 0.65
        let turn = Embedding::new(vec![0.65, (1.0f32 - 0.65 * 0.65).sqrt()]).unwrap();
        let strict = Lock::new(
            Enrolment {
                voice: Some(enrolled_voice.clone()),
                ..Enrolment::default()
            },
            PathBuf::from("/nonexistent"),
            None,
            None,
            Some(0.75),
        );
        assert!((strict.voice_threshold - 0.75).abs() < f32::EPSILON);
        assert!(
            !judge(
                &enrolled_voice,
                Role::SpeakerRecognition,
                &turn,
                strict.voice_threshold,
                "voice"
            )
            .allowed()
        );
        let default = lock(Enrolment::default());
        assert!((default.voice_threshold - VOICE_THRESHOLD).abs() < f32::EPSILON);
        assert!(
            judge(
                &enrolled_voice,
                Role::SpeakerRecognition,
                &turn,
                default.voice_threshold,
                "voice"
            )
            .allowed()
        );
    }

    /// A config cannot switch the lock off: thresholds at or below zero, above one, or not finite
    /// fall back to the defaults, while ones in range are kept.
    #[test]
    fn a_threshold_outside_zero_to_one_uses_the_default() {
        for bad in [0.0, -0.5, 1.5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let l = Lock::new(
                Enrolment::default(),
                PathBuf::from("/nonexistent"),
                None,
                Some(bad),
                Some(bad),
            );
            assert!(
                (l.face_threshold - FACE_THRESHOLD).abs() < f32::EPSILON,
                "{bad}"
            );
            assert!(
                (l.voice_threshold - VOICE_THRESHOLD).abs() < f32::EPSILON,
                "{bad}"
            );
        }
        assert!((valid_threshold(Some(1.0), 0.5) - 1.0).abs() < f32::EPSILON);
        assert!((valid_threshold(Some(0.01), 0.5) - 0.01).abs() < f32::EPSILON);
    }

    use crate::biometrics::face::{Face, FaceError};
    use crate::biometrics::voice::VoiceError;

    /// A face model that answers what it was told to.
    struct FakeFaces {
        /// `None`: the detector fails.
        faces: Option<Vec<Face>>,
        /// `None`: the recogniser fails.
        embedding: Option<Vec<f32>>,
    }

    impl FaceEngine for FakeFaces {
        fn detect(&self, _: &Image) -> Result<Vec<Face>, FaceError> {
            self.faces
                .clone()
                .ok_or_else(|| FaceError::Model("detector broke".into()))
        }
        fn why_no_face(&self, _: &Image) -> String {
            "fake: nothing there".into()
        }
        fn embed(&self, _: &Image, _: &Face) -> Result<Embedding, FaceError> {
            self.embedding
                .clone()
                .map(|v| Embedding::new(v).unwrap())
                .ok_or_else(|| FaceError::Model("recogniser broke".into()))
        }
    }

    /// A speaker model that answers what it was told to.
    struct FakeVoice(Result<Vec<f32>, ()>);

    impl SpeakerEngine for FakeVoice {
        fn embed(&self, _: &[f32]) -> Result<Embedding, VoiceError> {
            match &self.0 {
                Ok(v) => Ok(Embedding::new(v.clone()).unwrap()),
                Err(()) => Err(VoiceError::TooQuiet),
            }
        }
    }

    /// A checkerboard: sharp and contrasty enough to pass the liveness check.
    fn busy_image() -> Image {
        let rgb = (0..40 * 40)
            .flat_map(|i| {
                let v = if (i % 40 + i / 40) % 2 == 0 { 0 } else { 255 };
                [v, v, v]
            })
            .collect();
        Image {
            width: 40,
            height: 40,
            rgb,
        }
    }

    fn a_face() -> Face {
        Face {
            score: 0.9,
            bbox: [0.0, 0.0, 40.0, 40.0],
            landmarks: [
                [10.0, 12.0],
                [30.0, 12.0],
                [20.0, 22.0],
                [13.0, 30.0],
                [27.0, 30.0],
            ],
        }
    }

    fn faked(faces: FakeFaces, voice: FakeVoice) -> Lock {
        Lock::with_engines(
            Enrolment {
                face: Some(enrolled(Role::FaceRecognition, vec![1.0, 0.0])),
                voice: Some(enrolled(Role::SpeakerRecognition, vec![1.0, 0.0])),
                ..Enrolment::default()
            },
            Box::new(faces),
            Box::new(voice),
        )
    }

    fn faces_giving(faces: Option<Vec<Face>>, embedding: Option<Vec<f32>>) -> Lock {
        faked(
            FakeFaces { faces, embedding },
            FakeVoice(Ok(vec![1.0, 0.0])),
        )
    }

    #[test]
    fn a_near_miss_confirmed_by_another_check_is_learned() {
        // 0.30: below the face threshold, within the learning margin.
        let near = vec![0.3, (1.0f32 - 0.09).sqrt()];
        let l = faces_giving(Some(vec![a_face()]), Some(near));
        assert!(matches!(l.verify_face(&busy_image()), Verdict::Denied(_)));
        // The face itself opening learns nothing about the face.
        assert_eq!(l.learn_missed(Factor::Face), None);

        assert!(matches!(l.verify_face(&busy_image()), Verdict::Denied(_)));
        assert!(l.verify_voice_unlocking(&[0.0; 16]).allowed());
        let (saved, what) = l.learn_missed(Factor::Voice).unwrap();
        assert_eq!(what, vec!["face"]);
        assert!(saved.face.as_ref().unwrap().profiles[0].learned);
        assert!(
            l.verify_face(&busy_image()).allowed(),
            "it matches next time"
        );
        assert_eq!(
            l.learn_missed(Factor::Voice),
            None,
            "each miss is learned once"
        );
    }

    #[test]
    fn a_stranger_or_a_forgotten_miss_is_not_learned() {
        let l = faces_giving(Some(vec![a_face()]), Some(vec![0.0, 1.0]));
        assert!(matches!(l.verify_face(&busy_image()), Verdict::Denied(_)));
        assert_eq!(l.learn_missed(Factor::Pin), None, "too far off");

        let near = faces_giving(
            Some(vec![a_face()]),
            Some(vec![0.3, (1.0f32 - 0.09).sqrt()]),
        );
        assert!(matches!(
            near.verify_face(&busy_image()),
            Verdict::Denied(_)
        ));
        near.forget_missed();
        assert_eq!(
            near.learn_missed(Factor::Pin),
            None,
            "a new unlock starts clean"
        );

        let voice = faked(
            FakeFaces {
                faces: Some(vec![a_face()]),
                embedding: Some(vec![1.0, 0.0]),
            },
            FakeVoice(Ok(vec![0.45, (1.0f32 - 0.2025).sqrt()])),
        );
        assert!(matches!(voice.verify_voice(&[0.0; 16]), Verdict::Denied(_)));
        assert_eq!(
            voice.learn_missed(Factor::Pin),
            None,
            "a turn's voice check outside the unlock is not remembered"
        );
        assert!(matches!(
            voice.verify_voice_unlocking(&[0.0; 16]),
            Verdict::Denied(_)
        ));
        assert_eq!(voice.learn_missed(Factor::Pin).unwrap().1, vec!["voice"]);
    }

    #[test]
    fn a_blind_camera_never_adds_a_face_profile() {
        // The recogniser would give a near miss, so only the camera stops the learning.
        let near = Some(vec![0.3, (1.0f32 - 0.09).sqrt()]);
        let black = Image {
            width: 40,
            height: 40,
            rgb: vec![0; 40 * 40 * 3],
        };

        // Covered or dark: no face is found at all.
        let none = faces_giving(Some(vec![]), near.clone());
        assert!(matches!(none.verify_face(&black), Verdict::Denied(_)));
        assert_eq!(
            none.learn_missed(Factor::Pin),
            None,
            "no face, nothing learned"
        );

        // A "face" found in a flat black frame fails the liveness check.
        let flat = faces_giving(Some(vec![a_face()]), near);
        assert!(matches!(flat.verify_face(&black), Verdict::Denied(_)));
        assert_eq!(
            flat.learn_missed(Factor::Pin),
            None,
            "not live, nothing learned"
        );
        assert_eq!(flat.learn_missed(Factor::Voice), None);
        assert!(
            flat.enrolment()
                .face
                .as_ref()
                .unwrap()
                .profiles
                .iter()
                .all(|p| !p.learned),
            "the enrolment is untouched"
        );
    }

    #[test]
    fn the_enrolled_face_opens() {
        let l = faces_giving(Some(vec![a_face()]), Some(vec![1.0, 0.0]));
        assert!(l.verify_face(&busy_image()).allowed());
    }

    #[test]
    fn another_face_is_denied_with_its_score() {
        let l = faces_giving(Some(vec![a_face()]), Some(vec![0.0, 1.0]));
        match l.verify_face(&busy_image()) {
            Verdict::Denied(why) => assert!(why.contains("does not match"), "{why}"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn no_face_is_denied_with_the_reason() {
        let l = faces_giving(Some(vec![]), Some(vec![1.0, 0.0]));
        match l.verify_face(&busy_image()) {
            Verdict::Denied(why) => {
                assert!(why.contains("fake: nothing there"), "{why}");
                assert!(why.contains("well-lit"), "{why}");
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_flat_picture_is_denied_as_not_live() {
        let l = faces_giving(Some(vec![a_face()]), Some(vec![1.0, 0.0]));
        let flat = Image {
            width: 40,
            height: 40,
            rgb: vec![128; 40 * 40 * 3],
        };
        match l.verify_face(&flat) {
            Verdict::Denied(why) => assert!(why.contains("flat"), "{why}"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_failing_face_model_leaves_the_lock_closed() {
        let broken_detector = faces_giving(None, Some(vec![1.0, 0.0]));
        match broken_detector.verify_face(&busy_image()) {
            Verdict::Unavailable(why) => assert!(why.contains("detector broke"), "{why}"),
            other => panic!("{other:?}"),
        }
        let broken_recogniser = faces_giving(Some(vec![a_face()]), None);
        match broken_recogniser.verify_face(&busy_image()) {
            Verdict::Unavailable(why) => assert!(why.contains("recogniser broke"), "{why}"),
            other => panic!("{other:?}"),
        }
    }

    /// A fresh folder holding junk files named like the catalogue's models.
    fn junk_models_dir(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("voice-core-lock-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for role in [
            Role::FaceDetection,
            Role::FaceRecognition,
            Role::SpeakerRecognition,
        ] {
            let file = model_for(role).unwrap().file_name();
            std::fs::write(dir.join(file), b"not a model").unwrap();
        }
        dir
    }

    #[test]
    fn the_lock_reports_what_was_enrolled() {
        let enrolment = Enrolment {
            pin_hash: Some("hash".into()),
            ..Enrolment::default()
        };
        let l = lock(enrolment.clone());
        assert_eq!(*l.enrolment(), enrolment);
    }

    #[test]
    fn a_downloaded_model_file_is_found() {
        let dir = junk_models_dir("found");
        let path = model_file(&dir, Role::FaceDetection).unwrap();
        assert!(path.is_file());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn models_that_cannot_be_loaded_leave_the_lock_closed() {
        let dir = junk_models_dir("junk");
        let l = Lock::new(Enrolment::default(), dir.clone(), None, None, None);
        assert!(l.face_models().is_err());
        assert!(l.speaker_model().is_err());
        // The failure is remembered, not retried.
        assert!(l.face_models().is_err());
        assert!(l.speaker_model().is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_enrolled_voice_opens_and_another_does_not() {
        let faces = || FakeFaces {
            faces: Some(vec![]),
            embedding: None,
        };
        let same = faked(faces(), FakeVoice(Ok(vec![1.0, 0.0])));
        assert!(same.verify_voice(&[0.0; 16]).allowed());
        let other = faked(faces(), FakeVoice(Ok(vec![0.0, 1.0])));
        match other.verify_voice(&[0.0; 16]) {
            Verdict::Denied(why) => assert!(why.contains("does not match"), "{why}"),
            v => panic!("{v:?}"),
        }
    }

    #[test]
    fn too_little_speech_is_denied_with_advice() {
        let l = faked(
            FakeFaces {
                faces: Some(vec![]),
                embedding: None,
            },
            FakeVoice(Err(())),
        );
        match l.verify_voice(&[0.0; 16]) {
            Verdict::Denied(why) => assert!(why.contains("speaking clearly"), "{why}"),
            v => panic!("{v:?}"),
        }
    }

    #[test]
    fn an_enrolment_from_another_model_is_never_compared() {
        let mut e = enrolled(Role::FaceRecognition, vec![1.0, 0.0]);
        e.model = "some-older-model".into();
        let same = Embedding::new(vec![1.0, 0.0]).unwrap();
        match judge(&e, Role::FaceRecognition, &same, 0.3, "face") {
            Verdict::Unavailable(why) => assert!(why.contains("some-older-model"), "{why}"),
            other => panic!("{other:?}"),
        }
    }
}
