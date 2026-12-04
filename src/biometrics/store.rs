//! The enrolment: what the admin lock compares against. One small JSON file next to the config
//! (`admin_lock.json`), readable by you only, holding
//!
//! - the face and the voice as two lists of numbers (128 and 512), the average of the samples
//!   taken when you enrolled; no picture and no recording is kept;
//! - the PIN as an Argon2 hash;
//! - which models made the lists, because lists from another model cannot be compared.
//!
//! Delete the file ([`super::enrol::forget`], or by hand) and the lock forgets you; every check
//! then answers `Unavailable`, so whatever the app guards stays closed until you enrol again.

use super::Embedding;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// The file's name, in the same folder as `config.toml`.
pub const FILE_NAME: &str = "admin_lock.json";

/// What was enrolled. Any part can be missing: enrolling only a PIN is allowed.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Enrolment {
    /// The layout of this file, for reading older ones later.
    pub version: u32,
    /// The enrolled face, and the id of the catalogue model that made it.
    pub face: Option<Enrolled>,
    /// The enrolled voice, and the id of the catalogue model that made it.
    pub voice: Option<Enrolled>,
    /// The PIN's Argon2 hash (see [`super::pin`]).
    pub pin_hash: Option<String>,
}

/// An enrolled face or voice.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Enrolled {
    /// The catalogue id of the model that made it, e.g. `sface-2021dec`.
    pub model: String,
    /// The average of the samples taken.
    pub embedding: Embedding,
    /// How many samples it was made from.
    pub samples: usize,
    /// More enrolled variants (morning voice, another microphone), each compared on its own so a
    /// match against any of them counts. Older files have none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub profiles: Vec<Profile>,
}

/// One extra enrolled variant of a face or voice.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Profile {
    /// What the admin called it, e.g. `morning`.
    pub name: String,
    /// The average of its samples.
    pub embedding: Embedding,
    /// How many samples it was made from.
    pub samples: usize,
    /// Whether the app learned it from a near miss at an unlock another check confirmed, rather
    /// than the admin enrolling it.
    #[serde(default, skip_serializing_if = "is_false")]
    pub learned: bool,
}

#[allow(clippy::trivially_copy_pass_by_ref)]
fn is_false(b: &bool) -> bool {
    !*b
}

/// At most this many extra profiles are kept, so the enrolment cannot drift towards someone else
/// by piling up variants; adding one more replaces the oldest learned one, or else the oldest.
pub const MAX_PROFILES: usize = 8;

impl Enrolled {
    /// The closest match of `embedding` against the main enrolment and every profile.
    #[must_use]
    pub fn best_similarity(&self, embedding: &Embedding) -> f32 {
        self.profiles
            .iter()
            .map(|p| p.embedding.similarity(embedding))
            .fold(self.embedding.similarity(embedding), f32::max)
    }

    /// Add `profile`, replacing one of the same name. Past [`MAX_PROFILES`] the oldest learned
    /// profile goes first, so what the admin enrolled is kept longest.
    pub fn add_profile(&mut self, profile: Profile) {
        self.profiles.retain(|p| p.name != profile.name);
        self.profiles.push(profile);
        while self.profiles.len() > MAX_PROFILES {
            let oldest = self.profiles.iter().position(|p| p.learned).unwrap_or(0);
            self.profiles.remove(oldest);
        }
    }

    /// Keep `embedding`, a near miss that another check confirmed, as a learned profile.
    pub fn learn(&mut self, embedding: Embedding) {
        let next = self
            .profiles
            .iter()
            .filter_map(|p| p.name.strip_prefix("learned-")?.parse::<u32>().ok())
            .max()
            .map_or(1, |n| n + 1);
        self.add_profile(Profile {
            name: format!("learned-{next}"),
            embedding,
            samples: 1,
            learned: true,
        });
    }
}

impl Default for Enrolment {
    fn default() -> Self {
        Self {
            version: 1,
            face: None,
            voice: None,
            pin_hash: None,
        }
    }
}

impl Enrolment {
    /// Where the file lives: next to the config file.
    #[must_use]
    pub fn path() -> Option<PathBuf> {
        crate::storage::config_path().map(|config| config.with_file_name(FILE_NAME))
    }

    /// Whether anything was enrolled at all.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.face.is_none() && self.voice.is_none() && self.pin_hash.is_none()
    }

    /// Read the file at `path`; a missing file is an empty enrolment.
    ///
    /// # Errors
    ///
    /// Returns an error if the file exists but cannot be read or is not an enrolment.
    pub fn load_from(path: &Path) -> Result<Self> {
        match std::fs::read_to_string(path) {
            Ok(text) => serde_json::from_str(&text)
                .with_context(|| format!("{} is not a readable enrolment", path.display())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(e).with_context(|| format!("could not read {}", path.display())),
        }
    }

    /// Write the file at `path`, readable by you only, creating its folder.
    ///
    /// # Errors
    ///
    /// Returns an error if it cannot be written.
    pub fn save_to(&self, path: &Path) -> Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)
                .with_context(|| format!("could not create {}", dir.display()))?;
        }
        let text = serde_json::to_string_pretty(self)?;
        crate::storage::write_private(path, &text)
            .with_context(|| format!("could not write {}", path.display()))
    }

    /// Delete the file at `path`. Deleting a file that is not there is not an error.
    ///
    /// # Errors
    ///
    /// Returns an error if the file is there but cannot be deleted.
    pub fn forget_at(path: &Path) -> Result<bool> {
        match std::fs::remove_file(path) {
            Ok(()) => Ok(true),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
            Err(e) => Err(e).with_context(|| format!("could not delete {}", path.display())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Folder(PathBuf);

    impl Folder {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!(
                "voice-core-lock-{name}-{}-{:?}",
                std::process::id(),
                std::thread::current().id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            Self(dir)
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn enrolled() -> Enrolment {
        Enrolment {
            face: Some(Enrolled {
                model: "sface-2021dec".into(),
                embedding: Embedding::new(vec![1.0, 2.0, 2.0]).unwrap(),
                samples: 3,
                profiles: Vec::new(),
            }),
            voice: None,
            pin_hash: Some("$argon2id$v=19$m=19456,t=2,p=1$c2FsdA$aGFzaA".into()),
            ..Enrolment::default()
        }
    }

    #[test]
    fn it_survives_a_restart() {
        let folder = Folder::new("roundtrip");
        let path = folder.0.join(FILE_NAME);
        assert!(
            Enrolment::load_from(&path).unwrap().is_empty(),
            "nothing yet"
        );
        enrolled().save_to(&path).unwrap();
        assert_eq!(Enrolment::load_from(&path).unwrap(), enrolled());
    }

    #[cfg(unix)]
    #[test]
    fn only_you_can_read_it() {
        use std::os::unix::fs::PermissionsExt;
        let folder = Folder::new("private");
        let path = folder.0.join(FILE_NAME);
        enrolled().save_to(&path).unwrap();
        assert_eq!(
            std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o600
        );
    }

    #[test]
    fn forgetting_deletes_it_and_forgetting_twice_is_fine() {
        let folder = Folder::new("forget");
        let path = folder.0.join(FILE_NAME);
        enrolled().save_to(&path).unwrap();
        assert!(Enrolment::forget_at(&path).unwrap());
        assert!(!path.exists());
        assert!(!Enrolment::forget_at(&path).unwrap());
    }

    #[test]
    fn a_damaged_file_is_an_error_not_an_empty_enrolment() {
        let folder = Folder::new("damaged");
        let path = folder.0.join(FILE_NAME);
        std::fs::create_dir_all(&folder.0).unwrap();
        std::fs::write(&path, "{ not json").unwrap();
        // Treating it as empty would quietly unlock every protected profile.
        assert!(Enrolment::load_from(&path).is_err());
    }

    #[test]
    fn it_lives_next_to_the_config() {
        if let (Some(lock), Some(config)) = (Enrolment::path(), crate::storage::config_path()) {
            assert_eq!(lock.parent(), config.parent());
            assert_eq!(lock.file_name().unwrap(), FILE_NAME);
        }
    }

    fn profile(name: &str, values: Vec<f32>) -> Profile {
        Profile {
            name: name.into(),
            embedding: Embedding::new(values).unwrap(),
            samples: 3,
            learned: false,
        }
    }

    #[test]
    fn learned_profiles_are_numbered_and_dropped_before_enrolled_ones() {
        let mut voice = enrolled().face.unwrap();
        voice.add_profile(profile("glasses", vec![0.0, 1.0, 0.0]));
        for n in 0..=MAX_PROFILES {
            voice.learn(
                Embedding::new(vec![1.0, f32::from(u16::try_from(n).unwrap()), 1.0]).unwrap(),
            );
        }
        assert_eq!(voice.profiles.len(), MAX_PROFILES);
        assert_eq!(
            voice.profiles[0].name, "glasses",
            "the enrolled one is kept"
        );
        assert!(voice.profiles[1..].iter().all(|p| p.learned));
        // learned-1 and learned-2 went; the newest is learned-9.
        assert_eq!(voice.profiles[1].name, "learned-3");
        assert_eq!(voice.profiles.last().unwrap().name, "learned-9");
    }

    #[test]
    fn a_match_against_any_profile_counts() {
        let mut voice = enrolled().face.unwrap();
        voice.embedding = Embedding::new(vec![1.0, 0.0, 0.0]).unwrap();
        let morning = Embedding::new(vec![0.0, 1.0, 0.0]).unwrap();
        assert!(voice.best_similarity(&morning) < 0.01);
        voice.add_profile(profile("morning", vec![0.0, 1.0, 0.0]));
        assert!((voice.best_similarity(&morning) - 1.0).abs() < 1e-5);
        // The main enrolment still matches as before.
        let usual = Embedding::new(vec![1.0, 0.0, 0.0]).unwrap();
        assert!((voice.best_similarity(&usual) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn profiles_are_capped_and_replaced_by_name() {
        let mut voice = enrolled().face.unwrap();
        voice.add_profile(profile("morning", vec![0.0, 1.0, 0.0]));
        voice.add_profile(profile("morning", vec![0.0, 0.0, 1.0]));
        assert_eq!(voice.profiles.len(), 1);
        assert_eq!(
            voice.profiles[0].embedding,
            Embedding::new(vec![0.0, 0.0, 1.0]).unwrap()
        );
        for n in 0..MAX_PROFILES + 2 {
            voice.add_profile(profile(
                &format!("p{n}"),
                vec![1.0, f32::from(u16::try_from(n).unwrap()), 0.0],
            ));
        }
        assert_eq!(voice.profiles.len(), MAX_PROFILES);
        // The oldest went first.
        assert_eq!(voice.profiles[0].name, "p2");
    }

    #[test]
    fn profiles_survive_a_restart_and_older_files_still_read() {
        let folder = Folder::new("profiles");
        let path = folder.0.join(FILE_NAME);
        let mut saved = enrolled();
        saved
            .face
            .as_mut()
            .unwrap()
            .add_profile(profile("glasses", vec![0.0, 1.0, 0.0]));
        saved.save_to(&path).unwrap();
        assert_eq!(Enrolment::load_from(&path).unwrap(), saved);

        let old = r#"{"version":1,"face":null,"pin_hash":null,
            "voice":{"model":"campplus-en-voxceleb","embedding":[1.0,0.0],"samples":5}}"#;
        std::fs::write(&path, old).unwrap();
        let read = Enrolment::load_from(&path).unwrap();
        assert_eq!(read.voice.unwrap().profiles.len(), 0);
    }
}
