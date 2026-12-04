//! The admin lock: is this the enrolled admin? Checked by face, by voice, or by PIN when neither
//! works (low light, no camera, a cold). The app decides when to ask, for example a face when
//! something guarded is opened and the voice on every spoken request while it stays open.
//!
//! Everything runs inside this program, on this machine: the camera frame, the recording and the
//! enrolled face and voice never leave it, and are not kept beyond the check that uses them.
//! What is kept is the enrolment ([`store`]): two short lists of numbers and a PIN hash, in a
//! file only you can read.
//!
//! What it does not do: it is not proof against a printed photo, a video of you, or a recording
//! of your voice. It keeps a child or a colleague out of what the app guards; it does not stop a
//! determined attacker. How it decides is in `docs/architecture.md`.
//!
//! The models (see `models.toml`, role `face-detection`, `face-recognition`,
//! `speaker-recognition`) are ONNX files run with `tract`, which is pure Rust, so the lock works
//! the same on Linux, Apple Silicon and Intel Macs, with nothing to install.

pub mod camera;
pub mod enrol;
pub mod face;
pub mod fbank;
pub mod lock;
pub mod pin;
pub mod store;
pub mod voice;

/// A face or a voice as a direction in space: a vector of length one, so that how alike two of
/// them are is the cosine of the angle between them, from -1 (opposite) to 1 (the same).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(try_from = "Vec<f32>", into = "Vec<f32>")]
pub struct Embedding(Vec<f32>);

/// Why a list of numbers is not an embedding.
#[derive(Debug, PartialEq, Eq)]
pub enum EmbeddingError {
    /// No numbers, or all of them zero: there is no direction.
    Empty,
    /// A number that is not finite (a NaN or an infinity), which a broken model produces.
    NotFinite,
}

impl std::fmt::Display for EmbeddingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty => write!(f, "the embedding is empty or zero"),
            Self::NotFinite => write!(f, "the embedding has a number that is not finite"),
        }
    }
}

impl std::error::Error for EmbeddingError {}

impl Embedding {
    /// Normalise `values` to length one.
    ///
    /// # Errors
    ///
    /// Returns [`EmbeddingError`] if there is nothing to normalise or a value is not finite.
    pub fn new(values: Vec<f32>) -> Result<Self, EmbeddingError> {
        if values.iter().any(|v| !v.is_finite()) {
            return Err(EmbeddingError::NotFinite);
        }
        let norm = values.iter().map(|v| v * v).sum::<f32>().sqrt();
        if values.is_empty() || norm == 0.0 {
            return Err(EmbeddingError::Empty);
        }
        Ok(Self(values.into_iter().map(|v| v / norm).collect()))
    }

    /// How alike two embeddings are, from -1 to 1. Embeddings of different lengths come from
    /// different models and are not alike at all.
    #[must_use]
    pub fn similarity(&self, other: &Self) -> f32 {
        if self.0.len() != other.0.len() {
            return -1.0;
        }
        // Four lanes let the compiler vectorise the dot product.
        let mut lanes = [0.0_f32; 4];
        let (a, a_tail) = self.0.as_chunks::<4>();
        let (b, b_tail) = other.0.as_chunks::<4>();
        let tail: f32 = a_tail.iter().zip(b_tail).map(|(x, y)| x * y).sum();
        for (x, y) in a.iter().zip(b) {
            for i in 0..4 {
                lanes[i] += x[i] * y[i];
            }
        }
        lanes.iter().sum::<f32>() + tail
    }

    /// The direction of several embeddings together: what enrolment keeps from its samples.
    ///
    /// # Errors
    ///
    /// Returns [`EmbeddingError::Empty`] if there are none, or they have different lengths, or
    /// they cancel out.
    pub fn mean(all: &[Self]) -> Result<Self, EmbeddingError> {
        let Some(first) = all.first() else {
            return Err(EmbeddingError::Empty);
        };
        if all.iter().any(|e| e.0.len() != first.0.len()) {
            return Err(EmbeddingError::Empty);
        }
        let mut sum = vec![0.0; first.0.len()];
        for e in all {
            for (s, v) in sum.iter_mut().zip(&e.0) {
                *s += v;
            }
        }
        Self::new(sum)
    }

    /// How many numbers it has; it tells which model made it.
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Never true: an embedding always has numbers. (For clippy's `len_without_is_empty`.)
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl TryFrom<Vec<f32>> for Embedding {
    type Error = EmbeddingError;

    fn try_from(values: Vec<f32>) -> Result<Self, EmbeddingError> {
        Self::new(values)
    }
}

impl From<Embedding> for Vec<f32> {
    fn from(e: Embedding) -> Self {
        e.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_embedding_has_length_one() {
        let e = Embedding::new(vec![3.0, 4.0]).unwrap();
        assert!((e.similarity(&e) - 1.0).abs() < 1e-6);
        assert_eq!(Vec::<f32>::from(e), vec![0.6, 0.8]);
    }

    #[test]
    fn similarity_runs_from_opposite_to_the_same() {
        let a = Embedding::new(vec![1.0, 0.0]).unwrap();
        let b = Embedding::new(vec![0.0, 2.0]).unwrap();
        let c = Embedding::new(vec![-5.0, 0.0]).unwrap();
        assert!(a.similarity(&b).abs() < 1e-6, "at right angles");
        assert!((a.similarity(&c) + 1.0).abs() < 1e-6, "opposite");
    }

    #[test]
    fn similarity_matches_a_plain_dot_product_at_any_length() {
        for len in [1_u16, 3, 4, 5, 7, 8, 13, 128, 131] {
            let a = Embedding::new((0..len).map(|i| f32::from(i).sin() + 1.5).collect()).unwrap();
            let b = Embedding::new((0..len).map(|i| (f32::from(i) * 0.7).cos() + 0.3).collect())
                .unwrap();
            let plain: f32 = a.0.iter().zip(&b.0).map(|(x, y)| x * y).sum();
            assert!(
                (a.similarity(&b) - plain).abs() < 1e-5,
                "length {len}: lanes and tail agree with the plain sum"
            );
        }
    }

    #[test]
    fn embeddings_from_different_models_never_match() {
        let a = Embedding::new(vec![1.0, 0.0]).unwrap();
        let b = Embedding::new(vec![1.0, 0.0, 0.0]).unwrap();
        assert!((a.similarity(&b) + 1.0).abs() < 1e-6);
    }

    #[test]
    fn nothing_and_broken_numbers_are_not_embeddings() {
        assert_eq!(Embedding::new(vec![]), Err(EmbeddingError::Empty));
        assert_eq!(Embedding::new(vec![0.0, 0.0]), Err(EmbeddingError::Empty));
        assert_eq!(
            Embedding::new(vec![1.0, f32::NAN]),
            Err(EmbeddingError::NotFinite)
        );
        assert_eq!(
            Embedding::new(vec![f32::INFINITY]),
            Err(EmbeddingError::NotFinite)
        );
    }

    #[test]
    fn the_mean_points_between_its_samples() {
        let a = Embedding::new(vec![1.0, 0.0]).unwrap();
        let b = Embedding::new(vec![0.0, 1.0]).unwrap();
        let m = Embedding::mean(&[a.clone(), b.clone()]).unwrap();
        assert!((m.similarity(&a) - m.similarity(&b)).abs() < 1e-6);
        assert!(m.similarity(&a) > 0.7);
        assert_eq!(Embedding::mean(&[]), Err(EmbeddingError::Empty));
        let c = Embedding::new(vec![-1.0, 0.0]).unwrap();
        assert_eq!(
            Embedding::mean(&[a, c]),
            Err(EmbeddingError::Empty),
            "they cancel out"
        );
    }

    #[test]
    fn it_is_saved_as_a_plain_list_and_checked_when_read() {
        let e = Embedding::new(vec![3.0, 4.0]).unwrap();
        let json = serde_json::to_string(&e).unwrap();
        assert_eq!(json, "[0.6,0.8]");
        assert_eq!(serde_json::from_str::<Embedding>(&json).unwrap(), e);
        assert!(serde_json::from_str::<Embedding>("[0.0,0.0]").is_err());
    }
}
