//! The PIN: a way in when the camera or the microphone cannot help (low light, no camera, a
//! cold, a headless session).
//!
//! Only a hash is kept, made with Argon2id and a random salt, so the file does not tell the PIN.
//! A PIN of a few digits can still be found by trying them all against a stolen file, which is
//! why the file is readable by you only and why a PIN is a fallback, not the lock itself.

use argon2::Argon2;
use argon2::password_hash::{PasswordHasher, PasswordVerifier, phc::PasswordHash};

/// The fewest digits a PIN may have.
pub const MIN_DIGITS: usize = 4;
/// The most digits a PIN may have.
pub const MAX_DIGITS: usize = 12;

/// Why a PIN was not accepted.
#[derive(Debug, PartialEq, Eq)]
pub enum PinError {
    /// Not between [`MIN_DIGITS`] and [`MAX_DIGITS`] digits, or something other than digits.
    Format,
    /// The hash could not be made or read.
    Hash(String),
}

impl std::fmt::Display for PinError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Format => write!(f, "a PIN is {MIN_DIGITS} to {MAX_DIGITS} digits"),
            Self::Hash(why) => write!(f, "the PIN could not be stored or checked: {why}"),
        }
    }
}

impl std::error::Error for PinError {}

fn well_formed(pin: &str) -> bool {
    (MIN_DIGITS..=MAX_DIGITS).contains(&pin.len()) && pin.bytes().all(|b| b.is_ascii_digit())
}

/// The hash to keep for `pin`.
///
/// # Errors
///
/// Returns [`PinError::Format`] for a PIN that is not 4 to 12 digits.
pub fn hash(pin: &str) -> Result<String, PinError> {
    if !well_formed(pin) {
        return Err(PinError::Format);
    }
    // A random salt is made for each hash (the `getrandom` feature, on by default).
    Argon2::default()
        .hash_password(pin.as_bytes())
        .map(|h| h.to_string())
        .map_err(|e| PinError::Hash(e.to_string()))
}

/// Whether `pin` is the one `stored` was made from. A malformed PIN or hash is simply wrong.
#[must_use]
pub fn matches(pin: &str, stored: &str) -> bool {
    if !well_formed(pin) {
        return false;
    }
    PasswordHash::new(stored).is_ok_and(|parsed| {
        Argon2::default()
            .verify_password(pin.as_bytes(), &parsed)
            .is_ok()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_right_pin_matches_and_others_do_not() {
        let stored = hash("2580").unwrap();
        assert!(matches("2580", &stored));
        assert!(!matches("2581", &stored));
        assert!(!matches("", &stored));
        assert!(!matches("2580 ", &stored));
    }

    #[test]
    fn the_hash_does_not_contain_the_pin_and_is_salted() {
        let (a, b) = (hash("123456").unwrap(), hash("123456").unwrap());
        assert!(!a.contains("123456"));
        assert_ne!(a, b, "a random salt each time");
        assert!(a.starts_with("$argon2id$"), "{a}");
    }

    #[test]
    fn only_4_to_12_digits_are_a_pin() {
        for bad in ["123", "1234567890123", "12a4", "12 34", "", "１２３４"] {
            assert_eq!(hash(bad), Err(PinError::Format), "{bad}");
        }
        assert!(hash("1234").is_ok() && hash("123456789012").is_ok());
    }

    #[test]
    fn a_damaged_hash_never_matches() {
        assert!(!matches("1234", "not a hash"));
        assert!(!matches("1234", ""));
    }

    /// A PIN hashed by another Argon2 implementation (Python's argon2-cffi, the reference C
    /// code) still matches: the stored format is the standard PHC string, so an enrolment made
    /// with an older version of the argon2 crate keeps working after an upgrade.
    #[test]
    fn a_pin_hashed_by_another_implementation_matches() {
        let elsewhere = "$argon2id$v=19$m=19456,t=2,p=1$WHe0N/tkxskcnZAIXKhDOA$HhgyVAu2D7P/ANRLeuaz0fx/p8tCY6agLfe/qUfJBBQ";
        assert!(matches("4711", elsewhere));
        assert!(!matches("4712", elsewhere));
    }
}
