//! Judging a spoken answer: was it right, close or wrong?
//!
//! An app asks an [`Evaluator`] with an [`EvalRequest`]. [`ExactMatch`] is the plain word-match
//! rule that always works without a model. [`WithFallback`] wraps any other evaluator with a hard
//! time limit, so a slow or broken model never blocks the app: on a timeout or an error the
//! caller quietly gets the [`ExactMatch`] answer instead, and the reason is kept for logs.

use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// How good an answer was.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    Right,
    /// Nearly there: worth a hint and another try.
    Close,
    Wrong,
}

/// The verdict, with an optional hint to say to the learner.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvalResult {
    pub verdict: Verdict,
    pub hint: Option<String>,
}

impl EvalResult {
    /// A verdict with no hint.
    #[must_use]
    pub fn plain(verdict: Verdict) -> Self {
        Self {
            verdict,
            hint: None,
        }
    }
}

/// What to judge.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EvalRequest {
    /// The answers that count as right; any one of them is enough.
    pub expected: Vec<String>,
    /// What the learner said, as transcribed.
    pub heard: String,
    /// The language of the answer, such as `hr` or `en`.
    pub language: Option<String>,
    /// How the hint should sound, such as `gentle, for a six year old`.
    pub tone: Option<String>,
    /// Extra notes for the judge, such as `the article does not matter`.
    pub notes: Option<String>,
}

/// Why an evaluator gave no verdict.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EvalError {
    /// The judge did not answer within the time limit.
    Timeout(Duration),
    /// The judge could not be reached or stopped while working.
    Unavailable(String),
    /// The judge answered something that is not a verdict.
    BadReply(String),
}

impl std::fmt::Display for EvalError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Timeout(limit) => write!(f, "no verdict within {} ms", limit.as_millis()),
            Self::Unavailable(why) => write!(f, "the answer judge is unavailable: {why}"),
            Self::BadReply(reply) => {
                write!(f, "the answer judge replied without a verdict: {reply}")
            }
        }
    }
}

impl std::error::Error for EvalError {}

/// Something that judges answers.
pub trait Evaluator: Send + Sync {
    /// The verdict on `req`.
    ///
    /// # Errors
    /// When no verdict could be made; see [`EvalError`].
    fn evaluate(&self, req: &EvalRequest) -> Result<EvalResult, EvalError>;
}

/// The words of a sentence, without capitals or punctuation: `Hello, bunny!` is `hello bunny`.
fn words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(str::to_string)
        .collect()
}

/// Right when what was heard has one of the expected answers in it, as whole words in order;
/// otherwise wrong. Never close, never fails, needs no model.
#[derive(Debug, Clone, Copy, Default)]
pub struct ExactMatch;

impl ExactMatch {
    /// Whether `heard` has one of the `expected` answers in it, as whole words in order.
    #[must_use]
    pub fn matches(heard: &str, expected: &[String]) -> bool {
        let heard = words(heard);
        expected.iter().any(|answer| {
            let answer = words(answer);
            !answer.is_empty()
                && heard
                    .windows(answer.len())
                    .any(|said| said == answer.as_slice())
        })
    }

    /// The verdict on `req`, without the `Result` wrapper.
    #[must_use]
    pub fn judge(req: &EvalRequest) -> EvalResult {
        EvalResult::plain(if Self::matches(&req.heard, &req.expected) {
            Verdict::Right
        } else {
            Verdict::Wrong
        })
    }
}

impl Evaluator for ExactMatch {
    fn evaluate(&self, req: &EvalRequest) -> Result<EvalResult, EvalError> {
        Ok(Self::judge(req))
    }
}

/// Any evaluator with a hard time limit and [`ExactMatch`] behind it.
///
/// The inner evaluator runs on its own thread; if it is late, its answer is dropped when it
/// finally comes. Never returns an error.
pub struct WithFallback<E> {
    inner: Arc<E>,
    limit: Duration,
    last_fallback: Mutex<Option<EvalError>>,
}

impl<E: Evaluator + 'static> WithFallback<E> {
    #[must_use]
    pub fn new(inner: E, limit: Duration) -> Self {
        Self {
            inner: Arc::new(inner),
            limit,
            last_fallback: Mutex::new(None),
        }
    }

    /// Why the last answer came from [`ExactMatch`], or `None` when the inner evaluator gave it.
    pub fn last_fallback(&self) -> Option<EvalError> {
        self.last_fallback
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    fn ask_inner(&self, req: &EvalRequest) -> Result<EvalResult, EvalError> {
        let (send, receive) = mpsc::channel();
        let inner = Arc::clone(&self.inner);
        let req = req.clone();
        std::thread::Builder::new()
            .name("answer-judge".into())
            .spawn(move || {
                // The receiver is gone after a timeout; a late answer has nowhere to go.
                let _ = send.send(inner.evaluate(&req));
            })
            .map_err(|e| EvalError::Unavailable(e.to_string()))?;
        match receive.recv_timeout(self.limit) {
            Ok(result) => result,
            Err(mpsc::RecvTimeoutError::Timeout) => Err(EvalError::Timeout(self.limit)),
            Err(mpsc::RecvTimeoutError::Disconnected) => Err(EvalError::Unavailable(
                "the judge stopped without a verdict".into(),
            )),
        }
    }
}

impl<E: Evaluator + 'static> Evaluator for WithFallback<E> {
    fn evaluate(&self, req: &EvalRequest) -> Result<EvalResult, EvalError> {
        let (result, why) = match self.ask_inner(req) {
            Ok(result) => (result, None),
            Err(why) => (ExactMatch::judge(req), Some(why)),
        };
        *self
            .last_fallback
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = why;
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn ask(expected: &[&str], heard: &str) -> EvalRequest {
        EvalRequest {
            expected: expected.iter().map(ToString::to_string).collect(),
            heard: heard.into(),
            ..EvalRequest::default()
        }
    }

    struct Fixed(EvalResult);
    impl Evaluator for Fixed {
        fn evaluate(&self, _: &EvalRequest) -> Result<EvalResult, EvalError> {
            Ok(self.0.clone())
        }
    }

    struct Slow(Duration);
    impl Evaluator for Slow {
        fn evaluate(&self, _: &EvalRequest) -> Result<EvalResult, EvalError> {
            std::thread::sleep(self.0);
            Ok(EvalResult::plain(Verdict::Close))
        }
    }

    struct Failing;
    impl Evaluator for Failing {
        fn evaluate(&self, _: &EvalRequest) -> Result<EvalResult, EvalError> {
            Err(EvalError::Unavailable("no model".into()))
        }
    }

    struct Panicking;
    impl Evaluator for Panicking {
        fn evaluate(&self, _: &EvalRequest) -> Result<EvalResult, EvalError> {
            panic!("the judge fell over")
        }
    }

    const LIMIT: Duration = Duration::from_millis(200);

    #[test]
    fn exact_match_finds_whole_words_in_order() {
        let right = |expected: &[&str], heard| ExactMatch::judge(&ask(expected, heard)).verdict;
        assert_eq!(right(&["mačka"], "To je mačka!"), Verdict::Right);
        assert_eq!(right(&["red apple"], "a RED, apple"), Verdict::Right);
        assert_eq!(right(&["cat", "kitten"], "a kitten"), Verdict::Right);
        assert_eq!(right(&["cat"], "category"), Verdict::Wrong);
        assert_eq!(right(&["red apple"], "apple red"), Verdict::Wrong);
        assert_eq!(right(&["", "!"], "anything"), Verdict::Wrong);
        assert_eq!(right(&[], "anything"), Verdict::Wrong);
        assert_eq!(right(&["cat"], ""), Verdict::Wrong);
    }

    #[test]
    fn exact_match_never_fails() {
        assert!(ExactMatch.evaluate(&ask(&["x"], "y")).is_ok());
    }

    #[test]
    fn right_close_and_wrong_pass_through() {
        for verdict in [Verdict::Right, Verdict::Close, Verdict::Wrong] {
            let answer = EvalResult {
                verdict,
                hint: Some("try again".into()),
            };
            let judge = WithFallback::new(Fixed(answer.clone()), LIMIT);
            assert_eq!(judge.evaluate(&ask(&["cat"], "dog")), Ok(answer));
            assert_eq!(judge.last_fallback(), None);
        }
    }

    #[test]
    fn slow_judge_falls_back_within_the_limit() {
        let judge = WithFallback::new(Slow(Duration::from_secs(5)), LIMIT);
        let started = Instant::now();
        let result = judge.evaluate(&ask(&["cat"], "a cat"));
        assert!(started.elapsed() < LIMIT * 3);
        assert_eq!(result, Ok(EvalResult::plain(Verdict::Right)));
        assert_eq!(judge.last_fallback(), Some(EvalError::Timeout(LIMIT)));
    }

    #[test]
    fn failing_judge_falls_back_without_an_error() {
        let judge = WithFallback::new(Failing, LIMIT);
        assert_eq!(
            judge.evaluate(&ask(&["cat"], "dog")),
            Ok(EvalResult::plain(Verdict::Wrong))
        );
        assert_eq!(
            judge.last_fallback(),
            Some(EvalError::Unavailable("no model".into()))
        );
    }

    #[test]
    fn panicking_judge_falls_back_without_an_error() {
        let judge = WithFallback::new(Panicking, LIMIT);
        assert_eq!(
            judge.evaluate(&ask(&["cat"], "a cat")),
            Ok(EvalResult::plain(Verdict::Right))
        );
        assert!(matches!(
            judge.last_fallback(),
            Some(EvalError::Unavailable(_))
        ));
    }

    #[test]
    fn a_good_answer_after_a_fallback_clears_the_reason() {
        struct Flaky(Mutex<bool>);
        impl Evaluator for Flaky {
            fn evaluate(&self, _: &EvalRequest) -> Result<EvalResult, EvalError> {
                let mut failed = self.0.lock().unwrap();
                if *failed {
                    Ok(EvalResult::plain(Verdict::Close))
                } else {
                    *failed = true;
                    Err(EvalError::BadReply("maybe".into()))
                }
            }
        }
        let judge = WithFallback::new(Flaky(Mutex::new(false)), LIMIT);
        judge.evaluate(&ask(&["cat"], "dog")).unwrap();
        assert!(judge.last_fallback().is_some());
        judge.evaluate(&ask(&["cat"], "dog")).unwrap();
        assert_eq!(judge.last_fallback(), None);
    }
}
