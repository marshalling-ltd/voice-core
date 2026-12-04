//! The transcription worker: send it utterances, and read back each one's text, or why it was
//! dropped or failed, in the order they were sent.

use crate::transcribe::{TranscribeOptions, is_hallucination, strip_sounds, transcribe_audio};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};

/// One utterance waiting to be transcribed.
pub struct Job {
    pub id: usize,
    /// 16 kHz mono 16-bit WAV bytes.
    pub wav: Vec<u8>,
}

/// Result of transcribing one [`Job`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    /// Accepted text.
    Text { id: usize, text: String },
    /// Text rejected as a likely hallucination (may be empty).
    Dropped { id: usize, text: String },
    /// The request failed.
    Failed { id: usize, error: String },
}

impl Outcome {
    /// The id of the job this outcome belongs to.
    #[must_use]
    pub fn id(&self) -> usize {
        match self {
            Self::Text { id, .. } | Self::Dropped { id, .. } | Self::Failed { id, .. } => *id,
        }
    }
}

/// Start a worker that transcribes jobs one at a time, so outcomes arrive in the order the
/// jobs were sent. The worker stops when the returned sender is dropped.
#[must_use]
pub fn spawn_transcriber(
    client: reqwest::Client,
    opts: TranscribeOptions,
) -> (UnboundedSender<Job>, UnboundedReceiver<Outcome>) {
    let (job_tx, mut job_rx) = unbounded_channel::<Job>();
    let (out_tx, out_rx) = unbounded_channel::<Outcome>();
    tokio::spawn(async move {
        while let Some(job) = job_rx.recv().await {
            let id = job.id;
            let outcome = match transcribe_audio(&client, &job.wav, &opts).await {
                Ok(text) => {
                    let heard = text.trim().to_string();
                    // Coughs, sniffs and bangs are not part of what was said.
                    let said = strip_sounds(&heard);
                    if is_hallucination(&said) {
                        Outcome::Dropped { id, text: heard }
                    } else {
                        Outcome::Text { id, text: said }
                    }
                }
                Err(e) => Outcome::Failed {
                    id,
                    error: format!("{e:#}"),
                },
            };
            if out_tx.send(outcome).is_err() {
                break;
            }
        }
    });
    (job_tx, out_rx)
}
