//! Helpers for tests that talk to a mock HTTP server on a local port.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::oneshot;

/// Serve one canned response on a free local port.
///
/// Returns the server's base URL (for example `http://127.0.0.1:41234`) and a channel that
/// yields the raw text of the request that arrived, so a test can check which path and which
/// body the client really sent.
///
/// # Panics
///
/// Panics if no local port can be bound, which fails the test.
pub async fn capture_once(
    content_type: &'static str,
    body: impl Into<String>,
) -> (String, oneshot::Receiver<String>) {
    let body: String = body.into();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let (tx, rx) = oneshot::channel();
    tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut request = Vec::new();
        let mut buf = vec![0u8; 16 * 1024];
        // Read until the client has been quiet for a moment: the whole request has arrived.
        while let Ok(Ok(n)) =
            tokio::time::timeout(std::time::Duration::from_millis(200), socket.read(&mut buf)).await
        {
            if n == 0 {
                break;
            }
            request.extend_from_slice(&buf[..n]);
        }
        let head = format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nContent-Type: {content_type}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        let _ = socket.write_all(head.as_bytes()).await;
        let _ = socket.write_all(body.as_bytes()).await;
        let _ = tx.send(String::from_utf8_lossy(&request).to_string());
    });
    (base, rx)
}

/// How [`serve_file`] behaves.
#[derive(Clone, Copy, Debug, Default)]
pub struct Behaviour {
    /// Ignore `Range` headers and always send the whole file, like a server without range
    /// support.
    pub ignore_range: bool,
    /// On the first request only, send this many body bytes and then drop the connection,
    /// like a download that is interrupted.
    pub cut_first_after: Option<usize>,
    /// Answer every request with this status and no body.
    pub status: Option<u16>,
}

/// A local server holding one file, which remembers the requests it received.
pub struct FileServer {
    /// The address of the file.
    pub url: String,
    heads: Arc<Mutex<Vec<String>>>,
}

impl FileServer {
    /// How many requests arrived.
    ///
    /// # Panics
    ///
    /// Panics if the record is poisoned, which fails the test.
    #[must_use]
    pub fn request_count(&self) -> usize {
        self.heads.lock().unwrap().len()
    }

    /// The first byte asked for by each request: `None` for a request without a `Range`.
    ///
    /// # Panics
    ///
    /// Panics if the record is poisoned, which fails the test.
    #[must_use]
    pub fn range_starts(&self) -> Vec<Option<u64>> {
        self.heads
            .lock()
            .unwrap()
            .iter()
            .map(|h| range_start(h))
            .collect()
    }
}

/// The start of `Range: bytes=START-` in a request head.
fn range_start(head: &str) -> Option<u64> {
    head.lines()
        .find_map(|l| {
            l.to_ascii_lowercase()
                .strip_prefix("range: bytes=")
                .map(str::to_string)
        })
        .and_then(|v| v.split('-').next()?.trim().parse().ok())
}

/// Serve `body` at a free local port, honouring `Range` requests like a real file server.
///
/// # Panics
///
/// Panics if no local port can be bound, which fails the test.
pub async fn serve_file(body: Vec<u8>, behaviour: Behaviour) -> FileServer {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/models/file.bin", listener.local_addr().unwrap());
    let heads = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::new(AtomicUsize::new(0));
    let recorded = Arc::clone(&heads);
    tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                return;
            };
            let (body, heads, seen) = (body.clone(), Arc::clone(&recorded), Arc::clone(&seen));
            tokio::spawn(async move {
                let mut head = Vec::new();
                let mut buf = [0u8; 4096];
                while !head.windows(4).any(|w| w == b"\r\n\r\n") {
                    match socket.read(&mut buf).await {
                        Ok(0) | Err(_) => return,
                        Ok(n) => head.extend_from_slice(&buf[..n]),
                    }
                }
                let head = String::from_utf8_lossy(&head).to_string();
                let first = seen.fetch_add(1, Ordering::SeqCst) == 0;
                let start = range_start(&head).filter(|_| !behaviour.ignore_range);
                heads.lock().unwrap().push(head);
                let len = body.len();
                let (status, extra, slice): (String, String, &[u8]) =
                    match (behaviour.status, start) {
                        (Some(code), _) => (format!("{code} Error"), String::new(), &[]),
                        (None, Some(s)) if usize::try_from(s).is_ok_and(|s| s >= len) => (
                            "416 Range Not Satisfiable".into(),
                            format!("Content-Range: bytes */{len}\r\n"),
                            &[],
                        ),
                        (None, Some(s)) => {
                            let s = usize::try_from(s).unwrap();
                            (
                                "206 Partial Content".into(),
                                format!("Content-Range: bytes {s}-{}/{len}\r\n", len - 1),
                                &body[s..],
                            )
                        }
                        (None, None) => ("200 OK".into(), String::new(), &body[..]),
                    };
                let reply = format!(
                    "HTTP/1.1 {status}\r\n{extra}Content-Length: {}\r\nConnection: close\r\n\r\n",
                    slice.len()
                );
                let _ = socket.write_all(reply.as_bytes()).await;
                let cut = behaviour
                    .cut_first_after
                    .filter(|_| first && behaviour.status.is_none());
                let send = cut.map_or(slice.len(), |c| c.min(slice.len()));
                let _ = socket.write_all(&slice[..send]).await;
                let _ = socket.flush().await;
            });
        }
    });
    FileServer { url, heads }
}

/// How [`serve_chat_stream`] answers.
#[derive(Clone, Copy, Debug)]
pub struct ChatStream {
    /// Wait before the first token, as a model that is slow to start.
    pub first_token_after: std::time::Duration,
    /// Wait between the first token and the end of the first sentence.
    pub first_sentence_after: std::time::Duration,
}

/// A local chat server that streams a reply of two short sentences with known delays, so that
/// timing code can be tested against times it can predict. It counts the requests it served.
///
/// # Panics
///
/// Panics if no local port can be bound, which fails the test.
pub async fn serve_chat_stream(behaviour: ChatStream) -> (String, Arc<AtomicUsize>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!(
        "http://{}/v1/chat/completions",
        listener.local_addr().unwrap()
    );
    let served = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&served);
    tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                return;
            };
            let count = Arc::clone(&count);
            tokio::spawn(async move {
                let mut buf = [0u8; 8192];
                let _ = socket.read(&mut buf).await;
                count.fetch_add(1, Ordering::SeqCst);
                let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
                let _ = socket.write_all(head.as_bytes()).await;
                let chunk = |text: &str| {
                    format!("data: {{\"choices\":[{{\"delta\":{{\"content\":\"{text}\"}}}}]}}\n\n")
                };
                tokio::time::sleep(behaviour.first_token_after).await;
                let _ = socket.write_all(chunk("Octopuses").as_bytes()).await;
                let _ = socket.flush().await;
                tokio::time::sleep(behaviour.first_sentence_after).await;
                let _ = socket
                    .write_all(chunk(" have three hearts. They").as_bytes())
                    .await;
                let _ = socket.write_all(chunk(" are clever.").as_bytes()).await;
                let _ = socket.write_all(b"data: [DONE]\n\n").await;
                let _ = socket.flush().await;
            });
        }
    });
    (url, served)
}

/// A local server that answers its requests in turn with `responses` (status and JSON body) and
/// records the body of every request, for tests of a conversation with a server.
///
/// # Panics
///
/// Panics if no local port can be bound, which fails the test.
pub async fn serve_in_turn(responses: Vec<(u16, String)>) -> (String, Arc<Mutex<Vec<String>>>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let bodies = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&bodies);
    tokio::spawn(async move {
        for (status, body) in responses {
            let Ok((mut socket, _)) = listener.accept().await else {
                return;
            };
            let mut request = Vec::new();
            let mut buf = vec![0u8; 16 * 1024];
            // The head, then as many body bytes as it says.
            let (head_end, length) = loop {
                let Ok(n) = socket.read(&mut buf).await else {
                    return;
                };
                if n == 0 {
                    return;
                }
                request.extend_from_slice(&buf[..n]);
                if let Some(end) = request.windows(4).position(|w| w == b"\r\n\r\n") {
                    let head = String::from_utf8_lossy(&request[..end]).to_lowercase();
                    let length = head
                        .lines()
                        .find_map(|l| l.strip_prefix("content-length:"))
                        .and_then(|v| v.trim().parse::<usize>().ok())
                        .unwrap_or(0);
                    break (end + 4, length);
                }
            };
            while request.len() < head_end + length {
                let Ok(n) = socket.read(&mut buf).await else {
                    return;
                };
                if n == 0 {
                    break;
                }
                request.extend_from_slice(&buf[..n]);
            }
            seen.lock()
                .unwrap()
                .push(String::from_utf8_lossy(&request[head_end..]).to_string());
            let head = format!(
                "HTTP/1.1 {status} X\r\nContent-Length: {}\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n",
                body.len()
            );
            let _ = socket.write_all(head.as_bytes()).await;
            let _ = socket.write_all(body.as_bytes()).await;
        }
    });
    (base, bodies)
}
