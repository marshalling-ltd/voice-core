//! Best-effort model loading, never automatic prompt/KV eviction for already-loaded models.

use serde_json::{Value, json};
use std::time::Duration;
use tokio::task::JoinHandle;

const DEBOUNCE: Duration = Duration::from_millis(500);
const PROBE_TIMEOUT: Duration = Duration::from_secs(3);
const LOAD_TIMEOUT: Duration = Duration::from_secs(60);

/// Own exactly one warmup; changing selection or starting foreground work aborts it.
#[derive(Default)]
pub struct Warmup {
    task: Option<JoinHandle<()>>,
}

impl Warmup {
    /// Whether a warmup is waiting or running. For tests.
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub fn scheduled(&self) -> bool {
        self.task.as_ref().is_some_and(|task| !task.is_finished())
    }

    pub fn cancel(&mut self) {
        if let Some(task) = self.task.take() {
            task.abort();
        }
    }

    pub fn schedule(
        &mut self,
        enabled: bool,
        eligible: bool,
        client: &reqwest::Client,
        model: Option<&str>,
        chat_url: &str,
    ) {
        self.cancel();
        if !enabled || !eligible {
            return;
        }
        let Some(model) = model else {
            return;
        };
        let Some(base) = local_base(chat_url) else {
            return;
        };
        let (client, model, url) = (client.clone(), model.to_string(), chat_url.to_string());
        self.task = Some(tokio::spawn(async move {
            tokio::time::sleep(DEBOUNCE).await;
            if known_unloaded(&client, &base, &model).await {
                // No history, tools, user text or devices. No retry and no stored answer.
                let _ = client
                    .post(url)
                    .timeout(LOAD_TIMEOUT)
                    .json(&json!({
                        "model": model, "messages": [{"role": "user", "content": "Ready"}],
                        "max_tokens": 1, "stream": false,
                        "chat_template_kwargs": {"enable_thinking": false}
                    }))
                    .send()
                    .await;
            }
        }));
    }
}

impl Drop for Warmup {
    fn drop(&mut self) {
        self.cancel();
    }
}

fn local_base(chat_url: &str) -> Option<String> {
    let url = reqwest::Url::parse(chat_url).ok()?;
    let local = url.host_str().is_some_and(|host| {
        host.eq_ignore_ascii_case("localhost")
            || host
                .trim_matches(['[', ']'])
                .parse::<std::net::IpAddr>()
                .is_ok_and(|ip| ip.is_loopback())
    });
    if !local
        || !matches!(url.scheme(), "http" | "https")
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return None;
    }
    chat_url
        .strip_suffix("/v1/chat/completions")
        .map(str::to_string)
}

async fn probe(client: &reqwest::Client, url: String) -> Option<Value> {
    let response = client.get(url).timeout(PROBE_TIMEOUT).send().await.ok()?;
    if !response.status().is_success() {
        return None;
    }
    response.json().await.ok()
}

/// True only when llama-swap lists the model and `/running` positively shows it is not loaded.
/// Probe HTTP failures, redirects (with a no-follow client), malformed JSON, missing `model`
/// fields, unknown owners, or a loaded entry all mean "unknown / do not warm" — never guess.
async fn known_unloaded(client: &reqwest::Client, base: &str, model: &str) -> bool {
    let Some(models) = probe(client, format!("{base}/v1/models")).await else {
        return false;
    };
    let Some(entries) = models["data"].as_array() else {
        return false;
    };
    if !entries
        .iter()
        .any(|m| m["id"] == model && m["owned_by"] == "llama-swap")
    {
        return false;
    }
    let Some(running) = probe(client, format!("{base}/running")).await else {
        return false;
    };
    let Some(running) = running["running"].as_array() else {
        return false;
    };
    // A malformed response is unknown, not proof that anything is unloaded.
    running
        .iter()
        .all(|entry| entry["model"].as_str().is_some_and(|name| name != model))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    /// How the mock answers a single path.
    #[derive(Clone)]
    enum Answer {
        Json(u16, Value),
        /// `Location` points at `target`; body empty. Status defaults to 302.
        Redirect(String),
        /// Hold the socket open for `delay` before writing a JSON body (simulates slow load).
        SlowJson(Duration, Value),
    }

    /// Read a full HTTP/1.1 request: headers, then exactly `Content-Length` body bytes.
    async fn read_http_request(socket: &mut tokio::net::TcpStream) -> Option<Vec<u8>> {
        let mut request = Vec::new();
        let mut buf = vec![0u8; 16 * 1024];
        let (head_end, length) = loop {
            let n = socket.read(&mut buf).await.ok()?;
            if n == 0 {
                return None;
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
            // Pathological headers: give up rather than grow without bound.
            if request.len() > 64 * 1024 {
                return None;
            }
        };
        while request.len() < head_end + length {
            let n = socket.read(&mut buf).await.ok()?;
            if n == 0 {
                break;
            }
            request.extend_from_slice(&buf[..n]);
        }
        Some(request)
    }

    fn path_of(request: &[u8]) -> String {
        let head = String::from_utf8_lossy(request);
        head.split_whitespace()
            .nth(1)
            .unwrap_or("")
            .split('?')
            .next()
            .unwrap_or("")
            .to_string()
    }

    fn method_of(request: &[u8]) -> String {
        String::from_utf8_lossy(request)
            .split_whitespace()
            .next()
            .unwrap_or("")
            .to_string()
    }

    /// Loopback mock that records complete requests and answers by path.
    ///
    /// Stops after `max_requests` complete requests, ignoring short EOF probes.
    /// Each test runtime owns the task's lifetime.
    async fn server(
        models: Answer,
        running: Answer,
        chat: Answer,
    ) -> (String, Arc<Mutex<Vec<String>>>) {
        server_with_limit(models, running, chat, 32).await
    }

    async fn server_with_limit(
        models: Answer,
        running: Answer,
        chat: Answer,
        max_requests: usize,
    ) -> (String, Arc<Mutex<Vec<String>>>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let calls = Arc::new(Mutex::new(Vec::new()));
        let recorded = Arc::clone(&calls);
        tokio::spawn(async move {
            let mut served = 0usize;
            while served < max_requests {
                let Ok((mut socket, _)) = listener.accept().await else {
                    break;
                };
                let Some(request) = read_http_request(&mut socket).await else {
                    continue;
                };
                served += 1;
                let path = path_of(&request);
                recorded
                    .lock()
                    .unwrap()
                    .push(String::from_utf8_lossy(&request).to_string());
                let answer = match path.as_str() {
                    "/v1/models" => models.clone(),
                    "/running" => running.clone(),
                    _ => chat.clone(),
                };
                write_answer(&mut socket, answer).await;
            }
        });
        (base, calls)
    }

    async fn write_answer(socket: &mut tokio::net::TcpStream, answer: Answer) {
        match answer {
            Answer::Json(status, value) => {
                let body = value.to_string();
                let response = format!(
                    "HTTP/1.1 {status} X\r\nContent-Length: {}\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = socket.write_all(response.as_bytes()).await;
            }
            Answer::Redirect(target) => {
                let response = format!(
                    "HTTP/1.1 302 Found\r\nLocation: {target}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                );
                let _ = socket.write_all(response.as_bytes()).await;
            }
            Answer::SlowJson(delay, value) => {
                tokio::time::sleep(delay).await;
                let body = value.to_string();
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = socket.write_all(response.as_bytes()).await;
            }
        }
    }

    fn unloaded_running() -> Answer {
        Answer::Json(200, json!({"running": []}))
    }

    fn llama_models() -> Answer {
        Answer::Json(
            200,
            json!({"data": [{"id": "coder", "owned_by": "llama-swap"}]}),
        )
    }

    fn chat_ok() -> Answer {
        Answer::Json(200, json!({"choices": [{"message": {"content": "R"}}]}))
    }

    const MODEL: Option<&str> = Some("coder");

    fn no_redirect() -> reqwest::Client {
        reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .unwrap()
    }

    fn post_count(calls: &Mutex<Vec<String>>) -> usize {
        calls
            .lock()
            .unwrap()
            .iter()
            .filter(|c| c.starts_with("POST"))
            .count()
    }

    #[test]
    fn only_loopback_standard_chat_paths_can_be_prepared() {
        for url in [
            "http://localhost:8080/v1/chat/completions",
            "http://127.0.0.2/v1/chat/completions",
            "http://[::1]/v1/chat/completions",
        ] {
            assert!(local_base(url).is_some());
        }
        for url in [
            "https://gpu.example/v1/chat/completions",
            "http://127.0.0.1/elsewhere",
            "http://127.0.0.1/v1/chat/completions?key=hidden",
            "broken",
        ] {
            assert!(local_base(url).is_none());
        }
    }

    #[test]
    fn remote_or_malformed_chat_urls_never_schedule_a_task() {
        // schedule's local_base guard (distinct from a backend with no local model): enabled + local model,
        // but a non-loopback or non-chat path must not spawn work or touch the network.
        let client = no_redirect();
        let mut warmup = Warmup::default();
        for url in [
            "https://gpu.example/v1/chat/completions",
            "http://203.0.113.9/v1/chat/completions",
            "http://127.0.0.1/v1/models",
            "not-a-url",
        ] {
            warmup.schedule(true, true, &client, MODEL, url);
            assert!(warmup.task.is_none(), "must skip remote/malformed {url}");
        }
    }

    #[tokio::test]
    async fn only_confirmed_unloaded_llama_swap_models_are_warmed() {
        for (running, owner, expected) in [
            (json!({"running": []}), "llama-swap", true),
            (json!({"running": [{"model": "other"}]}), "llama-swap", true),
            (
                json!({"running": [{"model": "coder"}]}),
                "llama-swap",
                false,
            ),
            (json!({}), "llama-swap", false),
            (json!({"running": [{}]}), "llama-swap", false),
            (json!({"running": []}), "llamacpp", false),
        ] {
            let (base, calls) = server(
                Answer::Json(200, json!({"data": [{"id": "coder", "owned_by": owner}]})),
                Answer::Json(200, running),
                chat_ok(),
            )
            .await;
            let mut warmup = Warmup::default();
            warmup.schedule(
                true,
                true,
                &no_redirect(),
                MODEL,
                &format!("{base}/v1/chat/completions"),
            );
            warmup.task.take().unwrap().await.unwrap();
            let calls = calls.lock().unwrap();
            let sent = calls.iter().find(|call| call.starts_with("POST"));
            assert_eq!(sent.is_some(), expected, "owner={owner}");
            if let Some(sent) = sent {
                // Full body must be present (Content-Length read), not a truncated first packet.
                assert!(sent.contains("\"max_tokens\":1"), "{sent}");
                assert!(sent.contains("\"content\":\"Ready\""), "{sent}");
                assert!(!sent.contains("tools") && !sent.contains("workspace"));
            }
        }
    }

    #[tokio::test]
    async fn disabled_locked_cloud_and_cancelled_warmups_send_nothing() {
        let (base, calls) = server(llama_models(), unloaded_running(), chat_ok()).await;
        let url = format!("{base}/v1/chat/completions");
        let mut warmup = Warmup::default();
        let client = no_redirect();
        for (enabled, eligible, model) in [
            (false, true, MODEL),
            (true, false, MODEL),
            (true, true, None),
        ] {
            warmup.schedule(enabled, eligible, &client, model, &url);
            assert!(warmup.task.is_none());
        }
        warmup.schedule(true, true, &client, MODEL, &url);
        assert!(warmup.scheduled());
        warmup.cancel();
        assert!(!warmup.scheduled());
        tokio::time::sleep(DEBOUNCE + Duration::from_millis(20)).await;
        assert_eq!(calls.lock().unwrap().len(), 0);
        // A new selection replaces, rather than overlaps, the previous task.
        warmup.schedule(true, true, &client, MODEL, &url);
        warmup.schedule(true, true, &client, MODEL, &url);
        warmup.task.take().unwrap().await.unwrap();
        assert_eq!(post_count(&calls), 1);
    }

    #[tokio::test]
    async fn http_errors_on_probes_or_chat_do_not_warm_or_retry() {
        // /v1/models failure → never warm.
        let (base, calls) = server(
            Answer::Json(500, json!({"error": "boom"})),
            unloaded_running(),
            chat_ok(),
        )
        .await;
        let mut warmup = Warmup::default();
        warmup.schedule(
            true,
            true,
            &no_redirect(),
            MODEL,
            &format!("{base}/v1/chat/completions"),
        );
        warmup.task.take().unwrap().await.unwrap();
        assert_eq!(post_count(&calls), 0);
        assert!(
            calls
                .lock()
                .unwrap()
                .iter()
                .all(|c| c.starts_with("GET") && path_of(c.as_bytes()) == "/v1/models"),
            "only the models probe runs on error: {:?}",
            calls.lock().unwrap()
        );

        // /running failure → no POST.
        let (base, calls) = server(
            llama_models(),
            Answer::Json(503, json!({"error": "down"})),
            chat_ok(),
        )
        .await;
        let mut warmup = Warmup::default();
        warmup.schedule(
            true,
            true,
            &no_redirect(),
            MODEL,
            &format!("{base}/v1/chat/completions"),
        );
        warmup.task.take().unwrap().await.unwrap();
        assert_eq!(post_count(&calls), 0);
        assert!(
            calls
                .lock()
                .unwrap()
                .iter()
                .any(|c| path_of(c.as_bytes()) == "/running")
        );

        // Chat 500 once: still exactly one POST (no retry), body fully recorded.
        let (base, calls) = server(
            llama_models(),
            unloaded_running(),
            Answer::Json(500, json!({"error": "load failed"})),
        )
        .await;
        let mut warmup = Warmup::default();
        warmup.schedule(
            true,
            true,
            &no_redirect(),
            MODEL,
            &format!("{base}/v1/chat/completions"),
        );
        warmup.task.take().unwrap().await.unwrap();
        assert_eq!(post_count(&calls), 1);
        let posts: Vec<_> = calls
            .lock()
            .unwrap()
            .iter()
            .filter(|c| c.starts_with("POST"))
            .cloned()
            .collect();
        assert!(posts[0].contains("\"max_tokens\":1"));
        // A second schedule after failure still probes; with unloaded still true it POSTs once more
        // only if still unloaded — but never retries inside a single task.
        warmup.schedule(
            true,
            true,
            &no_redirect(),
            MODEL,
            &format!("{base}/v1/chat/completions"),
        );
        warmup.task.take().unwrap().await.unwrap();
        assert_eq!(
            post_count(&calls),
            2,
            "new schedule may post again; no inner retry"
        );
    }

    #[tokio::test]
    async fn redirects_are_refused_by_the_no_follow_client() {
        let external = "http://203.0.113.9/v1/models";
        // Redirect on models probe: unknown, no warm.
        let (base, calls) = server(
            Answer::Redirect(external.into()),
            unloaded_running(),
            chat_ok(),
        )
        .await;
        let mut warmup = Warmup::default();
        warmup.schedule(
            true,
            true,
            &no_redirect(),
            MODEL,
            &format!("{base}/v1/chat/completions"),
        );
        warmup.task.take().unwrap().await.unwrap();
        assert_eq!(post_count(&calls), 0);
        assert!(
            calls
                .lock()
                .unwrap()
                .iter()
                .all(|c| !c.contains("203.0.113.9")),
            "no-follow client must not hit the redirect target"
        );

        // Redirect on /running likewise blocks warming.
        let (base, calls) = server(
            llama_models(),
            Answer::Redirect("http://203.0.113.9/running".into()),
            chat_ok(),
        )
        .await;
        let mut warmup = Warmup::default();
        warmup.schedule(
            true,
            true,
            &no_redirect(),
            MODEL,
            &format!("{base}/v1/chat/completions"),
        );
        warmup.task.take().unwrap().await.unwrap();
        assert_eq!(post_count(&calls), 0);

        // Redirect on chat POST: still only one attempt, no follow, no retry.
        let (base, calls) = server(
            llama_models(),
            unloaded_running(),
            Answer::Redirect("http://203.0.113.9/v1/chat/completions".into()),
        )
        .await;
        let mut warmup = Warmup::default();
        warmup.schedule(
            true,
            true,
            &no_redirect(),
            MODEL,
            &format!("{base}/v1/chat/completions"),
        );
        warmup.task.take().unwrap().await.unwrap();
        assert_eq!(post_count(&calls), 1);
        assert!(
            calls
                .lock()
                .unwrap()
                .iter()
                .all(|c| !c.contains("203.0.113.9"))
        );
    }

    #[tokio::test]
    async fn cancel_during_slow_probe_prevents_post_and_does_not_retry() {
        let hold = Duration::from_millis(400);
        let (base, calls) = server(
            llama_models(),
            Answer::SlowJson(hold, json!({"running": []})),
            chat_ok(),
        )
        .await;
        let mut warmup = Warmup::default();
        warmup.schedule(
            true,
            true,
            &no_redirect(),
            MODEL,
            &format!("{base}/v1/chat/completions"),
        );
        // Past debounce and into the slow /running probe; abort before POST.
        tokio::time::sleep(DEBOUNCE + Duration::from_millis(50)).await;
        warmup.cancel();
        tokio::time::sleep(hold + Duration::from_millis(100)).await;
        assert_eq!(post_count(&calls), 0, "aborted warmup must not POST");
        // No spontaneous retry after cancel.
        tokio::time::sleep(DEBOUNCE + Duration::from_millis(50)).await;
        assert_eq!(post_count(&calls), 0);
    }

    #[tokio::test]
    async fn cancel_after_unloaded_check_before_post_completes_without_retry() {
        // Slow chat response: cancel while POST is in flight; no second POST.
        let hold = Duration::from_millis(300);
        let (base, calls) = server(
            llama_models(),
            unloaded_running(),
            Answer::SlowJson(hold, json!({"choices": [{"message": {"content": "R"}}]})),
        )
        .await;
        let mut warmup = Warmup::default();
        warmup.schedule(
            true,
            true,
            &no_redirect(),
            MODEL,
            &format!("{base}/v1/chat/completions"),
        );
        // Debounce + two fast probes; POST has started and is waiting on SlowJson.
        tokio::time::sleep(DEBOUNCE + Duration::from_millis(80)).await;
        // Give the POST a moment to leave the client.
        tokio::time::sleep(Duration::from_millis(40)).await;
        warmup.cancel();
        tokio::time::sleep(hold + Duration::from_millis(80)).await;
        assert_eq!(
            post_count(&calls),
            1,
            "at most the in-flight POST is seen; never a retry"
        );
    }

    /// Stateful mock: first chat is a slow cold load that marks the model running; later
    /// `/running` reports it loaded so a second schedule does not POST. Measures cold latency.
    #[tokio::test]
    async fn cold_load_is_slower_than_skipping_an_already_warmed_model() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let calls = Arc::new(Mutex::new(Vec::new()));
        let recorded = Arc::clone(&calls);
        let loaded = Arc::new(AtomicBool::new(false));
        let cold_delay = Duration::from_millis(80);
        let state = Arc::clone(&loaded);
        let server = tokio::spawn(async move {
            // Cold: models+running+POST; warm: models+running; plus one unknown GET.
            for _ in 0..6 {
                let Ok((mut socket, _)) = listener.accept().await else {
                    break;
                };
                let Some(request) = read_http_request(&mut socket).await else {
                    continue;
                };
                let path = path_of(&request);
                let method = method_of(&request);
                recorded
                    .lock()
                    .unwrap()
                    .push(String::from_utf8_lossy(&request).to_string());
                if path == "/v1/models" {
                    write_answer(
                        &mut socket,
                        Answer::Json(
                            200,
                            json!({"data": [{"id": "coder", "owned_by": "llama-swap"}]}),
                        ),
                    )
                    .await;
                } else if path == "/running" {
                    let body = if state.load(Ordering::SeqCst) {
                        json!({"running": [{"model": "coder"}]})
                    } else {
                        json!({"running": []})
                    };
                    write_answer(&mut socket, Answer::Json(200, body)).await;
                } else if method == "POST" {
                    tokio::time::sleep(cold_delay).await;
                    state.store(true, Ordering::SeqCst);
                    write_answer(
                        &mut socket,
                        Answer::Json(200, json!({"choices": [{"message": {"content": "R"}}]})),
                    )
                    .await;
                } else {
                    write_answer(&mut socket, Answer::Json(404, json!({}))).await;
                }
            }
        });

        let client = no_redirect();
        let url = format!("{base}/v1/chat/completions");

        let cold_start = std::time::Instant::now();
        let mut warmup = Warmup::default();
        warmup.schedule(true, true, &client, MODEL, &url);
        warmup.task.take().unwrap().await.unwrap();
        let cold = cold_start.elapsed();
        assert_eq!(post_count(&calls), 1);
        assert!(loaded.load(Ordering::SeqCst));
        assert!(
            cold >= DEBOUNCE + cold_delay,
            "cold path includes mock load delay, got {cold:?}"
        );

        // Already warmed: /running lists coder → known_unloaded is false → no second POST.
        let warm_start = std::time::Instant::now();
        warmup.schedule(true, true, &client, MODEL, &url);
        warmup.task.take().unwrap().await.unwrap();
        let warm = warm_start.elapsed();
        assert_eq!(
            post_count(&calls),
            1,
            "warmed model must not be POSTed again"
        );
        assert!(
            warm < DEBOUNCE + cold_delay,
            "loaded path includes debounce, not cold loading ({warm:?} vs delay {cold_delay:?})"
        );
        assert!(
            warm < cold,
            "warm schedule {warm:?} should be faster than cold {cold:?}"
        );

        // Unknown path hits the mock's 404 arm without scheduling more warmup work.
        let unknown = client
            .get(format!("{base}/not-a-probe"))
            .send()
            .await
            .unwrap();
        assert_eq!(unknown.status().as_u16(), 404);
        server.await.unwrap();
    }

    #[tokio::test]
    async fn mock_records_complete_post_bodies_via_content_length() {
        // Ensure the server helper itself waits for the full JSON body, not one socket read.
        // Finite accept loop: one ignored GET probe + one POST body (owned cleanup).
        let posts = Arc::new(AtomicUsize::new(0));
        let bodies = Arc::new(Mutex::new(Vec::new()));
        let gets = Arc::new(AtomicUsize::new(0));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let count = Arc::clone(&posts);
        let seen = Arc::clone(&bodies);
        let get_count = Arc::clone(&gets);
        let server = tokio::spawn(async move {
            for _ in 0..2 {
                let Ok((mut socket, _)) = listener.accept().await else {
                    return;
                };
                let Some(request) = read_http_request(&mut socket).await else {
                    continue;
                };
                if method_of(&request) == "POST" {
                    count.fetch_add(1, Ordering::SeqCst);
                    let text = String::from_utf8_lossy(&request).to_string();
                    // Body after header separator.
                    if let Some(idx) = text.find("\r\n\r\n") {
                        seen.lock().unwrap().push(text[idx + 4..].to_string());
                    }
                } else {
                    get_count.fetch_add(1, Ordering::SeqCst);
                }
                write_answer(&mut socket, chat_ok()).await;
            }
        });

        let client = no_redirect();
        let _ = client.get(format!("{base}/healthz")).send().await;
        let payload = json!({
            "model": "coder",
            "messages": [{"role": "user", "content": "Ready"}],
            "max_tokens": 1,
            "stream": false,
            "chat_template_kwargs": {"enable_thinking": false},
            "pad": "x".repeat(8 * 1024),
        });
        let response = client
            .post(format!("{base}/v1/chat/completions"))
            .json(&payload)
            .send()
            .await
            .unwrap();
        assert!(response.status().is_success());
        server.await.unwrap();
        assert_eq!(gets.load(Ordering::SeqCst), 1, "non-POST branch exercised");
        assert_eq!(posts.load(Ordering::SeqCst), 1);
        let body = bodies.lock().unwrap()[0].clone();
        assert!(body.contains("\"max_tokens\":1"));
        assert!(body.contains(&"x".repeat(8 * 1024)), "full body retained");
        assert!(serde_json::from_str::<Value>(&body).is_ok());
    }

    #[tokio::test]
    async fn read_http_request_covers_eof_oversized_headers_and_split_io() {
        // Drive the mock reader with raw TCP: no reqwest, no billable models.
        async fn once<F>(client: F) -> Option<Vec<u8>>
        where
            F: FnOnce(
                    std::net::SocketAddr,
                )
                    -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send>>
                + Send
                + 'static,
        {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let server = tokio::spawn(async move {
                let (mut socket, _) = listener.accept().await.unwrap();
                read_http_request(&mut socket).await
            });
            client(addr).await;
            server.await.unwrap()
        }

        // Peer closes before any bytes → EOF.
        assert!(
            once(|addr| {
                Box::pin(async move {
                    let _ = tokio::net::TcpStream::connect(addr).await.unwrap();
                })
            })
            .await
            .is_none()
        );

        // Headers never terminate and exceed the 64 KiB cap.
        assert!(
            once(|addr| {
                Box::pin(async move {
                    let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
                    let junk = vec![b'x'; 65 * 1024];
                    let _ = s.write_all(&junk).await;
                })
            })
            .await
            .is_none()
        );

        // Headers arrive in two reads, body in a third (Content-Length path).
        let body = once(|addr| {
            Box::pin(async move {
                let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
                s.write_all(b"POST /v1/chat/completions HTTP/1.1\r\n")
                    .await
                    .unwrap();
                tokio::time::sleep(Duration::from_millis(15)).await;
                s.write_all(b"Content-Length: 11\r\nHost: 127.0.0.1\r\n\r\n")
                    .await
                    .unwrap();
                tokio::time::sleep(Duration::from_millis(15)).await;
                s.write_all(b"hello world").await.unwrap();
            })
        })
        .await
        .expect("split request");
        let text = String::from_utf8_lossy(&body);
        assert!(text.contains("hello world"));
        assert!(text.contains("content-length: 11") || text.contains("Content-Length: 11"));

        // Declared body longer than what the peer sends: reader returns the partial request.
        let partial = once(|addr| {
            Box::pin(async move {
                let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
                s.write_all(b"POST /x HTTP/1.1\r\nContent-Length: 32\r\n\r\nshort")
                    .await
                    .unwrap();
                // Drop without the remaining 27 bytes.
            })
        })
        .await
        .expect("partial body still yields a request");
        assert!(String::from_utf8_lossy(&partial).contains("short"));
    }

    #[tokio::test]
    async fn server_skips_eof_clients_and_still_serves_later_requests() {
        let (base, calls) =
            server_with_limit(llama_models(), unloaded_running(), chat_ok(), 3).await;
        let addr: std::net::SocketAddr = base.trim_start_matches("http://").parse().unwrap();
        // Bare connect/drop → read_http_request EOF → continue without recording.
        drop(tokio::net::TcpStream::connect(addr).await.unwrap());
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert!(calls.lock().unwrap().is_empty());

        assert!(known_unloaded(&no_redirect(), &base, "coder").await);
        assert_eq!(
            calls.lock().unwrap().len(),
            2,
            "models + running after EOF skip"
        );
    }

    #[tokio::test]
    async fn known_unloaded_treats_missing_model_fields_as_unknown() {
        // Direct unit coverage of the gate used before POST.
        let (base, _) = server(
            llama_models(),
            Answer::Json(200, json!({"running": [{"model": null}, {}]})),
            chat_ok(),
        )
        .await;
        assert!(
            !known_unloaded(&no_redirect(), &base, "coder").await,
            "entries without a string model name are not proof of unload"
        );

        let (base, _) = server(
            Answer::Json(200, json!({"data": "not-an-array"})),
            unloaded_running(),
            chat_ok(),
        )
        .await;
        assert!(!known_unloaded(&no_redirect(), &base, "coder").await);

        let (base, _) = server(
            llama_models(),
            Answer::Json(200, json!({"running": "nope"})),
            chat_ok(),
        )
        .await;
        assert!(!known_unloaded(&no_redirect(), &base, "coder").await);

        let (base, _) = server(
            llama_models(),
            Answer::Json(200, json!({"running": [{"model": "coder"}]})),
            chat_ok(),
        )
        .await;
        assert!(!known_unloaded(&no_redirect(), &base, "coder").await);

        let (base, _) = server(llama_models(), unloaded_running(), chat_ok()).await;
        assert!(known_unloaded(&no_redirect(), &base, "coder").await);
    }
}
