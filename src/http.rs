//! The API key: the one secret this program handles, and every place it may travel.
//!
//! A server that is reachable beyond this machine should require a key (how is up to the server
//! and the app that sets it up). The program sends it as `Authorization: Bearer <key>` to the endpoints
//! you configured (speech to text, chat, the model list and speech), and to nobody else: model
//! downloads go to a host of the catalogue and use [`plain_client`], which has no key.
//!
//! The key is read from the app's `…_API_KEY` environment variable (see [`key_variable`]); an app may also read
//! `api_key` from its config file. There is deliberately no command-line flag, because arguments are visible to
//! every user of the machine (`ps`) and end up in shell history.

use anyhow::{Result, bail};
use reqwest::header::{AUTHORIZATION, HeaderMap, HeaderValue};
use reqwest::{Client, Response, StatusCode};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::time::Duration;

/// The environment variable the key is read from: the app's prefix and `API_KEY`.
#[must_use]
pub fn key_variable() -> String {
    crate::app::variable("API_KEY")
}

/// Allow cold model swaps and prompt prefill before an ordinary chat request times out.
pub const CHAT_TIMEOUT: Duration = Duration::from_secs(600);

/// A chat request with the same cold-start allowance for streamed replies and tool steps.
pub fn chat_request(client: &Client, url: &str) -> reqwest::RequestBuilder {
    client.post(url).timeout(CHAT_TIMEOUT)
}

/// An API key. Its `Debug` output hides it, so it cannot end up in a log or a panic message by
/// way of `{:?}` on the settings that hold it.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct ApiKey(String);

/// Why a text is not usable as an API key. Never contains the text itself.
#[derive(Debug, PartialEq, Eq)]
pub enum KeyError {
    /// Nothing, or only spaces.
    Empty,
    /// Has a space, a control character or a non-ASCII character in it: it could not be sent in
    /// a header, and is almost certainly a paste error.
    BadCharacter,
}

impl fmt::Display for KeyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => write!(f, "the API key is empty"),
            Self::BadCharacter => write!(
                f,
                "the API key has a space, a control character or a non-ASCII character in it"
            ),
        }
    }
}

impl std::error::Error for KeyError {}

impl ApiKey {
    /// A key from text. Surrounding whitespace (such as the newline of a pasted line) is
    /// removed; anything else that is not a visible ASCII character is refused.
    ///
    /// # Errors
    ///
    /// Returns [`KeyError`] if the text is empty or has a character that cannot be sent.
    pub fn new(text: &str) -> Result<Self, KeyError> {
        let text = text.trim();
        if text.is_empty() {
            return Err(KeyError::Empty);
        }
        if !text.bytes().all(|b| b.is_ascii_graphic()) {
            return Err(KeyError::BadCharacter);
        }
        Ok(Self(text.to_string()))
    }

    /// The key itself. Only for putting it into a request.
    #[must_use]
    pub fn expose(&self) -> &str {
        &self.0
    }

    /// The key from the environment: `Ok(None)` if the variable is not set or blank.
    ///
    /// # Errors
    ///
    /// Returns an error, naming the variable but not its value, if it is set to something that
    /// cannot be a key.
    pub fn from_environment() -> Result<Option<Self>> {
        Self::from_variable(std::env::var(key_variable()).ok().as_deref())
    }

    /// [`from_environment`](Self::from_environment) with the value given, for tests.
    pub(crate) fn from_variable(value: Option<&str>) -> Result<Option<Self>> {
        match value.map(str::trim) {
            None | Some("") => Ok(None),
            Some(text) => match Self::new(text) {
                Ok(key) => Ok(Some(key)),
                Err(e) => bail!("{} is not usable: {e}", key_variable()),
            },
        }
    }
}

impl fmt::Debug for ApiKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ApiKey(<hidden>)")
    }
}

impl TryFrom<String> for ApiKey {
    type Error = KeyError;

    fn try_from(text: String) -> Result<Self, KeyError> {
        Self::new(&text)
    }
}

impl From<ApiKey> for String {
    fn from(key: ApiKey) -> Self {
        key.0
    }
}

/// A client for the configured endpoints: every request carries the key, if there is one.
///
/// # Panics
///
/// Panics if the TLS backend cannot start, as [`Client::new`] does.
#[must_use]
pub fn api_client(key: Option<&ApiKey>) -> Client {
    build_client(key, reqwest::redirect::Policy::default())
}

/// A client for loopback-only preparation: redirects cannot forward work to another host.
#[must_use]
pub fn no_redirect_client(key: Option<&ApiKey>) -> Client {
    build_client(key, reqwest::redirect::Policy::none())
}

fn build_client(key: Option<&ApiKey>, redirects: reqwest::redirect::Policy) -> Client {
    let builder = Client::builder().redirect(redirects);
    let Some(key) = key else {
        return builder.build().expect("the TLS backend starts");
    };
    // A key is visible ASCII, so this cannot fail.
    let mut value = HeaderValue::from_str(&format!("Bearer {}", key.expose()))
        .expect("an ApiKey is always a valid header value");
    // Marks it so that it is left out of any debug output of the request.
    value.set_sensitive(true);
    let mut headers = HeaderMap::new();
    headers.insert(AUTHORIZATION, value);
    builder
        .default_headers(headers)
        .build()
        .expect("the TLS backend starts")
}

/// A client without the key, for hosts that are not your own servers (model downloads).
#[must_use]
pub fn plain_client() -> Client {
    Client::new()
}

/// The address of `url` without its path or query: `http://host:port`.
fn origin(url: &reqwest::Url) -> String {
    let host = url.host_str().unwrap_or("?");
    match url.port() {
        Some(port) => format!("{}://{host}:{port}", url.scheme()),
        None => format!("{}://{host}", url.scheme()),
    }
}

/// `response` if it succeeded; otherwise an error. A server that wants a key, or does not like
/// the one it was given, gets a message that says what to do, instead of a bare status code.
///
/// # Errors
///
/// Returns an error for any non-success status.
pub fn check(response: Response) -> Result<Response> {
    if matches!(
        response.status(),
        StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN
    ) {
        bail!(
            "{} answered {}: it needs an API key, or the one given is wrong. Set the {} \
             environment variable (or `api_key` in the config file) to the key of that server",
            origin(response.url()),
            response.status(),
            key_variable()
        );
    }
    let status = response.status();
    if !status.is_success() {
        let recovery = match status.as_u16() {
            429 => "Rate limit reached; wait before trying again and check the service quota",
            404 => "Model or endpoint unavailable; check the model name and chat URL",
            500..=599 => {
                "Service unavailable; check the server and selected model before trying again"
            }
            _ => "Request rejected; check the endpoint configuration",
        };
        bail!("{} answered {status}: {recovery}", origin(response.url()));
    }
    Ok(response)
}

/// Whether a response says the server wants a key.
#[must_use]
pub fn wants_key(status: StatusCode) -> bool {
    matches!(status, StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A key is trimmed (a pasted line ends in a newline), and what cannot be sent is refused.
    #[test]
    fn a_key_is_trimmed_and_checked() {
        assert_eq!(ApiKey::new("  sk-abc123\n").unwrap().expose(), "sk-abc123");
        assert_eq!(ApiKey::new(""), Err(KeyError::Empty));
        assert_eq!(ApiKey::new(" \n"), Err(KeyError::Empty));
        assert_eq!(ApiKey::new("two words"), Err(KeyError::BadCharacter));
        assert_eq!(ApiKey::new("tab\there"), Err(KeyError::BadCharacter));
        assert_eq!(ApiKey::new("naïve"), Err(KeyError::BadCharacter));
    }

    #[test]
    fn chat_requests_allow_ten_minutes_even_with_a_shorter_client_default() {
        let client = Client::builder()
            .timeout(Duration::from_secs(30))
            .build()
            .unwrap();
        let request = chat_request(&client, "http://127.0.0.1:8080/v1/chat/completions")
            .build()
            .unwrap();
        assert_eq!(request.method(), reqwest::Method::POST);
        assert_eq!(request.timeout(), Some(&Duration::from_secs(600)));
    }

    /// The secret does not appear in `Debug` output, nor in the debug output of what holds it.
    #[test]
    fn debug_output_hides_the_key() {
        let key = ApiKey::new("sk-very-secret").unwrap();
        assert!(!format!("{key:?}").contains("secret"));
        let held = Some(key);
        assert!(!format!("{held:?}").contains("secret"));
    }

    /// In the config file a key is a plain string, and a bad one is refused when it is read.
    #[test]
    fn a_key_round_trips_through_toml_and_a_bad_one_is_refused() {
        #[derive(Serialize, Deserialize, PartialEq, Debug)]
        struct Holder {
            api_key: ApiKey,
        }
        let holder = Holder {
            api_key: ApiKey::new("sk-abc").unwrap(),
        };
        let text = toml::to_string(&holder).unwrap();
        assert_eq!(text.trim(), "api_key = \"sk-abc\"");
        assert_eq!(toml::from_str::<Holder>(&text).unwrap(), holder);
        let error = toml::from_str::<Holder>("api_key = \"has space\"").unwrap_err();
        // The toml crate quotes the offending line of the user's own file; what this code adds
        // says what is wrong without repeating the value.
        assert!(error.to_string().contains("has a space"), "{error}");
    }

    /// An unset or blank variable is no key; a usable one is a key; a bad one is an error that
    /// names the variable and not its value.
    #[test]
    fn the_environment_variable() {
        assert_eq!(ApiKey::from_variable(None).unwrap(), None);
        assert_eq!(ApiKey::from_variable(Some("  ")).unwrap(), None);
        let key = ApiKey::from_variable(Some("sk-abc\n")).unwrap().unwrap();
        assert_eq!(key.expose(), "sk-abc");
        let error = ApiKey::from_variable(Some("bad key"))
            .unwrap_err()
            .to_string();
        assert!(error.contains(&key_variable()), "{error}");
        assert!(!error.contains("bad key"), "{error}");
    }

    #[test]
    fn only_401_and_403_mean_the_server_wants_a_key() {
        assert!(wants_key(StatusCode::UNAUTHORIZED));
        assert!(wants_key(StatusCode::FORBIDDEN));
        assert!(!wants_key(StatusCode::NOT_FOUND));
        assert!(!wants_key(StatusCode::INTERNAL_SERVER_ERROR));
    }

    #[tokio::test]
    async fn errors_offer_recovery_without_url_credentials_or_query() {
        for (status, advice) in [
            (401, "VOICE_CORE_API_KEY"),
            (403, "VOICE_CORE_API_KEY"),
            (404, "model name"),
            (429, "quota"),
            (503, "server"),
            (400, "configuration"),
        ] {
            let (url, _) = crate::test_support::serve_in_turn(vec![(status, String::new())]).await;
            let mut url = reqwest::Url::parse(&url).unwrap();
            url.set_username("username").unwrap();
            url.set_password(Some("private-password")).unwrap();
            url.set_query(Some("key=private-query"));
            let response = Client::new().get(url).send().await.unwrap();
            let error = format!("{:#}", check(response).unwrap_err());
            assert!(error.contains(advice), "{error}");
            assert!(
                !error.contains("private") && !error.contains("username"),
                "{error}"
            );
        }
    }

    #[test]
    fn the_origin_leaves_out_the_path_and_the_query() {
        let url = reqwest::Url::parse("http://gpu-box:8080/v1/models?x=secret").unwrap();
        assert_eq!(origin(&url), "http://gpu-box:8080");
        let url = reqwest::Url::parse("https://example.com/v1/models").unwrap();
        assert_eq!(origin(&url), "https://example.com");
    }

    fn key() -> ApiKey {
        ApiKey::new("sk-test-123").unwrap()
    }

    fn has_bearer(request: &str) -> bool {
        request
            .lines()
            .any(|l| l.eq_ignore_ascii_case("authorization: Bearer sk-test-123"))
    }

    fn has_authorization(request: &str) -> bool {
        request
            .lines()
            .any(|l| l.to_ascii_lowercase().starts_with("authorization:"))
    }

    /// With a key, the client sends it as a bearer token; without one it sends nothing.
    #[tokio::test]
    async fn the_api_client_sends_the_key_and_only_with_a_key() {
        let (url, request) = crate::test_support::capture_once("application/json", "{}").await;
        api_client(Some(&key())).get(&url).send().await.unwrap();
        assert!(has_bearer(&request.await.unwrap()));

        let (url, request) = crate::test_support::capture_once("application/json", "{}").await;
        api_client(None).get(&url).send().await.unwrap();
        assert!(!has_authorization(&request.await.unwrap()));
    }

    /// A client for downloads never carries a key, so it cannot reach the host a model comes from.
    #[tokio::test]
    async fn the_plain_client_never_sends_a_key() {
        // Even with the key in the environment of the process.
        let (url, request) = crate::test_support::capture_once("application/json", "{}").await;
        plain_client().get(&url).send().await.unwrap();
        assert!(!has_authorization(&request.await.unwrap()));
    }

    /// A server that wants a key gets a message that says what to do, and names the server
    /// without the path or query of the request, and without any key.
    #[tokio::test]
    async fn a_refusal_says_what_to_do() {
        for status in [401, 403] {
            let server = crate::test_support::serve_file(
                Vec::new(),
                crate::test_support::Behaviour {
                    status: Some(status),
                    ..Default::default()
                },
            )
            .await;
            let response = api_client(Some(&key()))
                .get(format!("{}?token=hidden", server.url))
                .send()
                .await
                .unwrap();
            let message = check(response).unwrap_err().to_string();
            assert!(message.contains("needs an API key"), "{message}");
            assert!(message.contains(&key_variable()), "{message}");
            assert!(message.contains("http://127.0.0.1:"), "{message}");
            assert!(!message.contains("/models/file.bin"), "{message}");
            assert!(!message.contains("hidden"), "{message}");
            assert!(!message.contains("sk-test-123"), "{message}");
        }
    }

    /// Other failures are not blamed on the key.
    #[tokio::test]
    async fn other_errors_are_not_blamed_on_the_key() {
        let server = crate::test_support::serve_file(
            Vec::new(),
            crate::test_support::Behaviour {
                status: Some(500),
                ..Default::default()
            },
        )
        .await;
        let response = plain_client().get(&server.url).send().await.unwrap();
        let message = check(response).unwrap_err().to_string();
        assert!(!message.contains("API key"), "{message}");
        assert!(message.contains("500"), "{message}");
    }
}
