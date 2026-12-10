# Using it

What an app does with each part of the library, and the types it touches. Every part works on
its own: an app that only transcribes never opens the admin lock, and one that only speaks never
downloads a model. The full signatures are in the code (`cargo doc --open`).

## Naming the app

`app::set` (`src/app.rs`) once, first thing in `main`, before anything reads config or the API
key. After that:

- `storage::config_path()` is `config.toml` in the app's config folder; other saved files, such
  as the admin lock's `admin_lock.json`, sit next to it. `storage::write_private` writes a file
  only the owner can read.
- `app::variable("API_KEY")` is `MY_APP_API_KEY`, and `http::key_variable()` names it in
  messages.
- The admin lock names `enrol_command` when nobody is enrolled.

## Servers and the API key

The library talks to OpenAI-compatible servers only. `endpoints::Endpoints` holds the four URLs:

| Job | Request | Default |
| --- | --- | --- |
| speech to text | `POST /v1/audio/transcriptions` | `http://127.0.0.1:8080` |
| chat | `POST /v1/chat/completions` | `http://127.0.0.1:8080` |
| model list | `GET /v1/models` | `http://127.0.0.1:8080` |
| text to speech | `POST /v1/audio/speech` | `http://127.0.0.1:8880` |

`Endpoints::from_base(url)` points the first three at one server; text to speech keeps its own
address. `validate` rejects anything that is not `http://` or `https://`.

`http::ApiKey::from_environment` reads the key from the app's `…_API_KEY` variable (the app may
fall back to its own config file). Build clients with `http::api_client` for the configured
endpoints and `http::plain_client` for model downloads, which never carry the key. Pass
responses through `http::check`, which turns 401/403, 404, 429 and 5xx into messages that say
what to do.

## Microphones and speakers

`devices::list(Direction::Input | Output)` lists devices with the default marked.
`devices::resolve` (or the pure `devices::plan`) matches what a person asked for: an exact id,
then an exact name, then a unique part of a name, ignoring case; several matches come back as
`Pick::Ambiguous` with the names. Save the id: `cpal` keeps it stable across reboots.

## Recording

```rust
// silence that ends an utterance (100–2000 ms), and how far above the room's noise speech must be (1.1–6)
let settings = AudioSettings::new(Processing::Legacy, 800, 2.0)?;
let mut rec = AudioRecorder::new(0.01, false)   // the lowest speech gate, no debug output
    .with_device(chosen_id)                      // None is the system default
    .with_processing(settings);
rec.start_recording()?;                          // MicError says why not
loop {
    for wav in rec.poll_segments()? { /* one finished utterance, 16 kHz mono WAV */ }
    // rec.level() and rec.is_speaking() for a level meter
}
let rest = rec.stop_recording()?;                // Some(wav) if speech was still in progress
```

Settings loaded from a config file go through the same checks, so a bad value never reaches the
recorder. If the chosen microphone is gone, the default is used and `take_notice` says so.

The recorder throws away the first 300 ms, measures the room for a second, then cuts speech into
utterances. `set_dialogue(true)` ends an utterance after a shorter pause, for conversations.
`Processing::Adaptive` lowers the gate while someone talks and keeps learning the room between
utterances. Problems never print: they come back as `MicError` (with a `MicProblem` kind) or
through `take_notice`, short enough for a one-line status area.

## Transcribing

`transcribe::transcribe_audio(client, wav, &TranscribeOptions)` sends one WAV to the speech-to-text
endpoint. Apply `strip_sounds` (drops `[music]`, `(laughs)` and the like) and `is_hallucination`
(Whisper's stock phrases from near-silence) to what comes back.

For a steady stream, `pipeline::spawn_transcriber` does all three on a worker: send it
`Job { id, wav }` and read `Outcome::Text`, `Dropped` or `Failed` back in the order the jobs went
in, one request at a time.

`transcribe::clean_transcript` asks a chat model to remove filler words and fix punctuation,
without changing what was said.

## Speaking

```rust
let mut speaker = Speaker::new(SpeechConfig { kokoro: Some(kokoro), system_voice: "en".into(), output_device });
speaker.enqueue("Hello. How can I help?");
// every frame or tick:
speaker.pump();
if let Some(notice) = speaker.take_notice() { /* show it once */ }
```

With a Kokoro server configured, audio is fetched in the background and played through the
chosen output device. If Kokoro fails, the speaker says once why and falls back to the system
voice (`say` on macOS, `espeak-ng` elsewhere), which always uses the default output.
`SentenceSplitter` cuts streamed chat text at sentence ends so speaking starts before the answer
is complete. `stop` silences everything queued. `speakable` strips markdown and symbols that
should not be read aloud.

`playback::Playback` plays a single WAV on a chosen device, if an app needs that alone.

## Judging a spoken answer

For quiz or practice apps: `eval::Evaluator` answers an `EvalRequest` with `Verdict::Right`,
`Close` or `Wrong`. `ExactMatch` compares words and needs no model. Wrap a model-backed
evaluator in `WithFallback` to give it a hard time limit; on a timeout or error the caller gets
the `ExactMatch` answer, and `last_fallback` says why.

## Choosing and downloading models

1. `hardware::detect()` finds memory, GPU and free disk; `Hardware::tier()` is the size class
   (`Minimal` under 8 GiB for models, `Light` 8–16, `Standard` 16–24, `Power` 24 and up).
   `summary` and `memory_rule` explain the choice in words.
2. `Catalogue::builtin().set(tier)` is what that class starts with: speech to text, chat, text to
   speech, and on `Power` a reasoning model.
3. Show each model's `licence` and `licence_url`, then `download::fetch` it. Downloads resume
   after an interruption, check size and sha256, and report `Progress` for the whole model
   through a callback; the app draws it. A big model can be split into several files
   (`Model::files`); `fetch` saves them all side by side, and `Model::file_name` is the first,
   the one to give a server. `download::on_disk` says from file sizes alone how much of a model
   is already in a folder, for showing it as installed, partly downloaded or missing.

When the chat model is too slow, `Catalogue::step_down(served_name, Some(tier))` suggests the
chat model of the next smaller class, never above what the machine fits.

`warmup::Warmup::schedule` loads the chosen chat model on a local server in the background after
a short pause, only if the server reports it unloaded. Call `cancel` when real work starts.

## The admin lock

For apps that guard something (running commands, changing settings) behind the person who owns
the machine:

1. Enrolment: `biometrics::enrol::run(models_dir, camera, microphone, min_threshold)` downloads
   the lock's models (asking about each licence), takes three pictures, three spoken samples and
   a PIN, and saves `admin_lock.json`. The app exposes it as the command named in
   `App::enrol_command`. `enrol::forget` deletes it.
2. Checking: load the enrolment with `Enrolment::load_from(Enrolment::path())`, build
   `Lock::new(enrolment, models_dir, camera, face_threshold, voice_threshold)` (`None`, or a
   value outside (0, 1], means the default), then call `check_face` (takes the picture itself),
   `verify_voice` with 16 kHz samples, or `verify_pin`. Each returns a `Verdict`; open only on `Verdict::Allowed`.
3. Learning: on an unlock screen use `verify_voice_unlocking`, which remembers near misses. Once
   another factor passes, `learn_missed` returns an updated enrolment for the app to save.
   `forget_missed` starts the next unlock fresh.

What the lock decides and why is in [Architecture](architecture.md#admin-lock). It keeps out a
child or a colleague, not a determined attacker.

## Themes

`theme::Theme` (One Dark, Tokyo Night, Catppuccin Mocha) gives a `Palette` of named colours for
apps with a terminal or graphical interface. `theme::set_active` and `theme::palette` share one
choice across the app.

## In the app's tests

With the `test-support` feature:

- `test_support::serve_file`, `serve_chat_stream` and `serve_in_turn` start fake HTTP servers on
  a local port (downloads with `Range` support, streamed chat, canned answers in order);
  `capture_once` records one request.
- Speech and playback never reach the real speaker, and the theme is kept per thread, as in this
  library's own tests.
