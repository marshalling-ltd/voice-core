# Voice Core

A Rust library with the parts any voice app needs, so each app only writes what it is for.

| Area | What you get |
| --- | --- |
| Listening | Microphone capture that calibrates to the room and cuts speech into utterances; transcription against any OpenAI-compatible speech-to-text server, with Whisper's made-up phrases dropped |
| Talking | A sentence queue that speaks through a Kokoro server, or the system voice when there is none |
| Devices | Listing microphones and speakers, and finding the one a person chose by id or name |
| Models | Hardware detection, a size class for the machine, a checked model catalogue and resumable, checksum-verified downloads |
| Admin lock | Face, voice and PIN checks that run entirely on the machine |
| Extras | Judging a spoken answer, colour themes, the API key and where it may go |

The library draws nothing and asks nothing: it returns values, progress and short messages, and
the app decides how to show them. It depends on no app.
[Voice Notes](https://marshalling-ltd.github.io/voice-notes/) is one app built on it.

## Use it

```toml
[dependencies]
voice-core = { git = "https://github.com/marshalling-ltd/voice-core" }

# For the app's own tests: fake HTTP servers, and no sound through the real speaker.
[dev-dependencies]
voice-core = { git = "https://github.com/marshalling-ltd/voice-core", features = ["test-support"] }
```

Say which app this is, first thing in `main`:

```rust
voice_core::app::set(voice_core::app::App {
    name: "my-app",
    config_folder: "my-app",
    variable_prefix: "MY_APP",
    enrol_command: "my-app setup --enrol",
})
.expect("the app is named once");
```

The library then

- saves the config file and the admin lock's enrolment under `~/.config/my-app` (on macOS,
  `~/Library/Application Support/my-app`),
- reads the API key from `MY_APP_API_KEY`,
- points people to `my-app setup --enrol` when the admin lock has nobody enrolled.

An app that never says so is `voice-core` in all three, so it cannot touch another app's files.

## Next

- [Using it](guide.md): each part, with the calls an app makes.
- [Architecture](architecture.md): for people changing the library: the modules, how the admin
  lock decides, the speech gate, downloads and the catalogue checks.
