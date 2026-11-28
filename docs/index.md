# Voice Core

The parts any voice app needs: microphone capture, playback, speech and transcription, model
downloads, the model catalogue, hardware detection and the admin lock (face, voice and PIN).

Nothing here knows what the app is for. Apps build their screens and conversations on top.
[Voice Notes](https://marshalling-ltd.github.io/voice-notes/) is the first app built on it.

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

- [Architecture](architecture.md): the modules, how the admin lock decides, the speech gate and
  the model catalogue checks.
