<div align="center">

<img src="docs/assets/logo.png" alt="marshalling" width="120">

# Voice Core

**The parts any voice app needs, in one Rust library.**

Microphone capture, transcription, speech, audio devices, model downloads, the model catalogue, hardware detection and the admin lock (face, voice and PIN). Nothing here knows what the app is for; apps build their screens and conversations on top.

[**📖 Documentation**](https://marshalling-ltd.github.io/voice-core/)

[![codecov](https://codecov.io/gh/marshalling-ltd/voice-core/graph/badge.svg)](https://codecov.io/gh/marshalling-ltd/voice-core)
[![CI](https://github.com/marshalling-ltd/voice-core/actions/workflows/ci.yml/badge.svg)](https://github.com/marshalling-ltd/voice-core/actions/workflows/ci.yml)
[![Docs](https://github.com/marshalling-ltd/voice-core/actions/workflows/docs.yml/badge.svg)](https://github.com/marshalling-ltd/voice-core/actions/workflows/docs.yml)
![Rust nightly](https://img.shields.io/badge/rust-nightly-orange)

</div>

## 🚀 Quick start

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

The library then saves its config and the admin lock's enrolment under `~/.config/my-app` (on macOS, `~/Library/Application Support/my-app`), reads the API key from `MY_APP_API_KEY`, and points people to `my-app setup --enrol` when nobody is enrolled. An app that never says so is `voice-core` in all three, so it cannot touch another app's files.

## 📚 Documentation

- [Overview](https://marshalling-ltd.github.io/voice-core/): adding the library and naming the app
- [Using it](https://marshalling-ltd.github.io/voice-core/guide/): each part, with the calls an app makes
- [Architecture](https://marshalling-ltd.github.io/voice-core/architecture/): the modules, microphone to text, the admin lock, the model catalogue and downloads, speaking

## 🤝 Contributing

Branch off `master` and make sure `make check` passes before you push.

```sh
make requirements   # one-time tool setup (on Linux also: sudo apt-get install -y libasound2-dev pkg-config build-essential)
make check          # run before every commit and PR
```

## 📄 Licence

Licensed under either of [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
Copyright © 2026 Marshalling d.o.o.

The models the catalogue downloads are not part of this library and keep their own licences.
