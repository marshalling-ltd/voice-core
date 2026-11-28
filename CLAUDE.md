# voice-core

Shared library crate for voice apps (audio, playback, speech, transcription, downloads, model
catalogue, hardware, theme, admin lock). `voice-notes` is the main consumer and pins it by `rev`.

- Must not depend on any app or know about coding work. App-specific names go through `src/app.rs`.
- Module map, admin lock rules, capture processing and catalogue rules: `docs/architecture.md`.
  Add a row there when adding a module.
- `models.toml` is embedded; `served_as` must match `voice-notes` `stack/profiles/*.yaml`, and the
  licence list in `voice-notes/docs/guide/licences.md` must follow it.
- Lock thresholds outside (0, 1] fall back to defaults; only `Verdict::Allowed` opens.
- Tests never play sound through the real speaker or open real audio devices.
- Checks: `make lint` and `make nextest` (all use `--all-features`). Linux needs ALSA headers.
- After a change lands, move the `rev` in `voice-notes/Cargo.toml`.
