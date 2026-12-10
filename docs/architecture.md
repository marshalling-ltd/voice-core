# Architecture

How voice-core is put together, for people changing it. How to use it from an app is in
[Using it](guide.md); what people see in an app (screens, guides, server setup) is in that app's
own docs.

## Rules

- Nothing here depends on an app, or knows about coding work: no Claude sessions, workspaces or
  terminals. An app says who it is once, through `app::set` (`src/app.rs`), and the library uses
  that name for its config folder, environment variables and the enrolment command it names.
- The client speaks OpenAI-compatible endpoints only (`src/endpoints.rs`), so any server that
  answers the same requests can be swapped in.
- The API key is the one secret, and `src/http.rs` lists every place it may travel.
- Tests never open a real audio device or play through the real speaker. Apps get the same
  guards, and the fake HTTP servers, with the `test-support` feature.

## Modules

| Path | What it does |
| --- | --- |
| `src/lib.rs` | The crate root: the list of modules |
| `src/app.rs` | Which app the library works for: name, config folder, variable prefix, enrol command |
| `src/audio.rs` | `AudioRecorder`: recording from the microphone, and why the microphone failed (`MicError`) |
| `src/audio/capture.rs` | Opens the input stream, downmixes into a bounded buffer, records stream errors |
| `src/audio/segment.rs` | Measures the room's noise floor, then cuts speech into segments with pre-roll and length limits |
| `src/audio/wav.rs` | WAV encoding, normalising and repair, and the windowed-sinc resampler to 16 kHz |
| `src/audio_processing.rs` | Validated capture settings and the speech gate (see below) |
| `src/devices.rs` | Lists microphones and speakers and finds the one a person chose, by id or name |
| `src/playback.rs` | Plays a WAV through the chosen output device, one thread per playback |
| `src/speech.rs` | Text-to-speech: a Kokoro server, or `say` / `espeak-ng` as a fallback |
| `src/transcribe.rs` | Sends audio to speech-to-text, drops hallucinations and sound tags, cleans transcripts |
| `src/pipeline.rs` | The transcription worker: utterances in, outcomes out in the same order |
| `src/message.rs` | The chat message every OpenAI-compatible call carries |
| `src/endpoints.rs` | Where the services live, and the default models |
| `src/eval.rs` | Judging a spoken answer as right, close or wrong, with a time limit and an exact-match fallback |
| `src/http.rs` | The API key and where it may be sent |
| `src/catalogue.rs` | Parses and checks `models.toml` (see below) |
| `src/download.rs` | Resumable, checksum-verified model downloads, safe to interrupt |
| `src/hardware.rs` | Memory, GPU and disk, and the size class (`Tier`) that suits the machine |
| `src/warmup.rs` | Loads the chosen chat model on a local server in the background, only if it is not loaded yet |
| `src/storage.rs` | Where saved files live, and how private ones are written |
| `src/numeric.rs` | Integer-to-float conversions, kept in one place for the precision lint |
| `src/theme.rs` | Three dark colour themes, one shared choice of them, and a palette of named colours |
| `src/biometrics/` | The admin lock (see below) |
| `src/test_support.rs` | Fake HTTP servers and test guards, behind the `test-support` feature |

Which module uses which (from the `use crate::` lines; `numeric` is used almost everywhere and
left out):

```mermaid
flowchart LR
    subgraph listen [Listening]
        audio --> audio_processing
        audio --> devices
        pipeline --> transcribe
        transcribe --> endpoints
        transcribe --> message
    end
    subgraph talk [Talking]
        speech --> http
        speech --> playback
        playback --> devices
    end
    subgraph models [Models]
        download --> catalogue
        download --> hardware
        catalogue --> hardware
    end
    subgraph lock [Admin lock]
        enrol[biometrics::enrol] --> audio
        enrol --> catalogue
        lockrs[biometrics::lock] --> catalogue
    end
```

## From microphone to text

An app polls the recorder, hands each finished utterance to the shared worker, and reads the
outcomes back in the order it sent them:

```mermaid
sequenceDiagram
    participant App
    participant Rec as AudioRecorder
    participant Cap as capture thread
    participant Work as spawn_transcriber
    participant STT as speech-to-text server
    App->>Rec: start_recording()
    Rec->>Cap: open input stream (chosen device)
    loop every 100 ms
        Cap-->>Rec: downmixed samples (bounded buffer)
        App->>Rec: poll_segments()
        Rec-->>App: finished utterances, 16 kHz mono WAV
        App->>Work: Job { id, wav }
    end
    Work->>STT: transcribe_audio (one job at a time)
    STT-->>Work: text, or an error
    Note over Work: strip_sounds, then is_hallucination
    Work-->>App: Outcome::Text, Dropped or Failed, in job order
    App->>Rec: stop_recording()
    Rec-->>App: any speech still in progress
```

## Admin lock

`src/biometrics/` checks that the person is the enrolled admin, by face, by voice, or by PIN when
neither works (low light, no camera, a cold). When to ask is the app's choice: for example a face
when something guarded is opened and the voice on every spoken request while it stays open. Everything
runs on the machine; the models (YuNet and SFace for faces, CAM++ for voices) are ONNX files run
with `tract`, so nothing needs installing.

| File | Part |
| --- | --- |
| `camera.rs` | One webcam frame through `ffmpeg`, released at once |
| `face.rs` | Finds the face and turns it into an embedding |
| `fbank.rs` | Kaldi-style filterbank features for the speaker model |
| `voice.rs` | Turns a recording into a voice embedding, in 3-second windows |
| `pin.rs` | The PIN, kept only as an Argon2id hash |
| `store.rs` | The enrolment file `admin_lock.json`, readable by the owner only |
| `enrol.rs` | Takes face, voice and PIN, after downloading the models and showing their licences |
| `lock.rs` | Decides |

How `lock.rs` decides:

- A check returns a `Verdict`: `Allowed`, `Denied` (someone else, or nobody), or `Unavailable`
  (no camera, a model missing, nothing enrolled). Only `Allowed` opens. A lock that cannot check
  stays closed and says why.
- Faces and voices are unit vectors compared by cosine similarity. The defaults are
  `FACE_THRESHOLD` 0.363 (OpenCV's recommendation for SFace) and `VOICE_THRESHOLD` 0.50
  (measured on this library's capture path). The app's config can override them; a value outside
  (0, 1] is ignored and the default used, because a threshold at or below zero would let anyone in.
- Near misses are remembered during an unlock. If another factor then confirms the admin, a miss
  within `LEARN_MARGIN` (0.15) below its threshold is learned into the enrolment; further off is
  more likely someone else.
- It keeps out a child or a colleague, not a determined attacker: a photo, video or recording
  can pass.

One face or voice check (`verify_face`, `check_voice`, ending in `judge`):

```mermaid
flowchart TD
    start([check]) --> enrolled{factor enrolled?}
    enrolled -- no --> unavail[Unavailable: run the enrol command]
    enrolled -- yes --> engine{model loads?}
    engine -- no --> unavail2[Unavailable: model missing or broken]
    engine -- yes --> embed{embedding made?}
    embed -- "no face, not live, too little speech" --> denied1[Denied, with the reason]
    embed -- yes --> same{enrolled with the same model?}
    same -- no --> unavail3[Unavailable: enrol again]
    same -- yes --> score{best cosine score >= threshold?}
    score -- yes --> allowed[Allowed]
    score -- no --> near{within LEARN_MARGIN?}
    near -- yes --> remember[Denied, and the miss is remembered]
    near -- no --> denied2[Denied, with the score]
```

Learning a near miss, once another factor has let the admin in:

```mermaid
sequenceDiagram
    participant App
    participant Lock
    App->>Lock: verify_voice_unlocking(samples)
    Lock-->>App: Denied (0.42, needs 0.50), miss remembered
    App->>Lock: verify_pin or verify_face
    Lock-->>App: Allowed
    App->>Lock: learn_missed(by)
    Note over Lock: learns every remembered miss except the factor that just passed
    Lock-->>App: updated enrolment and what was learned
    App->>App: save admin_lock.json
```

`forget_missed` starts a new unlock by dropping the misses remembered in an earlier one.

## Capture processing

`AudioSettings` are validated when built or loaded, so a bad config cannot reach the recorder.
`Processing` chooses the speech gate:

- `legacy` (the default): the fixed gate set by calibration.
- `adaptive`: while speech is active the gate drops to three quarters of its level (never below
  the minimum), so the ends of words are kept. Between utterances it keeps learning the room's
  noise from the last 100 quiet frames, updating every 10, at the same quiet percentile that
  calibration uses. It never learns from speech.

How the recorder cuts speech into utterances (`src/audio/segment.rs`):

```mermaid
stateDiagram-v2
    [*] --> Skip: stream opens
    Skip --> Calibrate: first 300 ms thrown away
    Calibrate --> Quiet: 1 s measured, gate set from the 10th-percentile frame
    Quiet --> Speech: a 20 ms frame above the gate (200 ms pre-roll kept)
    Speech --> Speech: talking, or a pause shorter than the silence limit
    Speech --> Check: pause long enough, or 20 s without one
    Check --> Quiet: under 250 ms of speech, or peak under 1.5x the gate, so dropped
    Check --> Quiet: kept, resampled to 16 kHz and returned as WAV
```

`for_dialogue` shortens the pause that ends an utterance to `DIALOGUE_SILENCE_MS` (250 ms),
because the gap between two speakers is shorter than a pause inside dictation.

## Model catalogue

`models.toml` is embedded in the program and parsed by `Catalogue::parse`, which reports every
problem together, naming the model and the field. `cargo test` checks that:

- every entry is complete: id, name, role, class, url, sha256, size, licence and licence link;
- urls are https and fixed to a commit, not a branch;
- a model split into parts gives url, sha256 and size on each of two or more `[[model.part]]`
  tables instead of on the model, and the parts' file names differ;
- every size class's set names models that exist and none too big for that class.

Models have a `role`. Speech to text, chat and text to speech run on a server and belong to a
size class (`Tier`); the admin lock's three models run inside the program and belong to none.
Each class has a starting set of jobs: speech to text, chat and text to speech are required, and
a reasoning model (also a chat model) is optional, so only `power` has one.

`hardware::Tier::for_memory` picks the class from the memory models can use: a card's VRAM, the
shared pool on Apple Silicon and AMD APUs, or half the RAM on CPU only, counted 2% generously so
a "24 GB" card is not put a class below. `Catalogue::step_down` suggests the next smaller class's
chat model when one is too slow, capped at what the machine fits.

`served_as` is the name the server serves a model under; the client saves it as its model once
the server serves the file. It must match the server configuration of the apps that use this
catalogue, and their licence lists must follow any added or changed model.

## Model download

`download::fetch` saves one catalogue model, one file after another when it is split into
parts. The free space is checked once, for everything still missing of the whole model, and
`Progress` counts the whole model. Each file then goes the same way; a half-finished or wrong
file never gets the real name:

```mermaid
flowchart TD
    start([fetch]) --> final{file already there?}
    final -- "yes, size and sha256 right" --> present[AlreadyPresent]
    final -- "yes, but wrong" --> del1[delete it] --> part
    final -- no --> part{NAME.part there?}
    part -- "bigger than the model" --> del2[delete it] --> room
    part -- "some or none" --> room{room on disk for the rest?}
    room -- no --> nospace[NotEnoughSpace]
    room -- yes --> stream[download the rest with a Range request]
    stream -- "cancel or dropped connection" --> kept[error, the .part is kept]
    stream --> sum{sha256 right?}
    sum -- no --> del3[delete the .part: WrongChecksum]
    sum -- yes --> rename[rename to NAME: Fresh or Resumed]
```

## Speaking

`Speaker` queues sentences (a `SentenceSplitter` cuts streamed text at sentence ends) and plays
them in order. The app calls `pump` regularly; nothing in it waits:

```mermaid
flowchart TD
    enq([enqueue text]) --> kokoro{Kokoro configured, and not failed yet?}
    kokoro -- yes --> fetch[start fetching audio in the background]
    kokoro -- no --> sys[queue for the system voice]
    fetch --> front
    sys --> front
    front{pump: what is at the front?} -- "audio still coming" --> wait[wait for the next pump]
    front -- "audio ready" --> play[play through the chosen output device]
    front -- "fetch failed" --> notice[say once why, then use say or espeak-ng]
    front -- "text" --> voice[say or espeak-ng]
    play -- "device fails" --> player[platform player, said once per reason]
```
