//! One frame from the webcam, taken with `ffmpeg` and released at once.
//!
//! `ffmpeg` reads the camera (`v4l2` on Linux, `avfoundation` on macOS), scales the picture to
//! 640 × 480 and hands over raw RGB. It reads a short burst and keeps the last frame, because a
//! webcam's first frames are dark while its exposure settles. Nothing is saved: the frame lives in
//! memory until the face check has used it.
//!
//! On macOS the first use asks for camera access for your terminal. Every failure is an
//! [`CameraError`] that says what to do, never a crash.

use super::face::Image;
use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// The size of the frames handed over.
pub const WIDTH: usize = 640;
/// The size of the frames handed over.
pub const HEIGHT: usize = 480;
/// Seconds of video read, the last frame of which is kept: long enough for a webcam's exposure to
/// settle. A duration rather than a number of frames, because a camera may deliver far fewer
/// frames a second than it promises (a 1080p webcam over USB 2 gives about 5).
const SETTLE: &str = "1.5";
/// How long the camera may take.
const TIMEOUT: Duration = Duration::from_secs(10);

/// What to read the picture from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Source {
    /// A camera: a device such as `/dev/video0` on Linux, or an index such as `0` on macOS.
    /// `None` is the first camera.
    Camera(Option<String>),
    /// ffmpeg's built-in test pattern, for tests: no camera is opened.
    #[cfg_attr(not(test), allow(dead_code))]
    TestPattern,
}

/// Why no frame came back.
#[derive(Debug, PartialEq, Eq)]
pub enum CameraError {
    /// `ffmpeg` is not installed.
    NoFfmpeg,
    /// No camera at that address.
    NoCamera(String),
    /// The system did not allow the camera to be used.
    NotAllowed,
    /// Another program is using the camera.
    Busy,
    /// Anything else, with ffmpeg's last message.
    Failed(String),
}

impl std::fmt::Display for CameraError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoFfmpeg => write!(
                f,
                "the camera is read with ffmpeg, which is not installed (macOS: brew install ffmpeg; Linux: sudo apt install ffmpeg)"
            ),
            Self::NoCamera(which) => write!(f, "no camera found ({which})"),
            Self::NotAllowed => write!(
                f,
                "the camera is not allowed: on macOS allow it for your terminal in System Settings > Privacy & Security > Camera; on Linux add yourself to the video group"
            ),
            Self::Busy => write!(f, "the camera is in use by another program"),
            Self::Failed(why) => write!(f, "the camera did not give a picture: {why}"),
        }
    }
}

impl std::error::Error for CameraError {}

/// The cameras on this machine, as (device, label): what the `camera` setting can be. Nothing is
/// opened: Linux lists `/sys/class/video4linux`, macOS asks ffmpeg for its device names.
#[must_use]
pub fn list() -> Vec<(String, String)> {
    if cfg!(target_os = "macos") {
        Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-f",
                "avfoundation",
                "-list_devices",
                "true",
                "-i",
                "",
            ])
            .output()
            .map_or_default(|out| parse_avfoundation(&String::from_utf8_lossy(&out.stderr)))
    } else {
        list_v4l2(Path::new("/sys/class/video4linux"))
    }
}

/// The capture devices under `sys`: each camera has several nodes, of which `index` 0 is the one
/// that gives pictures.
fn list_v4l2(sys: &Path) -> Vec<(String, String)> {
    let Ok(entries) = std::fs::read_dir(sys) else {
        return Vec::new();
    };
    let mut found: Vec<(String, String)> = entries
        .filter_map(Result::ok)
        .filter_map(|entry| {
            let dir = entry.path();
            let index = std::fs::read_to_string(dir.join("index")).ok()?;
            if index.trim() != "0" {
                return None;
            }
            let name = std::fs::read_to_string(dir.join("name")).ok()?;
            let device = format!("/dev/{}", entry.file_name().to_string_lossy());
            Some((device.clone(), format!("{} ({device})", name.trim())))
        })
        .collect();
    found.sort();
    found
}

/// The video devices in ffmpeg's `-list_devices` output for avfoundation, as (index, label).
fn parse_avfoundation(stderr: &str) -> Vec<(String, String)> {
    let mut in_video = false;
    let mut found = Vec::new();
    for line in stderr.lines() {
        if line.contains("AVFoundation video devices") {
            in_video = true;
        } else if line.contains("AVFoundation audio devices") {
            in_video = false;
        } else if in_video
            && let Some(rest) = line.rsplit_once("] [").map(|(_, r)| r)
            && let Some((index, name)) = rest.split_once("] ")
            && index.bytes().all(|b| b.is_ascii_digit())
        {
            found.push((index.to_string(), format!("{} ({index})", name.trim())));
        }
    }
    found
}

/// The arguments for ffmpeg, for `source` on this kind of system.
/// `ask_size`: ask the camera for 640 × 480 itself, which every common webcam offers and delivers
/// quickly; without it, many pick their largest mode, which can be slow.
fn arguments(source: &Source, macos: bool, ask_size: bool) -> Vec<String> {
    let mut args: Vec<String> = ["-hide_banner", "-loglevel", "error", "-nostdin"]
        .map(String::from)
        .to_vec();
    match source {
        Source::TestPattern => {
            args.extend(["-f", "lavfi", "-i", "testsrc=size=640x480:rate=30"].map(String::from));
        }
        Source::Camera(device) if macos => {
            let device = device.clone().unwrap_or_else(|| "0".to_string());
            args.extend(["-f", "avfoundation", "-framerate", "30"].map(String::from));
            if ask_size {
                args.extend(["-video_size", "640x480"].map(String::from));
            }
            args.push("-i".to_string());
            // avfoundation names "video:audio"; ":none" would be audio only, so give video only.
            args.push(device);
        }
        Source::Camera(device) => {
            let device = device.clone().unwrap_or_else(|| "/dev/video0".to_string());
            args.extend(["-f", "v4l2"].map(String::from));
            if ask_size {
                args.extend(["-video_size", "640x480"].map(String::from));
            }
            args.push("-i".to_string());
            args.push(device);
        }
    }
    args.extend([
        "-t".to_string(),
        SETTLE.to_string(),
        // Fit the picture into 640 × 480 keeping its shape, black bars around it: a squashed face
        // is harder to find.
        "-vf".to_string(),
        format!(
            "scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=decrease,pad={WIDTH}:{HEIGHT}:(ow-iw)/2:(oh-ih)/2"
        ),
        "-f".to_string(),
        "rawvideo".to_string(),
        "-pix_fmt".to_string(),
        "rgb24".to_string(),
        "pipe:1".to_string(),
    ]);
    args
}

/// What ffmpeg's complaint means.
fn classify(stderr: &str, source: &Source) -> CameraError {
    let lower = stderr.to_lowercase();
    let which = match source {
        Source::Camera(Some(d)) => d.clone(),
        Source::Camera(None) => "the first camera".to_string(),
        Source::TestPattern => "test pattern".to_string(),
    };
    if lower.contains("permission denied")
        || lower.contains("not authorized")
        || lower.contains("not permitted")
    {
        CameraError::NotAllowed
    } else if lower.contains("device or resource busy") {
        CameraError::Busy
    } else if lower.contains("no such file or directory")
        || lower.contains("no such device")
        || lower.contains("invalid device index")
    {
        CameraError::NoCamera(which)
    } else {
        let last = stderr
            .lines()
            .rev()
            .find(|l| !l.trim().is_empty())
            .unwrap_or("no message");
        CameraError::Failed(last.trim().to_string())
    }
}

/// The last whole frame in what ffmpeg wrote.
fn last_frame(raw: &[u8]) -> Option<Image> {
    let size = WIDTH * HEIGHT * 3;
    let frames = raw.len() / size;
    (frames > 0).then(|| Image {
        width: WIDTH,
        height: HEIGHT,
        rgb: raw[(frames - 1) * size..frames * size].to_vec(),
    })
}

/// One frame from `source`.
///
/// # Errors
///
/// Returns a [`CameraError`] that says what went wrong.
pub fn capture(source: &Source) -> Result<Image, CameraError> {
    capture_with(Path::new("ffmpeg"), source, cfg!(target_os = "macos"))
}

/// [`capture`] with the ffmpeg program and the kind of system given, for tests.
pub(crate) fn capture_with(
    program: &Path,
    source: &Source,
    macos: bool,
) -> Result<Image, CameraError> {
    match run_ffmpeg(program, &arguments(source, macos, true), source) {
        // A camera that has no 640 × 480 mode: let it pick its own, and scale.
        Err(CameraError::Failed(_)) if matches!(source, Source::Camera(_)) => {
            run_ffmpeg(program, &arguments(source, macos, false), source)
        }
        other => other,
    }
}

fn run_ffmpeg(program: &Path, args: &[String], source: &Source) -> Result<Image, CameraError> {
    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => CameraError::NoFfmpeg,
            _ => CameraError::Failed(e.to_string()),
        })?;
    let mut stdout = child.stdout.take().expect("stdout is piped");
    let mut stderr = child.stderr.take().expect("stderr is piped");
    let reader = std::thread::spawn(move || {
        let mut raw = Vec::new();
        let _ = stdout.read_to_end(&mut raw);
        raw
    });
    let errors = std::thread::spawn(move || {
        let mut text = String::new();
        let _ = stderr.read_to_string(&mut text);
        text
    });
    let started = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) if started.elapsed() > TIMEOUT => {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(20)),
            Err(e) => return Err(CameraError::Failed(e.to_string())),
        }
    };
    let raw = reader.join().unwrap_or_default();
    let message = errors.join().unwrap_or_default();
    match status {
        None => Err(CameraError::Failed(format!(
            "no picture within {} s",
            TIMEOUT.as_secs()
        ))),
        Some(status) if !status.success() => Err(classify(&message, source)),
        Some(_) => last_frame(&raw).ok_or_else(|| classify(&message, source)),
    }
}

#[cfg(test)]
mod tests {
    /// Run a fake ffmpeg that a test has just written. On Linux another test's fork can hold the
    /// new file open for a moment, and running it then fails with "Text file busy" (ETXTBSY); a
    /// real ffmpeg is never written just before it runs, so only the tests need to wait it out.
    #[cfg(unix)]
    fn capture_fake(fake: &Path, source: &Source) -> Result<Image, CameraError> {
        for _ in 0..50 {
            match capture_with(fake, source, false) {
                Err(CameraError::Failed(why)) if why.contains("Text file busy") => {
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                other => return other,
            }
        }
        capture_with(fake, source, false)
    }

    use super::*;

    #[test]
    fn linux_reads_v4l2_and_macos_avfoundation() {
        let linux = arguments(&Source::Camera(None), false, true).join(" ");
        assert!(
            linux.contains("-f v4l2 -video_size 640x480 -i /dev/video0"),
            "{linux}"
        );
        let mac = arguments(&Source::Camera(None), true, true).join(" ");
        assert!(
            mac.contains("-f avfoundation -framerate 30 -video_size 640x480 -i 0"),
            "{mac}"
        );
        let own = arguments(&Source::Camera(None), false, false).join(" ");
        assert!(
            own.contains("-f v4l2 -i /dev/video0"),
            "without the size: {own}"
        );
        let chosen = arguments(&Source::Camera(Some("/dev/video2".into())), false, true).join(" ");
        assert!(chosen.contains("-i /dev/video2"), "{chosen}");
        for args in [linux, mac] {
            assert!(args.contains("-pix_fmt rgb24 pipe:1"), "{args}");
            assert!(
                args.contains("force_original_aspect_ratio=decrease,pad=640:480"),
                "{args}"
            );
            assert!(
                args.contains("-t 1.5"),
                "a duration, not a frame count: {args}"
            );
        }
    }

    #[test]
    fn ffmpegs_complaints_become_advice() {
        let cam = Source::Camera(None);
        assert_eq!(
            classify("[video4linux2] /dev/video0: Permission denied", &cam),
            CameraError::NotAllowed
        );
        assert_eq!(
            classify("[AVFoundation] Not authorized to capture video", &cam),
            CameraError::NotAllowed
        );
        assert_eq!(
            classify("ioctl(VIDIOC_STREAMON): Device or resource busy", &cam),
            CameraError::Busy
        );
        assert_eq!(
            classify(
                "/dev/video9: No such file or directory",
                &Source::Camera(Some("/dev/video9".into()))
            ),
            CameraError::NoCamera("/dev/video9".into())
        );
        assert_eq!(
            classify("one\nsomething odd\n\n", &cam),
            CameraError::Failed("something odd".into())
        );
    }

    #[test]
    fn the_last_whole_frame_is_kept() {
        let size = WIDTH * HEIGHT * 3;
        let mut raw = vec![1u8; size];
        raw.extend(vec![2u8; size]);
        raw.extend(vec![3u8; 100]); // a cut-off frame
        let image = last_frame(&raw).unwrap();
        assert_eq!((image.width, image.height), (WIDTH, HEIGHT));
        assert!(image.rgb.iter().all(|b| *b == 2));
        assert!(last_frame(&raw[..size - 1]).is_none());
    }

    #[test]
    fn no_ffmpeg_is_said_plainly() {
        let missing = Path::new("/nonexistent/ffmpeg-for-a-test");
        assert_eq!(
            capture_with(missing, &Source::Camera(None), false),
            Err(CameraError::NoFfmpeg)
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_refusing_camera_is_reported_not_a_crash() {
        let dir = std::env::temp_dir().join(format!("voice-core-camera-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let fake = dir.join("ffmpeg");
        std::fs::write(
            &fake,
            "#!/bin/sh\necho '/dev/video0: Permission denied' >&2\nexit 1\n",
        )
        .unwrap();
        std::fs::set_permissions(&fake, std::os::unix::fs::PermissionsExt::from_mode(0o755))
            .unwrap();
        let result = capture_fake(&fake, &Source::Camera(None));
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(result, Err(CameraError::NotAllowed));
    }

    /// A camera without a 640 × 480 mode refuses the size; the capture tries again without it.
    #[cfg(unix)]
    #[test]
    fn a_camera_without_the_small_size_is_asked_again_without_it() {
        let dir =
            std::env::temp_dir().join(format!("voice-core-camera-size-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let fake = dir.join("ffmpeg");
        let script = format!(
            "#!/bin/sh\ncase \"$*\" in *-video_size*) echo 'Invalid argument' >&2; exit 1;; esac\nhead -c {} /dev/zero\n",
            WIDTH * HEIGHT * 3
        );
        std::fs::write(&fake, script).unwrap();
        std::fs::set_permissions(&fake, std::os::unix::fs::PermissionsExt::from_mode(0o755))
            .unwrap();
        let result = capture_fake(&fake, &Source::Camera(None));
        let _ = std::fs::remove_dir_all(&dir);
        let image = result.unwrap();
        assert_eq!((image.width, image.height), (WIDTH, HEIGHT));
    }

    /// The real ffmpeg, on its test pattern: proves the arguments and the frame reading, and
    /// opens no camera. Skipped where ffmpeg is not installed.
    #[test]
    fn a_frame_comes_back_from_the_test_pattern() {
        if Command::new("ffmpeg").arg("-version").output().is_err() {
            eprintln!("ffmpeg is not installed; skipped");
            return;
        }
        let image = capture(&Source::TestPattern).unwrap();
        assert_eq!(
            (image.width, image.height, image.rgb.len()),
            (WIDTH, HEIGHT, WIDTH * HEIGHT * 3)
        );
        let distinct: std::collections::BTreeSet<_> = image.rgb.chunks(3).collect();
        assert!(
            distinct.len() > 100,
            "{} colours: the test pattern is a picture, not a flat colour",
            distinct.len()
        );
    }

    #[test]
    fn macos_cameras_come_from_ffmpegs_device_list() {
        let stderr = "[AVFoundation indev @ 0x7f8] AVFoundation video devices:\n\
            [AVFoundation indev @ 0x7f8] [0] FaceTime HD Camera\n\
            [AVFoundation indev @ 0x7f8] [1] Capture screen 0\n\
            [AVFoundation indev @ 0x7f8] AVFoundation audio devices:\n\
            [AVFoundation indev @ 0x7f8] [0] MacBook Pro Microphone\n";
        assert_eq!(
            parse_avfoundation(stderr),
            vec![
                ("0".to_string(), "FaceTime HD Camera (0)".to_string()),
                ("1".to_string(), "Capture screen 0 (1)".to_string()),
            ]
        );
    }

    #[test]
    fn linux_cameras_are_the_capture_nodes() {
        let sys = std::env::temp_dir().join(format!("voice-core-v4l-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&sys);
        for (node, name, index) in [
            ("video0", "FHD WebCam", "0"),
            ("video1", "FHD WebCam", "1"),
            ("video2", "IR Camera", "0"),
        ] {
            std::fs::create_dir_all(sys.join(node)).unwrap();
            std::fs::write(sys.join(node).join("name"), format!("{name}\n")).unwrap();
            std::fs::write(sys.join(node).join("index"), format!("{index}\n")).unwrap();
        }
        let found = list_v4l2(&sys);
        let _ = std::fs::remove_dir_all(&sys);
        assert_eq!(
            found,
            vec![
                (
                    "/dev/video0".to_string(),
                    "FHD WebCam (/dev/video0)".to_string()
                ),
                (
                    "/dev/video2".to_string(),
                    "IR Camera (/dev/video2)".to_string()
                ),
            ]
        );
        assert_eq!(
            list_v4l2(Path::new("/nonexistent")),
            [] as [(std::string::String, std::string::String); 0]
        );
    }
}
