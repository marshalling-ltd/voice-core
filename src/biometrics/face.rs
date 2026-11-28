//! Whose face: `YuNet` finds faces in a camera frame, and `SFace` turns the one to check into an
//! [`Embedding`], which is compared with the enrolled face.
//!
//! This follows `OpenCV`'s `FaceDetectorYN` and `FaceRecognizerSF`, which these models were made
//! for: `YuNet` sees a 640 × 640 BGR image with values 0..255; each face it finds comes with five
//! landmarks (the eyes, the nose tip, the corners of the mouth), which are used to turn and scale
//! the face onto a fixed 112 × 112 template, the view `SFace` was trained on. `SFace` sees that crop as
//! RGB, also 0..255.

use super::Embedding;
use crate::numeric::ToFloat;
use anyhow::{Context, Result};
use std::path::Path;
use tract_onnx::prelude::*;

type Plan = std::sync::Arc<TypedSimplePlan>;

/// The size `YuNet` looks at.
const DETECT: usize = 640;
/// The size `SFace` looks at.
const CROP: usize = 112;
/// How sure `YuNet` must be that something is a face (`OpenCV`'s default).
const SCORE_THRESHOLD: f32 = 0.9;
/// Overlapping detections of one face are merged above this overlap (`OpenCV`'s default).
const NMS_THRESHOLD: f32 = 0.3;
/// Where the five landmarks of an upright face sit in `SFace`'s 112 × 112 view (the `ArcFace` template,
/// as used by `OpenCV`): right eye, left eye, nose tip, right and left corner of the mouth.
const TEMPLATE: [[f32; 2]; 5] = [
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
];

/// A camera frame: `width * height` pixels, three bytes each (red, green, blue), row by row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

impl Image {
    /// The colour at `(x, y)`, interpolated between pixels, and black outside the image.
    // Geometry: x, y, w, h and the transform's a, b read as the formulas they come from.
    #[allow(clippy::many_single_char_names, clippy::similar_names)]
    fn sample(&self, x: f32, y: f32) -> [f32; 3] {
        let (w, h) = (self.width.to_f32(), self.height.to_f32());
        if !(x > -1.0 && y > -1.0 && x < w && y < h) {
            return [0.0; 3];
        }
        let (x0, y0) = (x.floor(), y.floor());
        let (fx, fy) = (x - x0, y - y0);
        let pixel = |px: f32, py: f32| -> [f32; 3] {
            if px < 0.0 || py < 0.0 || px >= w || py >= h {
                return [0.0; 3];
            }
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let i = (py as usize * self.width + px as usize) * 3;
            [
                f32::from(self.rgb[i]),
                f32::from(self.rgb[i + 1]),
                f32::from(self.rgb[i + 2]),
            ]
        };
        let (a, b, c, d) = (
            pixel(x0, y0),
            pixel(x0 + 1.0, y0),
            pixel(x0, y0 + 1.0),
            pixel(x0 + 1.0, y0 + 1.0),
        );
        let mut out = [0.0; 3];
        for k in 0..3 {
            out[k] = a[k] * (1.0 - fx) * (1.0 - fy)
                + b[k] * fx * (1.0 - fy)
                + c[k] * (1.0 - fx) * fy
                + d[k] * fx * fy;
        }
        out
    }
}

/// A face that was found: how sure the detector is, where it is (`x, y, width, height`), and its
/// five landmarks, in the frame's pixels.
#[derive(Clone, Debug, PartialEq)]
pub struct Face {
    pub score: f32,
    pub bbox: [f32; 4],
    pub landmarks: [[f32; 2]; 5],
}

impl Face {
    fn area(&self) -> f32 {
        self.bbox[2] * self.bbox[3]
    }

    /// How much two boxes overlap: the shared area over the combined area, 0..1.
    fn overlap(&self, other: &Self) -> f32 {
        let [ax, ay, aw, ah] = self.bbox;
        let [bx, by, bw, bh] = other.bbox;
        let w = (ax + aw).min(bx + bw) - ax.max(bx);
        let h = (ay + ah).min(by + bh) - ay.max(by);
        if w <= 0.0 || h <= 0.0 {
            return 0.0;
        }
        let shared = w * h;
        shared / (self.area() + other.area() - shared)
    }
}

/// Why a frame gave no face to compare.
#[derive(Debug, PartialEq)]
pub enum FaceError {
    /// No face in the frame (too dark, turned away, out of the picture).
    NoFace,
    /// More than one face, where exactly one is needed (enrolment).
    SeveralFaces(usize),
    /// The face does not look like a live one (a flat or blurred picture, or an impossible
    /// arrangement of features).
    NotLive(String),
    /// A model failed.
    Model(String),
}

impl std::fmt::Display for FaceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoFace => write!(f, "no face in the picture: face the camera, in good light"),
            Self::SeveralFaces(n) => write!(
                f,
                "{n} faces in the picture: be alone in front of the camera"
            ),
            Self::NotLive(why) => write!(f, "this does not look like a live face: {why}"),
            Self::Model(why) => write!(f, "the face model failed: {why}"),
        }
    }
}

impl std::error::Error for FaceError {}

fn model_error(e: impl std::fmt::Display) -> FaceError {
    FaceError::Model(e.to_string())
}

/// What the lock needs from the face models, so tests can stand in for them.
pub trait FaceEngine: Send + Sync {
    /// The faces in `image`.
    ///
    /// # Errors
    ///
    /// Returns an error if the model cannot run on this input.
    fn detect(&self, image: &Image) -> Result<Vec<Face>, FaceError>;
    /// Why `image` gave no face.
    fn why_no_face(&self, image: &Image) -> String;
    /// The embedding of `face` in `image`.
    ///
    /// # Errors
    ///
    /// Returns an error if the model cannot run on this input.
    fn embed(&self, image: &Image, face: &Face) -> Result<Embedding, FaceError>;
}

impl FaceEngine for FaceModels {
    fn detect(&self, image: &Image) -> Result<Vec<Face>, FaceError> {
        Self::detect(self, image)
    }
    fn why_no_face(&self, image: &Image) -> String {
        Self::why_no_face(self, image)
    }
    fn embed(&self, image: &Image, face: &Face) -> Result<Embedding, FaceError> {
        Self::embed(self, image, face)
    }
}

/// The face detector and recogniser, loaded and ready.
pub struct FaceModels {
    detector: Plan,
    recogniser: Plan,
    /// How sure the detector was of its surest guess in the last frame, face or not: says how
    /// close a "no face" was.
    surest: std::sync::atomic::AtomicU32,
}

impl FaceModels {
    /// Load the two model files (the catalogue's `face-detection` and `face-recognition` models).
    ///
    /// # Errors
    ///
    /// Returns an error if a file cannot be read or is not the model expected.
    pub fn load(detector: &Path, recogniser: &Path) -> Result<Self> {
        let load = |path: &Path, size: usize| -> Result<Plan> {
            tract_onnx::onnx()
                .model_for_path(path)
                .with_context(|| format!("could not read the face model {}", path.display()))?
                .with_input_fact(0, f32::fact([1, 3, size, size]).into())?
                .into_optimized()?
                .into_runnable()
                .with_context(|| format!("{} is not the face model expected", path.display()))
        };
        Ok(Self {
            detector: load(detector, DETECT)?,
            recogniser: load(recogniser, CROP)?,
            surest: std::sync::atomic::AtomicU32::new(0),
        })
    }

    /// Every face in `image`, the surest first.
    ///
    /// # Errors
    ///
    /// Returns [`FaceError::Model`] if the detector fails.
    pub fn detect(&self, image: &Image) -> Result<Vec<Face>, FaceError> {
        // Fit the frame into the detector's square, keeping its shape; the rest stays black.
        let scale =
            (DETECT.to_f32() / image.width.to_f32()).min(DETECT.to_f32() / image.height.to_f32());
        let mut input = tract_ndarray::Array4::<f32>::zeros((1, 3, DETECT, DETECT));
        for y in 0..DETECT {
            for x in 0..DETECT {
                let [r, g, b] = image.sample(x.to_f32() / scale, y.to_f32() / scale);
                // BGR, as OpenCV hands images to the detector.
                input[[0, 0, y, x]] = b;
                input[[0, 1, y, x]] = g;
                input[[0, 2, y, x]] = r;
            }
        }
        let outputs = self
            .detector
            .run(tvec!(Tensor::from(input).into()))
            .map_err(model_error)?;
        let mut views = Vec::with_capacity(outputs.len());
        for o in &outputs {
            views.push(o.to_plain_array_view::<f32>().map_err(model_error)?);
        }
        if views.len() != 12 {
            return Err(FaceError::Model(format!("{} outputs, not 12", views.len())));
        }
        let mut faces = Vec::new();
        let mut surest: f32 = 0.0;
        for (level, stride) in [8usize, 16, 32].into_iter().enumerate() {
            let (cls, obj, bbox, kps) = (
                views[level].as_slice().unwrap_or_default(),
                views[3 + level].as_slice().unwrap_or_default(),
                views[6 + level].as_slice().unwrap_or_default(),
                views[9 + level].as_slice().unwrap_or_default(),
            );
            let (found, best) = decode(stride, cls, obj, bbox, kps);
            faces.extend(found);
            surest = surest.max(best);
        }
        self.surest
            .store(surest.to_bits(), std::sync::atomic::Ordering::Relaxed);
        let mut faces = suppress(faces);
        for face in &mut faces {
            for v in &mut face.bbox {
                *v /= scale;
            }
            for point in &mut face.landmarks {
                point[0] /= scale;
                point[1] /= scale;
            }
        }
        Ok(faces)
    }

    /// Why the last [`detect`](Self::detect) found no face in `image`: how bright the frame
    /// was and how close the detector came, so "too dark" and "covered" can be told apart from
    /// "turned away".
    #[must_use]
    pub fn why_no_face(&self, image: &Image) -> String {
        let surest = f32::from_bits(self.surest.load(std::sync::atomic::Ordering::Relaxed));
        explain_no_face(brightness(image), surest)
    }

    /// The embedding of `face`, found in `image`.
    ///
    /// # Errors
    ///
    /// Returns [`FaceError::Model`] if the recogniser fails.
    pub fn embed(&self, image: &Image, face: &Face) -> Result<Embedding, FaceError> {
        let crop = align(image, &face.landmarks);
        let outputs = self
            .recogniser
            .run(tvec!(Tensor::from(crop).into()))
            .map_err(model_error)?;
        let values: Vec<f32> = outputs[0]
            .to_plain_array_view::<f32>()
            .map_err(model_error)?
            .iter()
            .copied()
            .collect();
        Embedding::new(values).map_err(model_error)
    }
}

/// The faces one stride's outputs describe. `YuNet` divides the 640 × 640 view into a grid of
/// `640 / stride` cells per side; each cell says how likely a face is centred near it, and where
/// its box and landmarks are, relative to the cell.
// Geometry: x, y, w, h and the transform's a, b read as the formulas they come from.
#[allow(clippy::many_single_char_names, clippy::similar_names)]
fn decode(stride: usize, cls: &[f32], obj: &[f32], bbox: &[f32], kps: &[f32]) -> (Vec<Face>, f32) {
    let cols = DETECT / stride;
    let cells = cols * cols;
    if cls.len() < cells || obj.len() < cells || bbox.len() < cells * 4 || kps.len() < cells * 10 {
        return (Vec::new(), 0.0);
    }
    let s = stride.to_f32();
    let mut faces = Vec::new();
    let mut surest: f32 = 0.0;
    for i in 0..cells {
        let score = (cls[i].clamp(0.0, 1.0) * obj[i].clamp(0.0, 1.0)).sqrt();
        surest = surest.max(score);
        if score < SCORE_THRESHOLD {
            continue;
        }
        let (col, row) = ((i % cols).to_f32(), (i / cols).to_f32());
        let b = &bbox[i * 4..i * 4 + 4];
        let (cx, cy) = ((col + b[0]) * s, (row + b[1]) * s);
        let (w, h) = (b[2].exp() * s, b[3].exp() * s);
        let k = &kps[i * 10..i * 10 + 10];
        let mut landmarks = [[0.0; 2]; 5];
        for (n, point) in landmarks.iter_mut().enumerate() {
            *point = [(k[2 * n] + col) * s, (k[2 * n + 1] + row) * s];
        }
        faces.push(Face {
            score,
            bbox: [cx - w / 2.0, cy - h / 2.0, w, h],
            landmarks,
        });
    }
    (faces, surest)
}

/// Keep the surest of each group of overlapping detections (non-maximum suppression).
fn suppress(mut faces: Vec<Face>) -> Vec<Face> {
    faces.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<Face> = Vec::new();
    for face in faces {
        if kept.iter().all(|k| k.overlap(&face) <= NMS_THRESHOLD) {
            kept.push(face);
        }
    }
    kept
}

/// How bright `image` is on average, 0 (black) to 255 (white).
#[must_use]
pub fn brightness(image: &Image) -> f32 {
    if image.rgb.is_empty() {
        return 0.0;
    }
    let mean = image.rgb.iter().map(|b| f64::from(*b)).sum::<f64>() / image.rgb.len().to_f64();
    #[allow(clippy::cast_possible_truncation)]
    let mean = mean as f32;
    mean
}

/// A "no face" message that says what the frame looked like.
fn explain_no_face(brightness: f32, surest: f32) -> String {
    let light = if brightness < 8.0 {
        "the picture is black: is the camera covered, or its privacy shutter closed?"
    } else if brightness < 40.0 {
        "the picture is very dark: more light, please"
    } else {
        "face the camera, closer, in good light"
    };
    format!(
        "no face in the picture (brightness {brightness:.0} of 255; the surest guess was {surest:.2}, a face needs {SCORE_THRESHOLD:.2}): {light}"
    )
}

/// The face to check in a frame: the biggest, that is the person nearest the camera.
///
/// # Errors
///
/// Returns [`FaceError::NoFace`] if there is none.
pub fn nearest(faces: &[Face]) -> Result<&Face, FaceError> {
    faces
        .iter()
        .max_by(|a, b| a.area().total_cmp(&b.area()))
        .ok_or(FaceError::NoFace)
}

/// The face to enrol: there must be exactly one, so that nobody else is enrolled by mistake.
///
/// # Errors
///
/// Returns [`FaceError::NoFace`] or [`FaceError::SeveralFaces`].
pub fn only(faces: &[Face]) -> Result<&Face, FaceError> {
    match faces {
        [] => Err(FaceError::NoFace),
        [one] => Ok(one),
        many => Err(FaceError::SeveralFaces(many.len())),
    }
}

/// Smallest face, in pixels per side, that has enough detail to judge.
const MIN_LIVE_SIDE: usize = 24;
/// A real face has shading and features: its brightness varies by at least this much (standard
/// deviation, 0..255). A flat print, a blank screen or a covered lens varies less.
const MIN_CONTRAST: f32 = 10.0;
/// A real face, in focus, has fine detail: the variance of its Laplacian is at least this. A
/// blurred or smoothed-over picture has less.
const MIN_DETAIL: f32 = 3.0;

/// Brightness (0..255) of each pixel of the part of `image` inside `bbox`, row by row, with its
/// width and height. Empty if the box is outside the picture.
fn luma_crop(image: &Image, bbox: [f32; 4]) -> (Vec<f32>, usize, usize) {
    let (iw, ih) = (image.width.to_f32(), image.height.to_f32());
    let x0 = bbox[0].clamp(0.0, iw);
    let y0 = bbox[1].clamp(0.0, ih);
    let x1 = (bbox[0] + bbox[2]).clamp(0.0, iw);
    let y1 = (bbox[1] + bbox[3]).clamp(0.0, ih);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let (x0, y0, x1, y1) = (x0 as usize, y0 as usize, x1 as usize, y1 as usize);
    let mut out = Vec::with_capacity((x1 - x0) * (y1 - y0));
    for y in y0..y1 {
        for x in x0..x1 {
            let i = (y * image.width + x) * 3;
            let Some(px) = image.rgb.get(i..i + 3) else {
                continue;
            };
            out.push(
                0.299 * f32::from(px[0]) + 0.587 * f32::from(px[1]) + 0.114 * f32::from(px[2]),
            );
        }
    }
    (out, x1 - x0, y1 - y0)
}

/// Whether the five landmarks (eyes, nose, mouth corners) are arranged like a real, upright-ish
/// face: eyes level enough, nose between the eyes and the mouth, mouth below the eyes.
fn plausible_layout(l: &[[f32; 2]; 5]) -> bool {
    let [eye_a, eye_b, nose, mouth_a, mouth_b] = *l;
    let span = (eye_b[0] - eye_a[0]).abs();
    let tilt = (eye_b[1] - eye_a[1]).abs();
    if span < 1.0 || tilt > span {
        return false;
    }
    let eyes_y = f32::midpoint(eye_a[1], eye_b[1]);
    let mouth_y = f32::midpoint(mouth_a[1], mouth_b[1]);
    let (left, right) = (eye_a[0].min(eye_b[0]), eye_a[0].max(eye_b[0]));
    nose[1] > eyes_y && nose[1] < mouth_y && nose[0] > left && nose[0] < right
}

/// Check that `face`, found in `image`, looks like a live one rather than a flat, blurred or
/// impossible picture of one. This looks at a single frame, so it catches crude fakes: a
/// photo held up close, a blank or smoothed picture, a wrong detection. It does not catch a
/// sharp, well-lit photo or screen replay; that needs movement across frames or a depth sensor.
///
/// # Errors
///
/// Returns [`FaceError::NotLive`] saying what was wrong.
pub fn check_live(image: &Image, face: &Face) -> Result<(), FaceError> {
    let (luma, w, h) = luma_crop(image, face.bbox);
    if w < MIN_LIVE_SIDE || h < MIN_LIVE_SIDE {
        return Err(FaceError::NotLive(
            "the face is too small or too far away: come closer to the camera".into(),
        ));
    }
    if !plausible_layout(&face.landmarks) {
        return Err(FaceError::NotLive(
            "the face features are not where a face has them: look straight at the camera".into(),
        ));
    }
    let n = luma.len().to_f32();
    let mean = luma.iter().sum::<f32>() / n;
    let contrast = (luma.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / n).sqrt();
    if contrast < MIN_CONTRAST {
        return Err(FaceError::NotLive(format!(
            "the face is flat (contrast {contrast:.1}, a face needs {MIN_CONTRAST:.1}): check the lighting and that nothing covers it"
        )));
    }
    // Laplacian over the interior: four neighbours minus four times the centre.
    let mut sum = 0.0_f32;
    let mut sum_sq = 0.0_f32;
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let at = |xx: usize, yy: usize| luma[yy * w + xx];
            let lap = at(x - 1, y) + at(x + 1, y) + at(x, y - 1) + at(x, y + 1) - 4.0 * at(x, y);
            sum += lap;
            sum_sq += lap * lap;
        }
    }
    let m = ((w - 2) * (h - 2)).to_f32();
    let detail = sum_sq / m - (sum / m).powi(2);
    if detail < MIN_DETAIL {
        return Err(FaceError::NotLive(format!(
            "the face is blurred or smoothed over (detail {detail:.1}, a face needs {MIN_DETAIL:.1}): hold still and clean the lens"
        )));
    }
    Ok(())
}

/// The similarity transform (turn, scale and move, no stretching) that best carries `from` onto
/// `to`, by least squares: `x' = a x - b y + tx`, `y' = b x + a y + ty`. Returns `[a, b, tx, ty]`.
fn similarity(from: &[[f32; 2]; 5], to: &[[f32; 2]; 5]) -> [f32; 4] {
    let n = from.len().to_f32();
    let mean = |p: &[[f32; 2]; 5]| {
        let (sx, sy) = p.iter().fold((0.0, 0.0), |(x, y), q| (x + q[0], y + q[1]));
        [sx / n, sy / n]
    };
    let (mf, mt) = (mean(from), mean(to));
    let (mut dot, mut cross, mut norm) = (0.0, 0.0, 0.0);
    for (f, t) in from.iter().zip(to) {
        let (fx, fy) = (f[0] - mf[0], f[1] - mf[1]);
        let (tx, ty) = (t[0] - mt[0], t[1] - mt[1]);
        dot += fx * tx + fy * ty;
        cross += fx * ty - fy * tx;
        norm += fx * fx + fy * fy;
    }
    if norm == 0.0 {
        return [1.0, 0.0, mt[0] - mf[0], mt[1] - mf[1]];
    }
    let (a, b) = (dot / norm, cross / norm);
    [
        a,
        b,
        mt[0] - (a * mf[0] - b * mf[1]),
        mt[1] - (b * mf[0] + a * mf[1]),
    ]
}

/// `SFace`'s input: the face turned and scaled onto the 112 × 112 template, RGB, 0..255.
// Geometry: x, y, w, h and the transform's a, b read as the formulas they come from.
#[allow(clippy::many_single_char_names, clippy::similar_names)]
fn align(image: &Image, landmarks: &[[f32; 2]; 5]) -> tract_ndarray::Array4<f32> {
    let [a, b, tx, ty] = similarity(landmarks, &TEMPLATE);
    // Each pixel of the crop comes from the frame: undo the transform.
    let det = a * a + b * b;
    let mut out = tract_ndarray::Array4::<f32>::zeros((1, 3, CROP, CROP));
    for v in 0..CROP {
        for u in 0..CROP {
            let (du, dv) = (u.to_f32() - tx, v.to_f32() - ty);
            let x = (a * du + b * dv) / det;
            let y = (-b * du + a * dv) / det;
            let [r, g, bl] = image.sample(x, y);
            out[[0, 0, v, u]] = r;
            out[[0, 1, v, u]] = g;
            out[[0, 2, v, u]] = bl;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn face(score: f32, bbox: [f32; 4]) -> Face {
        Face {
            score,
            bbox,
            landmarks: [[0.0; 2]; 5],
        }
    }

    const LAYOUT: [[f32; 2]; 5] = [
        [30.0, 30.0],
        [70.0, 30.0],
        [50.0, 50.0],
        [35.0, 70.0],
        [65.0, 70.0],
    ];

    /// A 100 × 100 frame whose pixels are `value(x, y)` grey.
    fn grey(value: impl Fn(usize, usize) -> u8) -> Image {
        let mut rgb = Vec::new();
        for y in 0..100 {
            for x in 0..100 {
                rgb.extend([value(x, y); 3]);
            }
        }
        Image {
            width: 100,
            height: 100,
            rgb,
        }
    }

    fn live_face(landmarks: [[f32; 2]; 5]) -> Face {
        Face {
            score: 0.99,
            bbox: [10.0, 10.0, 80.0, 80.0],
            landmarks,
        }
    }

    /// Fine, uneven detail, like skin: a fixed pseudo-random pattern.
    fn textured(x: usize, y: usize) -> u8 {
        let h = (x * 7919 + y * 104_729 + x * y * 31) % 97;
        u8::try_from(80 + h).unwrap()
    }

    #[test]
    fn a_textured_face_with_a_real_layout_is_live() {
        assert_eq!(check_live(&grey(textured), &live_face(LAYOUT)), Ok(()));
    }

    #[test]
    fn a_flat_picture_is_not_live() {
        let r = check_live(&grey(|_, _| 120), &live_face(LAYOUT));
        assert!(matches!(r, Err(FaceError::NotLive(m)) if m.contains("flat")));
    }

    #[test]
    fn a_smooth_gradient_is_not_live() {
        // Plenty of contrast, but no fine detail: like a blurred print.
        let r = check_live(
            &grey(|x, _| u8::try_from(x * 2).unwrap()),
            &live_face(LAYOUT),
        );
        assert!(matches!(r, Err(FaceError::NotLive(m)) if m.contains("blurred")));
    }

    #[test]
    fn a_tiny_face_is_not_live() {
        let mut f = live_face(LAYOUT);
        f.bbox = [10.0, 10.0, 12.0, 12.0];
        let r = check_live(&grey(textured), &f);
        assert!(matches!(r, Err(FaceError::NotLive(m)) if m.contains("too small")));
    }

    #[test]
    fn a_box_outside_the_picture_is_not_live() {
        let mut f = live_face(LAYOUT);
        f.bbox = [500.0, 500.0, 80.0, 80.0];
        assert!(matches!(
            check_live(&grey(textured), &f),
            Err(FaceError::NotLive(_))
        ));
    }

    #[test]
    fn features_in_impossible_places_are_not_live() {
        let mut upside_down = LAYOUT;
        upside_down.swap(2, 3); // a mouth corner where the nose goes
        let mut tilted = LAYOUT;
        tilted[1][1] = 90.0; // an eye far below the other
        let mut nose_outside = LAYOUT;
        nose_outside[2][0] = 90.0;
        for landmarks in [upside_down, tilted, nose_outside] {
            assert!(matches!(
                check_live(&grey(textured), &live_face(landmarks)),
                Err(FaceError::NotLive(m)) if m.contains("features")
            ));
        }
    }

    #[test]
    fn the_not_live_message_says_why() {
        let m = FaceError::NotLive("flat".into()).to_string();
        assert!(m.contains("live face") && m.contains("flat"));
    }

    #[test]
    fn overlapping_detections_of_one_face_become_one() {
        let kept = suppress(vec![
            face(0.92, [10.0, 10.0, 100.0, 100.0]),
            face(0.97, [12.0, 11.0, 100.0, 100.0]),
            face(0.95, [300.0, 300.0, 80.0, 80.0]),
        ]);
        assert_eq!(kept.len(), 2);
        assert!((kept[0].score - 0.97).abs() < 1e-6, "the surest is kept");
    }

    #[test]
    fn the_nearest_face_is_the_biggest() {
        let faces = [
            face(0.99, [0.0, 0.0, 50.0, 50.0]),
            face(0.91, [0.0, 0.0, 200.0, 180.0]),
        ];
        assert!((nearest(&faces).unwrap().bbox[2] - 200.0).abs() < 1e-6);
        assert_eq!(nearest(&[]), Err(FaceError::NoFace));
    }

    #[test]
    fn enrolment_needs_exactly_one_face() {
        let one = [face(0.99, [0.0, 0.0, 50.0, 50.0])];
        assert!(only(&one).is_ok());
        assert_eq!(only(&[]), Err(FaceError::NoFace));
        let two = [one[0].clone(), face(0.95, [100.0, 0.0, 50.0, 50.0])];
        assert_eq!(only(&two), Err(FaceError::SeveralFaces(2)));
    }

    /// One confident cell decodes to a box centred on that cell and landmarks relative to it.
    #[test]
    fn a_confident_cell_decodes_to_a_face_where_it_is() {
        let cells = (DETECT / 32) * (DETECT / 32);
        let (mut cls, mut obj) = (vec![0.0; cells], vec![0.0; cells]);
        let (mut bbox, mut kps) = (vec![0.0; cells * 4], vec![0.0; cells * 10]);
        let i = 3 * 20 + 5; // row 3, column 5
        cls[i] = 0.98;
        obj[i] = 0.99;
        bbox[i * 4..i * 4 + 4].copy_from_slice(&[0.5, 0.5, 1.0f32.ln(), 2.0f32.ln()]);
        kps[i * 10] = 0.25;
        let (faces, surest) = decode(32, &cls, &obj, &bbox, &kps);
        assert!((surest - (0.98f32 * 0.99).sqrt()).abs() < 1e-4);
        assert_eq!(faces.len(), 1);
        let f = &faces[0];
        // Centre (5.5, 3.5) cells of 32 px; 32 px wide, 64 px tall.
        assert!((f.bbox[0] - (176.0 - 16.0)).abs() < 1e-3, "{:?}", f.bbox);
        assert!((f.bbox[1] - (112.0 - 32.0)).abs() < 1e-3, "{:?}", f.bbox);
        assert!((f.bbox[2] - 32.0).abs() < 1e-3 && (f.bbox[3] - 64.0).abs() < 1e-3);
        assert!((f.landmarks[0][0] - 5.25 * 32.0).abs() < 1e-3);
        assert_eq!(
            decode(32, &cls[..10], &obj, &bbox, &kps).0.len(),
            0,
            "short outputs are ignored"
        );
    }

    #[test]
    fn weak_cells_are_not_faces() {
        let cells = (DETECT / 32) * (DETECT / 32);
        let cls = vec![0.8; cells];
        let obj = vec![0.8; cells];
        let (faces, surest) = decode(
            32,
            &cls,
            &obj,
            &vec![0.0; cells * 4],
            &vec![0.0; cells * 10],
        );
        assert_eq!(faces.len(), 0, "a score of 0.8 is below the 0.9 needed");
        assert!((surest - 0.8).abs() < 1e-4, "the near miss is reported");
    }

    /// The transform found carries points onto a turned, scaled and moved copy of themselves.
    #[test]
    fn the_similarity_transform_recovers_a_known_one() {
        let (a, b, tx, ty) = (0.8_f32, 0.3_f32, 10.0_f32, -4.0_f32);
        let from = [
            [100.0, 120.0],
            [150.0, 118.0],
            [126.0, 150.0],
            [105.0, 180.0],
            [148.0, 178.0],
        ];
        let to = from.map(|[x, y]| [a * x - b * y + tx, b * x + a * y + ty]);
        let got = similarity(&from, &to);
        for (g, w) in got.iter().zip([a, b, tx, ty]) {
            assert!((g - w).abs() < 1e-3, "{got:?}");
        }
    }

    /// Landmarks already on the template give a crop that is the image itself.
    #[test]
    fn aligning_a_face_already_in_place_copies_it() {
        let rgb: Vec<u8> = (0..CROP * CROP)
            .flat_map(|i| {
                #[allow(clippy::cast_possible_truncation)]
                let v = (i % 251) as u8;
                [v, 255 - v, 7]
            })
            .collect();
        let image = Image {
            width: CROP,
            height: CROP,
            rgb,
        };
        let crop = align(&image, &TEMPLATE);
        for (y, x) in [(0, 0), (40, 60), (111, 111)] {
            let i = (y * CROP + x) * 3;
            assert!((crop[[0, 0, y, x]] - f32::from(image.rgb[i])).abs() < 0.5);
            assert!((crop[[0, 1, y, x]] - f32::from(image.rgb[i + 1])).abs() < 0.5);
        }
    }

    #[test]
    fn sampling_outside_the_image_is_black() {
        let image = Image {
            width: 2,
            height: 2,
            rgb: vec![200; 12],
        };
        assert_eq!(image.sample(-5.0, 0.0), [0.0; 3]);
        assert_eq!(image.sample(0.0, 9.0), [0.0; 3]);
        assert!((image.sample(0.5, 0.5)[0] - 200.0).abs() < 1e-3);
    }

    #[test]
    fn a_no_face_message_tells_dark_from_covered_from_turned_away() {
        assert!(explain_no_face(2.0, 0.01).contains("covered"));
        assert!(explain_no_face(25.0, 0.2).contains("very dark"));
        let lit = explain_no_face(120.0, 0.62);
        assert!(lit.contains("brightness 120 of 255"), "{lit}");
        assert!(
            lit.contains("surest guess was 0.62, a face needs 0.90"),
            "{lit}"
        );
        assert!(lit.contains("closer"), "{lit}");
    }

    #[test]
    fn brightness_is_the_average() {
        let image = Image {
            width: 2,
            height: 1,
            rgb: vec![0, 0, 0, 255, 255, 255],
        };
        assert!((brightness(&image) - 127.5).abs() < 1e-3);
    }

    #[test]
    fn a_truncated_picture_gives_only_the_pixels_it_has() {
        // Claims 4x4 but holds only two pixels.
        let image = Image {
            width: 4,
            height: 4,
            rgb: vec![10, 10, 10, 20, 20, 20],
        };
        let (pixels, w, h) = luma_crop(&image, [0.0, 0.0, 4.0, 4.0]);
        assert_eq!((w, h), (4, 4));
        assert_eq!(pixels.len(), 2);
    }
}
