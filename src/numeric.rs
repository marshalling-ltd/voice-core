//! Integer-to-float conversions for sample counts, byte sizes and indices.
//!
//! A float cannot hold every large integer exactly (`f32` above 2^24, `f64` above 2^53), which is
//! why clippy's pedantic `cast_precision_loss` lint flags every such `as` cast. For the averages,
//! durations, sizes and pixel positions this crate computes, losing the last bit of a huge count
//! does not matter, so the lint is allowed once here instead of at every call site.

/// Converts an integer to a float, accepting the rounding of very large values.
pub trait ToFloat: Copy {
    /// The nearest `f32`.
    fn to_f32(self) -> f32;
    /// The nearest `f64`.
    fn to_f64(self) -> f64;
}

macro_rules! to_float {
    ($($t:ty),*) => {$(
        #[allow(clippy::cast_precision_loss, clippy::cast_lossless)]
        impl ToFloat for $t {
            fn to_f32(self) -> f32 {
                self as f32
            }
            fn to_f64(self) -> f64 {
                self as f64
            }
        }
    )*};
}

to_float!(usize, u64, u32, i32);

#[cfg(test)]
mod tests {
    use super::ToFloat;

    #[test]
    fn small_values_convert_exactly() {
        assert!((16_000usize.to_f32() - 16_000.0).abs() < f32::EPSILON);
        assert!((3u32.to_f64() - 3.0).abs() < f64::EPSILON);
        assert!((1_000_000_000u64.to_f64() - 1e9).abs() < f64::EPSILON);
    }

    #[test]
    fn huge_values_round_instead_of_failing() {
        let rounded = u64::MAX.to_f64();
        assert!(rounded > 1.8e19);
    }
}
