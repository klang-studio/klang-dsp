//! Four-point Lagrange interpolation independent of delay-line storage.

/// Weights for offsets −1, 0, 1, 2 around the integer sample.
/// A fraction of zero selects the second sample, one selects the third.
#[inline]
pub fn lagrange3_weights(fraction: f32) -> [f32; 4] {
    let f = fraction;
    let before = f - 1.0;
    let after = f + 1.0;
    let second = f - 2.0;
    [
        -f * before * second * (1.0 / 6.0),
        after * before * second * 0.5,
        -after * f * second * 0.5,
        after * f * before * (1.0 / 6.0),
    ]
}

/// Interpolate the four samples at offsets −1, 0, 1, 2.
#[inline]
pub fn lagrange3(samples: [f32; 4], fraction: f32) -> f32 {
    let [a, b, c, d] = lagrange3_weights(fraction);
    a * samples[0] + b * samples[1] + c * samples[2] + d * samples[3]
}

/// Prepared delay in samples. The caller defines the index origin and
/// enforces the minimum delay required by its ring buffer.
#[derive(Clone, Copy, Debug)]
pub struct CubicTap {
    pub offset: usize,
    /// In increasing delay order, from offset − 1 through offset + 2.
    pub weights: [f32; 4],
}

impl CubicTap {
    /// Split a nonnegative, finite sample delay into an integer and a cubic tap.
    #[inline]
    pub fn new(delay: f32) -> Self {
        let offset = delay as usize;
        Self {
            offset,
            weights: lagrange3_weights(delay - offset as f32),
        }
    }

    /// Scale each polynomial before multiplication. This has a different
    /// rounding path from [Self::new], relevant inside feedback loops.
    #[inline]
    pub fn scaled_first(delay: f32) -> Self {
        let offset = delay as usize;
        let f = delay - offset as f32;
        let before = f - 1.0;
        let after = f + 1.0;
        let second = f - 2.0;
        Self {
            offset,
            weights: [
                (-1.0 / 6.0) * f * before * second,
                0.5 * after * before * second,
                -0.5 * after * f * second,
                (1.0 / 6.0) * after * f * before,
            ],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reproduces_cubics_and_selects_integer_samples() {
        let cubic = |x: f32| 2.0 * x * x * x - x * x - x + 3.0;
        let samples = [-1., 0., 1., 2.].map(cubic);
        assert_eq!(lagrange3(samples, 0.), samples[1]);
        assert_eq!(lagrange3(samples, 1.), samples[2]);
        for i in 0..=1024 {
            let f = i as f32 / 1024.;
            assert!((lagrange3(samples, f) - cubic(f)).abs() < 2e-6);
        }
    }

    #[test]
    fn tap_order_and_rounding_are_preserved() {
        for i in 0..1024 {
            let d = 13. + i as f32 / 1024.;
            let f = d - 13.;
            let tap = CubicTap::new(d);
            assert_eq!(tap.offset, 13);
            assert_eq!(tap.weights, lagrange3_weights(f));
            let scaled = CubicTap::scaled_first(d);
            assert_eq!(scaled.offset, 13);
            let mut expected = [
                (1. / 6.) * (f + 1.) * f * (f - 1.),
                -0.5 * (f + 1.) * f * (f - 2.),
                0.5 * (f + 1.) * (f - 1.) * (f - 2.),
                (-1. / 6.) * f * (f - 1.) * (f - 2.),
            ];
            expected.reverse();
            assert_eq!(scaled.weights.map(f32::to_bits), expected.map(f32::to_bits));
        }
    }
}
