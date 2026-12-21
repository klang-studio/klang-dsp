//! RBJ filter designs for callers that supply their own trigonometry.

use super::BiquadCoefs;

/// Peak and shelf gains are specified in decibels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Rbj {
    Lp,
    Hp,
    BandPass,
    Peak(f32),
    LowShelf(f32),
    HighShelf(f32),
}

impl Rbj {
    /// Design with (sin ω, cos ω), ω = 2π f / sample_rate, and positive Q.
    /// Pass the math functions used to tune the filter, e.g. `libm::powf` and
    /// `libm::sqrtf` or the host's `f32::powf` and `f32::sqrt`.
    /// Direct division by a0 preserves the rounding of the filter design.
    #[inline]
    pub fn coefficients(
        self,
        (sin, cos): (f32, f32),
        q: f32,
        pow: impl FnOnce(f32, f32) -> f32,
        sqrt: impl FnOnce(f32) -> f32,
    ) -> BiquadCoefs {
        let alpha = sin / (2.0 * q);
        let a = [1.0 + alpha, -2.0 * cos, 1.0 - alpha];
        let (b, a) = match self {
            Self::Lp => {
                let mid = 1.0 - cos;
                ([mid * 0.5, mid, mid * 0.5], a)
            }
            Self::Hp => {
                let mid = 1.0 + cos;
                ([mid * 0.5, -mid, mid * 0.5], a)
            }
            Self::BandPass => ([alpha, 0.0, -alpha], a),
            Self::Peak(db) => {
                let g = pow(10.0, db / 40.0);
                (
                    [1.0 + alpha * g, -2.0 * cos, 1.0 - alpha * g],
                    [1.0 + alpha / g, -2.0 * cos, 1.0 - alpha / g],
                )
            }
            Self::LowShelf(db) | Self::HighShelf(db) => {
                let g = pow(10.0, db / 40.0);
                let beta = 2.0 * sqrt(g) * alpha;
                Self::shelf_terms(matches!(self, Self::LowShelf(_)), g, cos, beta)
            }
        };
        BiquadCoefs {
            b0: b[0] / a[0],
            b1: b[1] / a[0],
            b2: b[2] / a[0],
            a1: a[1] / a[0],
            a2: a[2] / a[0],
        }
    }

    #[inline]
    pub(super) fn shelf_terms(low: bool, gain: f32, cos: f32, beta: f32) -> ([f32; 3], [f32; 3]) {
        let plus = gain + 1.0;
        let minus = gain - 1.0;
        let (x, y, b1, a1) = if low {
            (
                plus - minus * cos,
                plus + minus * cos,
                2.0 * gain * (minus - plus * cos),
                -2.0 * (minus + plus * cos),
            )
        } else {
            (
                plus + minus * cos,
                plus - minus * cos,
                -2.0 * gain * (minus + plus * cos),
                2.0 * (minus - plus * cos),
            )
        };
        (
            [gain * (x + beta), b1, gain * (x - beta)],
            [y + beta, a1, y - beta],
        )
    }
}
