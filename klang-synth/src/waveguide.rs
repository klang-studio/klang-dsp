//! Phase compensation for tuned feedback loops.
//!
//! Prepare the angular frequency (radians per sample, strictly between 0 and π)
//! once per tuning update. The caller supplies the matching sine and cosine
//! and its two-argument arctangent to retain the host's math implementation.

/// A single frequency at which to measure filter phase delay.
#[derive(Clone, Copy, Debug)]
pub struct Frequency {
    omega: f32,
    sin: f32,
    cos: f32,
}

impl Frequency {
    #[inline]
    pub fn new(omega: f32, (sin, cos): (f32, f32)) -> Self {
        Self { omega, sin, cos }
    }

    /// Delay in samples of a filter with denominator 1 − pole · z⁻¹
    /// and a positive real numerator.
    #[inline]
    pub fn one_pole_delay(self, pole: f32, atan2: impl Fn(f32, f32) -> f32) -> f32 {
        atan2(pole * self.sin, 1.0 - pole * self.cos) / self.omega
    }

    /// Delay in samples of (1 − z⁻¹) / (1 − pole · z⁻¹).
    /// The zero at DC gives a phase lead, so the result can be negative.
    #[inline]
    pub fn dc_block_delay(self, pole: f32, atan2: impl Fn(f32, f32) -> f32) -> f32 {
        self.one_pole_delay(pole, &atan2) - atan2(self.sin, 1.0 - self.cos) / self.omega
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_complex_response_of_dc_blocker() {
        for omega in [0.03_f32, 0.1, 0.5, 1.5, 3.0] {
            let (s, c) = omega.sin_cos();
            let at = Frequency::new(omega, (s, c));
            for pole in [0.0, 0.5, 0.98] {
                // Multiply numerator by the conjugate denominator.
                let re = (1.0 - c) * (1.0 - pole * c) + s * pole * s;
                let im = s * (1.0 - pole * c) - (1.0 - c) * pole * s;
                let delay = -im.atan2(re) / omega;
                assert!((at.dc_block_delay(pole, f32::atan2) - delay).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn one_pole_at_quarter_sample_rate() {
        let w = core::f32::consts::FRAC_PI_2;
        let frequency = Frequency::new(w, (1.0, 0.0));
        for pole in [-0.95_f32, 0., 0.25, 0.999] {
            assert!((frequency.one_pole_delay(pole, f32::atan2) - pole.atan() / w).abs() < 1e-6);
        }
    }
}
