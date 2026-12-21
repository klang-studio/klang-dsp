//! Causal stereo sample-rate conversion. The caller owns the phase table and
//! the clock. Keeping the clock separate lets hosts use a precise sample counter
//! while all filter arithmetic here stays single precision and allocation-free.

use core::f32::consts::{PI, TAU};

/// Window applied to the truncated sinc before normalizing each phase.
#[derive(Clone, Copy)]
pub enum Window {
    Hann,
    Blackman,
}

/// Fill one row per fractional phase, starting with phase zero. The cutoff is
/// relative to the lower Nyquist frequency. Supply the target's sine and cosine
/// (e.g. `libm::sinf` and `libm::cosf`) to keep the kernel reproducible within
/// a given math backend. Call during setup, outside the audio thread.
///
/// Rates must be positive and finite. Use an even number of taps (at least four).
///
/// # Panics
/// Panics if the rate ratio is nonpositive or nonfinite, if the cutoff lies
/// outside (0, 1], or if scaling it for downsampling rounds it to zero.
pub fn prepare<const TAPS: usize>(
    table: &mut [[f32; TAPS]],
    output_over_input: f32,
    cutoff: f32,
    window: Window,
    sin: impl Fn(f32) -> f32,
    cos: impl Fn(f32) -> f32,
) {
    const { assert!(TAPS >= 4 && TAPS.is_multiple_of(2)) };
    assert!(output_over_input.is_finite() && output_over_input > 0.);
    assert!(cutoff > 0. && cutoff <= 1.);
    let cutoff = cutoff * output_over_input.min(1.);
    assert!(cutoff > 0., "effective cutoff must be positive");
    let phases = table.len() as f32;
    let half = (TAPS / 2) as f32;
    for (phase, row) in table.iter_mut().enumerate() {
        for (i, tap) in row.iter_mut().enumerate() {
            let x = i as f32 - half + phase as f32 / phases;
            let w = PI * x;
            let sinc = if x == 0. { cutoff } else { sin(w * cutoff) / w };
            let gain = match window {
                Window::Hann => 0.5 + 0.5 * cos(w / half),
                Window::Blackman => {
                    let a = TAU * x / TAPS as f32;
                    0.42 + 0.5 * cos(a) + 0.08 * cos(2. * a)
                }
            };
            *tap = gain * sinc;
        }
        let sum = row.iter().sum::<f32>();
        for tap in row {
            *tap /= sum;
        }
    }
}

/// Rolling stereo history. For each output frame, push all newly elapsed input
/// frames (possibly none), then read with the selected phase of the table.
pub struct StreamingResampler<const TAPS: usize> {
    history: [[f32; 2]; TAPS],
    write: usize,
}

impl<const TAPS: usize> Default for StreamingResampler<TAPS> {
    fn default() -> Self {
        const { assert!(TAPS >= 4 && TAPS.is_multiple_of(2)) };
        Self {
            history: [[0.; 2]; TAPS],
            write: 0,
        }
    }
}

impl<const TAPS: usize> StreamingResampler<TAPS> {
    /// Group delay in input frames at phase zero. Add any preceding filter
    /// delay before converting to the output rate and rounding once.
    pub const DELAY: usize = TAPS / 2;

    pub fn reset(&mut self) {
        *self = Self::default();
    }

    #[inline]
    pub fn push(&mut self, frame: [f32; 2]) {
        self.write = (self.write + 1) % TAPS;
        self.history[self.write] = frame;
    }

    #[inline]
    pub fn read(&self, kernel: &[f32; TAPS]) -> [f32; 2] {
        let mut out = [0.; 2];
        for (i, &weight) in kernel.iter().enumerate() {
            let [l, r] = self.history[(self.write + TAPS - i) % TAPS];
            out[0] += l * weight;
            out[1] += r * weight;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[should_panic(expected = "effective cutoff must be positive")]
    fn reject_underflow_before_kernel_normalization() {
        let mut table = [[0.; 4]; 2];
        prepare(
            &mut table,
            f32::from_bits(1),
            0.25,
            Window::Hann,
            f32::sin,
            f32::cos,
        );
    }

    #[test]
    fn both_windows_preserve_dc_and_reject_nyquist_when_downsampling() {
        for window in [Window::Hann, Window::Blackman] {
            let mut table = [[0.; 32]; 64];
            prepare(&mut table, 0.5, 0.93, window, f32::sin, f32::cos);
            let mut stream = StreamingResampler::default();
            for i in 0..96 {
                stream.push([1., if i % 2 == 0 { 1. } else { -1. }]);
            }
            for row in table {
                let [dc, nyquist] = stream.read(&row);
                assert!((dc - 1.).abs() < 1e-6);
                assert!(nyquist.abs() < 0.001);
            }
        }
    }

    #[test]
    fn impulse_across_wraps_uses_newest_sample_first_and_reset_clears_history() {
        let mut stream = StreamingResampler::<32>::default();
        for _ in 0..28 {
            stream.push([0., 0.]);
        }
        let mut table = [[0.; 32]; 4];
        prepare(&mut table, 2., 0.93, Window::Hann, f32::sin, f32::cos);
        for (i, _) in table[0].iter().enumerate() {
            stream.push(if i == 0 { [1., -1.] } else { [0.; 2] });
            for row in &table {
                assert_eq!(stream.read(row), [row[i], -row[i]]);
            }
        }
        stream.reset();
        assert_eq!(stream.read(&table[0]), [0.; 2]);
    }
}
