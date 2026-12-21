//! Small, fast pseudo-random numbers (xorshift32) for noise, sample and hold
//! and per-note random values. Not for anything that needs real randomness.

/// Seed used by [`Rng::default`] and in place of 0, which xorshift would
/// never leave.
pub const DEFAULT_SEED: u32 = 0x9e37_79b9;

/// One xorshift32 step for independent lanes of raw state. Zero stays zero.
/// Prefer [`Rng`] for scalar streams, where it also handles seed selection.
#[inline]
pub const fn xorshift32(mut state: u32) -> u32 {
    state ^= state << 13;
    state ^= state >> 17;
    state ^ (state << 5)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rng(u32);

impl Default for Rng {
    fn default() -> Self {
        Self(DEFAULT_SEED)
    }
}

impl Rng {
    /// A generator starting from `seed`; 0 becomes [`DEFAULT_SEED`].
    pub const fn new(seed: u32) -> Self {
        Self(if seed == 0 { DEFAULT_SEED } else { seed })
    }

    /// Spread sequential indices across the state space with an odd multiplier.
    /// Index zero starts at state one.
    pub fn from_index(index: u32) -> Self {
        Self(index.wrapping_mul(2_654_435_761).max(1))
    }

    /// The current state, never 0.
    pub const fn state(&self) -> u32 {
        self.0
    }

    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        self.0 = xorshift32(self.0);
        self.0
    }

    /// Uniform in `[0, 1)`, 24 bits of resolution.
    #[inline]
    pub fn unipolar(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 * (1.0 / (1u32 << 24) as f32)
    }

    /// Uniform in `[-1, 1)`, 24 bits of resolution.
    #[inline]
    pub fn bipolar(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 * (2.0 / (1u32 << 24) as f32) - 1.0
    }

    /// Round all 32 bits to `f32` before scaling. Unlike [`Self::unipolar`],
    /// this can round to 1.0, so do not use it to index a table.
    #[inline]
    pub fn rounded_unipolar(&mut self) -> f32 {
        self.next_u32() as f32 / 4_294_967_296.0
    }

    /// Full-word rounding as in [`Self::rounded_unipolar`], mapped to [-1, 1].
    #[inline]
    pub fn rounded_bipolar(&mut self) -> f32 {
        self.rounded_unipolar() * 2.0 - 1.0
    }

    /// Uniform in `0..n`, `n > 0` (with a modulo bias that is negligible for
    /// small `n`).
    #[inline]
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u32() as usize) % n
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indexed_sequence() {
        let mut rng = Rng::from_index(0);
        assert_eq!(rng.state(), 1);
        assert_eq!(rng.next_u32(), 270_369);
        assert_eq!(rng.next_u32(), 67_634_689);
        assert_eq!(rng.next_u32(), 2_647_435_461);
        assert_eq!(Rng::from_index(1).state(), 2_654_435_761);
        assert_eq!(Rng::from_index(2).state(), 1_013_904_226);
        assert_eq!(xorshift32(0), 0);
    }

    #[test]
    fn noise_conversions_preserve_sample_bits() {
        for seed in [0, 1, 0x1234_5678, u32::MAX] {
            let mut raw = Rng::from_index(seed);
            let mut rounded = raw;
            let mut full = raw;
            let mut truncated = raw;
            for _ in 0..4096 {
                let x = raw.next_u32();
                let unit = x as f32 / 4_294_967_296.0;
                let signed = x as f32 / 2_147_483_648.0 - 1.0;
                let short = (x >> 8) as f32 / 16_777_216.0;
                assert_eq!(rounded.rounded_unipolar().to_bits(), unit.to_bits());
                assert_eq!(full.rounded_bipolar().to_bits(), signed.to_bits());
                assert_eq!(truncated.bipolar().to_bits(), (short * 2.0 - 1.0).to_bits());
            }
        }
    }

    #[test]
    fn ranges() {
        let mut rng = Rng::new(7);
        for _ in 0..10_000 {
            assert!((0.0..1.0).contains(&rng.unipolar()));
            assert!((-1.0..1.0).contains(&rng.bipolar()));
            assert!(rng.below(3) < 3);
        }
    }

    #[test]
    fn zero_seed_is_replaced() {
        assert_eq!(Rng::new(0), Rng::default());
        let mut rng = Rng::new(0);
        for _ in 0..1000 {
            assert_ne!(rng.next_u32(), 0);
        }
    }

    #[test]
    fn bipolar_is_zero_mean() {
        let mut rng = Rng::default();
        let n = 100_000;
        let mean = (0..n).map(|_| rng.bipolar() as f64).sum::<f64>() / n as f64;
        assert!(mean.abs() < 0.01, "{mean}");
    }
}
