//! First-order DC rejection with a linear approximation to the pole.
use core::f32::consts::TAU;

#[derive(Clone, Copy, Debug)]
pub struct DcBlock {
    pole: f32,
    previous: f32,
    output: f32,
}

impl DcBlock {
    /// Use a cutoff well below the sample rate so the pole lies inside the unit circle.
    pub fn pole(cutoff: f32, rate: f32) -> f32 {
        1.0 - TAU * cutoff / rate
    }

    pub fn new(cutoff: f32, rate: f32) -> Self {
        Self {
            pole: Self::pole(cutoff, rate),
            previous: 0.,
            output: 0.,
        }
    }

    /// Set floor to zero for unmodified feedback, or a positive amplitude
    /// threshold to clear a decaying tail before reaching subnormal values.
    #[inline]
    pub fn process(&mut self, input: f32, floor: f32) -> f32 {
        let y = input - self.previous + self.pole * self.output;
        self.previous = input;
        self.output = if y.abs() < floor { 0. } else { y };
        self.output
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn step_response_and_feedback_floor() {
        let mut dc = DcBlock::new(5., 48000.);
        assert_eq!(dc.process(1., 0.), 1.);
        assert_eq!(dc.process(1., 0.), DcBlock::pole(5., 48000.));
        let mut dc = DcBlock::new(5., 48000.);
        assert_eq!(dc.process(1e-22, 1e-20), 0.);
        assert_eq!(dc.process(1e-22, 0.), 0.);
    }
}
