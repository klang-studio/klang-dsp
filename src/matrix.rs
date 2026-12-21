//! Orthogonal mixing for eight feedback lines.

/// Unnormalized Walsh-Hadamard transform. Apply 1/sqrt(8) once in the
/// feedback path, possibly folded into the line gains.
#[inline]
pub fn hadamard8(x: &mut [f32; 8]) {
    for step in [1, 2, 4] {
        for pair in x.chunks_exact_mut(2 * step) {
            let (left, right) = pair.split_at_mut(step);
            for (a, b) in left.iter_mut().zip(right) {
                (*a, *b) = (*a + *b, *a - *b);
            }
        }
    }
}

/// Reflect across the hyperplane perpendicular to the all-ones vector.
#[inline]
pub fn householder8(mut x: [f32; 8]) -> [f32; 8] {
    let twice_mean = x.iter().sum::<f32>() * 0.25;
    for sample in &mut x {
        *sample -= twice_mean;
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn basis_and_energy() {
        for i in 0..8 {
            let mut x = [0.; 8];
            x[i] = 1.;
            let mut h = x;
            hadamard8(&mut h);
            for (j, value) in h.iter().enumerate() {
                assert_eq!(
                    *value,
                    if (i & j).count_ones() % 2 == 0 {
                        1.
                    } else {
                        -1.
                    }
                );
            }
            hadamard8(&mut h);
            assert_eq!(h, x.map(|v| v * 8.));
            let reflected = householder8(x);
            assert_eq!(reflected, x.map(|v| v - 0.25));
            assert_eq!(householder8(reflected), x);
            assert_eq!(reflected.iter().map(|v| v * v).sum::<f32>(), 1.);
        }
    }
}
