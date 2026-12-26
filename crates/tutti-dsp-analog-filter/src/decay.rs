//! The bounds of the impulse responses the filters of this crate have in their linear regime: a
//! small signal against the saturators' knees, where each model's transfer function is the
//! bilinear image of its analog prototype.

use num_complex::Complex64;
use tutti_dsp_section::Decay;

/// The bound of a two-pole filter `(a0 + a1 s + a2 s^2) / (s^2 + c s + 1)` times `drive` under the
/// bilinear transform `s = (1 - w) / (g (1 + w))` with the poles `poles` (a Sallen-Key filter has
/// `c = 2 - k`, a state-variable filter `c = 2 R`).
///
/// Multiplying numerator and denominator by `g^2 (1 + w)^2`: the numerator is
/// `a0 g^2 (1 + w)^2 + a1 g (1 - w^2) + a2 (1 - w)^2` and the denominator
/// `(1 - w)^2 + c g (1 - w^2) + g^2 (1 + w)^2`.
pub(crate) fn two_pole(
    g: f64,
    c: f64,
    numerator: [f64; 3],
    drive: f64,
    poles: [Complex64; 2],
) -> Decay {
    let [a0, a1, a2] = numerator;
    let top = [
        a0 * g * g + a1 * g + a2,
        2.0 * a0 * g * g - 2.0 * a2,
        a0 * g * g - a1 * g + a2,
    ]
    .map(|n| n * drive);
    let bottom = [1.0 + c * g + g * g, -2.0 + 2.0 * g * g, 1.0 - c * g + g * g];
    Decay::from_polynomials(top, bottom, poles)
}

/// The product of two polynomials in `w`, of degree at most 4.
pub(crate) fn multiply(a: &[f64], b: &[f64]) -> [f64; 5] {
    let mut out = [0.0; 5];
    for (i, x) in a.iter().enumerate() {
        for (j, y) in b.iter().enumerate() {
            if let Some(slot) = out.get_mut(i + j) {
                *slot += x * y;
            }
        }
    }
    out
}

/// The `n`th power of the polynomial `a`, of degree at most 4.
pub(crate) fn power(a: &[f64], n: usize) -> [f64; 5] {
    let mut out = [1.0, 0.0, 0.0, 0.0, 0.0];
    for _ in 0..n {
        out = multiply(&out, a);
    }
    out
}

/// The sum of two polynomials.
pub(crate) fn add(a: &[f64; 5], b: &[f64; 5]) -> [f64; 5] {
    core::array::from_fn(|i| a[i] + b[i])
}

/// A polynomial scaled.
pub(crate) fn scale(a: &[f64; 5], k: f64) -> [f64; 5] {
    a.map(|v| v * k)
}

#[cfg(test)]
mod tests;
