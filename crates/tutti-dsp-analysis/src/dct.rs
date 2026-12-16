//! The orthonormal DCT-II over a short vector, the transform that turns log mel energies into
//! cepstral coefficients.
//!
//! `c_k = s_k * sum over n of x_n cos(pi k (2n + 1) / 2N)` for `n` in `0..N`, with
//! `s_0 = sqrt(1 / N)` and `s_k = sqrt(2 / N)` (Ahmed, Natarajan and Rao, 1974). The scaling makes
//! the `N x N` matrix orthogonal, so the transform preserves the vector's norm and its inverse is
//! its transpose. It is applied directly in `O(N * K)` from a cosine table built once, which suits
//! the 20 to 128 bands of a mel bank.

use alloc::vec::Vec;
use core::num::NonZeroUsize;

use tutti_spectrum::{Band, Coefficient, ColumnCount, GridError, Spectrum, SpectrumMut};
use tutti_units::Real;

/// More coefficients asked of a DCT-II than it has points.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{outputs} coefficients asked of a transform of {inputs} points")]
pub struct TooManyOutputs {
    /// The coefficients asked for.
    pub outputs: usize,
    /// The points of the transform, the most it can give.
    pub inputs: usize,
}

/// A DCT-II of `inputs` band values that keeps the first `outputs` coefficients.
///
/// ```
/// use core::num::NonZeroUsize;
/// use tutti_dsp_analysis::Dct2;
/// use tutti_spectrum::{Band, Coefficient, Spectrum, SpectrumMut};
///
/// let n = NonZeroUsize::new(4).unwrap();
/// let dct = Dct2::new(n, n).unwrap();
/// let mut out = [0.0f64; 4];
/// dct.process(Spectrum::<f64, Band>::new(&[1.0; 4]), SpectrumMut::<f64, Coefficient>::new(&mut out))
///     .unwrap();
/// // A constant is the DC basis scaled by sqrt(N).
/// assert!((out[0] - 2.0).abs() < 1e-12 && out[1..].iter().all(|c| c.abs() < 1e-12));
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Dct2 {
    inputs: usize,
    outputs: usize,
    table: Vec<f64>,
}

impl Dct2 {
    /// The transform of `inputs` points keeping `outputs` coefficients.
    ///
    /// # Errors
    ///
    /// [`TooManyOutputs`] when `outputs` is more than `inputs`.
    pub fn new(inputs: NonZeroUsize, outputs: NonZeroUsize) -> Result<Self, TooManyOutputs> {
        let n = inputs.get();
        let k_count = outputs.get();
        if k_count > n {
            return Err(TooManyOutputs {
                outputs: k_count,
                inputs: n,
            });
        }
        let table = (0..k_count)
            .flat_map(|k| {
                let s = if k == 0 {
                    libm::sqrt(1.0 / n as f64)
                } else {
                    libm::sqrt(2.0 / n as f64)
                };
                (0..n).map(move |i| {
                    s * libm::cos(core::f64::consts::PI * (k * (2 * i + 1)) as f64 / (2 * n) as f64)
                })
            })
            .collect();
        Ok(Self {
            inputs: n,
            outputs: k_count,
            table,
        })
    }

    /// The points transformed.
    #[must_use]
    pub fn inputs(&self) -> ColumnCount<Band> {
        ColumnCount::new(self.inputs)
    }

    /// The coefficients kept.
    #[must_use]
    pub fn outputs(&self) -> ColumnCount<Coefficient> {
        ColumnCount::new(self.outputs)
    }

    /// Writes the kept coefficients of `input` into `output`, each summed in `f64` and narrowed
    /// once. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`GridError::Width`] when `input` is not [`inputs`](Self::inputs) wide or `output` is not
    /// [`outputs`](Self::outputs) wide.
    pub fn process<F: Real>(
        &self,
        input: Spectrum<'_, F, Band>,
        mut output: SpectrumMut<'_, F, Coefficient>,
    ) -> Result<(), GridError> {
        self.check(input.len().get(), output.len().get())?;
        for (out, row) in output.iter_mut().zip(self.table.chunks_exact(self.inputs)) {
            let sum: f64 = row
                .iter()
                .zip(input.iter())
                .map(|(c, &x)| c * Into::<f64>::into(x))
                .sum();
            *out = F::from_design(sum);
        }
        Ok(())
    }

    /// As [`process`](Self::process) over `f64` points, narrowed once.
    pub(crate) fn apply<F: Real>(&self, input: &[f64], output: &mut [F]) {
        for (out, row) in output.iter_mut().zip(self.table.chunks_exact(self.inputs)) {
            let sum: f64 = row.iter().zip(input).map(|(c, x)| c * x).sum();
            *out = F::from_design(sum);
        }
    }

    /// Refuses an input or an output of the wrong width.
    pub(crate) fn check(&self, inputs: usize, outputs: usize) -> Result<(), GridError> {
        if inputs != self.inputs {
            return Err(GridError::Width {
                axis: "band",
                expected: self.inputs,
                found: inputs,
            });
        }
        if outputs != self.outputs {
            return Err(GridError::Width {
                axis: "coefficient",
                expected: self.outputs,
                found: outputs,
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
