use alloc::vec::Vec;

use tutti_spectrum::{Band, Coefficient, ColumnCount, GridError, Spectrum, SpectrumMut};
use tutti_units::Real;

/// The reason a [`Dct2`] cannot be built.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[non_exhaustive]
pub enum Dct2Error {
    /// The transform has no points.
    #[error("a transform of no points")]
    NoInputs,
    /// No coefficients are asked for.
    #[error("no coefficients asked of the transform")]
    NoOutputs,
    /// More coefficients are asked for than the transform has points.
    #[error("{} coefficients asked of a transform of {} points", outputs.get(), inputs.get())]
    TooManyOutputs {
        /// The coefficients asked for.
        outputs: ColumnCount<Coefficient>,
        /// The points of the transform.
        inputs: ColumnCount<Band>,
    },
}

/// The discrete cosine transform of type II, which turns band energies into a few numbers that
/// describe their shape.
///
/// The first output is the overall level, the next the tilt, and further ones finer detail. It is
/// the last step of an [`Mfcc`](crate::Mfcc). It keeps the first `outputs` coefficients.
///
/// It is orthonormal (Ahmed, Natarajan and Rao, 1974):
/// `c_k = s_k * sum_n x_n cos(pi k (2n + 1) / 2N)`, with `s_0 = sqrt(1 / N)` and
/// `s_k = sqrt(2 / N)`. So it keeps the length of the vector, and its inverse is its transpose.
///
/// It is computed directly from a table made once, which suits 20 to 128 bands.
///
/// # Examples
///
/// Four equal values have a level and no shape:
///
/// ```
/// use tutti_dsp_analysis::Dct2;
/// use tutti_spectrum::{Band, Coefficient, ColumnCount, Spectrum, SpectrumMut};
///
/// let dct = Dct2::new(ColumnCount::<Band>::new(4), ColumnCount::<Coefficient>::new(4)).unwrap();
/// let mut out = [0.0f64; 4];
/// dct.process(Spectrum::<f64, Band>::new(&[1.0; 4]), SpectrumMut::<f64, Coefficient>::new(&mut out))
///     .unwrap();
/// assert!((out[0] - 2.0).abs() < 1e-12 && out[1..].iter().all(|c| c.abs() < 1e-12));
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Dct2 {
    inputs: usize,
    outputs: usize,
    table: Vec<f64>,
}

impl Dct2 {
    /// Creates a transform of `inputs` points that keeps `outputs` coefficients.
    ///
    /// See [`Dct2`](Self#examples) for an example.
    ///
    /// # Errors
    ///
    /// [`Dct2Error::NoInputs`] or [`Dct2Error::NoOutputs`] for a count of 0, and
    /// [`Dct2Error::TooManyOutputs`] if `outputs` is more than `inputs`.
    pub fn new(
        inputs: ColumnCount<Band>,
        outputs: ColumnCount<Coefficient>,
    ) -> Result<Self, Dct2Error> {
        let n = inputs.get();
        let k_count = outputs.get();
        if n == 0 {
            return Err(Dct2Error::NoInputs);
        }
        if k_count == 0 {
            return Err(Dct2Error::NoOutputs);
        }
        if k_count > n {
            return Err(Dct2Error::TooManyOutputs { outputs, inputs });
        }
        let table = (0..k_count)
            .flat_map(|k| {
                let s = if k == 0 {
                    Real::sqrt(1.0 / n as f64)
                } else {
                    Real::sqrt(2.0 / n as f64)
                };
                (0..n).map(move |i| {
                    s * Real::cos(core::f64::consts::PI * (k * (2 * i + 1)) as f64 / (2 * n) as f64)
                })
            })
            .collect();
        Ok(Self {
            inputs: n,
            outputs: k_count,
            table,
        })
    }

    /// Returns the number of points transformed.
    #[must_use]
    pub fn inputs(&self) -> ColumnCount<Band> {
        ColumnCount::new(self.inputs)
    }

    /// Returns the number of coefficients kept.
    #[must_use]
    pub fn outputs(&self) -> ColumnCount<Coefficient> {
        ColumnCount::new(self.outputs)
    }

    /// Writes the coefficients of `input` to `output`.
    ///
    /// This does not allocate. See [`Dct2`](Self#examples) for an example.
    ///
    /// # Errors
    ///
    /// Returns [`GridError::Width`] if `input` is not [`inputs`](Self::inputs) wide or `output` not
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
