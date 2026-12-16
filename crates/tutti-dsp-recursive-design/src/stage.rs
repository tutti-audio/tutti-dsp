//! One second-order stage of a cascade, in the two forms a filter runs.

use num_complex::Complex64;
use tutti_dsp_section::{SecondOrder, Svf, SvfCoefficients, SvfParts};
use tutti_units::{Hz, Real, SampleRate};

/// The state-variable form of a stage: the prewarped integrator gain `g`, the damping `k` and the
/// mix of the input, the band-pass state and the low-pass state, `m0 + (m1 s + m2) / (s^2 + k s +
/// 1)` under `s = (z - 1) / (g (z + 1))`: the fields of [`SvfParts`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Parts {
    pub(crate) g: f64,
    pub(crate) k: f64,
    pub(crate) mix: [f64; 3],
}

impl Parts {
    /// The parts of the state-variable section with the response of the direct-form section `b`.
    ///
    /// The prewarp `g` and damping `k` come from the denominator (`g^2 = (1 + a1 + a2) /
    /// (1 - a1 + a2)`, the response's frequency axis; `k` the remaining coefficient) and the
    /// mix `m0, m1, m2` from the numerator (`m0` is the response at Nyquist). A first-order
    /// section (`b2 = a2 = 0`) is the state-variable form with a double pole at the section's
    /// own, `k = 2`, and a zero cancelling the second: `H(s) = (c0 + c1 s) / (1 + s)` is
    /// `(c1 s^2 + (c0 + c1) s + c0) / (1 + s)^2`. `1 + a1 + a2` is a difference of terms near 1
    /// at a low cutoff, so the parts of a section at a cutoff far below the rate carry the
    /// rounding of the direct form: a design that has its analog prototype makes the parts from
    /// that.
    pub(crate) fn of(b: &SecondOrder<f64>) -> Self {
        if b.a2 == 0.0 && b.b2 == 0.0 {
            let g = (1.0 + b.a1) / (1.0 - b.a1);
            let c0 = (g + 1.0) * (b.b0 + b.b1) / (2.0 * g);
            let c1 = (g + 1.0) * (b.b0 - b.b1) / 2.0;
            return Self {
                g,
                k: 2.0,
                mix: [c1, c0 - c1, c0 - c1],
            };
        }
        let d = 1.0 - b.a1 + b.a2;
        let g = <f64 as Real>::sqrt((1.0 + b.a1 + b.a2) / d);
        let d0 = 4.0 / d;
        let k = (d0 - 1.0 - g * g) / g;
        let m0 = (b.b0 - b.b1 + b.b2) / d;
        let m1 = (d0 * (b.b0 - b.b2) - m0 * (d0 - b.a2 * d0)) / (2.0 * g);
        let m2 = (d0 * b.b0 - m0 * d0 - m1 * g) / (g * g);
        Self {
            g,
            k,
            mix: [m0, m1, m2],
        }
    }

    /// The stage as a state-variable filter in `f64`, `None` for parts that are not a stable
    /// section.
    pub(crate) fn svf(&self) -> Option<Svf<f64>> {
        let [m0, m1, m2] = self.mix;
        Svf::from_parts(SvfParts {
            g: self.g,
            k: self.k,
            m0,
            m1,
            m2,
        })
        .ok()
    }
}

/// A stage: a section in direct form and in state-variable form, one transfer function.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Stage {
    pub(crate) direct: SecondOrder<f64>,
    pub(crate) parts: Parts,
    pub(crate) state_variable: SvfCoefficients<f64>,
}

impl Stage {
    /// A stage that passes its input: what the unused places of a cascade hold.
    pub(crate) const IDENTITY: Self = Self {
        direct: SecondOrder::IDENTITY,
        parts: Parts {
            g: 1.0,
            k: 1.0,
            mix: [1.0, 0.0, 0.0],
        },
        state_variable: SvfCoefficients::IDENTITY,
    };

    /// The stage of `direct` and `parts`, `None` unless both are finite and `parts` are a stable
    /// state-variable section.
    pub(crate) fn new(direct: SecondOrder<f64>, parts: Parts) -> Option<Self> {
        let finite = [direct.b0, direct.b1, direct.b2, direct.a1, direct.a2]
            .iter()
            .all(|c| c.is_finite());
        let svf = parts.svf()?;
        finite.then_some(Self {
            direct,
            parts,
            state_variable: SvfCoefficients::from(svf),
        })
    }

    /// A stage from a direct-form section alone: its parts are [`Parts::of`] it. `None` unless the
    /// section is finite and stable.
    pub(crate) fn of_direct(direct: SecondOrder<f64>) -> Option<Self> {
        Self::new(direct, Parts::of(&direct))
    }

    /// The response at `frequency`, from the state-variable form: no cancellation at a low
    /// cutoff.
    pub(crate) fn response(&self, frequency: Hz, rate: SampleRate) -> Complex64 {
        self.parts
            .svf()
            .map_or(Complex64::new(f64::NAN, f64::NAN), |svf| {
                svf.response(frequency, rate)
            })
    }

    /// The larger pole modulus, from the state-variable form; infinite for parts that are not
    /// stable.
    pub(crate) fn spectral_radius(&self) -> f64 {
        self.parts
            .svf()
            .map_or(f64::INFINITY, |svf| svf.spectral_radius())
    }
}

/// `value` narrowed to the float `F`, once.
pub(crate) fn narrow<F: Real>(value: f64) -> F {
    F::from_design(value)
}
