// An analog lowpass prototype, stage by stage, and its bilinear image.

use num_complex::Complex64;
use tutti_dsp_section::{DesignError, SecondOrder};
use tutti_units::{Hz, Real, SampleRate};

use crate::stage::{Parts, Stage};
use crate::{FilterType, Order, Sos};
use tutti_dsp_section::{prewarp, prewarp_clamped};

/// The poles of one analog stage, in the left half plane.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Poles {
    /// A real pole `p < 0`: a first-order stage.
    Real(f64),
    /// The conjugate pair of `p` (`Im p > 0`): a second-order stage.
    Pair(Complex64),
}

/// One stage of an analog lowpass prototype in zero-pole-gain form, normalized to the cutoff 1
/// rad/s (Smith, *Introduction to Digital Filters*, "Recursive Digital Filter Design"): its poles,
/// the frequency of its zero pair on the imaginary axis (`None` for zeros at infinity) and its gain
/// at DC.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Prototype {
    pub(crate) poles: Poles,
    pub(crate) zero: Option<f64>,
    pub(crate) dc: f64,
}

impl Prototype {
    /// The stage of this prototype stage at the prewarped edge `g` (see
    /// [`prewarp()`](tutti_dsp_section::prewarp())), as a lowpass (`s = g p`) or as a highpass
    /// (`s = g / p`), in the two forms a filter runs.
    ///
    /// The map `z = (1 + s) / (1 - s)` takes the stage's poles and zeros to the unit disc, and
    /// the numerator is scaled to the stage's DC gain at `z = 1` (lowpass) or to its gain at
    /// Nyquist (highpass), the images of `s = 0` and of `s = infinity`. `None` for a stage that is
    /// not finite.
    pub(crate) fn stage(&self, filter_type: FilterType, g: f64) -> Option<Stage> {
        Stage::new(self.direct(filter_type, g), self.parts(filter_type, g))
    }

    fn direct(&self, filter_type: FilterType, g: f64) -> SecondOrder {
        let low = filter_type == FilterType::LowPass;
        let map = |p: Complex64| {
            let s = if low {
                p * g
            } else {
                Complex64::new(g, 0.0) / p
            };
            (1.0 + s) / (1.0 - s)
        };
        // `z^-1` where the numerator is scaled: 1 at DC, -1 at Nyquist.
        let at = if low { 1.0 } else { -1.0 };
        match self.poles {
            Poles::Real(p) => {
                let a1 = -map(Complex64::new(p, 0.0)).re;
                let b0 = self.dc * (1.0 + a1 * at) / 2.0;
                SecondOrder {
                    b0,
                    b1: b0 * at,
                    b2: 0.0,
                    a1,
                    a2: 0.0,
                }
            }
            Poles::Pair(p) => {
                let z = map(p);
                let (a1, a2) = (-2.0 * z.re, z.norm_sqr());
                let n1 = match self.zero {
                    None => 2.0 * at,
                    Some(w) => {
                        let t = if low { g * w } else { g / w };
                        -2.0 * (1.0 - t * t) / (1.0 + t * t)
                    }
                };
                let b0 = self.dc * (1.0 + a1 * at + a2) / (2.0 + n1 * at);
                SecondOrder {
                    b0,
                    b1: b0 * n1,
                    b2: b0,
                    a1,
                    a2,
                }
            }
        }
    }

    /// The state-variable form, from the analog stage itself and not from the direct form: the
    /// stage `S^2 + b S + |p|^2` scaled to unit pole modulus is `S'^2 + k S' + 1`, with the
    /// integrator gain `g |p|` (`g / |p|` for the highpass, whose pole is `1 / p`) and the damping
    /// `k = -2 Re p / |p|` for both. The numerator over the denominator is split into the mix of
    /// the input, the band-pass state and the low-pass state.
    fn parts(&self, filter_type: FilterType, g: f64) -> Parts {
        let low = filter_type == FilterType::LowPass;
        let dc = self.dc;
        match self.poles {
            // The first-order stage `1 / (S' + 1)`, written as the second-order one with a double
            // pole at -1 and a zero cancelling the second: `(S' + 1) / (S' + 1)^2` for the
            // lowpass, `(S'^2 + S') / (S' + 1)^2` for the highpass.
            Poles::Real(p) => {
                let a = -p;
                if low {
                    Parts {
                        g: g * a,
                        k: 2.0,
                        mix: [0.0, dc, dc],
                    }
                } else {
                    Parts {
                        g: g / a,
                        k: 2.0,
                        mix: [dc, -dc, -dc],
                    }
                }
            }
            Poles::Pair(p) => {
                let modulus = <f64 as Real>::sqrt(p.norm_sqr());
                let k = -2.0 * p.re / modulus;
                if low {
                    // `dc (S'^2 / r^2 + 1) / (S'^2 + k S' + 1)` for the zero at `r = w / |p|`,
                    // `dc / (S'^2 + k S' + 1)` without one.
                    let mix = match self.zero {
                        None => [0.0, 0.0, dc],
                        Some(w) => {
                            let r2 = w * w / p.norm_sqr();
                            [dc / r2, -dc * k / r2, dc * (r2 - 1.0) / r2]
                        }
                    };
                    Parts {
                        g: g * modulus,
                        k,
                        mix,
                    }
                } else {
                    // `dc (S'^2 + r^2) / (S'^2 + k S' + 1)` for the zero `1 / w` of the lowpass,
                    // `r = 1 / (w |p'|)`, and `dc S'^2 / (S'^2 + k S' + 1)` without one.
                    let r2 = self.zero.map_or(0.0, |w| p.norm_sqr() / (w * w));
                    Parts {
                        g: g / modulus,
                        k,
                        mix: [dc, -dc * k, dc * (r2 - 1.0)],
                    }
                }
            }
        }
    }
}

/// How a design takes its cutoff: refused outside `(0, Nyquist)`, or moved into
/// [`cutoff_range`](tutti_dsp_section::cutoff_range).
#[derive(Clone, Copy, Debug)]
pub(crate) enum Edge {
    Checked,
    Clamped,
}

impl Edge {
    /// The prewarped gain of `cutoff`.
    fn gain(self, cutoff: Hz, rate: SampleRate) -> Result<f64, DesignError> {
        match self {
            Self::Checked => prewarp(cutoff, rate),
            Self::Clamped => Ok(prewarp_clamped(cutoff, rate)),
        }
    }
}

/// The cascade of a clamped design: `design`'s, or no section where a stage is not finite, which no
/// cutoff in the clamped band makes (a test sweeps the families, orders and rates).
pub(crate) fn or_empty(design: Result<Sos, DesignError>, rate: SampleRate) -> Sos {
    design.unwrap_or_else(|_| Sos::new(rate))
}

/// The prototype sections of a cascade, apart from its pole pairs.
pub(crate) struct Prototypes {
    pub(crate) order: Order,
    /// How many times each section goes into the cascade.
    pub(crate) repeats: usize,
    /// The real pole an odd order has.
    pub(crate) real: f64,
}

/// Designs the order-`order` prototype at `cutoff` and `rate` into a cascade: the real pole `real`
/// first for an odd order, then `pair(k)` for `k = order / 2` down to 1, so the poles nearest the
/// unit circle come last, each stage `repeats` times (a Linkwitz-Riley filter is the Butterworth
/// filter twice).
///
/// # Errors
///
/// [`DesignError::Cutoff`] for a cutoff `edge` refuses, or one at which a stage is not finite.
pub(crate) fn design(
    filter_type: FilterType,
    edge: Edge,
    cutoff: Hz,
    rate: SampleRate,
    prototypes: Prototypes,
    mut pair: impl FnMut(usize) -> Prototype,
) -> Result<Sos, DesignError> {
    let Prototypes {
        order,
        repeats,
        real,
    } = prototypes;
    let g = edge.gain(cutoff, rate)?;
    let nyquist = Hz::new(rate.get() / 2.0);
    let mut sos = Sos::new(rate);
    let n = usize::from(order.get());
    let mut push = |prototype: Prototype| {
        let stage = prototype
            .stage(filter_type, g)
            .ok_or(DesignError::Cutoff { cutoff, nyquist })?;
        sos.push(stage);
        sos.repeat_last(repeats - 1);
        Ok::<(), DesignError>(())
    };
    if n % 2 == 1 {
        push(Prototype {
            poles: Poles::Real(real),
            zero: None,
            dc: 1.0,
        })?;
    }
    for k in (1..=n / 2).rev() {
        push(pair(k))?;
    }
    Ok(sos)
}
