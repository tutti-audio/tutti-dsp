use core::f64::consts::PI;

use num_complex::Complex64;
use tutti_dsp_section::{DesignError, SecondOrder};
use tutti_units::{Hz, Real, SampleRate};

use crate::Sos;
use crate::analog_filter::{AnalogFilter, MAX_POLES};
use crate::stage::Stage;

/// Where to put the zeros that an analog filter has at infinity.
///
/// A filter with more poles than zeros has its missing zeros at `s = ∞`, which `z = e^{sT}` cannot
/// map.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum InfiniteZeros {
    /// At `z = -1`, the Nyquist frequency, so the response is zero there.
    ///
    /// There is no added delay, and the numerator is as long as the denominator, as in a bilinear
    /// design.
    Nyquist,
    /// At `z = 0`, which drops them.
    ///
    /// The response at Nyquist is then not zero, and the filter delays its input by the number of
    /// zeros dropped.
    Origin,
}

/// The frequency at which the digital filter's level is made equal to the analog one.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum MatchAt {
    /// 0 Hz. Not for a filter with a zero there.
    Dc,
    /// A frequency above 0 and below the Nyquist frequency.
    Frequency(Hz),
}

/// The error returned by [`AnalogFilter::matched_z`].
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum MatchedZError {
    /// The matching frequency is not above 0 Hz and below the Nyquist frequency.
    #[error(transparent)]
    Frequency(#[from] DesignError),
    /// The analog or digital response is zero or not finite at the matching frequency, so there is
    /// no level to match.
    #[error("the response at {0:?} is zero or not finite: there is no gain to match")]
    NoGain(Hz),
    /// A pole maps outside the unit circle, or a coefficient is not a number.
    #[error("the mapped sections are not finite and stable")]
    Unstable,
}

impl AnalogFilter {
    /// Returns the digital filter whose poles and zeros are those of this one, mapped by
    /// `z = e^{sT}`.
    ///
    /// `T` is `1 / rate`. The zeros at infinity go where `infinite` says, and the level is set to
    /// match at `at`. The sign of the analog gain is kept.
    ///
    /// A stable analog filter gives a stable digital one. The response agrees with the analog one
    /// near 0 Hz and differs near Nyquist, where the analog response folds back (*aliasing*). So
    /// use it for poles and zeros well below the sample rate.
    ///
    /// A pole very close to `z = 1`, from a cutoff far below the rate, loses precision.
    ///
    /// # Errors
    ///
    /// Returns [`MatchedZError`]: [`Frequency`](MatchedZError::Frequency) for a matching frequency
    /// out of range, [`NoGain`](MatchedZError::NoGain) when there is no level to match, and
    /// [`Unstable`](MatchedZError::Unstable) for sections that are not finite and stable.
    ///
    /// # Examples
    ///
    /// ```
    /// use num_complex::Complex64;
    /// use tutti_dsp_recursive_design::{AnalogFilter, InfiniteZeros, MatchAt};
    /// use tutti_units::SampleRate;
    ///
    /// // `1000 / (s + 1000)` at 48 kHz: one section with the pole `exp(-1000 / 48000)`.
    /// let analog = AnalogFilter::new(&[Complex64::new(-1000.0, 0.0)], &[], 1000.0).unwrap();
    /// let sos = analog
    ///     .matched_z(SampleRate::HZ_48000, InfiniteZeros::Origin, MatchAt::Dc)
    ///     .unwrap();
    /// let a1 = sos.sections().next().unwrap().a1;
    /// assert!((a1 + (-1000.0f64 / 48_000.0).exp()).abs() < 1e-15);
    /// ```
    ///
    /// See Wikipedia, "Matched Z-transform method".
    pub fn matched_z(
        &self,
        rate: SampleRate,
        infinite: InfiniteZeros,
        at: MatchAt,
    ) -> Result<Sos, MatchedZError> {
        let nyquist = Hz::new(rate.get() / 2.0);
        let frequency = match at {
            MatchAt::Dc => Hz::new(0.0),
            MatchAt::Frequency(f) if f.get() > 0.0 && f.get() < nyquist.get() => f,
            MatchAt::Frequency(cutoff) => {
                return Err(DesignError::Cutoff { cutoff, nyquist }.into());
            }
        };
        let period = rate.get().recip();
        let poles = map_roots(self.pole_roots().reals(), self.pole_roots().pairs(), period);
        let mut zeros = map_roots(self.zero_roots().reals(), self.zero_roots().pairs(), period);
        let missing = self.order() - self.zero_roots().count();
        let at_infinity = match infinite {
            InfiniteZeros::Nyquist => -1.0,
            InfiniteZeros::Origin => 0.0,
        };
        for _ in 0..missing {
            zeros.push_real(at_infinity);
        }
        let mut directs = [SecondOrder::IDENTITY; MAX_POLES];
        let count = sections(&poles, &zeros, &mut directs).ok_or(MatchedZError::Unstable)?;
        let directs = &mut directs[..count];
        // The numerators so far have a leading coefficient of 1; the gain scales the first.
        let digital = directs.iter().fold(Complex64::new(1.0, 0.0), |h, d| {
            h * d.response(frequency, rate)
        });
        let analog = self.response(2.0 * PI * frequency.get());
        let target = Real::hypot(analog.re, analog.im);
        let reached = Real::hypot(digital.re, digital.im);
        if !(target > 0.0 && reached > 0.0 && target.is_finite() && reached.is_finite()) {
            return Err(MatchedZError::NoGain(frequency));
        }
        let gain = self.gain().signum() * target / reached;
        if let Some(first) = directs.first_mut() {
            first.b0 *= gain;
            first.b1 *= gain;
            first.b2 *= gain;
        }
        let mut sos = Sos::new(rate);
        for direct in directs.iter() {
            sos.push(Stage::from_direct(*direct).ok_or(MatchedZError::Unstable)?);
        }
        Ok(sos)
    }
}

/// Roots in the z plane: real ones and one of each conjugate pair (positive imaginary part).
struct Mapped {
    real: [f64; 2 * MAX_POLES],
    reals: usize,
    pairs: [Complex64; MAX_POLES / 2],
    pair_count: usize,
}

impl Mapped {
    fn push_real(&mut self, z: f64) {
        self.real[self.reals] = z;
        self.reals += 1;
    }
}

/// `e^{sT}` of each root.
fn map_roots(real: &[f64], pairs: &[Complex64], period: f64) -> Mapped {
    let mut out = Mapped {
        real: [0.0; 2 * MAX_POLES],
        reals: 0,
        pairs: [Complex64::new(0.0, 0.0); MAX_POLES / 2],
        pair_count: 0,
    };
    for &r in real {
        out.push_real(Real::exp(r * period));
    }
    for p in pairs {
        let radius = Real::exp(p.re * period);
        out.pairs[out.pair_count] = Complex64::new(
            radius * Real::cos(p.im * period),
            radius * Real::sin(p.im * period),
        );
        out.pair_count += 1;
    }
    out
}

/// A section's coefficient pair `(c1, c2)` of `1 + c1 z^-1 + c2 z^-2` and its degree.
type Quadratic = (f64, f64, usize);

fn from_pair(z: Complex64) -> Quadratic {
    (-2.0 * z.re, z.norm_sqr(), 2)
}

fn from_reals(a: f64, b: f64) -> Quadratic {
    (-(a + b), a * b, 2)
}

/// Writes the sections into `out`, returning how many: denominators the poles, grouped to second
/// order, and numerators the zeros dealt to them, the sections with the poles nearest the unit
/// circle last; `None` when the zeros do not fill the numerators.
fn sections(poles: &Mapped, zeros: &Mapped, out: &mut [SecondOrder; MAX_POLES]) -> Option<usize> {
    let mut denominators = [(0.0, 0.0, 0); MAX_POLES];
    let mut count = 0;
    for p in &poles.pairs[..poles.pair_count] {
        denominators[count] = from_pair(*p);
        count += 1;
    }
    for chunk in poles.real[..poles.reals].chunks(2) {
        denominators[count] = match *chunk {
            [a, b] => from_reals(a, b),
            [a] => (-a, 0.0, 1),
            _ => return None,
        };
        count += 1;
    }
    // The pole radius squared, smallest first.
    let radius = |d: &Quadratic| if d.2 == 2 { d.1 } else { d.0 * d.0 };
    denominators[..count].sort_unstable_by(|a, b| radius(a).total_cmp(&radius(b)));
    let mut zero_pairs = zeros.pairs[..zeros.pair_count].iter();
    let mut zero_reals = zeros.real[..zeros.reals].iter();
    for (slot, denominator) in out.iter_mut().zip(&denominators[..count]) {
        let numerator = if denominator.2 == 2 {
            match zero_pairs.next() {
                Some(z) => from_pair(*z),
                None => from_reals(*zero_reals.next()?, *zero_reals.next()?),
            }
        } else {
            (-*zero_reals.next()?, 0.0, 1)
        };
        *slot = SecondOrder {
            b0: 1.0,
            b1: numerator.0,
            b2: numerator.1,
            a1: denominator.0,
            a2: denominator.1,
        };
    }
    Some(count)
}

#[cfg(test)]
mod tests;
