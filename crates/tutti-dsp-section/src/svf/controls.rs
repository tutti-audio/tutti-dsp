//! The controls a state-variable response is designed from, and the one recipe of each response
//! that both the clamped designs of [`Svf`] and [`ModulatedSvf`](crate::ModulatedSvf) solve.

use tutti_dsp_interpolation::{Lerp, lerp_step, step_distance};
use tutti_units::{Db, Hz, Q, Real, SampleRate};

use super::{Solved, Svf};
use crate::design::{clamp_cutoff, clamp_gain, prewarp_clamped};

/// Which response a state-variable filter has, with its gain where it has one.
///
/// Each variant is the [`Svf`] constructor of the same name.
///
/// See [`SvfControls::design`] for an example.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SvfShape {
    /// Keeps what is below the cutoff.
    LowPass,
    /// Keeps what is above the cutoff.
    HighPass,
    /// Keeps a band, with a gain of 1 at its centre.
    BandPass,
    /// Keeps a band, with a gain of `Q` at its centre.
    BandPassConstantSkirtGain,
    /// Removes a narrow band.
    Notch,
    /// Changes only the phase.
    AllPass,
    /// An EQ bell.
    Peaking {
        /// The gain at the centre.
        gain: Db,
    },
    /// Boosts or cuts the lows.
    LowShelf {
        /// The gain below the cutoff.
        gain: Db,
    },
    /// Boosts or cuts the highs.
    HighShelf {
        /// The gain above the cutoff.
        gain: Db,
    },
}

/// The settings of a state-variable filter: response, cutoff and `Q`.
///
/// This is what [`ModulatedSvf`](crate::ModulatedSvf) is driven by.
///
/// See [`design`](Self::design) for an example.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SvfControls {
    /// The response, with its gain where it has one.
    pub shape: SvfShape,
    /// The cutoff, or the centre of a band-pass, notch, all-pass or bell.
    pub cutoff: Hz,
    /// How sharp or narrow the response is.
    pub q: Q,
}

impl SvfControls {
    /// Returns the [`Svf`] for these settings at `rate`.
    ///
    /// No value is refused: each is moved into range, as in [`Svf::lowpass_clamped`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_section::{Svf, SvfControls, SvfShape};
    /// use tutti_units::{Hz, Q, SampleRate};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let controls = SvfControls {
    ///     shape: SvfShape::Notch,
    ///     cutoff: Hz::new(1_000.0),
    ///     q: Q::BUTTERWORTH,
    /// };
    /// assert_eq!(
    ///     controls.design::<f32>(rate),
    ///     Svf::notch_clamped(Hz::new(1_000.0), Q::BUTTERWORTH, rate),
    /// );
    /// ```
    #[must_use]
    pub fn design<F: Real>(&self, rate: SampleRate) -> Svf<F> {
        Tone::from_shape(self.shape).solve(self.cutoff, self.q.get(), rate)
    }

    /// The controls with every value moved into the range the clamped designs take: the same
    /// design.
    pub(crate) fn clamped(self, rate: SampleRate) -> Self {
        let shape = match self.shape {
            SvfShape::Peaking { gain } => SvfShape::Peaking {
                gain: clamp_gain(gain),
            },
            SvfShape::LowShelf { gain } => SvfShape::LowShelf {
                gain: clamp_gain(gain),
            },
            SvfShape::HighShelf { gain } => SvfShape::HighShelf {
                gain: clamp_gain(gain),
            },
            other => other,
        };
        Self {
            shape,
            cutoff: clamp_cutoff(self.cutoff, rate),
            q: Q::clamped(clamped_q(self.q.get())),
        }
    }
}

/// `q` moved into [`MIN_Q`](crate::MIN_Q) up to [`MAX_Q`](crate::MAX_Q).
fn clamped_q(q: f64) -> f64 {
    <f64 as Real>::min(
        <f64 as Real>::max(q, crate::MIN_Q.get()),
        crate::MAX_Q.get(),
    )
}

/// A shape and its gain as numbers, so that two of them can be blended: what a design is apart
/// from its cutoff and `Q`.
///
/// With `w` the prewarped cutoff and `k` the damping: `g = w * times / over`, `k = 1 / (Q *
/// damping)` kept in `1 / MAX_Q` up to `1 / MIN_Q`, and the mix is `[m0, plus + k * per_k * then,
/// m2]`. The order of the operations is that of the fallible designs of [`Svf`], so the bits are
/// theirs inside the ranges.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Tone([f64; 8]);

impl Tone {
    pub(crate) fn from_shape(shape: SvfShape) -> Self {
        // [times, over, damping, m0, plus, per_k, then, m2]
        let flat = |m0: f64, plus: f64, per_k: f64, m2: f64| {
            Self([1.0, 1.0, 1.0, m0, plus, per_k, 1.0, m2])
        };
        // The amplitude `A = 10^(gain / 40)`.
        let half = |gain: Db| Db::new(0.5 * clamp_gain(gain).get()).to_amplitude().get();
        match shape {
            SvfShape::LowPass => flat(0.0, 0.0, 0.0, 1.0),
            SvfShape::HighPass => flat(1.0, 0.0, -1.0, -1.0),
            SvfShape::BandPass => flat(0.0, 0.0, 1.0, 0.0),
            SvfShape::BandPassConstantSkirtGain => flat(0.0, 1.0, 0.0, 0.0),
            SvfShape::Notch => flat(1.0, 0.0, -1.0, 0.0),
            SvfShape::AllPass => flat(1.0, 0.0, -2.0, 0.0),
            SvfShape::Peaking { gain } => {
                let a = half(gain);
                Self([1.0, 1.0, a, 1.0, 0.0, a * a - 1.0, 1.0, 0.0])
            }
            SvfShape::LowShelf { gain } => {
                let a = half(gain);
                let over = <f64 as Real>::sqrt(a);
                Self([1.0, over, 1.0, 1.0, 0.0, a - 1.0, 1.0, a * a - 1.0])
            }
            SvfShape::HighShelf { gain } => {
                let a = half(gain);
                let times = <f64 as Real>::sqrt(a);
                Self([times, 1.0, 1.0, a * a, 0.0, 1.0 - a, a, 1.0 - a * a])
            }
        }
    }

    /// The design at `cutoff` and `q`, each moved into the range of the clamped designs (a NaN
    /// cutoff reads as the lower edge).
    #[inline]
    pub(crate) fn solve<F: Real>(&self, cutoff: Hz, q: f64, rate: SampleRate) -> Svf<F> {
        let [times, over, damping, m0, plus, per_k, then, m2] = self.0;
        let k = <f64 as Real>::min(
            <f64 as Real>::max(1.0 / (clamped_q(q) * damping), 1.0 / crate::MAX_Q.get()),
            1.0 / crate::MIN_Q.get(),
        );
        Svf::new(Solved {
            g: prewarp_clamped(cutoff, rate) * times / over,
            k,
            mix: [m0, plus + k * per_k * then, m2],
        })
    }
}

impl Lerp for Tone {
    fn lerp(&self, to: &Self, k: u32, n: u32) -> Self {
        Self(core::array::from_fn(|i| {
            lerp_step(self.0[i], to.0[i], k, n)
        }))
    }

    fn distance(&self, to: &Self) -> f64 {
        self.0
            .iter()
            .zip(&to.0)
            .map(|(&a, &b)| step_distance(a, b))
            .sum()
    }
}
