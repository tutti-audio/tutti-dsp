use crate::stored::{Section, Stage};
use core::f64::consts::TAU;

use tutti_dsp_section::{FirstOrder, FirstOrderState};
use tutti_units::{Real, Unit};

use crate::tuning::{StringTuning, allpass_phase_delay};

/// The sections of the dispersion all-pass: a cascade of this many identical first-order
/// all-passes.
pub(crate) const SECTIONS: usize = 8;

/// The most partials the design fits.
const FITTED: usize = 8;

/// The inharmonicity `B` of a stiff string: its partials sound at `f_n = n f0 sqrt(1 + B n^2)`
/// instead of `n f0`, `n = 1, 2, ...` and `f0` the pitch the string would have with no stiffness
/// (Julius O. Smith, *Physical Audio Signal Processing*, "Stiff String"; Fletcher and Rossing,
/// *The Physics of Musical Instruments*, for the piano's `B` from `1e-4` in the bass to some
/// `1e-2` in the treble). Zero is an ideal string, and the string takes no dispersion
/// all-pass. A string with the controls' `frequency` sounds that pitch at its fundamental, so its
/// `f0` is `frequency / sqrt(1 + B)`.
///
/// The string's loop holds a cascade of eight first-order all-passes
/// `(z^-1 - g) / (1 - g z^-1)` with one coefficient `g`, whose phase delay falls with frequency, so
/// the higher partials see a shorter loop and sound sharp. The coefficient is the one that puts the
/// loop's phase delay nearest `fs / (f_n / n)` at the first eight partials below `fs / 4`, and the
/// tuning all-pass takes up the rest at the fundamental, so the pitch is exact. The fit is of
/// a single coefficient, so a partial is off by some cents at a large `B`; a string whose
/// loop is too short to hold the cascade's delay gets the largest coefficient that fits, and one
/// with fewer than two partials below `fs / 4` has none.
///
/// [`new`](Self::new) refuses a value outside `[0, 0.05]` and never clamps.
///
/// # A change of the value
///
/// A string takes a new `B` through its `retarget`, so a caller that reads it from a control can
/// retarget at every block: an unchanged `B` changes nothing of the sound, and a string at rest
/// that takes a new one sounds, bit for bit, as a string that had it from the start. A new `B` on a
/// sounding string is not click-free, in [`retarget`](crate::WaveguideString::retarget) and in
/// [`retarget_in`](crate::WaveguideString::retarget_in) alike (a glide moves the pitch and takes
/// the stiffness at once): the dispersion all-passes and the length of the rails change in one
/// frame. A change of a fraction of a per cent goes unnoticed, but a step of some per cent of `B` can be heard as a click, so
/// keep a note's `B` while it sounds and give it the new one once it is at rest.
///
/// With the `param` feature it is a `tutti_param::ParamValue`, so it can be a
/// `tutti_param::Param`.
///
/// # Examples
///
/// ```
/// use tutti_dsp_waveguide::Inharmonicity;
///
/// assert_eq!(Inharmonicity::NONE.get(), 0.0);
/// assert!(Inharmonicity::new(4e-4).is_some());
/// assert_eq!(Inharmonicity::new(0.5), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = 0.0, max = 0.05, neutral = 0.0))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct Inharmonicity(f64);

#[cfg(feature = "param")]
impl tutti_param::ParamValue for Inharmonicity {
    type Encoding = tutti_param::ByUnit;
}

impl Inharmonicity {
    /// An ideal string, `B = 0`: the default.
    pub const NONE: Self = Self(0.0);
}

/// The dispersion all-pass of a string: [`SECTIONS`] first-order all-passes of one coefficient, or
/// a bypass.
#[derive(Clone, Debug)]
pub(crate) struct Dispersion<F> {
    section: FirstOrder<F>,
    states: [FirstOrderState<F>; SECTIONS],
    active: bool,
    /// The sections a frame runs: [`SECTIONS`], or a share of them where a string splits its
    /// cascade between two places.
    count: usize,
}

impl<F: Real> Dispersion<F> {
    pub(crate) fn new() -> Self {
        Self {
            section: FirstOrder::IDENTITY,
            states: [FirstOrderState::default(); SECTIONS],
            active: false,
            count: SECTIONS,
        }
    }

    /// Runs `count` of the sections a frame, at most all of them. A section that comes or goes
    /// starts from silence.
    pub(crate) fn share(&mut self, count: usize) {
        let count = count.min(SECTIONS);
        if count != self.count {
            for state in &mut self.states[count.min(self.count)..] {
                *state = FirstOrderState::default();
            }
            self.count = count;
        }
    }

    /// Sets the coefficient `g` of every section; `None` bypasses the cascade. The states are kept.
    pub(crate) fn retarget(&mut self, g: Option<f64>) {
        match g {
            Some(g) => {
                self.section = FirstOrder {
                    b0: F::from_design(-g),
                    b1: F::ONE,
                    a1: F::from_design(-g),
                };
                self.active = true;
            }
            None => self.active = false,
        }
    }

    pub(crate) fn reset(&mut self) {
        self.states = [FirstOrderState::default(); SECTIONS];
    }

    /// Whether every section's state is exactly 0, a bypassed cascade's too: a section that was
    /// stopped with sound in it keeps that sound until [`reset`](Self::reset).
    pub(crate) fn is_at_rest(&self) -> bool {
        self.states.iter().all(|&s| s == FirstOrderState::default())
    }

    pub(crate) fn is_finite(&self) -> bool {
        self.states.iter().all(|s| s.get().is_finite())
    }

    /// The cascade as a stage of a stored-energy chain; `None` for a bypass.
    pub(crate) fn stage<'a>(&self) -> Option<Stage<'a, F>> {
        (self.active && self.count > 0).then(|| Stage::Cascade {
            section: Section::of(&self.section),
            states: core::array::from_fn(|i| self.states[i].get().into()),
            count: self.count,
        })
    }

    #[inline]
    pub(crate) fn tick(&mut self, x: F) -> F {
        if !self.active {
            return x;
        }
        let mut y = x;
        for state in &mut self.states[..self.count] {
            y = self.section.tick(state, y);
        }
        y
    }
}

/// What the dispersion takes of a loop: the coefficient and the phase delay of the cascade at the
/// fundamental.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Fit {
    pub(crate) coefficient: f64,
    pub(crate) delay: f64,
}

/// The coefficient of the cascade for a loop of `period` frames, split in `step`s of whole delay
/// and the `loss_delay` of the loss filter (its phase delay at a frequency), or `None` when the
/// string takes no cascade.
pub(crate) fn fit(
    b: Inharmonicity,
    period: f64,
    step: usize,
    loss_delay: impl Fn(f64) -> f64,
) -> Option<Fit> {
    let b = b.get();
    let w1 = TAU / period;
    // Partials up to a quarter of the rate: `period / 4` of them, at most `FITTED`.
    let partials = ((period / 4.0) as usize).min(FITTED);
    if b == 0.0 || partials < 2 {
        return None;
    }
    let sections = SECTIONS as f64;
    // The cascade's delay at the fundamental may take no more than leaves one whole step and the
    // all-pass of the tuning.
    let room = period - loss_delay(w1) - 1.0 - step as f64 - 0.5;
    if sections > room {
        return None;
    }
    let delay_at = |g: f64, w: f64| sections * allpass_phase_delay(g, w);
    let (mut lo, mut hi) = (0.0, 0.97);
    if delay_at(hi, w1) > room {
        for _ in 0..40 {
            let mid = 0.5 * (lo + hi);
            if delay_at(mid, w1) > room {
                hi = mid;
            } else {
                lo = mid;
            }
        }
    } else {
        lo = hi;
    }
    let g_max = lo;
    // The relative error of the loop's phase delay at each partial's target frequency.
    let error = |g: f64| -> f64 {
        let tuning = StringTuning::design(period, loss_delay(w1), step, delay_at(g, w1));
        let whole = tuning.whole().get() as f64;
        let tune = tuning.coefficient().get();
        let mut sum = 0.0;
        for n in 2..=partials {
            let n = n as f64;
            let wn = n * w1 * <f64 as Real>::sqrt((1.0 + b * n * n) / (1.0 + b));
            let want = TAU * n / wn;
            let have = whole + loss_delay(wn) + allpass_phase_delay(tune, wn) + delay_at(g, wn);
            let relative = (have - want) / want;
            sum += relative * relative;
        }
        sum
    };
    let (mut a, mut c) = (0.0, g_max);
    let phi = 0.618_033_988_749_894_9;
    for _ in 0..28 {
        let (x, y) = (c - phi * (c - a), a + phi * (c - a));
        if error(x) < error(y) {
            c = y;
        } else {
            a = x;
        }
    }
    let g = 0.5 * (a + c);
    let g = if error(g_max) < error(g) { g_max } else { g };
    Some(Fit {
        coefficient: g,
        delay: delay_at(g, w1),
    })
}

#[cfg(test)]
mod tests;
