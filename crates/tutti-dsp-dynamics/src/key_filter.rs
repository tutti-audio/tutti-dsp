use alloc::boxed::Box;
use alloc::vec;
use core::array::from_fn;
use core::ops::Range;

use tutti_buffers::{ChannelCount, Float, Planes};
use tutti_dsp_section::{DesignError, Section, Svf, SvfCoefficients, SvfState};
use tutti_units::{Amplitude, Db, Hz, Q, SampleRate, Tail};

use crate::key::{key_level, key_levels, largest_level};

/// Half a level, as 20 log10(2) dB.
pub(crate) const HALF_DB: f64 = 6.020_599_913_279_624;

/// A filter applied to the signal a dynamics processor measures, not to the signal it processes.
///
/// A high-pass keeps a bass note from driving a compressor, and a band-pass makes a de-esser. The
/// filter is a state-variable filter ([`Svf`]) at the cutoff and `Q`; a running processor that
/// switches from [`Off`](Self::Off) starts it from silence, and one that switches between the
/// two responses keeps the state, since both read the same two integrators. A change of cutoff or
/// `Q` takes effect at once: the filter only feeds a detector, which smooths what it reads.
///
/// # Examples
///
/// ```
/// use tutti_dsp_dynamics::KeyFilter;
/// use tutti_units::Hz;
///
/// let filter = KeyFilter::high_pass(Hz::new(100.0));
/// assert_ne!(filter, KeyFilter::Off);
/// assert_eq!(KeyFilter::default(), KeyFilter::Off);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum KeyFilter {
    /// No filtering: the processor measures its key unchanged.
    #[default]
    Off,
    /// A second-order high-pass: the key without its low frequencies.
    HighPass {
        /// The corner, above 0 Hz and below Nyquist.
        cutoff: Hz,
        /// The quality at the corner; [`Q::BUTTERWORTH`] is the flattest.
        q: Q,
    },
    /// A second-order band-pass of unity gain at its centre: only the band around the cutoff.
    BandPass {
        /// The centre, above 0 Hz and below Nyquist.
        cutoff: Hz,
        /// The quality: the narrower, the higher.
        q: Q,
    },
}

impl KeyFilter {
    /// A Butterworth high-pass at `cutoff`.
    #[must_use]
    pub const fn high_pass(cutoff: Hz) -> Self {
        Self::HighPass {
            cutoff,
            q: Q::BUTTERWORTH,
        }
    }

    /// The filter's coefficients at `rate` with its cutoff moved into [`Svf::cutoff_range`] and
    /// its `Q` into [`Svf::MIN_Q`] up to [`Svf::MAX_Q`], or `None` for [`Off`](Self::Off).
    fn design_clamped<F: Float>(self, rate: SampleRate) -> Option<SvfCoefficients<F>> {
        match self {
            Self::Off => None,
            Self::HighPass { cutoff, q } => Some(Svf::highpass_clamped(cutoff, q, rate).into()),
            Self::BandPass { cutoff, q } => Some(Svf::bandpass_clamped(cutoff, q, rate).into()),
        }
    }

    /// The filter's coefficients at `rate`, or `None` for [`Off`](Self::Off).
    ///
    /// # Errors
    ///
    /// [`DesignError::Cutoff`] for a cutoff that is not above 0 Hz and below Nyquist.
    fn design<F: Float>(self, rate: SampleRate) -> Result<Option<SvfCoefficients<F>>, DesignError> {
        Ok(match self {
            Self::Off => None,
            Self::HighPass { cutoff, q } => Some(Svf::highpass(cutoff, q, rate)?.into()),
            Self::BandPass { cutoff, q } => Some(Svf::bandpass(cutoff, q, rate)?.into()),
        })
    }
}

/// The path a key takes to a detector: through its [`KeyFilter`] while one is on, one state per
/// channel.
#[derive(Clone, Debug)]
pub(crate) struct KeyPath<F: Float> {
    rate: SampleRate,
    coefficients: Option<SvfCoefficients<F>>,
    states: Box<[SvfState<F>]>,
    /// Whether the states may carry what other coefficients made of the key.
    changed: bool,
}

impl<F: Float> KeyPath<F> {
    /// A path with no filter that would filter `width` key channels. Allocates.
    pub(crate) fn new(width: ChannelCount, rate: SampleRate) -> Self {
        Self {
            rate,
            coefficients: None,
            states: vec![SvfState::default(); width.count()].into_boxed_slice(),
            changed: false,
        }
    }

    /// Checks that `filter` can be designed, so a set of controls is refused before it changes
    /// anything.
    pub(crate) fn check(&self, filter: KeyFilter) -> Result<(), DesignError> {
        filter.design::<F>(self.rate).map(|_| ())
    }

    /// Takes `filter`: a design that fails leaves the path as it was. A switch in from off starts
    /// the filter from silence.
    pub(crate) fn retarget(&mut self, filter: KeyFilter) -> Result<(), DesignError> {
        self.take(filter.design::<F>(self.rate)?);
        Ok(())
    }

    /// As [`retarget`](Self::retarget) with `filter` clamped (see [`KeyFilter::design_clamped`]),
    /// which cannot fail.
    pub(crate) fn retarget_clamped(&mut self, filter: KeyFilter) {
        self.take(filter.design_clamped::<F>(self.rate));
    }

    fn take(&mut self, coefficients: Option<SvfCoefficients<F>>) {
        if self.coefficients.is_none() {
            self.states.fill(SvfState::default());
        }
        let empty = self.states.iter().all(|s| s.get() == [F::ZERO; 2]);
        self.changed = !empty && (self.changed || coefficients != self.coefficients);
        self.coefficients = coefficients;
    }

    /// Whether the key's ring has ended: no filter is on, or every state of it is 0, so that a
    /// silent key reads as silence.
    pub(crate) fn is_at_rest(&self) -> bool {
        self.coefficients.is_none() || self.states.iter().all(|state| state.get() == [F::ZERO; 2])
    }

    /// How long after the key goes silent the path's output stays over silence's level: see
    /// [`ring`](Self::ring), for the filter that is on.
    pub(crate) fn tail(&self, floor: Db) -> Tail {
        self.ring(self.coefficients, self.changed, floor)
    }

    /// As [`tail`](Self::tail) were `filter` taken.
    pub(crate) fn tail_at(&self, filter: KeyFilter, floor: Db) -> Tail {
        let coefficients = self.designed(filter);
        let changed = self.changed || coefficients != self.coefficients;
        self.ring(coefficients, changed, floor)
    }

    /// The section's tail to `floor` or to [`Db::FLOOR`], whichever is lower, so that a detector
    /// reading the path past it reads a level at or under the level of silence; [`Tail::None`] with
    /// no filter.
    ///
    /// [`Section::tail`] bounds the sum of the section's impulse response past the frame it gives,
    /// so past it the output of every key within full scale is under the floor. A key louder than
    /// full scale takes longer by the time its excess takes to decay.
    ///
    /// Where the states may carry what other coefficients made of the key, both this figure and
    /// [`Section::state_tail`] of the states as they are go to half the floor, so that what they
    /// still give and what later keys add stay under it together.
    fn ring(&self, coefficients: Option<SvfCoefficients<F>>, changed: bool, floor: Db) -> Tail {
        let floor = if floor.get() > Db::FLOOR.get() {
            Db::FLOOR
        } else {
            floor
        };
        let Some(c) = coefficients else {
            return Tail::None;
        };
        // States zeroed when a filter is turned on carry nothing.
        if !changed || self.coefficients.is_none() {
            return c.tail(floor);
        }
        let half = Db::new(floor.get() - HALF_DB);
        let level = half.to_amplitude().get();
        self.states.iter().fold(c.tail(half), |tail, state| {
            tail.max(c.state_tail(state, level))
        })
    }

    /// The most the filter that is on can lift the peak of its input, in dB and 0 or more: the L1
    /// norm of its impulse response ([`Section::weight`] at 1, a bound of it), or `None` with no
    /// filter.
    pub(crate) fn lift(&self) -> Option<Db> {
        self.coefficients.map(Self::lift_by)
    }

    /// As [`lift`](Self::lift) were `filter` taken.
    pub(crate) fn lift_of(&self, filter: KeyFilter) -> Option<Db> {
        self.designed(filter).map(Self::lift_by)
    }

    fn lift_by(coefficients: SvfCoefficients<F>) -> Db {
        let norm = Amplitude::clamped(coefficients.weight(1.0).max(1.0));
        Db::from_amplitude(norm)
    }

    fn designed(&self, filter: KeyFilter) -> Option<SvfCoefficients<F>> {
        filter
            .design::<F>(self.rate)
            .unwrap_or_else(|_| filter.design_clamped::<F>(self.rate))
    }

    /// Whether a filter is on.
    pub(crate) fn is_on(&self) -> bool {
        self.coefficients.is_some()
    }

    /// A level no frame of a silent key exceeds, for a path that is off or band-pass: 0 when off,
    /// else the band-pass mix times the largest norm of a channel's two states. With no input a
    /// section's state norm never grows and its band-pass node is at most that norm.
    pub(crate) fn silent_level_bound(&self) -> F {
        self.coefficients.map_or(F::ZERO, |c| {
            debug_assert!(c.m0 == F::ZERO && c.m2 == F::ZERO, "a band-pass mix");
            self.states.iter().fold(F::ZERO, |largest, state| {
                let [a, b] = state.get();
                // `|a| + |b|` is at least the norm, and squares no subnormal to 0.
                largest.max(c.m1.abs() * (a.abs() + b.abs()))
            })
        })
    }

    /// Silences the filter's state.
    pub(crate) fn reset(&mut self) {
        self.states.fill(SvfState::default());
        self.changed = false;
    }

    /// The key's level at each frame of `frames`, into `out` (as long as `frames`): the loudest
    /// channel of the filtered key. Key channels past the path's width are not read through the
    /// filter. A frame where the filter's output is not finite reads the unfiltered key's level
    /// there (quiet for a key sample that is not finite), and the filter's state of the channel
    /// resets after the call, so a non-finite key affects at most one call. Allocates nothing.
    pub(crate) fn levels(&mut self, key: &Planes<'_, F>, frames: Range<usize>, out: &mut [F]) {
        let Some(coefficients) = self.coefficients else {
            key_levels(key, frames, out);
            return;
        };
        self.filtered(key, frames, out, |_| coefficients);
    }

    /// As [`levels`](Self::levels) through the filter whose coefficients at frame `k` of `frames`
    /// are `designs[k]`, for a filter a signal drives. `designs` is as long as `frames`.
    pub(crate) fn levels_designed(
        &mut self,
        key: &Planes<'_, F>,
        frames: Range<usize>,
        out: &mut [F],
        designs: &[SvfCoefficients<F>],
    ) {
        self.filtered(key, frames, out, |k| designs[k]);
    }

    /// The loudest filtered channel at each frame, with the coefficients of frame `k` from
    /// `design`.
    #[inline]
    fn filtered(
        &mut self,
        key: &Planes<'_, F>,
        frames: Range<usize>,
        out: &mut [F],
        design: impl Fn(usize) -> SvfCoefficients<F>,
    ) {
        out.fill(F::ZERO);
        let width = self.states.len().min(key.channels().count());
        let (pairs, last) = self.states[..width].as_chunks_mut::<2>();
        for (i, pair) in pairs.iter_mut().enumerate() {
            side_by_side(pair, key, 2 * i, frames.clone(), out, &design);
        }
        if let [state] = last {
            let state = core::array::from_mut(state);
            side_by_side(state, key, width - 1, frames, out, &design);
        }
    }
}

/// [`KeyPath::filtered`] over the `N` channels from `first` on, whose states are `states`: each
/// frame goes through all of them before the next, so the compiler overlaps their recursions.
#[inline]
fn side_by_side<F: Float, const N: usize>(
    states: &mut [SvfState<F>; N],
    key: &Planes<'_, F>,
    first: usize,
    frames: Range<usize>,
    out: &mut [F],
    design: &impl Fn(usize) -> SvfCoefficients<F>,
) {
    let x: [&[F]; N] = from_fn(|l| &key.plane(first + l)[frames.clone()][..out.len()]);
    let mut side = *states;
    for (k, m) in out.iter_mut().enumerate() {
        let coefficients = design(k);
        for (x, state) in x.iter().zip(&mut side) {
            let y = coefficients.tick(state, x[k]);
            let level = if y.is_finite() {
                y.abs().min(largest_level())
            } else {
                key_level(x[k])
            };
            *m = m.max(level);
        }
    }
    for state in &mut side {
        if !state.get().iter().all(|s| s.is_finite()) {
            *state = SvfState::default();
        }
    }
    *states = side;
}

#[cfg(test)]
mod tests;
