use alloc::boxed::Box;
use alloc::vec;
use core::cell::Cell;
use core::f64::consts::{PI, SQRT_2};
use tutti_dsp_processor::StatefulProcessor;

use num_complex::Complex64;
use tutti_buffers::{Block, BlockMismatch, ChannelCount, ChannelIndex, Float};
use tutti_dsp_interpolation::{Lerp, Modulation, Offset, Ramp};
use tutti_dsp_lti::{Lti, OutputOutOfRange, ResponseError};
use tutti_dsp_section::{
    Carried, DesignError, ModulatedSvf, SecondOrder, Section, Svf, SvfCoefficients, SvfParts,
    SvfState, bound_tail,
};
use tutti_units::{Db, Hz, Latency, Real, SampleRate, Samples, Tail};

use crate::Sos;
use crate::stage::{Parts, Stage};
use tutti_dsp_section::{cutoff_range, prewarp, prewarp_clamped};

/// The most frames between two updates of a moving split's coefficients: 64.
pub const MAX_INTERVAL: usize = 64;

/// The most split frequencies a crossover has: five, which make six bands.
pub const MAX_SPLITS: usize = 5;

/// The damping `k` of every section: `1 / Q` of a Butterworth section, `Q = 1 / sqrt(2)`.
const DAMPING: f64 = SQRT_2;

/// The frames of a stride of a driven [`Crossover`].
const STRIDE: u64 = Crossover::<f64>::STRIDE.get() as u64;

/// Offsets that move a [`Crossover`]'s split frequencies frame by frame, such as from an LFO.
///
/// There is one signal for each split, lowest first. A split that nothing drives takes a signal of
/// zeros, which leaves it exactly as it is. Entries past the splits are not read. A signal used
/// must be at least as long as the block; [`process`](Crossover::process) refuses a shorter one.
///
/// Each offset is added by its law ([`Octaves`](tutti_dsp_interpolation::Offset::Octaves) for
/// octaves) to the split in hertz, and is not smoothed. A value that is not finite counts as 0.
///
/// The driven splits are then ordered as [`CrossoverDesign::clamped`] does it: each inside
/// [`cutoff_range`] and above the one below by at least
/// [`MIN_SPLIT_RATIO`](CrossoverDesign::MIN_SPLIT_RATIO). The lower split has priority: one driven
/// past the next pushes it up, and one driven below the one under it stops just above it.
///
/// See [`Crossover`] for an example.
#[derive(Clone, Copy, Debug)]
pub struct CrossoverSignals<'a, F> {
    /// The offset of each split, lowest first.
    pub splits: [Modulation<'a, F>; MAX_SPLITS],
}

/// The offsets of a stride, each with the law of the signal it was read from; a split that is not
/// read keeps an offset of 0.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Offsets([(Offset, f64); MAX_SPLITS]);

impl Offsets {
    /// The offsets of frame `i` of the first `splits` signals, or none when all of them are 0.
    #[inline]
    fn read<F: Real>(signals: &CrossoverSignals<'_, F>, splits: usize, i: usize) -> Option<Self> {
        let mut offsets = [(Offset::Linear, 0.0); MAX_SPLITS];
        let mut any = false;
        for (offset, signal) in offsets.iter_mut().zip(&signals.splits).take(splits) {
            *offset = (signal.law, signal.offset(i));
            any |= offset.1 != 0.0;
        }
        any.then_some(Self(offsets))
    }
}

/// The error returned by [`CrossoverDesign`] and [`Crossover`].
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum CrossoverError {
    /// The splits do not make two to six bands.
    #[error("{bands} bands: {min} to {max} are supported")]
    Bands {
        /// The number of bands asked for.
        bands: usize,
        /// The fewest supported.
        min: usize,
        /// The most supported.
        max: usize,
    },
    /// A design with another number of bands than the crossover it should retarget.
    ///
    /// A crossover's number of outputs is fixed when it is built.
    #[error(
        "a crossover of {built} bands cannot take a design of {requested}: a change of band count is a rebuild"
    )]
    BandCount {
        /// The bands of the crossover.
        built: usize,
        /// The bands of the design given.
        requested: usize,
    },
    /// A split frequency that is not finite and above 0 Hz, or not below Nyquist.
    #[error("split {index} is {frequency:?}: it must be above 0 Hz and below {nyquist:?}")]
    Frequency {
        /// Which split.
        index: usize,
        /// The value given.
        frequency: Hz,
        /// Half the sample rate given.
        nyquist: Hz,
        /// Why the design refused the frequency.
        #[source]
        cause: DesignError,
    },
    /// A split that is not above the one before it.
    #[error("split {index} is not above split {}: they must strictly increase", index.saturating_sub(1))]
    Order {
        /// Which split.
        index: usize,
    },
    /// An interval of 0 frames or of more than [`MAX_INTERVAL`].
    #[error("an interval of {interval:?} is not from 1 to {MAX_INTERVAL} frames")]
    Interval {
        /// The interval given.
        interval: Samples,
    },
    /// The crossover would output more channels than a block can count (65535).
    #[error("{width:?} channels of {bands} bands make more channels than a block counts")]
    Channels {
        /// The width of the crossover.
        width: ChannelCount,
        /// The bands of its design.
        bands: usize,
    },
}

/// Where a crossover splits a signal into bands: two to six bands, at a sample rate.
///
/// A *crossover* divides a sound into low, middle and high parts that add back to the original
/// level. This type holds only the split frequencies; [`Crossover`] runs them.
///
/// # Examples
///
/// ```
/// use tutti_dsp_recursive_design::CrossoverDesign;
/// use tutti_units::{Hz, SampleRate};
///
/// // Three bands: below 300 Hz, 300 Hz to 3 kHz, and above.
/// let design = CrossoverDesign::new(&[Hz::new(300.0), Hz::new(3_000.0)], SampleRate::HZ_48000)
///     .unwrap();
/// assert_eq!(design.bands(), 3);
/// ```
///
/// # How the bands add up
///
/// Each split is an LR4 pair: a low-pass and a high-pass, each two Butterworth sections, 6 dB down
/// at the split and in phase there. `N` bands are `N − 1` splits in a chain: split 0 takes off band
/// 0, split 1 takes band 1 from the rest, and so on.
///
/// A band split off early also passes through an *all-pass* (it changes timing, not level) for each
/// later split. So every band has one phase response, and the bands add to a flat level.
///
/// See Linkwitz and Riley, "Active Crossover Networks for Noncoincident Drivers", JAES, 1976, and
/// Zavalishin, *The Art of VA Filter Design*, section 10.8, "Crossovers".
///
/// It is an [`Lti`] with one input and one output per band, lowest first.
///
/// # Serde
///
/// With the `serde` feature it saves as its sample rate and split frequencies. Reading goes through
/// [`new`](Self::new). The frequencies come back within rounding, and a second round trip changes
/// nothing.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(into = "CrossoverDesignForm", try_from = "CrossoverDesignForm")
)]
pub struct CrossoverDesign {
    rate: SampleRate,
    bands: usize,
    /// `tan(pi f / fs)` of each split; the entries past the splits are 1 and not read.
    gains: [f64; MAX_SPLITS],
}

impl CrossoverDesign {
    /// The fewest bands.
    pub const MIN_BANDS: usize = 2;

    /// The most bands.
    pub const MAX_BANDS: usize = MAX_SPLITS + 1;

    /// Creates a crossover with a split at each of `frequencies`, so one more band than splits.
    ///
    /// # Errors
    ///
    /// Returns [`CrossoverError::Bands`] for no split or more than five,
    /// [`CrossoverError::Frequency`] for a split that is not above 0 Hz and below Nyquist, and
    /// [`CrossoverError::Order`] for a split that is not above the one before it.
    ///
    /// See [`CrossoverDesign`] for an example.
    pub fn new(frequencies: &[Hz], rate: SampleRate) -> Result<Self, CrossoverError> {
        let bands = frequencies.len() + 1;
        if !(Self::MIN_BANDS..=Self::MAX_BANDS).contains(&bands) {
            return Err(CrossoverError::Bands {
                bands,
                min: Self::MIN_BANDS,
                max: Self::MAX_BANDS,
            });
        }
        let mut gains = [1.0; MAX_SPLITS];
        for (index, (gain, &frequency)) in gains.iter_mut().zip(frequencies).enumerate() {
            *gain = prewarp(frequency, rate).map_err(|cause| CrossoverError::Frequency {
                index,
                frequency,
                nyquist: Hz::new(rate.get() / 2.0),
                cause,
            })?;
            if index > 0 && frequency <= frequencies[index - 1] {
                return Err(CrossoverError::Order { index });
            }
        }
        Ok(Self { rate, bands, gains })
    }

    /// The smallest ratio between a split and the one below it that [`clamped`](Self::clamped)
    /// keeps: 1.001, about 1.7 cents.
    pub const MIN_SPLIT_RATIO: f64 = 1.001;

    /// Creates a crossover from any splits, moving them into order instead of failing.
    ///
    /// Splits past [`MAX_SPLITS`] are not read. Each is moved into [`cutoff_range`] (a NaN gives
    /// the lowest it may be), above the one before by [`MIN_SPLIT_RATIO`](Self::MIN_SPLIT_RATIO)
    /// and low enough to leave room for those above. At a rate so low that five such steps do not
    /// fit, the steps shrink. Splits that [`new`](Self::new) accepts and that are that far apart
    /// come out bit for bit.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_recursive_design::CrossoverDesign;
    /// use tutti_units::{Hz, SampleRate};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// // Out of order and past Nyquist: still three splits, rising.
    /// let design = CrossoverDesign::clamped(Hz::new(9_000.0), &[Hz::new(300.0), Hz::new(1e9)], rate);
    /// assert_eq!(design.bands(), 4);
    /// assert!(design.frequency(0).unwrap() < design.frequency(1).unwrap());
    /// assert!(design.frequency(1).unwrap() < design.frequency(2).unwrap());
    /// assert!(CrossoverDesign::new(&[Hz::new(9_000.0), Hz::new(300.0), Hz::new(1e9)], rate).is_err());
    /// ```
    #[must_use]
    pub fn clamped(first: Hz, rest: &[Hz], rate: SampleRate) -> Self {
        let splits = (1 + rest.len()).min(MAX_SPLITS);
        let mut asked = [0.0; MAX_SPLITS];
        for (i, slot) in asked.iter_mut().enumerate().take(splits) {
            *slot = if i == 0 { first } else { rest[i - 1] }.get();
        }
        let mut gains = [1.0; MAX_SPLITS];
        let kept = Self::ordered(asked, splits, rate);
        for (gain, &split) in gains.iter_mut().zip(&kept).take(splits) {
            *gain = prewarp_clamped(Hz::new(split), rate);
        }
        Self {
            rate,
            bands: splits + 1,
            gains,
        }
    }

    /// The frequencies `asked` of the first `splits` splits, each moved into [`cutoff_range`] (a
    /// NaN gives the lowest it may be), above the one before it by the least ratio and under the
    /// top of the band by that ratio for each split above it. The entries past the splits are 0.
    fn ordered(asked: [f64; MAX_SPLITS], splits: usize, rate: SampleRate) -> [f64; MAX_SPLITS] {
        let band = cutoff_range(rate);
        let (low, high) = (band.start().get(), band.end().get());
        let ratio = <f64 as Real>::min(
            Self::MIN_SPLIT_RATIO,
            <f64 as Real>::powf(high / low, 1.0 / (MAX_SPLITS - 1) as f64),
        );
        let mut out = [0.0; MAX_SPLITS];
        // The lowest the next split may be.
        let mut floor = low;
        for (i, (slot, &asked)) in out.iter_mut().zip(&asked).enumerate().take(splits) {
            let ceiling = high / <f64 as Real>::powf(ratio, (splits - 1 - i) as f64);
            *slot = if asked.is_nan() {
                floor
            } else {
                <f64 as Real>::min(<f64 as Real>::max(asked, floor), ceiling)
            };
            floor = *slot * ratio;
        }
        out
    }

    /// The design with each split moved by its offset, ordered as [`clamped`](Self::clamped) orders
    /// them, or `None` when the offsets move no split. A split that ends where it started keeps its
    /// gain, bit for bit.
    fn offset_by(&self, offsets: &Offsets) -> Option<Self> {
        let splits = self.splits();
        let mut base = [0.0; MAX_SPLITS];
        let mut asked = [0.0; MAX_SPLITS];
        let mut moved = false;
        for (i, &(law, offset)) in offsets.0.iter().enumerate().take(splits) {
            base[i] = <f64 as Real>::atan(self.gains[i]) * self.rate.get() / PI;
            // A frame or a result that is not finite leaves the split (`Offset::apply`).
            asked[i] = law.apply(base[i], offset);
            moved |= asked[i] != base[i];
        }
        if !moved {
            return None;
        }
        let kept = Self::ordered(asked, splits, self.rate);
        let mut out = *self;
        for (i, gain) in out.gains.iter_mut().enumerate().take(splits) {
            if kept[i] != base[i] {
                *gain = prewarp_clamped(Hz::new(kept[i]), self.rate);
            }
        }
        Some(out)
    }

    /// Returns the number of bands.
    #[must_use]
    pub const fn bands(&self) -> usize {
        self.bands
    }

    /// Returns the sample rate the design is for.
    #[must_use]
    pub const fn sample_rate(&self) -> SampleRate {
        self.rate
    }

    const fn splits(&self) -> usize {
        self.bands - 1
    }

    /// Returns the frequency of split `index`, or `None` past the last.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_recursive_design::CrossoverDesign;
    /// use tutti_units::{Hz, SampleRate};
    ///
    /// let design = CrossoverDesign::new(&[Hz::new(1_000.0)], SampleRate::HZ_48000).unwrap();
    /// assert!((design.frequency(0).unwrap().get() - 1_000.0).abs() < 1e-9);
    /// assert_eq!(design.frequency(1), None);
    /// ```
    #[must_use]
    pub fn frequency(&self, index: usize) -> Option<Hz> {
        (index < self.splits())
            .then(|| Hz::new(<f64 as Real>::atan(self.gains[index]) * self.rate.get() / PI))
    }

    /// Returns the filter of band `index`, lowest first, or `None` past the last.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_recursive_design::CrossoverDesign;
    /// use tutti_units::{Hz, SampleRate};
    ///
    /// let design = CrossoverDesign::new(&[Hz::new(1_000.0)], SampleRate::HZ_48000).unwrap();
    /// // The low band of an LR4 split is two sections.
    /// assert_eq!(design.band(0).unwrap().len(), 2);
    /// assert!(design.band(2).is_none());
    /// ```
    #[must_use]
    pub fn band(&self, index: usize) -> Option<Sos> {
        if index >= self.bands {
            return None;
        }
        let mut sos = Sos::new(self.rate);
        for (j, &g) in self.gains[..self.splits()].iter().enumerate() {
            let (kind, copies) = match j.cmp(&index) {
                core::cmp::Ordering::Less => (Kind::High, 2),
                core::cmp::Ordering::Equal => (Kind::Low, 2),
                core::cmp::Ordering::Greater => (Kind::All, 1),
            };
            let stage = kind.stage(g)?;
            sos.push(stage);
            sos.repeat_last(copies - 1);
        }
        Some(sos)
    }
}

/// The three outputs of a split section.
#[derive(Clone, Copy)]
enum Kind {
    Low,
    High,
    All,
}

impl Kind {
    /// The mix of the input, the band-pass state and the low-pass state: the lowpass `lp`, the
    /// highpass `x - k bp - lp` and the allpass `x - 2 k bp`.
    const fn mix(self) -> [f64; 3] {
        match self {
            Self::Low => [0.0, 0.0, 1.0],
            Self::High => [1.0, -DAMPING, -1.0],
            Self::All => [1.0, -2.0 * DAMPING, 0.0],
        }
    }

    /// The stage of this output at the integrator gain `g`.
    fn stage(self, g: f64) -> Option<Stage> {
        let parts = Parts {
            g,
            k: DAMPING,
            mix: self.mix(),
        };
        let direct = SecondOrder::from(parts.svf()?);
        Stage::new(direct, parts)
    }
}

impl Lerp for CrossoverDesign {
    /// Each split's `g` blended linearly, `k / n` of the way: the coefficients are solved at that
    /// `g`, so a blend is the crossover at some split frequency in between and every frame is a
    /// Linkwitz-Riley set. The band count of a blend is the target's.
    #[inline]
    fn lerp(&self, to: &Self, k: u32, n: u32) -> Self {
        let mut out = *to;
        for (o, (a, b)) in out
            .gains
            .iter_mut()
            .zip(self.gains.iter().zip(&to.gains))
            .take(to.splits())
        {
            *o = a.lerp(b, k, n);
        }
        out
    }

    /// The sum of the changes of the split gains.
    #[inline]
    fn distance(&self, to: &Self) -> f64 {
        self.gains
            .iter()
            .zip(&to.gains)
            .take(to.splits())
            .map(|(a, b)| a.distance(b))
            .sum()
    }
}

impl Lti for CrossoverDesign {
    fn outputs(&self) -> ChannelCount {
        ChannelCount::clamped(self.bands)
    }

    /// Zero: the bands are not delayed.
    fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// Returns the longest tail of any band: how long the bands still sound after the input stops.
    ///
    /// Each band's figure is that of its sections ([`Sos::tail`](Lti::tail)). It runs no filter and
    /// does not allocate, but it is not free: call it when the design changes, not on every block.
    fn tail(&self, floor: Db) -> Tail {
        (0..self.bands)
            .filter_map(|band| self.band(band))
            .map(|band| band.proven_tail(floor))
            .fold(Tail::None, Tail::max)
    }

    /// Band `output`: the highpass of every split before it twice, the lowpass of its own twice and
    /// the allpass of every split after.
    fn frequency_response(
        &self,
        output: ChannelIndex,
        frequencies: &[Hz],
        gain: &mut [Complex64],
    ) -> Result<(), ResponseError> {
        self.check_response(output, frequencies, gain)?;
        // Every band is one output of its own cascade, whose only output is the first.
        match (self.band(output.get()), ChannelCount::MONO.index(0)) {
            (Some(band), Some(first)) => band.frequency_response(first, frequencies, gain),
            _ => Err(OutputOutOfRange {
                output,
                outputs: self.outputs(),
            }
            .into()),
        }
    }

    fn spectral_radius(&self) -> Option<f64> {
        (0..self.bands)
            .filter_map(|band| self.band(band))
            .map(|band| band.spectral_radius())
            .try_fold(0.0, |largest, radius| {
                radius.map(|radius| <f64 as Real>::max(largest, radius))
            })
    }

    /// The largest band's bound; `None` when a band has none.
    fn l1_norm(&self) -> Option<f64> {
        (0..self.bands)
            .filter_map(|band| self.band(band))
            .map(|band| band.l1_norm())
            .try_fold(0.0, |largest, bound| {
                bound.map(|bound| <f64 as Real>::max(largest, bound))
            })
    }

    /// 1: every band is a product of Butterworth lowpasses and highpasses (each under 1 everywhere,
    /// so each squared too) and allpasses (exactly 1), and the band that holds DC (or Nyquist)
    /// reaches it.
    fn hinf_norm(&self) -> Option<f64> {
        Some(1.0)
    }
}

/// The three outputs of one split at one integrator gain, in the float `F`.
#[derive(Clone, Copy, Debug)]
struct SplitSections<F> {
    low: SvfCoefficients<F>,
    high: SvfCoefficients<F>,
    all: SvfCoefficients<F>,
}

impl<F: Real> SplitSections<F> {
    /// The sections at `g`, solved in `f64` and narrowed once. A `g` that is not a split's (not
    /// finite and above 0: no design holds one) is the identity.
    fn from_prewarped(g: f64) -> Self {
        let narrow = |c: SvfCoefficients<f64>, mix: [f64; 3]| SvfCoefficients {
            d: F::from_design(c.d),
            a2: F::from_design(c.a2),
            a3: F::from_design(c.a3),
            m0: F::from_design(mix[0]),
            m1: F::from_design(mix[1]),
            m2: F::from_design(mix[2]),
        };
        let [lm, hm, am] = [Kind::Low, Kind::High, Kind::All].map(Kind::mix);
        let base = Svf::<f64>::from_parts(SvfParts {
            g,
            k: DAMPING,
            m0: lm[0],
            m1: lm[1],
            m2: lm[2],
        })
        .map_or(SvfCoefficients::IDENTITY, SvfCoefficients::from);
        Self {
            low: narrow(base, lm),
            high: narrow(base, hm),
            all: narrow(base, am),
        }
    }
}

/// The state of one channel: two sections each of the lowpass and the highpass of every split, and
/// the allpass of each later split for each band.
#[derive(Clone, Copy, Debug)]
struct ChannelState<F: Real> {
    low: [[SvfState<F>; 2]; MAX_SPLITS],
    high: [[SvfState<F>; 2]; MAX_SPLITS],
    all: [[SvfState<F>; MAX_SPLITS]; MAX_SPLITS],
}

impl<F: Real> Default for ChannelState<F> {
    fn default() -> Self {
        Self {
            low: [[SvfState::default(); 2]; MAX_SPLITS],
            high: [[SvfState::default(); 2]; MAX_SPLITS],
            all: [[SvfState::default(); MAX_SPLITS]; MAX_SPLITS],
        }
    }
}

impl<F: Real> ChannelState<F> {
    /// Whether every state value is 0.
    fn is_zero(&self) -> bool {
        let zero = |s: &SvfState<F>| s.get() == [F::ZERO; 2];
        self.low.iter().flatten().all(zero)
            && self.high.iter().flatten().all(zero)
            && self.all.iter().flatten().all(zero)
    }

    fn is_finite(&self) -> bool {
        let finite = |s: &SvfState<F>| s.get().iter().all(|w| w.is_finite());
        self.low.iter().flatten().all(finite)
            && self.high.iter().flatten().all(finite)
            && self.all.iter().flatten().all(finite)
    }

    /// One frame through the tree the `splits` sections describe: the bands, lowest first, in the
    /// first entries of the result (the rest are 0).
    #[inline]
    fn tick(&mut self, splits: &[SplitSections<F>], x: F) -> [F; MAX_SPLITS + 1] {
        let mut out = [F::ZERO; MAX_SPLITS + 1];
        let mut rest = x;
        for (j, slot) in out.iter_mut().enumerate().take(splits.len()) {
            let c = &splits[j];
            let first = c.low.tick(&mut self.low[j][0], rest);
            let low = c.low.tick(&mut self.low[j][1], first);
            let first = c.high.tick(&mut self.high[j][0], rest);
            let high = c.high.tick(&mut self.high[j][1], first);
            let mut band = low;
            for (k, later) in splits.iter().enumerate().skip(j + 1) {
                band = later.all.tick(&mut self.all[j][k], band);
            }
            *slot = band;
            rest = high;
        }
        out[splits.len()] = rest;
        out
    }
}

impl<F: Real> ChannelState<F> {
    /// The largest over the bands of a bound `W(s)` of `sum_n |y[n]| s^n`, `y` what the states
    /// give with no input under the `splits` sections: along each band's path a bound `w` becomes
    /// `w * weight(s) + state_weight(state, s)` at each section.
    fn weight(&self, splits: &[SplitSections<F>], s: f64) -> f64 {
        let after = |w: f64, section: &SvfCoefficients<F>, state: &SvfState<F>| {
            w * section.weight(s) + section.state_weight(state, s)
        };
        let mut most = 0.0f64;
        let mut rest = 0.0f64;
        for (j, c) in splits.iter().enumerate() {
            let low = after(
                after(rest, &c.low, &self.low[j][0]),
                &c.low,
                &self.low[j][1],
            );
            let band = splits
                .iter()
                .enumerate()
                .skip(j + 1)
                .fold(low, |w, (k, later)| after(w, &later.all, &self.all[j][k]));
            most = most.max(band);
            rest = after(
                after(rest, &c.high, &self.high[j][0]),
                &c.high,
                &self.high[j][1],
            );
        }
        most.max(rest)
    }
}

/// Splits each channel of a signal into bands as it plays, with splits that can move.
///
/// It has `bands × width` outputs: plane `band × width + channel` holds that band of that channel.
/// The sum of the bands is an all-pass of the input, so its level is flat. It adds no latency, and
/// it is not linear-phase.
///
/// # Examples
///
/// Split a mono signal at 1 kHz, and move the split an octave up:
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_interpolation::{Modulation, Offset};
/// use tutti_dsp_recursive_design::{Crossover, CrossoverDesign, CrossoverSignals, MAX_SPLITS};
/// use tutti_units::{Hz, SampleRate, Samples};
///
/// let design = CrossoverDesign::new(&[Hz::new(1_000.0)], SampleRate::HZ_48000).unwrap();
/// let mut crossover =
///     Crossover::<f32>::new(ChannelCount::MONO, design, Samples::new(16), Samples::new(16)).unwrap();
/// let octaves = [1.0f32; 64];
/// let signals = CrossoverSignals {
///     splits: [Modulation { law: Offset::Octaves, frames: &octaves }; MAX_SPLITS],
/// };
/// let input = [0.5f32; 64];
/// let mut output = [0.0f32; 2 * 64]; // the low band, then the high band
/// let mut block = Block::new(
///     Planes::mono(&input),
///     PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
/// )
/// .unwrap();
/// crossover.process(signals, &mut block).unwrap();
/// ```
///
/// # Moving a split
///
/// [`retarget`](Self::retarget) moves the splits to a new design over the steps given to
/// [`new`](Self::new). The coefficients are solved every `interval` frames, and every frame in
/// between is still a matched set, so the bands keep adding to a flat level.
///
/// Offsets given to [`process`](Self::process) are read every [`STRIDE`](Self::STRIDE) frames,
/// counted from [`new`](Self::new), and hold until the next reading. So the output does not depend
/// on how the stream is cut into blocks. Signals of zeros change nothing, not one bit.
///
/// While the splits are changing, the bands are filters that vary in time, and their sum is not
/// exactly an all-pass. Once the splits stop, the difference rings out.
///
/// # Bad input and denormals
///
/// A NaN or an infinity that reaches a channel resets that channel after the block, so the rest of
/// that block may not be finite.
///
/// With `f32`, turn on flush-to-zero in the audio thread (`flush_denormals::with_no_denormals`), as
/// for the filters of `tutti-dsp-section`. Without it the tail never reaches exactly 0.
///
/// # Stability
///
/// The sections are trapezoidal state-variable filters (Zavalishin, section 3.6), whose state stays
/// bounded however the split moves.
#[derive(Clone, Debug)]
pub struct Crossover<F: Real> {
    width: ChannelCount,
    design: Ramp<CrossoverDesign>,
    states: Box<[ChannelState<F>]>,
    /// The coefficients of the interval in progress, solved at its first frame.
    interval_sections: [SplitSections<F>; MAX_SPLITS],
    /// The frames of the interval in progress that remain; 0 where the next frame starts one.
    interval_left: usize,
    /// The frames between two solutions.
    interval: usize,
    /// The floor and the figure of the target's tail last worked out, while the target stays.
    tail: Cell<Option<(Db, Tail)>>,
    /// The input since the states were last 0, and whether other coefficients have run since.
    carried: Carried,
    /// The frames rendered and skipped since `new`, which the stride counts in.
    frame: u64,
    /// The offsets of the stride in progress, where one of them is not 0.
    offsets: Option<Offsets>,
    /// Whether the design of the stride in progress is to be made at the next frame.
    stale: bool,
    /// The ramped design and the offsets `driven` was made from.
    memo: Option<(CrossoverDesign, Offsets)>,
    /// The sections of the driven design, `None` where its offsets move no split.
    driven: Option<[SplitSections<F>; MAX_SPLITS]>,
    /// Whether the last call rendered with an offset that was not 0.
    modulated: bool,
}

impl<F: Real> Crossover<F> {
    /// The frames between two readings of the offsets.
    pub const STRIDE: Samples = ModulatedSvf::<f32>::STRIDE;

    /// Creates a silent crossover of `width` channels at `initial`.
    ///
    /// A later design is reached over `steps` frames. A moving split's coefficients are solved
    /// every `interval` frames: a smaller one follows more closely and costs more. 16 is a good
    /// value and 1 solves every frame.
    ///
    /// This allocates, so call it while setting up.
    ///
    /// # Errors
    ///
    /// Returns [`CrossoverError::Channels`] if `width × bands` is more channels than a block
    /// counts, and [`CrossoverError::Interval`] if `interval` is 0 or over [`MAX_INTERVAL`].
    ///
    /// The intervals count from the start of a ramp, so a stream sounds the same however it is cut.
    ///
    /// See [`Crossover`] for an example.
    pub fn new(
        width: ChannelCount,
        initial: CrossoverDesign,
        steps: Samples,
        interval: Samples,
    ) -> Result<Self, CrossoverError> {
        if !(1..=MAX_INTERVAL).contains(&interval.get()) {
            return Err(CrossoverError::Interval { interval });
        }
        let bands = initial.bands();
        if u16::try_from(width.count() * bands).is_err() {
            return Err(CrossoverError::Channels { width, bands });
        }
        Ok(Self {
            width,
            design: Ramp::new(initial).with_steps(steps),
            states: vec![ChannelState::default(); width.count()].into_boxed_slice(),
            interval_sections: [SplitSections::from_prewarped(1.0); MAX_SPLITS],
            interval_left: 0,
            interval: interval.get(),
            tail: Cell::new(None),
            carried: Carried::default(),
            frame: 0,
            offsets: None,
            stale: false,
            memo: None,
            driven: None,
            modulated: false,
        })
    }

    /// Returns the number of input channels, which is also the channels of each band.
    #[must_use]
    pub const fn width(&self) -> ChannelCount {
        self.width
    }

    /// Returns the design the splits are moving to.
    #[must_use]
    pub fn target(&self) -> CrossoverDesign {
        self.design.target()
    }

    /// Returns the number of output channels: `bands × width`.
    #[must_use]
    pub fn outputs(&self) -> ChannelCount {
        ChannelCount::clamped(self.width.count() * self.design.target().bands())
    }

    /// Moves the splits to `to` over the steps given at construction.
    ///
    /// Sending the same design again does not stretch the ramp, so you can send it every block. A
    /// design whose splits are not finite is ignored.
    ///
    /// # Errors
    ///
    /// Returns [`CrossoverError::BandCount`] if `to` has another number of bands. Changing the
    /// number of bands means building a new crossover.
    ///
    /// See [`tail_at`](Self::tail_at) for an example.
    pub fn retarget(&mut self, to: CrossoverDesign) -> Result<(), CrossoverError> {
        let bands = self.design.target().bands();
        if to.bands() != bands {
            return Err(CrossoverError::BandCount {
                built: bands,
                requested: to.bands(),
            });
        }
        let before = self.design.target();
        self.design.retarget(to);
        if self.design.target() != before {
            self.tail.set(None);
            self.carried.change();
            self.interval_left = 0;
            self.stale = true;
        }
        Ok(())
    }

    /// Returns whether the splits are still moving toward the target.
    ///
    /// [`jump_to_target`](Self::jump_to_target) and [`reset`](Self::reset) end the move at once.
    #[must_use]
    pub fn is_ramping(&self) -> bool {
        self.design.is_moving()
    }

    /// Moves the splits to the target at once.
    pub fn jump_to_target(&mut self) {
        self.design.jump_to_target();
        self.interval_left = 0;
        self.stale = true;
    }

    /// Silences every channel, as if the input had always been silent. A moving split arrives at
    /// its target.
    pub fn reset(&mut self) {
        self.states.fill(ChannelState::default());
        self.carried.forget();
        self.modulated = false;
        self.jump_to_target();
    }

    /// Moves on by `frames` frames of silence without processing them, and empties the filters.
    ///
    /// Call it for frames that are skipped, once the filters have died away. Nothing heard before
    /// sounds again. Its cost does not depend on `frames`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_recursive_design::{Crossover, CrossoverDesign};
    /// use tutti_units::{Hz, SampleRate, Samples};
    ///
    /// let design = CrossoverDesign::new(&[Hz::new(1_000.0)], SampleRate::HZ_48000).unwrap();
    /// let mut crossover =
    ///     Crossover::<f32>::new(ChannelCount::MONO, design, Samples::new(16), Samples::new(16)).unwrap();
    /// if crossover.is_at_rest() {
    ///     crossover.advance(Samples::new(48_000));
    /// }
    /// assert!(crossover.is_at_rest());
    /// ```
    pub fn advance(&mut self, frames: Samples) {
        let n = frames.get();
        if n == 0 {
            return;
        }
        let splits = self.design.target().bands() - 1;
        let ramp = self.design.block(frames);
        let blended = ramp.blended().get();
        if self.stale && self.offsets.is_some() {
            let at = if blended > 0 {
                ramp.value_at(0)
            } else {
                ramp.target()
            };
            self.drive(at, splits);
        }
        // The intervals of the moving frames: the one in progress, then whole ones, then the one the
        // skip ends in, solved at its first frame.
        if blended <= self.interval_left {
            self.interval_left -= blended;
        } else {
            let into = (blended - self.interval_left) % self.interval;
            if into > 0 {
                self.interval_sections = Self::sections(&ramp.value_at(blended - into), splits);
                self.interval_left = self.interval - into;
            } else {
                self.interval_left = 0;
            }
        }
        // A skip that reaches the next stride leaves the offsets of this one behind, and the strides
        // it enters had offsets of 0.
        if n as u64 >= STRIDE - self.frame % STRIDE {
            self.offsets = None;
        }
        self.frame = self.frame.wrapping_add(n as u64);
        self.modulated = self.offsets.is_some();
        self.states.fill(ChannelState::default());
        self.carried.forget();
    }

    /// Returns whether the last call ran with an offset that was not 0, after which
    /// [`tail`](Self::tail) is [`Tail::Unknown`].
    #[must_use]
    pub fn is_modulated(&self) -> bool {
        self.modulated
    }

    /// Makes the design of the stride in progress from the ramped design `at`, unless the last one
    /// was made from the same values.
    fn drive(&mut self, at: CrossoverDesign, splits: usize) {
        self.stale = false;
        let Some(offsets) = self.offsets else {
            return;
        };
        if self.memo != Some((at, offsets)) {
            self.driven = at
                .offset_by(&offsets)
                .map(|design| Self::sections(&design, splits));
            self.memo = Some((at, offsets));
        }
    }

    /// Returns whether the splits are still and every filter's state is 0, so that silence changes
    /// nothing.
    ///
    /// With flush-to-zero on, a tail ends at exactly 0. It costs a pass over the states and does
    /// not allocate. A caller that skips silence calls [`advance`](Self::advance) to keep the count
    /// of frames right.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_recursive_design::{Crossover, CrossoverDesign};
    /// use tutti_units::{Hz, SampleRate, Samples};
    ///
    /// let design = CrossoverDesign::new(&[Hz::new(1_000.0)], SampleRate::HZ_48000).unwrap();
    /// let crossover =
    ///     Crossover::<f32>::new(ChannelCount::MONO, design, Samples::new(16), Samples::new(16)).unwrap();
    /// assert!(crossover.is_at_rest());
    /// ```
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        !self.design.is_moving() && self.states.iter().all(ChannelState::is_zero)
    }

    /// Returns 0: the crossover is recursive and adds no delay.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// Returns how long the bands still sound after the input stops, down to `floor` of the input's
    /// peak.
    ///
    /// It is the longest ring-out of any band of the target design, and never short.
    /// [`TAIL_FLOOR`](tutti_dsp_lti::TAIL_FLOOR) is the usual floor.
    ///
    /// It is [`Tail::Unknown`] while the splits are moving, and after a call with a non-zero offset
    /// (until a call with zero offsets, or a [`reset`](Self::reset)). No bound holds for a filter
    /// that changes as it runs.
    ///
    /// After the splits have changed, and until the state is 0 or reset, it is the longer of the
    /// design's figure and the one from the current state, as for
    /// [`Filter::tail`](tutti_dsp_section::Filter::tail).
    ///
    /// # Real-time use
    ///
    /// It does not allocate. The last answer is kept until the target or the floor changes, so
    /// asking once a block costs a comparison. Because of that the crossover is not `Sync`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_lti::TAIL_FLOOR;
    /// use tutti_dsp_recursive_design::{Crossover, CrossoverDesign};
    /// use tutti_units::{Hz, SampleRate, Samples, Tail};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let design = |f: f64| CrossoverDesign::new(&[Hz::new(f)], rate).unwrap();
    /// let mut crossover =
    ///     Crossover::<f32>::new(ChannelCount::MONO, design(4_000.0), Samples::new(16), Samples::new(16))
    ///         .unwrap();
    /// let asked = crossover.tail_at(&design(200.0), TAIL_FLOOR);
    /// crossover.retarget(design(200.0)).unwrap();
    /// // The splits are moving: the answer is not known yet.
    /// assert_eq!(crossover.tail(TAIL_FLOOR), Tail::Unknown);
    /// crossover.jump_to_target();
    /// assert_eq!(crossover.tail(TAIL_FLOOR), asked);
    /// ```
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        if self.modulated || self.design.is_moving() {
            return Tail::Unknown;
        }
        let design = self.design.target();
        self.carried.tail(
            floor,
            |floor| self.target_tail(floor),
            |level| self.state_tail(&design, level),
        )
    }

    /// Returns the [`tail`](Self::tail) the crossover will report once it has moved to `design`.
    ///
    /// The crossover is not changed. A design with another number of bands gives the tail of its
    /// own bands. Like [`tail`](Self::tail), it is [`Tail::Unknown`] after a call with an offset.
    /// Only the answer for the current target is kept; others are worked out on each call.
    ///
    /// See [`tail`](Self::tail) for an example.
    #[must_use]
    pub fn tail_at(&self, design: &CrossoverDesign, floor: Db) -> Tail {
        if self.modulated {
            return Tail::Unknown;
        }
        let states = |level| self.state_tail(design, level);
        if *design == self.design.target() {
            self.carried
                .tail(floor, |floor| self.target_tail(floor), states)
        } else {
            let mut carried = self.carried.clone();
            if !self.states.iter().all(ChannelState::is_zero) {
                carried.change();
            }
            carried.tail(floor, |floor| design.tail(floor), states)
        }
    }

    /// The tail of the target design, kept until the target or the floor changes.
    fn target_tail(&self, floor: Db) -> Tail {
        match self.tail.get() {
            Some((asked, tail)) if asked == floor => tail,
            _ => {
                let tail = self.design.target().tail(floor);
                self.tail.set(Some((floor, tail)));
                tail
            }
        }
    }

    /// The frames the states as they are take to come under `level` with no further input,
    /// through the sections of `design`.
    fn state_tail(&self, design: &CrossoverDesign, level: f64) -> Tail {
        let splits = design.bands() - 1;
        if splits != self.design.target().bands() - 1 {
            // A crossover of another band count is built anew, from zero states.
            return Tail::None;
        }
        let sections = Self::sections(design, splits);
        let sections = &sections[..splits];
        let radius = sections
            .iter()
            .fold(0.0, |r, c| <f64 as Real>::max(r, c.low.radius()));
        bound_tail(radius, level, |s| {
            self.states.iter().fold(0.0, |w, state| {
                <f64 as Real>::max(w, state.weight(sections, s))
            })
        })
    }

    /// The sections of the first `splits` splits of `design`; the rest are not solved.
    fn sections(design: &CrossoverDesign, splits: usize) -> [SplitSections<F>; MAX_SPLITS] {
        core::array::from_fn(|j| {
            if j < splits {
                SplitSections::from_prewarped(design.gains[j])
            } else {
                SplitSections::from_prewarped(1.0)
            }
        })
    }
}

impl<F: Float> Crossover<F> {
    /// Splits each input channel into bands, and writes them to the block's output.
    ///
    /// `signals` move the splits, frame `i` of a signal at frame `i` of the block. It does not
    /// allocate.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch`] if the input is not `width` channels, the output is not
    /// `width × bands`, or a split's signal is shorter than the block. Nothing is processed then.
    ///
    /// See [`Crossover`] for an example.
    pub fn process(
        &mut self,
        signals: CrossoverSignals<'_, F>,
        block: &mut Block<'_, F>,
    ) -> Result<(), BlockMismatch> {
        // The state's norm never grows, so a moving split cannot blow up. With `V(s) = s' P s` for a
        // symmetric positive definite `P`, `V(s') - V(s) = 4 g v' P u` at each frame for its own
        // `g`; the state's coordinates do not depend on `g`, and with no input `P = I` gives
        // `|s'|^2 = |s|^2 - 4 g k bp^2`.
        let width = self.width.count();
        block.check_channels(self.width, self.outputs())?;
        let bands = self.design.target().bands();
        let splits = bands - 1;
        let frames = block.frames();
        for signal in &signals.splits[..splits] {
            signal.check(frames)?;
        }
        let n = frames.get();
        if n == 0 {
            return Ok(());
        }
        // Offsets of zero move nothing by any law, so with none left from a stride in progress no
        // design is driven, and the choice changes no bit.
        let still = self.offsets.is_none()
            && signals.splits[..splits]
                .iter()
                .all(|signal| signal.is_zero(frames));
        let first = self.frame;
        let (input, mut output) = block.split();
        self.carried
            .block(self.states.iter().all(ChannelState::is_zero), frames);
        for c in 0..width {
            self.carried.input(input.plane(c));
        }
        let ramp = self.design.block(frames);
        let blended = ramp.blended().get();
        let target_splits = Self::sections(&ramp.target(), splits);
        let mut start = 0;
        while start < n {
            // The moving frames run in intervals at coefficients solved at the interval's first
            // frame; the frames at the target run at the target's.
            let mut end = if start < blended {
                if self.interval_left == 0 {
                    self.interval_sections = Self::sections(&ramp.value_at(start), splits);
                    self.interval_left = self.interval;
                }
                (start + self.interval_left).min(blended)
            } else {
                n
            };
            // Driven frames run a stride at a time too.
            if !still {
                let into = first.wrapping_add(start as u64) % STRIDE;
                if into == 0 {
                    self.offsets = Offsets::read(&signals, splits, start);
                    self.stale = true;
                }
                if self.stale && self.offsets.is_some() {
                    let at = if start < blended {
                        ramp.value_at(start)
                    } else {
                        ramp.target()
                    };
                    self.drive(at, splits);
                }
                end = end.min(start + (STRIDE - into) as usize);
            }
            let mut coefficients = if start < blended {
                self.interval_left -= end - start;
                &self.interval_sections
            } else {
                &target_splits
            };
            if let (Some(_), Some(driven)) = (&self.offsets, &self.driven) {
                coefficients = driven;
            }
            for (c, state) in self.states.iter_mut().enumerate() {
                for (i, &x) in input.plane(c)[start..end].iter().enumerate() {
                    let bands_out = state.tick(&coefficients[..splits], x);
                    for (band, &y) in bands_out.iter().enumerate().take(bands) {
                        output.plane_mut(band * width + c)[start + i] = y;
                    }
                }
            }
            start = end;
        }
        for state in &mut self.states {
            if !state.is_finite() {
                *state = ChannelState::default();
            }
        }
        self.frame = first.wrapping_add(n as u64);
        if self.frame.is_multiple_of(STRIDE) {
            self.offsets = None;
        }
        self.modulated = !still;
        // Offsets moved the coefficients, so the states are no longer those of the design.
        if !still {
            self.carried.change();
        }
        Ok(())
    }
}

/// The saved form of [`CrossoverDesign`]: the arguments of [`CrossoverDesign::new`].
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "CrossoverDesign")]
struct CrossoverDesignForm {
    rate: SampleRate,
    frequencies: alloc::vec::Vec<Hz>,
}

#[cfg(feature = "serde")]
impl From<CrossoverDesign> for CrossoverDesignForm {
    fn from(design: CrossoverDesign) -> Self {
        Self {
            rate: design.rate,
            frequencies: (0..design.splits())
                .filter_map(|index| design.frequency(index))
                .collect(),
        }
    }
}

#[cfg(feature = "serde")]
impl TryFrom<CrossoverDesignForm> for CrossoverDesign {
    type Error = CrossoverError;

    fn try_from(form: CrossoverDesignForm) -> Result<Self, CrossoverError> {
        Self::new(&form.frequencies, form.rate)
    }
}

impl<F: Real> StatefulProcessor for Crossover<F> {
    fn latency(&self) -> Latency {
        Self::latency(self)
    }

    fn tail(&self, floor: Db) -> Tail {
        Self::tail(self, floor)
    }

    fn is_ramping(&self) -> bool {
        Self::is_ramping(self)
    }

    fn jump_to_target(&mut self) {
        Self::jump_to_target(self);
    }

    fn is_at_rest(&self) -> bool {
        Self::is_at_rest(self)
    }

    fn advance(&mut self, frames: Samples) {
        Self::advance(self, frames);
    }

    fn reset(&mut self) {
        Self::reset(self);
    }
}

#[cfg(test)]
mod tests;
