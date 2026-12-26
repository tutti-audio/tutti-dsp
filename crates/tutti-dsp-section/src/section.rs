use tutti_dsp_interpolation::Lerp;
use tutti_units::{Db, Real, Tail};

/// One small filter: coefficients that are run against a state, one sample at a time.
///
/// You need this trait to write code that works with any filter of this crate, or to add a filter
/// of your own to a [`Filter`](crate::Filter). Code that names one filter type calls that type's
/// `tick`.
///
/// A section is plain data. Its [`State`](Self::State) is one value per channel, and
/// [`tick`](Self::tick) does not allocate.
///
/// Sections are [`Lerp`], so a [`Ramp`](tutti_dsp_interpolation::Ramp) can glide from one design to
/// the next. Every section over a float `F` is one for any `F: Real`.
///
/// # Examples
///
/// A function that filters with any section:
///
/// ```
/// use tutti_dsp_section::{FirstOrder, Section};
/// use tutti_units::{Hz, SampleRate};
///
/// fn run<S: Section>(section: &S, input: &[S::Sample]) -> Vec<S::Sample> {
///     let mut state = S::State::default();
///     input.iter().map(|&x| section.tick(&mut state, x)).collect()
/// }
///
/// let lowpass = FirstOrder::<f64>::lowpass(Hz::new(1_000.0), SampleRate::HZ_48000)?;
/// let out = run(&lowpass, &[1.0; 8]);
/// // A step rises toward 1, the gain of a low-pass for a constant.
/// assert!(out[0] > 0.0 && out[7] > out[0] && out[7] < 1.0);
/// # Ok::<(), tutti_dsp_section::DesignError>(())
/// ```
pub trait Section: Copy + Lerp {
    /// The float the section computes in.
    type Sample: Real;

    /// What one channel remembers between samples.
    type State: Copy + Default + PartialEq + core::fmt::Debug;

    /// The section that passes its input unchanged.
    ///
    /// It fills the unused places of a [`Series`](crate::Series), so that a
    /// [`SeriesFilter`](crate::SeriesFilter) can blend two of different lengths.
    const IDENTITY: Self;

    /// Filters one sample: returns the output for `x` and updates `state`.
    ///
    /// See [`Section`] for an example.
    fn tick(&self, state: &mut Self::State, x: Self::Sample) -> Self::Sample;

    /// Filters one sample of audio of type `A`.
    ///
    /// A [`Filter`](crate::Filter) and a [`SeriesFilter`](crate::SeriesFilter) call this instead of
    /// [`tick`](Self::tick).
    ///
    /// A section that computes in a wider type than its audio can use `A` to decide when a fading
    /// state counts as zero. The output must be that of `tick`.
    ///
    /// A section made of sections passes `A` on to each. The default is `tick`.
    ///
    /// See [`Section`] for an example.
    #[inline]
    fn tick_for<A: Real>(&self, state: &mut Self::State, x: Self::Sample) -> Self::Sample {
        self.tick(state, x)
    }

    /// Returns `false` if `state` holds a NaN or an infinity.
    ///
    /// A [`Filter`](crate::Filter) resets such a channel after the block that wrote it.
    ///
    /// See [`Section`] for an example of using a state.
    fn is_finite(state: &Self::State) -> bool;

    /// Returns how long the section keeps sounding after its input stops.
    ///
    /// The result is the number of samples after which the output stays under `floor` of the
    /// input's peak, whatever the input was.
    ///
    /// It is [`Tail::Unbounded`] if the section never dies away (a pole on or outside the unit
    /// circle). It is [`Tail::Unknown`] where no bound can be given, as for some saturating
    /// filters.
    ///
    /// See [`Filter::tail`](crate::Filter::tail) for an example.
    fn tail(&self, floor: Db) -> Tail;

    /// Returns how slowly the section forgets: the largest magnitude of its poles.
    ///
    /// A *pole* is a feedback factor of the filter. Below 1 the section dies away, and it is 0 for
    /// a section with no feedback.
    ///
    /// See [`SecondOrder::spectral_radius`](crate::SecondOrder::spectral_radius) for an example.
    fn radius(&self) -> f64;

    /// Returns a bound on `sum |h[n]| s^n`, where `h` is the response to a single click.
    ///
    /// `s` is at least 1. The result is infinite unless `s` times [`radius`](Self::radius) is under 1. It is used to bound the tail of several sections together: see [`Decay`](crate::Decay).
    ///
    /// The weight of a [`Cascade`](crate::Cascade) is at most the product of its sections' weights,
    /// and that of a [`Parallel`](crate::Parallel) their sum.
    ///
    /// A NaN means that no bound is known. The tail of a cascade containing such a section is
    /// [`Tail::Unknown`]. The section should then also answer NaN from
    /// [`state_weight`](Self::state_weight), and `Unknown` from its own tails.
    ///
    /// See [`Decay::weight`](crate::Decay::weight) for an example.
    fn weight(&self, s: f64) -> f64;

    /// Returns a lower bound on `|h[0]|`, the first sample of the response to a click.
    ///
    /// A cascade multiplies these. Zero, the default, is always correct.
    ///
    /// A [`Parallel`](crate::Parallel), whose terms may cancel, gives zero. A cascade of sections
    /// that cancel to a flat response therefore has no tail.
    ///
    /// See [`Decay::head`](crate::Decay::head).
    fn head(&self) -> f64 {
        0.0
    }

    /// As [`weight`](Self::weight), for what the section still gives from `state` with no input.
    ///
    /// A saturating section answers as its [`tail`](Self::tail) does: for its unsaturated behaviour
    /// where that covers it, and NaN where it has no bound.
    ///
    /// See [`bound_tail`](crate::bound_tail) for an example.
    fn state_weight(&self, state: &Self::State, s: f64) -> f64;

    /// Returns the number of samples after which the output from `state` stays at most `level`.
    ///
    /// A [`Filter`](crate::Filter) asks this after its coefficients change. A state left by an
    /// earlier design can ring longer than [`tail`](Self::tail) says.
    ///
    /// The default uses [`state_weight`](Self::state_weight). A section with a shorter way can use
    /// [`Decay::zero_input`](crate::Decay::zero_input).
    ///
    /// See [`bound_tail`](crate::bound_tail) for an example.
    fn state_tail(&self, state: &Self::State, level: f64) -> Tail {
        crate::bound_tail(self.radius(), level, |s| self.state_weight(state, s))
    }
}
