use tutti_dsp_interpolation::Lerp;
use tutti_units::{Db, Real, Tail};

/// A digital filter stage that processes one sample at a time: a small set of coefficients plus a
/// state that remembers the previous samples (after Julius O. Smith, *Introduction to Digital
/// Filters*).
///
/// A section is pure data. Its [`State`](Self::State) is one value per channel, made during setup,
/// and [`tick`](Self::tick) is a pure function of the coefficients, the state and the input
/// frame: it allocates nothing and has no dynamic dispatch. The coefficients are [`Lerp`], so a
/// [`Ramp`](tutti_dsp_interpolation::Ramp) can carry a section from one design to the next. Every
/// section over a float `F` is `Lerp` and `Section` for any `F: Real`: code generic over `F` needs
/// no `Lerp` bound on it.
///
/// The trait exists only because [`Filter`](crate::Filter), [`Cascade`](crate::Cascade), [`Series`](crate::Series)
/// and [`Parallel`](crate::Parallel) are generic over the sections. Code that names one section
/// calls its own `tick`.
///
/// # Examples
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
/// let lowpass = FirstOrder::<f64>::lowpass(Hz::new(1_000.0), SampleRate::HZ_48000).unwrap();
/// let out = run(&lowpass, &[1.0; 8]);
/// // A step through a lowpass rises toward its DC gain, 1.
/// assert!(out[0] > 0.0 && out[7] > out[0] && out[7] < 1.0);
/// ```
pub trait Section: Copy + Lerp {
    /// The float the section computes in.
    type Sample: Real;

    /// The memory of one channel: the values the recurrence carries from one frame to the next.
    type State: Copy + Default + PartialEq + core::fmt::Debug;

    /// The section that passes its input unchanged (`H(z) = 1`). It fills the unused places of a
    /// [`Series`](crate::Series), which lets a [`SeriesFilter`](crate::SeriesFilter) blend two of
    /// different lengths.
    const IDENTITY: Self;

    /// Runs one frame: returns the output for the input `x` and moves `state` on by one frame.
    fn tick(&self, state: &mut Self::State, x: Self::Sample) -> Self::Sample;

    /// [`tick`](Self::tick) for audio of `A`, which is what a [`Filter`](crate::Filter) and a
    /// [`SeriesFilter`](crate::SeriesFilter) call.
    ///
    /// A section that ends a ring by setting a decayed state to 0, and computes in a type wider
    /// than its audio, ends it at the level of `A`: it is at rest when its audio is, not when its
    /// own type has nothing left. An implementor keeps the output of `tick`; only the level of
    /// rest differs. A section made of sections passes `A` on to each. The default is `tick`.
    #[inline]
    fn tick_for<A: Real>(&self, state: &mut Self::State, x: Self::Sample) -> Self::Sample {
        self.tick(state, x)
    }

    /// Whether every value of `state` is a finite number. A [`Filter`](crate::Filter) resets a
    /// channel whose state is not, after the block that wrote it.
    fn is_finite(state: &Self::State) -> bool;

    /// How long the section rings after its input stops: the frame past which the output stays
    /// under `floor` of the input's peak for every input of that peak, so that the sum of `|h|` past
    /// it is under `floor`. [`Tail::Unbounded`] when its slowest pole is on or outside the unit
    /// circle, and [`Tail::Unknown`] where the section has no figure, as one that saturates may not.
    fn tail(&self, floor: Db) -> Tail;

    /// The largest pole modulus, the figure every [`weight`](Self::weight) is finite below: `1 / radius`.
    /// A section with no pole is 0, and one that is not stable is 1 or more.
    fn radius(&self) -> f64;

    /// A bound of `sum_n |h[n]| s^n` over the impulse response `h`, for `s >= 1` with `s *
    /// radius` under 1 (infinite otherwise). The weight of a [`Cascade`](crate::Cascade) is at most
    /// the product of its sections' and the weight of a [`Parallel`](crate::Parallel) the sum: see
    /// [`Decay`](crate::Decay).
    ///
    /// A NaN says that no bound is known: the tails of a cascade with the section in it are then
    /// [`Tail::Unknown`]. Such a section answers a NaN here and from
    /// [`state_weight`](Self::state_weight) and `Unknown` from its own tails.
    fn weight(&self, s: f64) -> f64;

    /// A lower bound of `|h[0]|`, the response's first frame: a cascade has the product of its
    /// sections' and a [`Parallel`](crate::Parallel), whose terms may cancel, has none. The tail of a
    /// cascade takes it off the weight, since the sum of the response from frame 1 on is the sum
    /// less `|h[0]|`: a cascade of sections that cancel to a flat response has no tail. Zero, the
    /// default, is always a lower bound.
    fn head(&self) -> f64 {
        0.0
    }

    /// A bound of `sum_n |y[n]| s^n` over what the section gives from `state` with no input, for
    /// `s >= 1` with `s * radius` under 1, as [`weight`](Self::weight) is for the impulse response.
    /// A section that saturates answers as its [`tail`](Self::tail) does: for its linear regime
    /// where that covers it, and a NaN where it has no figure.
    fn state_weight(&self, state: &Self::State, s: f64) -> f64;

    /// The frame from which what the section gives from `state` with no input stays at most
    /// `level`. A [`Filter`](crate::Filter) asks it after its coefficients changed, since a state
    /// an earlier design left can ring past [`tail`](Self::tail), which is a figure for states
    /// the present design makes.
    ///
    /// The default reads [`state_weight`](Self::state_weight) on circles inside the pole of
    /// [`radius`](Self::radius). A section of one response states a shorter figure with
    /// [`Decay::zero_input`](crate::Decay::zero_input).
    fn state_tail(&self, state: &Self::State, level: f64) -> Tail {
        crate::bound_tail(self.radius(), level, |s| self.state_weight(state, s))
    }
}
