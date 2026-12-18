//! How long a section rings: the tail of a pole radius.

use tutti_dsp_lti::TAIL_FLOOR;
use tutti_units::{Db, Real, Samples, Tail};

use crate::Section;

/// How long a section rings after its input stops, until it is [`TAIL_FLOOR`] down: the figure
/// [`Filter::tail`](crate::Filter::tail) reports for the design it is aimed at, asked of any
/// `design`.
///
/// The tail ceiling over a range of designs is the longest of the tails of the designs it may
/// take, [`Tail::max`] over them (the section's tail is a function of the design alone, so the
/// ceiling needs no filter).
///
/// # Examples
///
/// ```
/// use tutti_dsp_section::{FirstOrder, tail_at};
/// use tutti_units::{Hz, SampleRate, Tail};
///
/// let rate = SampleRate::HZ_48000;
/// let ceiling = [50.0, 500.0, 5_000.0]
///     .into_iter()
///     .map(|f| tail_at(&FirstOrder::<f64>::lowpass(Hz::new(f), rate).unwrap()))
///     .fold(Tail::None, Tail::max);
/// // The lowest cutoff rings longest.
/// let lowest = tail_at(&FirstOrder::<f64>::lowpass(Hz::new(50.0), rate).unwrap());
/// assert_eq!(ceiling, lowest);
/// ```
#[must_use]
pub fn tail_at<S: Section>(design: &S) -> Tail {
    design.tail(TAIL_FLOOR)
}

/// Returns how long a filter rings after its input stops, from the radius of its slowest pole.
///
/// The ring-out is the number of frames until the impulse response has fallen to `floor`. For a
/// pole of modulus `radius` repeated `multiplicity` times the response decays like
/// `n^(multiplicity - 1) radius^n`; `delays` is how many frames the numerator reaches back (1 for
/// a first-order section, 2 for a second-order one) and is added to the result. One time
/// constant of the pole (`1 / -ln radius`) is added too, because the response of a section peaks
/// some frames in and not at the first one. The figure may be longer than the true ring-out, never shorter.
///
/// A `radius` that is NaN or at least 1 gives [`Tail::Unbounded`]; a `radius` of 0 or less leaves
/// only the `delays`.
///
/// # Real-time
///
/// The work is bounded: three refinement steps, then a closed form.
///
/// # Examples
///
/// ```
/// use tutti_dsp_section::ring_out;
/// use tutti_units::{Db, Samples, Tail};
///
/// // A single pole at 0.5 loses 6 dB a frame, so 60 dB takes about ten frames, and the figure
/// // adds one time constant and the numerator's delay.
/// let Tail::Finite(frames) = ring_out(0.5, 1, 1, Db::new(-60.0)) else { panic!() };
/// assert!(frames >= Samples::new(10) && frames <= Samples::new(20));
/// assert_eq!(ring_out(1.0, 1, 1, Db::new(-60.0)), Tail::Unbounded);
/// ```
#[must_use]
pub fn ring_out(radius: f64, multiplicity: u32, delays: u32, floor: Db) -> Tail {
    if radius.is_nan() || radius >= 1.0 {
        return Tail::Unbounded;
    }
    let delays = f64::from(delays);
    let frames = if radius <= 0.0 {
        delays
    } else {
        let eps = <f64 as Real>::ln(floor.to_amplitude().get());
        let per_frame = -<f64 as Real>::ln(radius);
        let mut frames = eps / -per_frame;
        for _ in 0..3 {
            let poly = f64::from(multiplicity.saturating_sub(1))
                * <f64 as Real>::ln(Real::max(frames, 2.0));
            frames = (eps.abs() + poly) / per_frame;
        }
        Real::max(frames, 0.0) + 1.0 / per_frame + delays
    };
    if frames >= usize::MAX as f64 {
        return Tail::Unbounded;
    }
    // `as` saturates, and the count is non-negative.
    let frames = <f64 as Real>::ceil(frames) as usize;
    if frames == 0 {
        Tail::None
    } else {
        Tail::Finite(Samples::new(frames))
    }
}
