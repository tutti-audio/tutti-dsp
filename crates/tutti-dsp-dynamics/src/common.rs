use core::ops::Range;

use tutti_buffers::{Float, Planes, PlanesMut};
use tutti_dsp_interpolation::Modulation;
use tutti_dsp_section::{ModulatedSvf, SvfCoefficients, SvfControls};
use tutti_units::{Db, SampleRate, Samples, Seconds, Tail};

// What the processors share: the chunk a pass over a block takes, the decibel conversions in
// the graph's float, and the scaling of a block by a gain a frame.

/// The frames a pass over a block takes at a time: the levels of a stretch become its gains in a
/// stack array.
pub(crate) const CHUNK: usize = 64;

/// The default length of a gain change: 5 ms. A processor ramps a changed makeup, range or bypass
/// over this long so the change does not click. A processor is built with the ramp in frames; this
/// is the figure to convert (`GAIN_RAMP.to_samples_ceil(rate)`).
///
/// ```
/// use tutti_dsp_dynamics::GAIN_RAMP;
/// use tutti_units::SampleRate;
///
/// assert_eq!(GAIN_RAMP.to_samples_ceil(SampleRate::HZ_48000).get(), 240);
/// ```
pub const GAIN_RAMP: Seconds = Seconds::new(0.005);

/// The widest knee, in dB, a curve runs: the knee term is at most `knee / 2`, and its square
/// stays finite in `f32` up to this.
pub const MAX_KNEE: Db = Db::new(400.0);

/// The farthest a curve's threshold lies from 0 dB, either way, in dB: the same 400 dB as
/// [`MAX_KNEE`] and [`MAX_MAKEUP`], so a level, a threshold and a knee together stay finite in
/// `f32`. A signal's level is at least [`Db::FLOOR`], so a threshold past this either way acts at
/// no level the processor measures.
pub const MAX_THRESHOLD: Db = Db::new(400.0);

/// The most makeup, in dB either way, a processor applies: 10^(400/20) is 1e20, so the gain of a
/// makeup and a gain change stays finite whatever either is.
pub const MAX_MAKEUP: Db = Db::new(400.0);

/// The frames a runner has rendered and skipped since it was built, in which the stride of its
/// driven filter designs is counted: [`ModulatedSvf::STRIDE`], at the same anchors whatever the
/// stream is cut into.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Stride(u64);

impl Stride {
    const FRAMES: u64 = ModulatedSvf::<f64>::STRIDE.get() as u64;

    /// Whether frame `i` from here reads the offsets of the frames up to the next anchor.
    #[inline]
    pub(crate) fn is_anchor(self, i: usize) -> bool {
        self.0.wrapping_add(i as u64).is_multiple_of(Self::FRAMES)
    }

    /// Moves on by `frames`, and says whether that leaves the stride in progress, so that a design
    /// made for it is of no more use.
    #[inline]
    pub(crate) fn advance(&mut self, frames: Samples) -> bool {
        let frames = frames.get() as u64;
        let left = frames >= Self::FRAMES - self.0 % Self::FRAMES;
        self.0 = self.0.wrapping_add(frames);
        left
    }
}

/// The last state-variable design of a driven filter and the controls it was made from, so that
/// controls that repeat from stride to stride cost a compare.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LastDesign<F>(Option<(SvfControls, SvfCoefficients<F>)>);

impl<F: Float> LastDesign<F> {
    pub(crate) const NONE: Self = Self(None);

    /// The design of `controls`, the clamped one of [`SvfControls::design`].
    #[inline]
    pub(crate) fn coefficients(
        &mut self,
        controls: SvfControls,
        rate: SampleRate,
    ) -> SvfCoefficients<F> {
        match self.0 {
            Some((from, coefficients)) if from == controls => coefficients,
            _ => {
                let coefficients = SvfCoefficients::from(controls.design::<F>(rate));
                self.0 = Some((controls, coefficients));
                coefficients
            }
        }
    }
}

/// The tail of a ramp of `steps` frames: it reaches its target in that many frames.
pub(crate) fn ramp_tail(steps: Samples) -> Tail {
    if steps == Samples::ZERO {
        Tail::None
    } else {
        Tail::Finite(steps)
    }
}

/// `value` limited to `min..=max`, and 0 dB for a NaN.
pub(crate) fn clamp_db(value: Db, min: Db, max: Db) -> Db {
    if value.get().is_nan() {
        Db::UNITY
    } else {
        Db::new(value.get().clamp(min.get(), max.get()))
    }
}

/// The most an upward curve lifts, and the deepest a [`Gate`](crate::Gate) closes, in dB:
/// 10^(400/20) is 1e20, so the lift and a makeup stay finite together and a closed gain of
/// 10^(-400/20) is silence to every float.
pub const MAX_RANGE: Db = Db::new(400.0);

/// `base` moved by the offset of frame `i` of `signal` and clamped into `min..=max`, or `None` where
/// the offset moves nothing: a frame that moves nothing reads the base as it is, so the frames of a
/// signal of zeros have the bits of a call that reads no signal.
#[inline]
pub(crate) fn moved<F: Float>(
    signal: &Modulation<'_, F>,
    base: f64,
    i: usize,
    min: f64,
    max: f64,
) -> Option<f64> {
    let to = signal.apply(base, i);
    (to != base).then(|| to.clamp(min, max))
}

/// The decibels of an amplitude `level` in `F`, floored at [`Db::FLOOR`]: a level of zero or below
/// is the floor, so a level can be compared and clamped without an infinity.
#[inline]
pub(crate) fn level_db<F: Float>(level: F) -> F {
    if level <= F::ZERO {
        F::from_unit(Db::FLOOR)
    } else {
        F::lit(20.0) * level.log10()
    }
}

/// A level far under [`Db::FLOOR`], in dB: what a ringing key or a falling mean square can read
/// before it is exactly 0, which [`level_db`] does not floor.
pub(crate) const UNDER_FLOOR: f64 = -1000.0;

/// The amplitude ratio of `db` decibels in `F`, `10^(db / 20)`.
#[inline]
pub(crate) fn db_gain<F: Float>(db: F) -> F {
    F::lit(10.0).powf(db / F::lit(20.0))
}

/// As [`db_gain`], limited to the largest finite `F`, so that a silent input times it is 0 and
/// never `0 * inf`. A NaN stays one.
#[inline]
pub(crate) fn finite_db_gain<F: Float>(db: F) -> F {
    let gain = db_gain(db);
    if gain > F::MAX { F::MAX } else { gain }
}

/// `frames` of every channel of `input` scaled by `gains`, one gain a frame, into `output`.
#[inline]
pub(crate) fn scale_by_gains<F: Float>(
    input: &Planes<'_, F>,
    output: &mut PlanesMut<'_, F>,
    frames: Range<usize>,
    gains: &[F],
) {
    for c in 0..input.channels().count() {
        let xs = &input.plane(c)[frames.clone()];
        let ys = &mut output.plane_mut(c)[frames.clone()];
        for ((y, &x), &g) in ys.iter_mut().zip(xs).zip(gains) {
            *y = x * g;
        }
    }
}

/// A pass over `frames` frames in chunks of at most [`CHUNK`]: `pass(range, gains)` for each
/// chunk's frames, with the stack array of that many gains to fill.
#[inline]
pub(crate) fn for_chunks<F: Float>(frames: usize, mut pass: impl FnMut(Range<usize>, &mut [F])) {
    let mut gains = [F::ZERO; CHUNK];
    let mut start = 0;
    while start < frames {
        let n = (frames - start).min(CHUNK);
        pass(start..start + n, &mut gains[..n]);
        start += n;
    }
}
