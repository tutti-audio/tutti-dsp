use alloc::boxed::Box;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_delay_line::{DELAY_SLEW, DelayLine, InterpolationMode, MAX_CAPACITY};
use tutti_dsp_interpolation::Ramp;
use tutti_dsp_section::{OnePole, OnePoleState, ring};
use tutti_units::{
    Db, Hz, Latency, Metres, ReadPosition, Real, SampleRate, Samples, Seconds, Speed, Tail, Unit,
};

/// The frames a delay's two-tap linear read spreads an echo over, taken beyond the delay itself.
const SPREAD: usize = 2;

/// The distance, at least 1 mm, at which a [`Distance`] passes the input at full level.
///
/// # Examples
///
/// ```
/// use tutti_dsp_spatial::ReferenceDistance;
///
/// assert_eq!(ReferenceDistance::new(0.0005), None);
/// assert_eq!(ReferenceDistance::DEFAULT.get(), 1.0);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Unit)]
#[unit(range(
    what = "a finite distance of at least 1 mm, in metres",
    valid = |raw| raw.is_finite() && raw >= 0.001
))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct ReferenceDistance(f64);

impl ReferenceDistance {
    /// 1 m.
    pub const DEFAULT: Self = Self(1.0);

    /// The reference as a distance.
    #[must_use]
    pub fn metres(self) -> Metres {
        Metres::clamped(self.0)
    }
}

impl Default for ReferenceDistance {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// A [`Distance`] built to a value that cannot run.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum DistanceError {
    /// A slew that is not above zero, or not finite: a delay that may not move cannot follow a
    /// distance.
    #[error("the slew must be finite and above zero, not {0}")]
    Slew(f64),
    /// A farthest distance whose delay does not fit the longest line: the line holds `capacity`
    /// frames and `max_distance` is `frames` frames of delay at the speed and rate given.
    #[error(
        "a farthest distance of {frames} frames of delay is more than the {capacity} a line holds"
    )]
    TooLong {
        /// The frames a line would need: the delay at the farthest distance, and one more.
        frames: usize,
        /// The longest line, [`MAX_CAPACITY`].
        capacity: Samples,
    },
}

/// What a [`Distance`] is built for.
///
/// # Examples
///
/// ```
/// use tutti_dsp_spatial::DistanceDesign;
/// use tutti_units::{Hz, Metres};
///
/// let design = DistanceDesign {
///     air_cutoff: Some(Hz::new(16_000.0)),
///     ..DistanceDesign::new(Metres::new(100.0).unwrap())
/// };
/// assert_eq!(design.reference.get(), 1.0);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DistanceDesign {
    /// The farthest distance; it sizes the delay line, and a farther source is heard at this one.
    pub max_distance: Metres,
    /// The distance at which the level is 1. A nearer source is not louder than the reference.
    pub reference: ReferenceDistance,
    /// The speed of the wave: its delay is the distance over this.
    pub speed: Speed,
    /// The cutoff of the air's low-pass at the reference distance, which falls in proportion as the
    /// level does, or `None` for no air absorption.
    pub air_cutoff: Option<Hz>,
    /// The fewest frames a new distance takes to be reached. A distance sent once a block moves in
    /// a straight line when this is the block's length or more.
    pub glide: Samples,
    /// The fastest the delay may move, in frames of delay per frame: it bends the pitch by at most
    /// this factor of the rate (Doppler: a delay that grows by `s` frames a frame plays at
    /// `1 - s`). [`DELAY_SLEW`] by default, which allows 43 m/s of Doppler. A source whose path
    /// length changes at `u` metres a second needs `u / c` or more (a source at 150 m/s approaching
    /// needs about 0.78).
    pub slew: f64,
}

impl DistanceDesign {
    /// A distance of up to `max_distance`, a reference of 1 m, the speed of sound in air at 20
    /// degrees Celsius, no air cutoff, a glide of 64 frames and the slew [`DELAY_SLEW`].
    #[must_use]
    pub fn new(max_distance: Metres) -> Self {
        Self {
            max_distance,
            reference: ReferenceDistance::DEFAULT,
            speed: Speed::SOUND_IN_AIR_20C,
            air_cutoff: None,
            glide: Samples::new(64),
            slew: DELAY_SLEW,
        }
    }
}

/// The cutoff of the air at distance `r` metres for the cutoff `air_cutoff` at `reference` metres:
/// `fc_ref r_ref / max(r, r_ref)`, limited to Nyquist.
fn air_cutoff_at(air_cutoff: Option<Hz>, reference: f64, rate: SampleRate, r: f64) -> Option<Hz> {
    air_cutoff.map(|at_reference| {
        let near = r.max(reference);
        Hz::new((at_reference.get() * reference / near).min(rate.get() / 2.0))
    })
}

/// Simulates a sound source at a changing distance from the listener, per channel: the input
/// delayed by `r / c` (the distance over the speed of the wave), scaled by `r_ref / max(r, r_ref)`
/// (the inverse-distance law, 6 dB a doubling, limited to 1 inside the reference so a near source
/// is not boosted), and optionally low-passed by the air. Moving the distance produces the Doppler
/// effect.
///
/// **Absorption** is a one-pole low-pass (DC gain 1) whose cutoff at distance `r` is
/// `fc_ref r_ref / max(r, r_ref)`: the cutoff `fc_ref` at the reference, and falling with the
/// level. That law is this crate's design; it is not taken from a standard.
///
/// **Doppler is the delay's own motion** (Julius O. Smith, *Physical Audio Signal Processing*,
/// "Doppler Effect"). The distance is the length of the path of the sound that arrives now, and the
/// delay follows it, so a path that grows at `u` metres a second reads the input at `1 - u / c` of
/// its rate and a sine of `f` comes out at `f (1 - u / c)`. A source receding at `v` along the line
/// of sight has, at the listener, `u = v c / (c + v)` and plays at `f c / (c + v)`; one approaching
/// has `u = -v c / (c - v)` and plays at `f c / (c - v)`.
///
/// **Moving.** [`retarget`](Self::retarget) takes the distance a block ends at and reaches it in
/// [`glide`](DistanceDesign::glide) frames or, if the delay would move faster than the
/// [`slew`](DistanceDesign::slew), in as many as keep it at the slew. With a glide of the block's
/// length a distance sent every block is the straight lines between them, which is the constant
/// speed's Doppler, and any cut of the stream into blocks renders the same bits.
///
/// The delay is part of the effect and is not reported as latency: the latency is none.
///
/// If a NaN or an infinity enters a channel's delay line, the line and the air are cleared at the
/// end of that block, so the damage is limited to that block. Everything is allocated in
/// [`new`](Self::new); [`process`](Self::process) allocates nothing.
///
/// # Denormals
///
/// In `f32` the air's one-pole can stay in the subnormal range long after the input stops, which is
/// slow on many CPUs. Wrap the render in `flush_denormals::with_no_denormals`, as the filters of
/// `tutti-dsp-section` ask.
///
/// # Examples
///
/// A source 3.43 m away, which is 480 frames at 48 kHz, at `1 / 3.43` of the reference's level:
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_spatial::{Distance, DistanceDesign};
/// use tutti_units::{Metres, SampleRate};
///
/// let mut distance = Distance::<f64>::new(
///     ChannelCount::MONO,
///     SampleRate::HZ_48000,
///     &DistanceDesign::new(Metres::new(50.0).unwrap()),
/// )
/// .unwrap();
/// distance.retarget(Metres::new(3.43).unwrap());
/// distance.jump_to_target();
///
/// let mut input = [0.0f64; 600];
/// input[0] = 1.0;
/// let mut output = [0.0f64; 600];
/// let mut block = Block::new(
///     Planes::mono(&input),
///     PlanesMut::mono(&mut output),
/// )
/// .unwrap();
/// distance.process(&mut block).unwrap();
/// assert!((output[480] - 1.0 / 3.43).abs() < 1e-9);
/// ```
#[derive(Clone, Debug)]
pub struct Distance<F> {
    rate: SampleRate,
    speed: f64,
    reference: f64,
    air_cutoff: Option<Hz>,
    glide: Samples,
    slew: f64,
    max_distance: f64,
    lines: Box<[DelayLine<F>]>,
    air: Box<[OnePoleState<F>]>,
    /// The distance in metres.
    distance: Ramp<f64>,
}

impl<F: Float> Distance<F> {
    /// A silent source of `width` channels at the reference distance, at `sample_rate`. Allocates.
    ///
    /// # Errors
    ///
    /// [`DistanceError::Slew`] for a slew that is not finite and above zero, and
    /// [`DistanceError::TooLong`] for a farthest distance whose delay is longer than the longest
    /// delay line ([`MAX_CAPACITY`]: about 120 km of sound in air at 48 kHz).
    pub fn new(
        width: ChannelCount,
        sample_rate: SampleRate,
        design: &DistanceDesign,
    ) -> Result<Self, DistanceError> {
        if !(design.slew.is_finite() && design.slew > 0.0) {
            return Err(DistanceError::Slew(design.slew));
        }
        let speed = design.speed.get();
        let frames = (design.max_distance / design.speed)
            .to_samples_ceil(sample_rate)
            .get();
        let needed = frames.saturating_add(1);
        if needed > MAX_CAPACITY.get() {
            return Err(DistanceError::TooLong {
                frames: needed,
                capacity: MAX_CAPACITY,
            });
        }
        let line = DelayLine::new(Samples::new(needed));
        Ok(Self {
            rate: sample_rate,
            speed,
            reference: design.reference.get(),
            air_cutoff: design.air_cutoff,
            glide: design.glide,
            slew: design.slew,
            max_distance: design.max_distance.get(),
            lines: (0..width.count()).map(|_| line.clone()).collect(),
            air: (0..width.count()).map(|_| OnePoleState::ZERO).collect(),
            distance: Ramp::new(design.reference.get().min(design.max_distance.get())),
        })
    }

    /// The number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        ChannelCount::clamped(self.lines.len())
    }

    /// Sets the target to `distance`, limited to the design's farthest. The distance moves there in
    /// the design's glide or in the frames that keep the delay at its slew, whichever is longer; a
    /// target equal to the one already set leaves the ramp as it is. Allocates nothing.
    pub fn retarget(&mut self, distance: Metres) {
        let to = distance.get().min(self.max_distance);
        let frames = (to - self.distance.now()).abs() / self.speed * self.rate.get();
        // `as` saturates, so a distance that cannot be reached in a `usize` of frames is the longest.
        let by_slew = <f64 as Real>::ceil(frames / self.slew) as usize;
        self.distance
            .retarget_in(to, Samples::new(by_slew.max(self.glide.get())));
    }

    /// Moves the distance to its target at once, skipping the ramp.
    pub fn jump_to_target(&mut self) {
        self.distance.jump_to_target();
    }

    /// Moves the distance's ramp on by `frames` frames, as processing that many does, without
    /// touching the lines and the air, in constant time. For a source whose lines and air are
    /// silent, as after [`reset`](Self::reset), this is a run of `frames` frames of silent input,
    /// bit for bit: a caller that skips such a stretch calls it with the frames it skipped. A
    /// source that still rings is not moved on by this.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_spatial::{Distance, DistanceDesign};
    /// use tutti_units::{Metres, SampleRate, Samples};
    ///
    /// let mut distance = Distance::<f32>::new(
    ///     ChannelCount::MONO,
    ///     SampleRate::HZ_48000,
    ///     &DistanceDesign::new(Metres::new(100.0).unwrap()),
    /// )?;
    /// distance.retarget(Metres::new(10.0).unwrap());
    /// assert!(!distance.is_arrived());
    /// distance.advance(Samples::new(48_000));
    /// assert!(distance.is_arrived());
    /// # Ok::<(), tutti_dsp_spatial::DistanceError>(())
    /// ```
    pub fn advance(&mut self, frames: Samples) {
        self.distance.advance(frames);
    }

    /// Silences every line and the air. The distance keeps its target.
    pub fn reset(&mut self) {
        for (line, air) in self.lines.iter_mut().zip(&mut self.air) {
            line.reset();
            *air = OnePoleState::ZERO;
        }
    }

    /// The processing latency: none, the delay is the effect.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// Whether the distance has reached its target: no frame of the glide or of the slew's longer
    /// move is left. It is true for a source at rest, after
    /// [`jump_to_target`](Self::jump_to_target) and after a [`retarget`](Self::retarget) to the
    /// target already set; it turns false at a retarget that moves the distance and true once as
    /// many frames as that move takes have been processed. The output still rings after it by the
    /// [`tail`](Self::tail).
    #[must_use]
    pub fn is_arrived(&self) -> bool {
        !self.distance.is_moving()
    }

    /// How long the output rings after the input stops, until it is `floor` below the input's peak,
    /// for the distance it moves to or from, whichever is farther: the delay, the frames of a read
    /// and the air's ring-out at that distance. Without air the figure is the delay and the read,
    /// exact in frames whatever the floor.
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        let farther = self.distance.now().max(self.distance.target());
        self.tail_at(Metres::clamped(farther), floor)
    }

    /// The tail to `floor` of a source at `distance` (limited to the design's farthest), as
    /// [`tail`](Self::tail) answers for it.
    #[must_use]
    pub fn tail_at(&self, distance: Metres, floor: Db) -> Tail {
        let r = distance.get().min(self.max_distance);
        let delay = <f64 as Real>::ceil(r / self.speed * self.rate.get()) as usize;
        let air = self.cutoff(r).map_or(0, |cutoff| {
            let pole = OnePole::<f64>::from_cutoff(cutoff, self.rate);
            ring(pole.decay(), floor).to_samples_ceil().get()
        });
        Tail::Finite(Samples::new(
            delay.saturating_add(SPREAD).saturating_add(air),
        ))
    }

    /// The cutoff of the air at distance `r` metres, if there is absorption: `fc_ref r_ref / max(r,
    /// r_ref)`, clamped to Nyquist.
    fn cutoff(&self, r: f64) -> Option<Hz> {
        air_cutoff_at(self.air_cutoff, self.reference, self.rate, r)
    }

    /// Runs channel `c` of the block's input through its line into channel `c` of its output: frame
    /// `i` is read at the delay of the distance `r` the ramp has at that frame, times
    /// `r_ref / max(r, r_ref)`, through the air. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's input or output is not the source's width. Nothing is
    /// processed then, and the distance does not move.
    pub fn process(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        let width = self.width();
        block.check_channels(width, width)?;
        let ramp = self.distance.block(block.frames());
        let (air_cutoff, reference, rate, speed) =
            (self.air_cutoff, self.reference, self.rate, self.speed);
        let (input, mut output) = block.split();
        for (c, (line, air)) in self.lines.iter_mut().zip(&mut self.air).enumerate() {
            let (x, y) = (input.plane(c), output.plane_mut(c));
            for (i, (y, &x)) in y.iter_mut().zip(x).enumerate() {
                let r = ramp.value_at(i);
                line.push(x);
                let delay = ReadPosition::from_seconds(Seconds::new(r / speed), rate);
                let near = r.max(reference);
                let mut out =
                    line.read(delay, InterpolationMode::Linear) * F::from_design(reference / near);
                if let Some(cutoff) = air_cutoff_at(air_cutoff, reference, rate, r) {
                    out = OnePole::<F>::from_cutoff(cutoff, rate).step(air, out);
                }
                *y = out;
            }
            if !line.is_finite() {
                line.reset();
                *air = OnePoleState::ZERO;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
