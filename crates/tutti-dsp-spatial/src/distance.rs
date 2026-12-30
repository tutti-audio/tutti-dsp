use alloc::boxed::Box;
use tutti_dsp_processor::StatefulProcessor;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_delay_line::{DELAY_SLEW, DelayLine, InterpolationMode, MAX_CAPACITY};
use tutti_dsp_interpolation::Ramp;
use tutti_dsp_section::{OnePole, OnePoleState, ring};
use tutti_units::{
    Db, Hz, Latency, Metres, ReadPosition, Real, SampleRate, Samples, Seconds, Speed, Tail, Unit,
};

/// The frames a delay's two-tap linear read spreads an echo over, taken beyond the delay itself.
const SPREAD: usize = 2;

/// The distance at which a [`Distance`] plays a source at its own level, at least 1 mm.
///
/// # Examples
///
/// ```
/// use tutti_dsp_spatial::ReferenceDistance;
///
/// assert_eq!(ReferenceDistance::DEFAULT.get(), 1.0);
/// assert_eq!(ReferenceDistance::DEFAULT.metres().get(), 1.0);
/// assert_eq!(ReferenceDistance::new(0.0005), None); // under 1 mm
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

    /// Returns the reference as a distance.
    ///
    /// See [`ReferenceDistance`] for an example.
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

/// The error for building a [`Distance`].
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum DistanceError {
    /// The slew is not finite and above zero. A delay that may not move cannot follow a distance.
    #[error("the slew must be finite and above zero, not {0}")]
    Slew(f64),
    /// The farthest distance needs more delay than the longest delay line holds.
    #[error(
        "a farthest distance of {frames} frames of delay is more than the {capacity} a line holds"
    )]
    TooLong {
        /// The frames a line would need: the delay at the farthest distance, plus one.
        frames: usize,
        /// The longest line, [`MAX_CAPACITY`].
        capacity: Samples,
    },
}

/// The settings a [`Distance`] is built with.
///
/// Start from [`new`](Self::new) and change the fields you need.
///
/// # Examples
///
/// Sound up to 100 m away, dulled by the air:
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
    /// The farthest distance. It sizes the delay line, and a farther source is heard from here.
    pub max_distance: Metres,
    /// The distance at which the level is 1. A nearer source is not made louder.
    pub reference: ReferenceDistance,
    /// The speed of the sound: the delay is the distance divided by it.
    pub speed: Speed,
    /// The *cutoff* of the air's low-pass filter (the frequency above which it dulls) at the
    /// reference distance, or `None` for no air absorption.
    ///
    /// The cutoff falls in proportion as the level does.
    pub air_cutoff: Option<Hz>,
    /// The fewest frames a new distance takes to be reached.
    ///
    /// Set it to your block length or more, and a distance sent once a block moves in a straight
    /// line.
    pub glide: Samples,
    /// The fastest the delay may change, in frames of delay per frame.
    ///
    /// This limits how much the pitch can bend: a delay that grows by `s` frames a frame plays at
    /// `1 - s` of the speed. The default, [`DELAY_SLEW`], allows a source moving at about 43 m/s. A
    /// source whose path changes at `u` metres a second needs `u / c` or more, where `c` is the
    /// speed of sound: at 150 m/s approaching, about 0.78.
    pub slew: f64,
}

impl DistanceDesign {
    /// Creates settings for a source up to `max_distance` away.
    ///
    /// The reference is 1 m, the speed that of sound in air at 20 °C, there is no air absorption,
    /// the glide is 64 frames and the slew is [`DELAY_SLEW`]. See [`DistanceDesign`] for an
    /// example.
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

/// Makes a sound come from a distance: later, quieter, duller and, when it moves, at another pitch.
///
/// The delay is the distance divided by the speed of sound. The level falls by 6 dB each time the
/// distance doubles past the reference. The air can dull the high frequencies. A source that moves
/// changes pitch, which is the *Doppler effect* you hear as a siren passes.
///
/// This is per channel: each channel of the source is delayed and scaled alike.
///
/// # Examples
///
/// A click from 3.43 m away arrives 10 ms later (480 frames at 48 kHz), 3.43 times quieter:
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_spatial::{Distance, DistanceDesign};
/// use tutti_units::{Db, Metres, SampleRate, Tail};
///
/// let far = Metres::new(3.43).unwrap();
/// let mut distance = Distance::<f64>::new(
///     ChannelCount::MONO,
///     SampleRate::HZ_48000,
///     &DistanceDesign::new(Metres::new(50.0).unwrap()),
/// )?;
/// distance.retarget(far);
/// distance.jump_to_target(); // start there, instead of gliding
///
/// let mut input = [0.0f64; 600];
/// input[0] = 1.0;
/// let mut output = [0.0f64; 600];
/// let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
/// distance.process(&mut block).unwrap();
/// assert!((output[480] - 1.0 / 3.43).abs() < 1e-9);
///
/// // The tail is how long it still sounds after the input stops: the delay and 2 frames of reading.
/// let floor = Db::new(-60.0);
/// assert_eq!(distance.tail(floor), Tail::Finite(tutti_units::Samples::new(482)));
/// assert_eq!(distance.tail_at(far, floor), distance.tail(floor));
/// # Ok::<(), tutti_dsp_spatial::DistanceError>(())
/// ```
///
/// # Moving the source
///
/// [`retarget`](Self::retarget) sets the distance a block ends at. It is reached over the design's
/// [`glide`](DistanceDesign::glide), or longer if the delay would move faster than the
/// [`slew`](DistanceDesign::slew). With a glide of one block and a distance sent every block, the
/// source moves in straight lines, and cutting the stream differently gives the same output.
///
/// The delay is the effect itself, so the reported latency is none.
///
/// # Doppler
///
/// The delay follows the length of the path the sound takes. A path that grows at `u` metres a
/// second reads the input at `1 - u / c` of its speed, so a tone of `f` Hz comes out at
/// `f (1 - u / c)`.
///
/// A source moving away at `v` metres a second plays at `f c / (c + v)`, and one approaching at
/// `f c / (c - v)`.
///
/// # Bad input
///
/// If a NaN or an infinity enters a delay line, that line and its air filter are cleared at the end
/// of the block.
///
/// # Memory and tiny numbers
///
/// All memory is allocated in [`new`](Self::new); [`process`](Self::process) allocates nothing. In
/// `f32` the air filter can stay at *subnormal* values (very close to zero, and slow on many CPUs)
/// long after the input stops. Run it under `flush_denormals::with_no_denormals`.
///
/// # Background
///
/// Julius O. Smith, *Physical Audio Signal Processing*, "Doppler Effect". The air absorption is a
/// one-pole low-pass whose cutoff at distance `r` is `fc_ref r_ref / max(r, r_ref)`. That law is
/// this crate's design, not a standard's.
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
    /// Creates a silent source of `width` channels, at the reference distance. This allocates.
    ///
    /// See [`Distance`] for an example.
    ///
    /// # Errors
    ///
    /// Returns [`DistanceError::Slew`] if the slew is not finite and above zero, and
    /// [`DistanceError::TooLong`] if the farthest distance needs more delay than the longest line,
    /// [`MAX_CAPACITY`] (about 120 km of sound in air at 48 kHz).
    ///
    /// # Examples
    ///
    /// A delay that may not move cannot follow a distance:
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_spatial::{Distance, DistanceDesign, DistanceError};
    /// use tutti_units::{Metres, SampleRate};
    ///
    /// let design = DistanceDesign { slew: 0.0, ..DistanceDesign::new(Metres::new(10.0).unwrap()) };
    /// let error = Distance::<f32>::new(ChannelCount::MONO, SampleRate::HZ_48000, &design).unwrap_err();
    /// assert_eq!(error, DistanceError::Slew(0.0));
    /// ```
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

    /// Returns the number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        ChannelCount::clamped(self.lines.len())
    }

    /// Sets the distance to move to, no farther than the design's farthest.
    ///
    /// It moves there over the design's glide or, if longer, as many frames as keep the delay
    /// within its slew. Setting the target already set changes nothing. This does not allocate. See
    /// [`Distance`] for an example.
    pub fn retarget(&mut self, distance: Metres) {
        let to = distance.get().min(self.max_distance);
        let frames = (to - self.distance.now()).abs() / self.speed * self.rate.get();
        // `as` saturates, so a distance that cannot be reached in a `usize` of frames is the longest.
        let by_slew = <f64 as Real>::ceil(frames / self.slew) as usize;
        self.distance
            .retarget_in(to, Samples::new(by_slew.max(self.glide.get())));
    }

    /// Moves to the target distance at once.
    pub fn jump_to_target(&mut self) {
        self.distance.jump_to_target();
    }

    /// Moves the glide on by `frames` frames without processing audio, and silences the lines, in
    /// constant time.
    ///
    /// Use it to skip silence: for a source whose lines are silent, as after
    /// [`reset`](Self::reset), it is the same as processing that much silence. What was still on
    /// its way is lost, and nothing from before sounds again, wherever the source moves.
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
    /// distance.advance(Samples::new(48_000)); // a second
    /// assert!(distance.is_arrived());
    /// distance.reset();
    /// # Ok::<(), tutti_dsp_spatial::DistanceError>(())
    /// ```
    pub fn advance(&mut self, frames: Samples) {
        self.distance.advance(frames);
        if frames == Samples::ZERO {
            return;
        }
        // Nothing old is read should the source move off.
        for (line, air) in self.lines.iter_mut().zip(&mut self.air) {
            line.forget();
            *air = OnePoleState::ZERO;
        }
    }

    /// Silences the delay lines and air filters, and ends the glide at the target distance.
    pub fn reset(&mut self) {
        for (line, air) in self.lines.iter_mut().zip(&mut self.air) {
            line.reset();
            *air = OnePoleState::ZERO;
        }
        self.jump_to_target();
    }

    /// Returns the processing delay, which is none: the delay is the effect.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// Returns `true` if the distance has reached its target.
    ///
    /// It becomes `false` when a [`retarget`](Self::retarget) moves the distance, and `true` once
    /// the frames that move takes have been processed. The sound still rings after that, for the
    /// [`tail`](Self::tail). See [`advance`](Self::advance) for an example.
    #[must_use]
    pub fn is_arrived(&self) -> bool {
        !self.distance.is_moving()
    }

    /// Returns how long the output keeps sounding after the input stops, until it is `floor` below
    /// the input's peak.
    ///
    /// It takes the farther of the distance now and the target. It counts the delay, the 2 frames
    /// of reading between samples and the air filter's ring-out. Without air absorption the figure
    /// is exact, whatever the floor. See [`Distance`] for an example.
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        let farther = self.distance.now().max(self.distance.target());
        self.tail_at(Metres::clamped(farther), floor)
    }

    /// Returns the [`tail`](Self::tail) of a source at `distance`, no farther than the design's
    /// farthest.
    ///
    /// See [`Distance`] for an example.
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

    /// Delays, scales and dulls each channel of the input of `block` into its output.
    ///
    /// Each frame uses the distance the glide has at that frame. This does not allocate. See
    /// [`Distance`] for an example.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch`] if the input or output of the block is not the source's width.
    /// Nothing is processed then, and the distance does not move.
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

impl<F: Float> StatefulProcessor for Distance<F> {
    fn latency(&self) -> Latency {
        Self::latency(self)
    }

    fn tail(&self, floor: Db) -> Tail {
        Self::tail(self, floor)
    }

    fn is_ramping(&self) -> bool {
        self.distance.is_moving()
    }

    fn jump_to_target(&mut self) {
        Self::jump_to_target(self);
    }

    fn is_at_rest(&self) -> bool {
        self.lines.iter().all(DelayLine::is_at_rest)
            && self.air.iter().all(|&air| air == OnePoleState::ZERO)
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
