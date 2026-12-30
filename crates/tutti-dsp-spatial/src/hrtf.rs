use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use tutti_dsp_processor::StatefulProcessor;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float, Planes, PlanesMut, Sample};
use tutti_dsp_fir::{Convolver, FftFloat, PartitionedResponse, PartitionedResponseError};
use tutti_dsp_interpolation::{Ramp, WindowedSinc, lerp};
use tutti_dsp_window::CosineWindow;
use tutti_units::{Db, Direction, Latency, Real, SampleRate, Samples, Tail};

use crate::direction_set::{DirectionSet, DirectionSetError};

/// The frames a block is cut into: the size of the scratch, fixed.
const CHUNK: usize = 64;

/// Runs `x` through `convolver`, which is on `response`, into `y`, one channel of as many frames.
fn run<F: Float + FftFloat>(
    convolver: &mut Convolver<F>,
    response: &PartitionedResponse<F>,
    x: &[F],
    y: &mut [F],
) {
    let block = Block::new(Planes::mono(x), PlanesMut::mono(y));
    debug_assert!(block.is_ok(), "equal frames on one channel");
    if let Ok(mut block) = block {
        let done = convolver.process(response, &mut block);
        debug_assert!(done.is_ok(), "a mono convolver takes a mono block");
    }
}

/// The zero crossings of the sinc each side of its centre that bring a response to another rate.
const CROSSINGS: f64 = 16.0;

/// What each ear heard from a sound at one direction: the input to an [`HrtfSet`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HrtfMeasurement<'a, S: Sample> {
    /// Where the source was, from the listener.
    pub direction: Direction,
    /// The left ear's recording of a click.
    pub left: &'a [S],
    /// The right ear's recording of the same click.
    pub right: &'a [S],
}

/// The error for building an [`HrtfSet`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[non_exhaustive]
pub enum HrtfError {
    /// The measured directions cannot be panned between.
    #[error("the measured directions cannot be panned between: {0}")]
    Directions(#[from] DirectionSetError),
    /// A response is not as long as the first.
    #[error(
        "measurement {measurement} has a response of {found} frames, but the first has {expected}"
    )]
    Length {
        /// The position of the measurement in the list.
        measurement: usize,
        /// The length of the first response.
        expected: usize,
        /// The length found.
        found: usize,
    },
    /// The responses have no frames.
    #[error("the responses have no frames")]
    Empty,
    /// A response holds a NaN or an infinity.
    #[error("measurement {measurement} holds a sample that is not finite")]
    NotFinite {
        /// The position of the measurement in the list.
        measurement: usize,
    },
    /// A response could not be prepared for convolution.
    #[error("the responses cannot be convolved: {0}")]
    Convolver(#[from] PartitionedResponseError),
}

/// The error for running a renderer at another sample rate than its set.
///
/// The renderer does not resample. [`HrtfSet::new`] takes the rate to play at.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[error("the set was built for {set:?} and the renderer runs at {renderer:?}")]
pub struct HrtfRateMismatch {
    /// The set's rate.
    pub set: SampleRate,
    /// The renderer's rate.
    pub renderer: SampleRate,
}

/// A response `impulse_response` measured at `from` read at `to`: the band-limited interpolation
/// `y(t) = Σ x[m] w(t - m)` at the output frames' positions (Julius O. Smith, *Physical Audio
/// Signal Processing*, "Windowed Sinc Interpolation"), with the kernel's cutoff at the lower
/// Nyquist so a response brought to a lower rate is band-limited first. The length scales with the
/// rates, rounded up.
pub(crate) fn resample(impulse_response: &[f64], from: SampleRate, to: SampleRate) -> Vec<f64> {
    if from == to {
        return impulse_response.to_vec();
    }
    let ratio = to.get() / from.get();
    let Some(kernel) = WindowedSinc::new(ratio.min(1.0), CROSSINGS, CosineWindow::BLACKMAN) else {
        return impulse_response.to_vec();
    };
    let reach = kernel.half_width();
    let frames = <f64 as Real>::ceil(impulse_response.len() as f64 * ratio) as usize;
    (0..frames)
        .map(|j| {
            let t = j as f64 / ratio;
            let first = <f64 as Real>::ceil(t - reach).max(0.0) as usize;
            let last = (<f64 as Real>::floor(t + reach) as usize)
                .min(impulse_response.len().saturating_sub(1));
            // The kernel is normalised for a cutoff at or under 1 in input samples, and a lower rate
            // has narrowed it by `ratio`: the sum is the interpolation at the input's rate.
            (first..=last)
                .map(|m| impulse_response[m] * kernel.weight(t - m as f64))
                .sum::<f64>()
        })
        .collect()
}

/// Recordings of how each ear hears a sound from many directions, ready to render with.
///
/// A *head-related impulse response* (HRIR) is what an ear hears when a click plays at some
/// direction: the head and ears shape it. Its Fourier transform is the *head-related transfer
/// function* (HRTF). Filtering a sound with the pair for a direction makes headphones sound as if
/// it came from there.
///
/// A set holds the pair for each measured direction. It is built once and shared, through an `Arc`,
/// by any number of [`HrtfBinaural`] renderers, which show how to build one.
///
/// # Between measurements
///
/// A source between measured directions is rendered through a blend of the responses at the corners
/// of the pair or triplet it lies in (see [`DirectionSet`]). The weights sum to 1. *Convolution*
/// (filtering by a response) is linear, so blending the responses is the same as blending the
/// filtered sounds: `x * (Σ w_k h_k) = Σ w_k (x * h_k)`.
///
/// # Memory
///
/// Everything is allocated when the set is built. A set holds up to [`DirectionSet::MAX`]
/// measurements. More measurements take more memory and more time to find a base, but no more to
/// filter a block.
#[derive(Clone, Debug)]
pub struct HrtfSet<F: Float + FftFloat> {
    directions: DirectionSet,
    /// The left and right spectra of each measurement.
    ears: Box<[[Arc<PartitionedResponse<F>>; 2]]>,
    len: usize,
    /// The frames of silence after which no convolver has anything of its input left.
    history: usize,
    rate: SampleRate,
}

impl<F: Float + FftFloat> HrtfSet<F> {
    /// Creates a set from `measurements` recorded at the rate `measured`, to be played at `rate`.
    ///
    /// If the rates differ, the responses are resampled. Each is cut into *partitions* of
    /// `partition` frames for convolution. The first `partition` taps (samples of the response) run
    /// directly, so there is no delay. A smaller partition costs more transforms per frame and a
    /// larger one more direct multiply-adds; HRIRs are a few hundred frames long, and 64 is a fair
    /// choice.
    ///
    /// This allocates. See [`HrtfBinaural`] for an example.
    ///
    /// # Errors
    ///
    /// Returns [`HrtfError`] if the directions cannot be panned between, a response is empty, not
    /// as long as the first or not finite, or the partition is not one the convolver takes.
    pub fn new<S: Sample>(
        measurements: &[HrtfMeasurement<'_, S>],
        measured: SampleRate,
        rate: SampleRate,
        partition: Samples,
    ) -> Result<Self, HrtfError> {
        let directions: Vec<Direction> = measurements.iter().map(|m| m.direction).collect();
        let layout = DirectionSet::new(&directions)?;
        let expected = measurements[0].left.len();
        if expected == 0 {
            return Err(HrtfError::Empty);
        }
        let mut ears = Vec::with_capacity(measurements.len());
        let mut len = 0;
        for (measurement, m) in measurements.iter().enumerate() {
            let mut pair = Vec::with_capacity(2);
            for impulse_response in [m.left, m.right] {
                if impulse_response.len() != expected {
                    return Err(HrtfError::Length {
                        measurement,
                        expected,
                        found: impulse_response.len(),
                    });
                }
                let samples: Vec<f64> = impulse_response.iter().map(|s| s.to_f64()).collect();
                if samples.iter().any(|s| !s.is_finite()) {
                    return Err(HrtfError::NotFinite { measurement });
                }
                let samples = resample(&samples, measured, rate);
                len = samples.len();
                pair.push(Arc::new(PartitionedResponse::zero_latency(
                    &Planes::mono(&samples),
                    rate,
                    partition,
                )?));
            }
            let right = pair.pop();
            let left = pair.pop();
            if let (Some(left), Some(right)) = (left, right) {
                ears.push([left, right]);
            }
        }
        Ok(Self {
            directions: layout,
            ears: ears.into_boxed_slice(),
            len,
            history: len + 2 * partition.get(),
            rate,
        })
    }

    /// Returns the number of measured directions.
    #[must_use]
    pub fn len(&self) -> usize {
        self.ears.len()
    }

    /// Returns `false`: a set has at least one measurement.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ears.is_empty()
    }

    /// Returns the sample rate the responses are played at, which a renderer of this set runs at.
    #[must_use]
    pub fn sample_rate(&self) -> SampleRate {
        self.rate
    }

    /// Returns the length of a response in frames, at the rate it is played at.
    #[must_use]
    pub fn response_len(&self) -> Samples {
        Samples::new(self.len)
    }

    /// Returns the measured directions.
    #[must_use]
    pub fn directions(&self) -> &DirectionSet {
        &self.directions
    }
}

/// The voices of a renderer. A blend is the vertices of one base, at most three; a move made while
/// a glide is under way leaves the three the weights glide from, the three they glide to and the
/// three of the new base: nine measurements with weight, the most one move after a finished glide
/// and one more made inside it have.
const POOL: usize = 9;

/// A pair of convolvers, one for each ear, loaded with the responses of one measurement. Every
/// voice hears the whole input, so it is always up to date, and is pointed at another measurement's
/// responses (`Convolver::fade_to`, over no frames) when it has no weight and another measurement
/// needs one.
#[derive(Clone, Debug)]
struct Voice<F: Float + FftFloat> {
    ears: [Convolver<F>; 2],
    /// The measurement whose responses the convolvers hold.
    measurement: usize,
}

/// Places a mono sound around a listener wearing headphones.
///
/// *Binaural* means made for two ears. The renderer filters the sound with what each ear would hear
/// from the chosen direction, taken from an [`HrtfSet`]. Its input is mono and its output stereo.
///
/// # Examples
///
/// Two made-up measurements, each ear a single gain. A source at the first one's direction is heard
/// through its responses, and the second takes over once the source has moved:
///
/// ```
/// use std::sync::Arc;
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_spatial::{HrtfBinaural, HrtfMeasurement, HrtfSet};
/// use tutti_units::{Azimuth, Direction, Elevation, SampleRate, Samples};
///
/// let at = |azimuth| Direction::new(Azimuth::new(azimuth), Elevation::default());
/// let loud = [1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
/// let quiet = [0.5f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
/// let measurements = [
///     HrtfMeasurement { direction: at(30.0), left: &loud, right: &quiet },
///     HrtfMeasurement { direction: at(-30.0), left: &quiet, right: &loud },
/// ];
/// let rate = SampleRate::HZ_48000;
/// let set = Arc::new(HrtfSet::<f32>::new(&measurements, rate, rate, Samples::new(8)).unwrap());
/// // Moves glide over 16 frames.
/// let mut renderer = HrtfBinaural::new(set, rate, at(30.0), Samples::new(16)).unwrap();
///
/// let mut input = [0.0f32; 16];
/// input[0] = 1.0; // one click
/// let mut output = [0.0f32; 2 * 16];
/// let mut block = Block::new(
///     Planes::mono(&input),
///     PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
/// )
/// .unwrap();
/// renderer.process(&mut block).unwrap();
/// assert!((output[0] - 1.0).abs() < 1e-5); // left ear
/// assert!((output[16] - 0.5).abs() < 1e-5); // right ear
///
/// // Move to the other side, let the glide pass in silence, and click again.
/// renderer.retarget(at(-30.0));
/// renderer.advance(Samples::new(16));
/// let mut block = Block::new(
///     Planes::mono(&input),
///     PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
/// )
/// .unwrap();
/// renderer.process(&mut block).unwrap();
/// assert!((output[0] - 0.5).abs() < 1e-5);
/// assert!((output[16] - 1.0).abs() < 1e-5);
/// ```
///
/// # Moving the source
///
/// [`retarget`](Self::retarget) finds the measurements around the new direction, and the output
/// moves to them over the `steps` the renderer was built with, with no jump. A measurement that
/// joins the blend sounds exactly from that call on, with no replay of the input.
///
/// The renderer mixes at most nine measurements at once, however large the set. Moves made faster
/// than the glide pile up measurements that are still fading out. When nine are in use, the weakest
/// fading one is dropped at once, which can be heard as a step.
///
/// The output is the exact convolution of the input with the blended responses, `y = Σ_k w_k (x *
/// h_k)` for each ear. It has no delay and rings for the response's length. Cutting the stream into
/// blocks differently gives the same output.
///
/// # Bad input
///
/// A NaN or an infinity in the input passes through, and is gone `response length + 2 * partition`
/// frames after the last one.
///
/// # Memory
///
/// Everything is allocated in [`new`](Self::new).
#[derive(Clone, Debug)]
pub struct HrtfBinaural<F: Float + FftFloat> {
    set: Arc<HrtfSet<F>>,
    voices: Box<[Voice<F>]>,
    /// The weight of each measurement at the start of the glide, at its end, and the next target.
    from: Box<[f64]>,
    target: Box<[f64]>,
    next: Box<[f64]>,
    blend: Ramp<f64>,
    steps: Samples,
    /// The frames of silent input in a row.
    silent: usize,
}

impl<F: Float + FftFloat> HrtfBinaural<F> {
    /// Creates a silent renderer of `set` running at `rate`, placed at `direction`.
    ///
    /// A change of direction glides over `steps` frames. A `direction` that no measurements
    /// surround is placed as [`retarget`](Self::retarget) places it. This allocates. See
    /// [`HrtfBinaural`] for an example.
    ///
    /// # Errors
    ///
    /// Returns [`HrtfRateMismatch`] if `rate` is not [`set.sample_rate()`](HrtfSet::sample_rate).
    /// Playing the responses at another rate would move the ears' cues in pitch and time.
    ///
    /// # Panics
    ///
    /// It does not panic: the responses of a set are always at the set's rate, which the convolvers
    /// check.
    pub fn new(
        set: Arc<HrtfSet<F>>,
        rate: SampleRate,
        direction: Direction,
        steps: Samples,
    ) -> Result<Self, HrtfRateMismatch> {
        if rate != set.rate {
            return Err(HrtfRateMismatch {
                set: set.rate,
                renderer: rate,
            });
        }
        let count = set.ears.len();
        let mut renderer = Self {
            voices: set
                .ears
                .iter()
                .take(POOL)
                .enumerate()
                .map(|(measurement, [left, right])| Voice {
                    ears: [left, right].map(|response| {
                        Convolver::new(ChannelCount::MONO, set.rate, response)
                            .expect("the responses of a set are at its rate")
                    }),
                    measurement,
                })
                .collect(),
            from: vec![0.0; count].into_boxed_slice(),
            target: vec![0.0; count].into_boxed_slice(),
            next: vec![0.0; count].into_boxed_slice(),
            blend: Ramp::new(1.0).with_steps(steps),
            steps,
            silent: set.history,
            set,
        };
        renderer.weigh(direction);
        renderer.target.copy_from_slice(&renderer.next);
        renderer.from.copy_from_slice(&renderer.next);
        renderer.assign_voices();
        Ok(renderer)
    }

    /// Gives every measurement that has weight in `to` a voice: one that holds its responses, or a
    /// voice with no weight, pointed at them. When every voice has weight (moves made faster than
    /// the glide pile up fading vertices), the fading vertex with the least weight loses it, at
    /// once, and its voice is taken.
    fn assign_voices(&mut self) {
        for measurement in 0..self.target.len() {
            if self.target[measurement] == 0.0
                || self.voices.iter().any(|v| v.measurement == measurement)
            {
                continue;
            }
            let (from, to) = (&self.from, &self.target);
            let weight = |v: &Voice<F>| (from[v.measurement], to[v.measurement]);
            let free = self.voices.iter().position(|v| weight(v) == (0.0, 0.0));
            let taken = free.or_else(|| {
                self.voices
                    .iter()
                    .enumerate()
                    .filter(|(_, v)| weight(v).1 == 0.0)
                    .min_by(|(_, a), (_, b)| weight(a).0.total_cmp(&weight(b).0))
                    .map(|(at, _)| at)
            });
            // Three measurements at most have weight in `to`, and there are more voices than that.
            debug_assert!(taken.is_some(), "a voice holds no weight in the target");
            if let Some(at) = taken {
                let voice = &mut self.voices[at];
                self.from[voice.measurement] = 0.0;
                let [left, right] = &self.set.ears[measurement];
                for (ear, response) in voice.ears.iter_mut().zip([left, right]) {
                    let taken = ear.fade_to(response, Samples::ZERO);
                    debug_assert!(taken.is_ok(), "the responses of a set have one shape");
                }
                voice.measurement = measurement;
            }
        }
    }

    /// The weights of the measurements at `direction`, into `next`: the coordinates in the base,
    /// scaled to sum to 1.
    fn weigh(&mut self, direction: Direction) {
        let solution = self.set.directions.solve(direction);
        let weights = &solution.weights[..solution.arity];
        let sum: f64 = weights.iter().sum();
        self.next.fill(0.0);
        for (&vertex, &w) in solution.vertices.iter().zip(weights) {
            self.next[vertex] = w / sum;
        }
    }

    /// Sets the direction to move to.
    ///
    /// A direction that a pair or triplet of the set contains is a blend of its measurements. One
    /// that none contains (above a set with nothing overhead) is the nearest measurement by angle,
    /// the first in the list of two equally near. A NaN or infinite azimuth is the front.
    ///
    /// Setting the direction already set changes nothing. This does not allocate. See
    /// [`HrtfBinaural`] for an example.
    pub fn retarget(&mut self, direction: Direction) {
        self.weigh(direction);
        if self.next == self.target {
            return;
        }
        let t = self.blend.now();
        for (from, &to) in self.from.iter_mut().zip(&self.target) {
            *from = lerp(*from, to, t);
        }
        self.target.copy_from_slice(&self.next);
        self.blend = Ramp::new(0.0).with_steps(self.steps);
        self.blend.retarget(1.0);
        self.assign_voices();
    }

    /// Moves to the target direction at once, skipping the rest of the glide.
    pub fn jump_to_target(&mut self) {
        self.from.copy_from_slice(&self.target);
        self.blend = Ramp::new(1.0).with_steps(self.steps);
    }

    /// Silences the filters, and moves the source to its target direction at once.
    ///
    /// Each filter keeps its place in its partition, which [`advance`](Self::advance) moves on over
    /// skipped frames.
    pub fn reset(&mut self) {
        for voice in &mut self.voices {
            for ear in &mut voice.ears {
                ear.reset();
            }
        }
        self.silent = self.set.history;
        self.jump_to_target();
    }

    /// Moves on by `frames` frames of silence without processing them.
    ///
    /// The output that follows, after any [`retarget`](Self::retarget), is bit for bit that of a
    /// renderer that processed the silence. This does not allocate, and its cost does not grow with
    /// `frames`. See [`HrtfBinaural`] for an example.
    pub fn advance(&mut self, frames: Samples) {
        self.silent = self.silent.saturating_add(frames.get());
        self.blend.advance(frames);
        if !self.blend.is_moving() {
            self.from.copy_from_slice(&self.target);
        }
        for voice in &mut self.voices {
            for (ear, response) in voice.ears.iter_mut().zip(&self.set.ears[voice.measurement]) {
                let moved = ear.advance(response, frames);
                debug_assert!(moved.is_ok(), "a voice is on its measurement's responses");
            }
        }
    }

    /// Returns the processing delay, which is none.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// Returns how long the output keeps sounding after the input stops: the length of a response
    /// after its first frame.
    ///
    /// The sound ends in exact silence, so `floor` makes no difference.
    #[must_use]
    pub fn tail(&self, _floor: Db) -> Tail {
        Tail::Finite(Samples::new(self.set.len.saturating_sub(1)))
    }

    /// Renders the mono input of `block` into its stereo output (left, right).
    ///
    /// This does not allocate. See [`HrtfBinaural`] for an example.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch`] if the input is not mono or the output not stereo. Nothing is
    /// processed then, and the glide does not move.
    pub fn process(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        block.check_channels(ChannelCount::MONO, ChannelCount::STEREO)?;
        let blend = self.blend.block(block.frames());
        let frames = block.frames().get();
        let (input, mut output) = block.split();
        let x = input.plane(0);
        self.silent = silent_run(x, self.silent);
        let mut heard = [F::ZERO; CHUNK];
        let mut sum = [[F::ZERO; CHUNK]; 2];
        let mut start = 0;
        while start < frames {
            let n = CHUNK.min(frames - start);
            let x = &x[start..start + n];
            sum[0][..n].fill(F::ZERO);
            sum[1][..n].fill(F::ZERO);
            for voice in &mut self.voices {
                let (from, to) = (self.from[voice.measurement], self.target[voice.measurement]);
                let responses = &self.set.ears[voice.measurement];
                for ((ear, response), sum) in voice.ears.iter_mut().zip(responses).zip(&mut sum) {
                    // Every voice hears the input, whether or not it has weight.
                    run(ear, response, x, &mut heard[..n]);
                    if from == 0.0 && to == 0.0 {
                        continue;
                    }
                    for (i, (s, &h)) in sum[..n].iter_mut().zip(&heard[..n]).enumerate() {
                        let w = crate::glided(from, to, blend.value_at(start + i));
                        *s += F::from_design(w) * h;
                    }
                }
            }
            output.plane_mut(0)[start..start + n].copy_from_slice(&sum[0][..n]);
            output.plane_mut(1)[start..start + n].copy_from_slice(&sum[1][..n]);
            start += n;
        }
        if !self.blend.is_moving() {
            self.from.copy_from_slice(&self.target);
        }
        Ok(())
    }
}

// Shared between threads through an `Arc`.
const _: () = {
    const fn send_sync<T: Send + Sync>() {}
    send_sync::<HrtfSet<f32>>();
    send_sync::<HrtfSet<f64>>();
};

impl<F: Float + FftFloat> StatefulProcessor for HrtfBinaural<F> {
    fn latency(&self) -> Latency {
        Self::latency(self)
    }

    fn tail(&self, floor: Db) -> Tail {
        Self::tail(self, floor)
    }

    fn is_ramping(&self) -> bool {
        self.blend.is_moving()
    }

    fn jump_to_target(&mut self) {
        Self::jump_to_target(self);
    }

    fn is_at_rest(&self) -> bool {
        self.silent >= self.set.history
    }

    fn advance(&mut self, frames: Samples) {
        Self::advance(self, frames);
    }

    fn reset(&mut self) {
        Self::reset(self);
    }
}

/// The frames of silent input in a row after `x`, which followed `before` of them.
///
/// Kept out of line: inside `process` it slowed the convolutions there by a fifth.
#[inline(never)]
fn silent_run<F: Float>(x: &[F], before: usize) -> usize {
    match x.iter().rposition(|&x| x != F::ZERO) {
        Some(last) => x.len() - 1 - last,
        None => before.saturating_add(x.len()),
    }
}

#[cfg(test)]
mod tests;
