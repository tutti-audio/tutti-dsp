use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float, Planes, PlanesMut, Sample};
use tutti_dsp_fir::{Convolver, FftFloat, PartitionedResponse, PartitionedResponseError};
use tutti_dsp_interpolation::{Ramp, WindowedSinc, lerp};
use tutti_dsp_window::CosineWindow;
use tutti_units::{Direction, Latency, Real, SampleRate, Samples, Tail};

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

/// The responses of the two ears measured at one direction, as the samples of the format they were
/// stored in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HrtfMeasurement<'a, S: Sample> {
    /// Where the source was, from the listener.
    pub direction: Direction,
    /// The response of the left ear.
    pub left: &'a [S],
    /// The response of the right ear.
    pub right: &'a [S],
}

/// A set of responses that cannot be rendered.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[non_exhaustive]
pub enum HrtfError {
    /// The directions are not a set that can be panned between.
    #[error("the measured directions cannot be panned between: {0}")]
    Directions(#[from] DirectionSetError),
    /// A response is not as long as the first.
    #[error(
        "measurement {measurement} has a response of {found} frames, but the first has {expected}"
    )]
    Length {
        /// The measurement.
        measurement: usize,
        /// The first response's length.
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
        /// The measurement.
        measurement: usize,
    },
    /// The convolution of a response could not be set up.
    #[error("the responses cannot be convolved: {0}")]
    Convolver(#[from] PartitionedResponseError),
}

/// A renderer asked to run at another rate than its set was built for. Nothing here resamples at
/// that point: [`HrtfSet::new`] takes the rate the set is played at.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[error("the set was built for {set:?} and the renderer runs at {renderer:?}")]
pub struct HrtfRateMismatch {
    /// The set's rate.
    pub set: SampleRate,
    /// The renderer's.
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

/// The impulse responses of both ears at each of a set of directions, transformed for convolution
/// at the rate they are played at and shared by every [`HrtfBinaural`] built from it.
///
/// A mono source placed at a direction is rendered through the head-related impulse responses
/// measured around a head. The response of each ear to a source at a direction is a head-related
/// impulse response (HRIR); its Fourier transform is the head-related transfer function (HRTF). A
/// set holds the pair measured at each of a number of directions. A source between them is rendered
/// through a blend of the responses at the vertices of the pair or triplet it lies in, with the
/// coordinates of the direction in that base scaled to sum to 1 (the base of [`DirectionSet`]: the
/// facets of the convex hull of the measured directions). Convolution is linear, so the blend of
/// the responses is the blend of the convolutions: `x * (Σ w_k h_k) = Σ w_k (x * h_k)`.
///
/// A set allocates when it is built, before audio processing starts: it holds the partitioned
/// spectra of every response (`PartitionedResponse` of `tutti-dsp-fir`, zero latency), and the
/// [`DirectionSet`] of the measured directions that finds the base a source lies in. A set holds up
/// to [`DirectionSet::MAX`] measurements: its size sets the memory of the spectra and the cost of
/// finding a base (one dot product for each base), and no part of what a block costs, which is nine
/// voices.
#[derive(Clone, Debug)]
pub struct HrtfSet<F: Float + FftFloat> {
    directions: DirectionSet,
    /// The left and right spectra of each measurement.
    ears: Box<[[Arc<PartitionedResponse<F>>; 2]]>,
    len: usize,
    rate: SampleRate,
}

impl<F: Float + FftFloat> HrtfSet<F> {
    /// The set of `measurements`, taken at `measured` and brought to `rate` by windowed-sinc
    /// interpolation when the two differ, each response cut into partitions of `partition` frames
    /// (the first `partition` taps run as a direct filter, so the render has no latency).
    ///
    /// A smaller partition costs more transforms per frame and a larger one more direct
    /// multiply-adds; HRIRs are a few hundred frames long, for which 64 is a fair split.
    ///
    /// # Errors
    ///
    /// [`HrtfError`] when the directions are not a layout, a response is empty, not as long as the
    /// first or not finite, or the partition is not one the convolver takes.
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
            rate,
        })
    }

    /// The number of measured directions.
    #[must_use]
    pub fn len(&self) -> usize {
        self.ears.len()
    }

    /// Whether the set has no measurement: never, a set has at least one.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ears.is_empty()
    }

    /// The sample rate the responses are played at, which a renderer of this set runs at.
    #[must_use]
    pub fn sample_rate(&self) -> SampleRate {
        self.rate
    }

    /// The frames of a response at the rate they are played at.
    #[must_use]
    pub fn response_len(&self) -> Samples {
        Samples::new(self.len)
    }

    /// The measured directions and the bases a source between them is blended over.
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

/// A mono source at a direction, rendered through an [`HrtfSet`]: the input convolved with the
/// response of each ear at the direction, the blend of the responses of the measurements around it.
///
/// **Direction.** [`retarget`](Self::retarget) finds the base (a pair or triplet of measurements)
/// the direction lies in and sets the weights of its vertices as the target, which glide there from
/// the weights in force over the `steps` the renderer was built with: the output is the sum over
/// the vertices of the vertex's convolution times its weight, so the output moves from one filter
/// to the next with no jump. A vertex whose weight is zero is not mixed.
///
/// **Moving quickly.** Moving the source quickly can fade out up to nine responses at once; the
/// renderer's memory does not grow with the set (it holds nine pairs of convolvers, fewer for a set
/// of fewer measurements). A vertex that joins the blend is exact from the call to
/// [`retarget`](Self::retarget) that gives it weight, with no replay of the input. Moves made
/// faster than the glide, each inside the one before, pile up vertices that are still fading out;
/// when all nine have weight, the fading vertex with the least loses it at once (its weight steps
/// to zero) and its place is the new vertex's.
///
/// The output is the exact convolution of the input with the blended responses (see [`HrtfSet`]):
/// `y = Σ_k w_k (x * h_k)` per ear. It has no latency, and rings for the response's length. Any cut
/// of the stream into blocks, with the same [`retarget`](Self::retarget)s at the same frames,
/// renders the same bits. A NaN or an infinity in the input passes through the convolvers and
/// leaves them `ir_len + 2 * partition` frames after the last one.
///
/// Everything is allocated in [`new`](Self::new); nothing after that is.
///
/// # Examples
///
/// Two measurements, each ear a delta of one gain; a source at the first one's direction is heard
/// through its responses:
///
/// ```
/// use std::sync::Arc;
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_spatial::{HrtfBinaural, HrtfMeasurement, HrtfSet};
/// use tutti_units::{Azimuth, Direction, Elevation, SampleRate, Samples};
///
/// let direction = |azimuth| Direction::new(Azimuth::new(azimuth), Elevation::default());
/// let loud = [1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
/// let quiet = [0.5f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
/// let measurements = [
///     HrtfMeasurement { direction: direction(30.0), left: &loud, right: &quiet },
///     HrtfMeasurement { direction: direction(-30.0), left: &quiet, right: &loud },
/// ];
/// let rate = SampleRate::HZ_48000;
/// let set = Arc::new(HrtfSet::<f32>::new(&measurements, rate, rate, Samples::new(8)).unwrap());
/// let mut renderer =
///     HrtfBinaural::new(Arc::clone(&set), rate, direction(30.0), Samples::new(16)).unwrap();
///
/// let mut input = [0.0f32; 16];
/// input[0] = 1.0;
/// let mut output = [0.0f32; 2 * 16];
/// let mut block = Block::new(
///     Planes::mono(&input),
///     PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
/// )
/// .unwrap();
/// renderer.process(&mut block).unwrap();
/// assert!((output[0] - 1.0).abs() < 1e-5); // left ear
/// assert!((output[16] - 0.5).abs() < 1e-5); // right ear
/// ```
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
}

impl<F: Float + FftFloat> HrtfBinaural<F> {
    /// A silent renderer of `set` that runs at `rate`, placed at `direction`, whose weights glide
    /// to another direction's in `steps` frames. Allocates.
    ///
    /// A `direction` no base of the set contains is placed as [`retarget`](Self::retarget) places
    /// it.
    ///
    /// # Errors
    ///
    /// [`HrtfRateMismatch`] when `rate` is not [`set.sample_rate()`](HrtfSet::sample_rate): the
    /// set's responses played at another rate would move the ears' cues in frequency and time.
    ///
    /// # Panics
    ///
    /// Never: the responses of a set are at its rate.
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

    /// Sets the target to `direction`: the weights glide there from where they are. A direction
    /// equal to the one already set leaves the glide as it is. Allocates nothing.
    ///
    /// Every direction has a target. A direction a base of the set contains is the blend of that
    /// base's measurements; one no base contains (above a set with nothing overhead, say) is the
    /// measurement nearest to it by angle, the lowest index of two that are as near; one whose
    /// azimuth is NaN or infinite is the front.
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

    /// Moves to the direction it glides to now, skipping the rest of the glide.
    pub fn jump_to_target(&mut self) {
        self.from.copy_from_slice(&self.target);
        self.blend = Ramp::new(1.0).with_steps(self.steps);
    }

    /// Silences every convolver. The weights keep their targets, and every convolver its position
    /// in its partition ([`Convolver::reset`]), which [`advance`](Self::advance) moves over frames
    /// that are not processed.
    pub fn reset(&mut self) {
        for voice in &mut self.voices {
            for ear in &mut voice.ears {
                ear.reset();
            }
        }
    }

    /// Moves on by `frames` frames of silence without reading a block or writing one: the glide
    /// advances and every convolver moves as [`Convolver::advance`] does, so every output that
    /// follows, after any [`retarget`](Self::retarget), is bit for bit that of a renderer that ran
    /// the silence.
    ///
    /// It asks nothing of the state. Allocates nothing, and its cost does not grow with `frames`:
    /// for a renderer not processed since it was built or [reset](Self::reset) it moves counters,
    /// and otherwise each of its convolvers, two for each of nine voices at most, does at most
    /// three partitions' worth of work.
    pub fn advance(&mut self, frames: Samples) {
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

    /// The processing latency: none, the head of every response is a direct filter.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// How long the output rings after the input stops: the response's frames after its first.
    #[must_use]
    pub fn tail(&self) -> Tail {
        Tail::Finite(Samples::new(self.set.len.saturating_sub(1)))
    }

    /// Renders the block's mono input into its two output channels (left, right) at the direction
    /// in force. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's input is not mono or its output not stereo. Nothing is
    /// processed then, and the weights do not move.
    pub fn process(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        block.check_channels(ChannelCount::MONO, ChannelCount::STEREO)?;
        let blend = self.blend.block(block.frames());
        let frames = block.frames().get();
        let (input, mut output) = block.split();
        let x = input.plane(0);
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

#[cfg(test)]
mod tests;
