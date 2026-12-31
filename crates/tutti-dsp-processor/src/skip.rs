use tutti_units::{Db, Samples};

use crate::StatefulProcessor;

/// Whether the input of a block is silent.
///
/// The input is everything the processor reads: the signal, every side-chain and every signal that
/// moves a setting frame by frame. See [`SilenceSkipper`] for an example.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Input {
    /// All of it is zero, in every frame of the block.
    Silent,
    /// Anything else.
    Sound,
}

/// What [`SilenceSkipper::run`] did with a block.
///
/// See [`SilenceSkipper`] for an example.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[must_use = "a skipped block's output is silence, which the caller writes"]
pub enum Ran {
    /// `process` was called, and wrote the output.
    Processed,
    /// The processor was moved over the frames. Their output is silence, and nobody wrote it.
    Skipped,
}

/// The silent frames still to come until the tail of `processor` has run out, after `silent` of
/// them since the last sound or change of settings, or `None` where it gives no count.
///
/// [`SilenceSkipper`] and the check both ask this, so that they cannot differ.
pub(crate) fn silent_frames_left<P: StatefulProcessor + ?Sized>(
    processor: &P,
    floor: Db,
    silent: usize,
) -> Option<usize> {
    let tail = processor.tail(floor).samples()?.get();
    // A tail does not count the latency: what went in last has that long to come out first.
    let latency = processor.latency().get().get();
    Some(latency.saturating_add(tail).saturating_sub(silent))
}

/// Owns a [`StatefulProcessor`] and skips its blocks while there is nothing to hear.
///
/// A block is skipped when its input is silent, no setting is ramping, and the processor is at
/// rest or has had silence for its latency and its tail together. It is then moved on with
/// [`advance`](StatefulProcessor::advance). [`reset`](StatefulProcessor::reset) is never called.
///
/// The silence is counted from the last sound and from the last change of a setting. The skipper
/// owns the processor, so that a change cannot go untold: [`change`](Self::change) is the way to
/// the processor's settings.
///
/// # Examples
///
/// ```
/// use tutti_dsp_processor::{Input, Ran, SilenceSkipper, StatefulProcessor};
/// use tutti_dsp_processor::tutti_units::{Db, Latency, Samples, Tail};
///
/// /// A delay of one block of 4 frames, and a gain.
/// struct Delay {
///     line: [f32; 4],
///     gain: f32,
/// }
///
/// impl StatefulProcessor for Delay {
///     fn latency(&self) -> Latency {
///         Latency::ZERO
///     }
///     fn tail(&self, _floor: Db) -> Tail {
///         Tail::Finite(Samples::new(4))
///     }
///     fn is_ramping(&self) -> bool {
///         false
///     }
///     fn jump_to_target(&mut self) {}
///     fn is_at_rest(&self) -> bool {
///         self.line == [0.0; 4]
///     }
///     fn advance(&mut self, _frames: Samples) {}
///     fn reset(&mut self) {
///         self.line = [0.0; 4];
///     }
/// }
///
/// let mut skipper = SilenceSkipper::new(Delay { line: [0.0; 4], gain: 1.0 }, Db::new(-120.0));
/// let frames = Samples::new(4);
/// let mut block = |skipper: &mut SilenceSkipper<Delay>, input: [f32; 4]| {
///     let silent = if input == [0.0; 4] { Input::Silent } else { Input::Sound };
///     let mut output = [0.0; 4];
///     let ran = skipper.run(frames, silent, |delay| {
///         output = delay.line.map(|x| x * delay.gain);
///         delay.line = input;
///     });
///     (ran, output)
/// };
///
/// assert_eq!(block(&mut skipper, [1.0; 4]).0, Ran::Processed);
/// assert_eq!(block(&mut skipper, [0.0; 4]), (Ran::Processed, [1.0; 4])); // the echo
/// assert_eq!(block(&mut skipper, [0.0; 4]), (Ran::Skipped, [0.0; 4]));
///
/// skipper.change(|delay| delay.gain = 0.5);
/// assert_eq!(block(&mut skipper, [0.0; 4]).0, Ran::Skipped); // still at rest
/// ```
#[derive(Clone, Debug)]
pub struct SilenceSkipper<P> {
    processor: P,
    floor: Db,
    /// The silent frames since the last sound or change.
    silent: usize,
}

impl<P: StatefulProcessor> SilenceSkipper<P> {
    /// Takes `processor`, which counts as done when what is left of its input is under `floor`: a
    /// level under 0 dB of full scale, such as -120 dB. See [`SilenceSkipper`] for an example.
    pub fn new(processor: P, floor: Db) -> Self {
        Self {
            processor,
            floor,
            silent: 0,
        }
    }

    /// Runs one block of `frames` frames: calls `process`, or moves the processor over them.
    ///
    /// On [`Ran::Skipped`] the output is silence, which the caller writes. `process` runs the
    /// block and changes no setting: that is what [`change`](Self::change) is for. See
    /// [`SilenceSkipper`] for an example.
    pub fn run(&mut self, frames: Samples, input: Input, process: impl FnOnce(&mut P)) -> Ran {
        let skip = input == Input::Silent && !self.processor.is_ramping() && self.is_done();
        self.silent = match input {
            Input::Silent => self.silent.saturating_add(frames.get()),
            Input::Sound => 0,
        };
        if skip {
            self.processor.advance(frames);
            Ran::Skipped
        } else {
            process(&mut self.processor);
            Ran::Processed
        }
    }

    fn is_done(&self) -> bool {
        self.processor.is_at_rest()
            || silent_frames_left(&self.processor, self.floor, self.silent) == Some(0)
    }

    /// Changes the processor, and counts the silence again from here.
    ///
    /// Retargets, resets and whatever else moves the processor outside a block go through this.
    /// Call it only when a value differs from the one in force: a caller that passes the same
    /// settings before every block would never let the processor be skipped. See
    /// [`SilenceSkipper`] for an example.
    pub fn change<R>(&mut self, change: impl FnOnce(&mut P) -> R) -> R {
        self.silent = 0;
        change(&mut self.processor)
    }

    /// Returns the processor, to read it. See [`SilenceSkipper`] for an example.
    #[must_use]
    pub fn processor(&self) -> &P {
        &self.processor
    }

    /// Returns the processor, and drops the count. See [`SilenceSkipper`] for an example.
    #[must_use]
    pub fn into_inner(self) -> P {
        self.processor
    }
}
