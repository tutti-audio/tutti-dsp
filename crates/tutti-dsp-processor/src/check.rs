use alloc::vec;
use alloc::vec::Vec;

use tutti_units::{Db, Samples};

use crate::StatefulProcessor;

/// The most frames `process` is given at once.
const BLOCK: usize = 64;
/// The frames that give a processor a past: a full-scale constant, which rings the longest in a
/// feedback loop, then full-scale noise. Half a second at 48 kHz.
const HEARD: (usize, usize) = (12_000, 12_000);
/// The silent frames, then the frames of noise, of the signal two processors are compared on.
const PROBE: (usize, usize) = (256, 2048);
/// The frames every glide must end within: a second at 48 kHz.
const GLIDE: usize = 48_000;

/// What [`reset`](StatefulProcessor::reset) gives, which [`check_stateful_processor`] is told.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResetsTo {
    /// What long silence gives. This is the answer for a filter, a delay, a reverb or a compressor.
    Silence,
    /// What a new processor gives, where that is not what silence gives: silence would lift the
    /// sound (an upward compressor), and nothing starts louder than its input, or silence would be
    /// taken as something heard (a leveller, which takes it as a measurement of loudness).
    New,
}

/// Tests the answers of a [`StatefulProcessor`] by running it.
///
/// `build` makes the processor, with its settings in place and nothing heard. It must make the
/// same one each time. `process` runs a block of at most 64 frames: `input` and `output` have the
/// same length, one value for each frame. Give the input to every channel and every sidechain the
/// processor has, and write one channel of the output; call the function once for each channel you
/// want tested. `change` sets other settings, ones that glide if the processor has any. It must not
/// set one that takes effect at once and moves where the processor rests, such as the threshold of
/// an upward compressor: [`advance`](StatefulProcessor::advance) does not answer for that.
/// `resets_to` says what `reset` gives. With [`ResetsTo::New`], `build` must not call `reset`,
/// and must leave the processor as its constructor and settings do.
///
/// Two processors are built, taken to the same point by different roads, and then heard on the
/// same probe. They must agree within `floor`, an amplitude relative to full scale. This tests
/// that:
///
/// - [`tail`](StatefulProcessor::tail) frames after the noise, the processor gives what one that
///   heard only silence gives;
/// - [`is_at_rest`](StatefulProcessor::is_at_rest) is `true` only when nothing is left;
/// - [`advance`](StatefulProcessor::advance) does what processing silence does, once what was
///   heard has died away;
/// - [`reset`](StatefulProcessor::reset) gives what `resets_to` says, without moving positions in
///   time back;
/// - [`is_ramping`](StatefulProcessor::is_ramping) is `true` while a glide is under way, and
///   [`jump_to_target`](StatefulProcessor::jump_to_target) ends it.
///
/// [`latency`](StatefulProcessor::latency) is not tested. The signals are the same each run. A test
/// runs a few million frames for a tail of a second.
///
/// # Panics
///
/// Panics with the answer that is not true. It also panics if the tail at `floor` is not a number
/// of frames: use settings under which the sound ends.
///
/// # Examples
///
/// ```
/// use tutti_dsp_processor::{ResetsTo, StatefulProcessor, check_stateful_processor};
/// use tutti_dsp_processor::tutti_units::{Db, Latency, Samples, Tail};
///
/// /// A gain. It hears nothing it keeps.
/// struct Gain(f32);
///
/// impl StatefulProcessor for Gain {
///     fn latency(&self) -> Latency {
///         Latency::ZERO
///     }
///     fn tail(&self, _floor: Db) -> Tail {
///         Tail::None
///     }
///     fn is_ramping(&self) -> bool {
///         false
///     }
///     fn jump_to_target(&mut self) {}
///     fn is_at_rest(&self) -> bool {
///         true
///     }
///     fn advance(&mut self, _frames: Samples) {}
///     fn reset(&mut self) {}
/// }
///
/// check_stateful_processor(
///     || Gain(0.5),
///     |gain, input, output| {
///         for (out, x) in output.iter_mut().zip(input) {
///             *out = gain.0 * x;
///         }
///     },
///     |gain| gain.0 = 0.25,
///     Db::new(-90.0),
///     ResetsTo::Silence,
/// );
/// ```
pub fn check_stateful_processor<P: StatefulProcessor>(
    build: impl FnMut() -> P,
    process: impl FnMut(&mut P, &[f32], &mut [f32]),
    change: impl FnMut(&mut P),
    floor: Db,
    resets_to: ResetsTo,
) {
    let mut harness = Harness {
        build,
        process,
        change,
        floor,
    };
    harness.glides();
    harness.tail_leaves_nothing();
    harness.rest_leaves_nothing();
    // `advance` after silence before `reset`, whose test may be of a processor that was advanced.
    let tail = harness.tail(false).max(harness.tail(true));
    harness.advance_is_silence(Step::Silence(tail));
    harness.reset_gives(resets_to);
    // A processor that resets to new need not be where silence leaves it: see `advance`.
    if resets_to == ResetsTo::Silence {
        harness.advance_is_silence(Step::Reset);
    }
}

/// What a processor has been given before the steps.
#[derive(Clone, Copy)]
enum Past {
    /// Nothing: it is as `build` made it.
    Nothing,
    /// The constant and the noise.
    Noise,
    /// As many frames of silence.
    Silence,
}

/// What is done to a processor after its past, in order.
#[derive(Clone, Copy)]
enum Step {
    Change,
    Silence(usize),
    Advance(usize),
    Jump,
    Reset,
}

struct Harness<B, R, C> {
    build: B,
    process: R,
    change: C,
    floor: Db,
}

impl<P, B, R, C> Harness<B, R, C>
where
    P: StatefulProcessor,
    B: FnMut() -> P,
    R: FnMut(&mut P, &[f32], &mut [f32]),
    C: FnMut(&mut P),
{
    fn run(&mut self, processor: &mut P, input: &[f32]) -> Vec<f32> {
        let mut output = vec![0.0; input.len()];
        for (i, o) in input.chunks(BLOCK).zip(output.chunks_mut(BLOCK)) {
            (self.process)(processor, i, o);
        }
        output
    }

    fn after(&mut self, past: Past, steps: &[Step]) -> P {
        let mut processor = (self.build)();
        match past {
            Past::Nothing => {}
            Past::Noise => {
                let mut heard = vec![1.0; HEARD.0];
                heard.extend(noise(HEARD.1, 0x9E37_79B9));
                self.run(&mut processor, &heard);
            }
            Past::Silence => {
                self.run(&mut processor, &vec![0.0; HEARD.0 + HEARD.1]);
            }
        }
        for &step in steps {
            match step {
                Step::Change => (self.change)(&mut processor),
                Step::Silence(frames) => {
                    self.run(&mut processor, &vec![0.0; frames]);
                }
                Step::Advance(frames) => processor.advance(Samples::new(frames)),
                Step::Jump => processor.jump_to_target(),
                Step::Reset => processor.reset(),
            }
        }
        processor
    }

    #[track_caller]
    fn agree(&mut self, one: (Past, &[Step]), other: (Past, &[Step]), fault: &str) {
        let mut probe = vec![0.0; PROBE.0];
        probe.extend(noise(PROBE.1, 0x2545_F491));
        let mut a = self.after(one.0, one.1);
        let mut b = self.after(other.0, other.1);
        // A glide one of them still has may not show in a probe that starts with empty lines.
        let gliding = (a.is_ramping(), b.is_ramping());
        assert!(
            gliding.0 == gliding.1,
            "{fault}: `is_ramping` is {} against {}",
            gliding.0,
            gliding.1
        );
        let a = self.run(&mut a, &probe);
        let b = self.run(&mut b, &probe);
        let most = self.floor.to_amplitude().get();
        for (frame, (&x, &y)) in a.iter().zip(&b).enumerate() {
            // Written so that a NaN fails.
            let near = f64::from((x - y).abs()) <= most;
            assert!(
                near,
                "{fault}: frame {frame} of the probe is {x} against {y}"
            );
        }
    }

    /// The tail after the noise, and after the change too.
    fn tail(&mut self, changed: bool) -> usize {
        let steps: &[Step] = if changed { &[Step::Change] } else { &[] };
        let tail = self.after(Past::Noise, steps).tail(self.floor);
        tail.samples()
            .unwrap_or_else(|| panic!("the tail is {tail:?}: check settings under which it ends"))
            .get()
    }

    fn glides(&mut self) {
        let mut processor = self.after(Past::Noise, &[Step::Change]);
        if !processor.is_ramping() {
            self.agree(
                (Past::Noise, &[Step::Change]),
                (Past::Noise, &[Step::Change, Step::Jump]),
                "`is_ramping` is `false` with a glide under way",
            );
        }
        processor.jump_to_target();
        assert!(
            !processor.is_ramping(),
            "`jump_to_target` leaves a glide under way"
        );
    }

    fn tail_leaves_nothing(&mut self) {
        let steps = [Step::Silence(self.tail(false)), Step::Jump];
        self.agree(
            (Past::Noise, &steps),
            (Past::Silence, &steps),
            "`tail` is too short",
        );
        let steps = [Step::Change, Step::Silence(self.tail(true)), Step::Jump];
        self.agree(
            (Past::Noise, &steps),
            (Past::Silence, &steps),
            "`tail` is too short after the change",
        );
    }

    fn rest_leaves_nothing(&mut self) {
        for changed in [false, true] {
            let first: &[Step] = if changed { &[Step::Change] } else { &[] };
            let limit = self.tail(changed) + GLIDE;
            let mut processor = self.after(Past::Noise, first);
            let mut silent = 0;
            // Stop at the first block at which it says it is at rest: the hardest to be right at.
            while !processor.is_at_rest() && silent < limit {
                self.run(&mut processor, &[0.0; BLOCK]);
                silent += BLOCK;
            }
            if !processor.is_at_rest() {
                continue;
            }
            let mut steps = first.to_vec();
            steps.extend([Step::Silence(silent), Step::Jump]);
            self.agree(
                (Past::Noise, &steps),
                (Past::Silence, &steps),
                "`is_at_rest` is `true` with something heard left",
            );
        }
    }

    fn advance_is_silence(&mut self, died: Step) {
        // Within a glide, over several blocks, and past its end.
        for frames in [1, 17, 1000, GLIDE] {
            self.agree(
                (Past::Noise, &[died, Step::Change, Step::Silence(frames)]),
                (Past::Noise, &[died, Step::Change, Step::Advance(frames)]),
                "`advance` is not what processing silence is",
            );
        }
    }

    fn reset_gives(&mut self, resets_to: ResetsTo) {
        let processor = self.after(Past::Noise, &[Step::Change, Step::Reset]);
        assert!(!processor.is_ramping(), "`reset` leaves a glide under way");
        let at_rest = processor.is_at_rest();
        let heard = [Step::Change, Step::Reset];
        let silent = [Step::Change, Step::Jump];
        if resets_to == ResetsTo::Silence {
            self.agree(
                (Past::Silence, &silent),
                (Past::Noise, &heard),
                "`reset` is not what long silence is",
            );
            return;
        }
        // Moved over the frames the other one heard, for the positions in time.
        let new = [Step::Advance(HEARD.0 + HEARD.1), Step::Change, Step::Jump];
        self.agree(
            (Past::Nothing, &new),
            (Past::Noise, &heard),
            "`reset` is not what a new processor is",
        );
        if at_rest {
            self.agree(
                (Past::Silence, &silent),
                (Past::Noise, &heard),
                "`is_at_rest` is `true` after a `reset` that silence has something to add to",
            );
        }
    }
}

/// Seeded white noise between -1 and 1 (xorshift).
fn noise(frames: usize, seed: u32) -> Vec<f32> {
    let mut x = seed;
    (0..frames)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x >> 8) as f32 / (1u32 << 23) as f32 - 1.0
        })
        .collect()
}
