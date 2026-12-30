use alloc::vec;
use alloc::vec::Vec;

use tutti_units::{Db, Samples, Tail};

use crate::StatefulProcessor;

/// The most frames `process` is given at once.
const BLOCK: usize = 64;
/// The fewest frames of each half of the past: a quarter of a second at 48 kHz.
const HEARD: usize = 12_000;
/// The silent frames at the start of a probe.
const QUIET: usize = 256;
/// The fewest frames a probe's noise runs for, and the fewest that are listened to for silence: a
/// second at 48 kHz.
const LISTEN: usize = 48_000;
/// The frames every ramp must end within: a second at 48 kHz.
const RAMP: usize = 48_000;
/// The most silent frames waited for a tail that is [`Tail::Unknown`] to become a count: ten
/// seconds at 48 kHz. It is also the most a claimed tail lengthens the past.
const WAIT: usize = 480_000;

/// What [`reset`](StatefulProcessor::reset) gives, which [`check_stateful_processor`] is told.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResetsTo {
    /// What long silence gives. This is the answer for a filter, a delay, a reverb or a compressor.
    Silence,
    /// What a new processor gives, where that is not what silence gives: silence would lift the
    /// sound (an upward compressor), and `reset` leaves the gain at 0 dB, or silence would not
    /// bring the processor back (a leveller, which keeps its gain).
    New,
}

/// Tests the answers of a [`StatefulProcessor`] by running it.
///
/// `build` makes the processor, with its settings in place and nothing heard. It must make the
/// same one each time. `process` runs a block of at most 64 frames: `input` and `output` have the
/// same length, one value for each frame. Give the input to every channel and every side-chain the
/// processor has, and write one channel of the output; call the function once for each channel you
/// want tested. `change` sets other settings, ones that ramp if the processor has any. It must not
/// set one that takes effect at once and moves where the processor rests, such as the threshold of
/// an upward compressor: [`advance`](StatefulProcessor::advance) does not answer for that.
///
/// `longest` is the longest time input can stay inside the processor without showing at the
/// output: its longest delay line, window or look-ahead, and 0 for a filter or a compressor. It
/// must be at least the latency. `floor` is the level under which two outputs count as the same,
/// in decibels relative to full scale: under 0, such as -90 dB. `resets_to` says what `reset`
/// gives. With [`ResetsTo::New`], `build` must not call `reset`, and must leave the processor as
/// its constructor and settings do.
///
/// Two processors are built, taken to the same point by different roads, and then heard on the
/// same probe. The past one of them is given is noise and then a full-scale constant, each as long
/// as the longer of `longest`, the tail claimed and a quarter of a second. The probe is a moment
/// of silence and then noise, for `longest` or a second, whichever is more, so that what the past
/// has left inside comes out while it is heard. They must agree within `floor`. This tests that:
///
/// - sound comes out of the past at all;
/// - [`latency`](StatefulProcessor::latency) and [`tail`](StatefulProcessor::tail) frames after
///   it, the processor gives what one that heard
///   only silence gives, and silence for silence;
/// - [`is_at_rest`](StatefulProcessor::is_at_rest) is `true` only when nothing is left;
/// - [`reset`](StatefulProcessor::reset) gives what `resets_to` says, without moving positions in
///   time back;
/// - [`advance`](StatefulProcessor::advance) does what processing silence does, once the
///   processor is done with its input;
/// - [`is_ramping`](StatefulProcessor::is_ramping) is `true` while a ramp is under way and `false`
///   within a second of frames, and [`jump_to_target`](StatefulProcessor::jump_to_target) ends
///   the ramp.
///
/// # What it cannot test
///
/// - Input that stays inside for longer than `longest` and a second is not seen: a `longest` that
///   is stated too short can pass a `tail` that is too short.
/// - A tail that is [`Tail::Unknown`] is asked again as silence goes by, for up to ten seconds at
///   48 kHz, and counted from there. A processor that gives no count at all is not compared with
///   one that heard silence: of its `is_at_rest` only this is tested, that the output is then
///   silent and `advance` may stand for silence. A tail that is [`Tail::Unbounded`] promises
///   nothing, and nothing of it is tested.
/// - [`latency`](StatefulProcessor::latency) is not measured. One stated too long only makes the
///   waits longer; one stated too short shows where the tail does not cover the rest.
///
/// The signals are the same each run. A test runs a few million frames for a tail of a second.
///
/// # Panics
///
/// Panics with the answer that is not true. It also panics if `floor` is not under 0 dB, if
/// `longest` is under the latency, if nothing is heard during the past, and if a processor gives
/// no tail and is never at rest, for then nothing says when it is done: use settings under which
/// the sound ends.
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
///     Samples::ZERO,
///     Db::new(-90.0),
///     ResetsTo::Silence,
/// );
/// ```
pub fn check_stateful_processor<P: StatefulProcessor>(
    mut build: impl FnMut() -> P,
    process: impl FnMut(&mut P, &[f32], &mut [f32]),
    change: impl FnMut(&mut P),
    longest: Samples,
    floor: Db,
    resets_to: ResetsTo,
) {
    assert!(floor.get() < 0.0, "a floor of {floor:?} passes everything");
    let fresh = build();
    let latency = fresh.latency().get();
    assert!(
        longest >= latency,
        "`longest` is {} frames, under the latency of {}",
        longest.get(),
        latency.get()
    );
    let claimed = fresh
        .tail(floor)
        .samples()
        .map_or(0, |tail| latency.get().saturating_add(tail.get()));
    let mut harness = Harness {
        build,
        process,
        change,
        floor,
        heard: HEARD.max(longest.get()).max(claimed.min(WAIT)),
        listen: LISTEN.max(longest.get() + QUIET),
    };
    harness.sounds();
    harness.ramps();
    harness.tail_leaves_nothing();
    harness.rest_leaves_nothing();
    harness.reset_gives(resets_to);
    if let (Some(before), Some(after)) = (harness.done(false), harness.done(true)) {
        harness.advance_is_silence(Step::Silence(before.max(after)));
    }
}

/// What a processor has been given before the steps.
#[derive(Clone, Copy)]
enum Past {
    /// Nothing: it is as `build` made it.
    Nothing,
    /// The noise and the constant.
    Sound,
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
    /// The frames of each half of the past.
    heard: usize,
    /// The frames a probe's noise runs for.
    listen: usize,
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

    fn past(&self) -> Vec<f32> {
        let mut heard = noise(self.heard, 0x9E37_79B9);
        heard.extend(vec![1.0; self.heard]);
        heard
    }

    fn after(&mut self, past: Past, steps: &[Step]) -> P {
        let mut processor = (self.build)();
        match past {
            Past::Nothing => {}
            Past::Sound => {
                let heard = self.past();
                self.run(&mut processor, &heard);
            }
            Past::Silence => {
                self.run(&mut processor, &vec![0.0; 2 * self.heard]);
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
        let mut probe = vec![0.0; QUIET];
        probe.extend(noise(self.listen, 0x2545_F491));
        let mut a = self.after(one.0, one.1);
        let mut b = self.after(other.0, other.1);
        // A ramp one of them still has may not show in a probe that starts with empty lines.
        let ramping = (a.is_ramping(), b.is_ramping());
        assert!(
            ramping.0 == ramping.1,
            "{fault}: `is_ramping` is {} against {}",
            ramping.0,
            ramping.1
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

    /// Asserts that a processor that is done with its input gives silence for silence.
    #[track_caller]
    fn quiet(&mut self, past: Past, steps: &[Step]) {
        let mut processor = self.after(past, steps);
        let most = self.floor.to_amplitude().get();
        let silence = vec![0.0; self.listen];
        for (frame, &y) in self.run(&mut processor, &silence).iter().enumerate() {
            assert!(
                f64::from(y.abs()) <= most,
                "silent input does not give silence when the processor is done: frame {frame} is {y}"
            );
        }
    }

    /// A check that hears nothing tells nothing.
    fn sounds(&mut self) {
        let mut processor = (self.build)();
        let mut heard = self.past();
        heard.extend(vec![0.0; self.listen]);
        let most = self.floor.to_amplitude().get();
        assert!(
            self.run(&mut processor, &heard)
                .iter()
                .any(|y| f64::from(y.abs()) > most),
            "no sound comes out of the noise and the constant: nothing is tested"
        );
    }

    /// The silent frames after the past, and after the change too, at which the tail has run out,
    /// or `None` if the processor never gives a count.
    fn done(&mut self, changed: bool) -> Option<usize> {
        let steps: &[Step] = if changed { &[Step::Change] } else { &[] };
        let mut processor = self.after(Past::Sound, steps);
        let mut waited = 0;
        loop {
            let tail = processor.tail(self.floor);
            if tail == Tail::Unbounded {
                return None;
            }
            if let Some(tail) = tail.samples() {
                return Some(waited + processor.latency().get().get() + tail.get());
            }
            if waited >= WAIT {
                return None;
            }
            self.run(&mut processor, &[0.0; 1024]);
            waited += 1024;
        }
    }

    fn ramps(&mut self) {
        let mut processor = self.after(Past::Sound, &[Step::Change]);
        if !processor.is_ramping() {
            self.agree(
                (Past::Sound, &[Step::Change]),
                (Past::Sound, &[Step::Change, Step::Jump]),
                "`is_ramping` is `false` with a ramp under way",
            );
        }
        let heard = noise(RAMP, 0x6C07_8965);
        self.run(&mut processor, &heard);
        assert!(
            !processor.is_ramping(),
            "`is_ramping` is still `true` a second after the change"
        );
        let mut processor = self.after(Past::Sound, &[Step::Change]);
        processor.jump_to_target();
        assert!(
            !processor.is_ramping(),
            "`jump_to_target` leaves a ramp under way"
        );
    }

    fn tail_leaves_nothing(&mut self) {
        for changed in [false, true] {
            let Some(done) = self.done(changed) else {
                continue;
            };
            let mut steps: Vec<Step> = if changed {
                vec![Step::Change]
            } else {
                Vec::new()
            };
            steps.extend([Step::Silence(done), Step::Jump]);
            self.agree(
                (Past::Sound, &steps),
                (Past::Silence, &steps),
                "`tail` is too short",
            );
            self.quiet(Past::Sound, &steps);
        }
    }

    fn rest_leaves_nothing(&mut self) {
        for changed in [false, true] {
            let first: &[Step] = if changed { &[Step::Change] } else { &[] };
            let done = self.done(changed);
            let limit = done.unwrap_or(WAIT) + RAMP;
            let mut processor = self.after(Past::Sound, first);
            let mut silent = 0;
            // Stop at the first block at which it says it is at rest: the hardest to be right at.
            while !processor.is_at_rest() && silent < limit {
                self.run(&mut processor, &[0.0; BLOCK]);
                silent += BLOCK;
            }
            if !processor.is_at_rest() {
                // An unbounded tail says itself that silence never ends it.
                assert!(
                    done.is_some() || processor.tail(self.floor) == Tail::Unbounded,
                    "there is no `tail`, and `is_at_rest` is never `true`: nothing says when the \
                     processor is done"
                );
                continue;
            }
            let mut steps = first.to_vec();
            steps.push(Step::Silence(silent));
            if done.is_none() {
                // It keeps a part of what it heard: at rest, silence may be skipped.
                for frames in [1, 1000, RAMP] {
                    let processed = [&steps[..], &[Step::Silence(frames)]].concat();
                    let skipped = [&steps[..], &[Step::Advance(frames)]].concat();
                    self.agree(
                        (Past::Sound, &processed),
                        (Past::Sound, &skipped),
                        "`advance` is not what processing silence is, at rest",
                    );
                }
                self.quiet(Past::Sound, &steps);
                continue;
            }
            steps.push(Step::Jump);
            self.agree(
                (Past::Sound, &steps),
                (Past::Silence, &steps),
                "`is_at_rest` is `true` with something heard left",
            );
            self.quiet(Past::Sound, &steps);
        }
    }

    fn advance_is_silence(&mut self, died: Step) {
        // Within a ramp, over several blocks, and past its end.
        for frames in [1, 17, 1000, RAMP] {
            self.agree(
                (Past::Sound, &[died, Step::Change, Step::Silence(frames)]),
                (Past::Sound, &[died, Step::Change, Step::Advance(frames)]),
                "`advance` is not what processing silence is",
            );
        }
    }

    fn reset_gives(&mut self, resets_to: ResetsTo) {
        let processor = self.after(Past::Sound, &[Step::Change, Step::Reset]);
        assert!(!processor.is_ramping(), "`reset` leaves a ramp under way");
        let at_rest = processor.is_at_rest();
        let heard = [Step::Change, Step::Reset];
        let silent = [Step::Change, Step::Jump];
        if resets_to == ResetsTo::Silence {
            self.agree(
                (Past::Silence, &silent),
                (Past::Sound, &heard),
                "`reset` is not what long silence is",
            );
        } else {
            // Moved over the frames the other one heard, for the positions in time.
            let new = [Step::Advance(2 * self.heard), Step::Change, Step::Jump];
            self.agree(
                (Past::Nothing, &new),
                (Past::Sound, &heard),
                "`reset` is not what a new processor is",
            );
            if at_rest && self.done(true).is_some() {
                self.agree(
                    (Past::Silence, &silent),
                    (Past::Sound, &heard),
                    "`is_at_rest` is `true` after a `reset` that silence has something to add to",
                );
            }
        }
        // A processor at rest may be advanced, however it got there.
        if at_rest {
            self.advance_is_silence(Step::Reset);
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
