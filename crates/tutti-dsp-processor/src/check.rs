use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use tutti_units::{Db, SampleRate, Samples, Tail};

use crate::StatefulProcessor;
use crate::skip::silent_frames_left;

/// The most frames `process` is given at once.
const BLOCK: usize = 64;
/// The silent frames at the start of a probe.
const QUIET: usize = 256;
/// The levels a probe's noise is played at: as it is, and quiet enough to lie under what a
/// detector has heard.
const PROBE_LEVELS: [f32; 2] = [1.0, 0.01];
/// The lowest floor: an `f32` output under full scale cannot be told apart much under it.
const LOWEST_FLOOR: Db = Db::new(-140.0);
/// The seconds waited for a tail that is [`Tail::Unknown`] to become a count.
const UNKNOWN_SECONDS: usize = 10;

/// An answer of a [`StatefulProcessor`] that is not true, or a check set up so that it tells
/// nothing.
///
/// Its message says which. See [`check_stateful_processor`] for an example.
#[derive(Clone, PartialEq, Eq)]
pub struct Failure {
    message: String,
}

impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

/// The message alone, so that a test that unwraps reads well.
impl fmt::Debug for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

impl core::error::Error for Failure {}

/// Returns a [`Failure`] with the message unless the condition holds.
macro_rules! require {
    ($holds:expr, $($message:tt)*) => {
        if $holds {
        } else {
            return Err(Failure {
                message: format!($($message)*),
            });
        }
    };
}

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

type BuildProcessor<'a, P> = Box<dyn FnMut() -> P + 'a>;
type ProcessBlock<'a, P> = Box<dyn FnMut(&mut P, &[f32], &mut [f32]) + 'a>;
type ChangeSettings<'a, P> = Box<dyn FnMut(&mut P) + 'a>;

/// A check of a [`StatefulProcessor`], being set up by [`check_stateful_processor`].
///
/// See [`check_stateful_processor`] for an example.
#[must_use = "nothing is checked until `run`"]
pub struct ProcessorCheck<'a, P> {
    build: BuildProcessor<'a, P>,
    process: ProcessBlock<'a, P>,
    change: Option<ChangeSettings<'a, P>>,
    change_back: Option<ChangeSettings<'a, P>>,
    longest: Samples,
    floor: Db,
    resets_to: ResetsTo,
    rate: SampleRate,
}

impl<P> fmt::Debug for ProcessorCheck<'_, P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ProcessorCheck")
            .field("longest", &self.longest)
            .field("floor", &self.floor)
            .field("resets_to", &self.resets_to)
            .field("rate", &self.rate)
            .finish_non_exhaustive()
    }
}

/// Returns a check of the answers of a [`StatefulProcessor`], which [`run`](ProcessorCheck::run)
/// carries out by running it.
///
/// Everything runs with denormals flushed to zero (`flush_denormals::with_no_denormals`), as a
/// graph renders: a processor that comes to rest only so passes.
///
/// `build` makes the processor, with its settings in place and nothing heard. It must make the
/// same one each time. `process` runs a block of at most 64 frames: `input` and `output` have the
/// same length, one value for each frame. Give the input to every channel and every side-chain the
/// processor has, and write one channel of the output; call the check once for each channel you
/// want tested.
///
/// The rest the methods say, each with what holds if it is not called:
///
/// | Method | What it says | If not called |
/// |---|---|---|
/// | [`changes`](ProcessorCheck::changes) | other settings to move to | no setting changes |
/// | [`changes_back`](ProcessorCheck::changes_back) | how to move back | one direction only |
/// | [`longest`](ProcessorCheck::longest) | how long input can stay inside unheard | the latency |
/// | [`floor`](ProcessorCheck::floor) | under what two outputs are the same | -90 dB |
/// | [`resets_to`](ProcessorCheck::resets_to) | what `reset` gives | [`ResetsTo::Silence`] |
/// | [`sample_rate`](ProcessorCheck::sample_rate) | the rate the processor runs at | 48 kHz |
///
/// Two processors are built, taken to the same point by different roads, and then heard on the
/// same probe. The past one of them is given is noise and then a full-scale constant, each as long
/// as the longer of `longest`, the tail claimed and a quarter of a second; for `tail` and
/// `is_at_rest` also a single block of noise after as much silence. The probe is a moment
/// of silence and then noise, for `longest` or a second, whichever is more, so that what the past
/// has left inside comes out while it is heard. It is played twice, as it is and 40 dB quieter.
/// The two must agree within the floor. This tests that:
///
/// - sound comes out of the past at all;
/// - [`latency`](StatefulProcessor::latency) and [`tail`](StatefulProcessor::tail) frames after
///   it, the processor gives what one that heard only silence gives, and silence for silence,
///   with the tail asked again as the silence goes by, as
///   [`SilenceSkipper`](crate::SilenceSkipper) asks it;
/// - [`is_at_rest`](StatefulProcessor::is_at_rest) is `true` only when nothing is left;
/// - [`reset`](StatefulProcessor::reset) gives what `resets_to` says, without moving positions in
///   time back;
/// - [`advance`](StatefulProcessor::advance) does what processing silence does to positions in
///   time and ramps, once the processor is done with its input;
/// - after `advance`, nothing heard before sounds again: with the settings then changed, the
///   processor gives what one that heard only silence gives, also where processed silence would
///   leave old sound to be read;
/// - after `advance` of a second or more, [`is_at_rest`](StatefulProcessor::is_at_rest) is `true`
///   where it is for one that heard only silence;
/// - [`is_ramping`](StatefulProcessor::is_ramping) is `true` while a ramp is under way and `false`
///   within a second of frames, and [`jump_to_target`](StatefulProcessor::jump_to_target) ends
///   the ramp.
///
/// # What it cannot test
///
/// - What goes wrong only with particular settings shows only if `changes` asks for them, and
///   what goes wrong only one way round needs [`changes_back`](ProcessorCheck::changes_back).
/// - A tail that falls short by less than the floor lets through cannot be told from a true one.
/// - Input that stays inside for longer than `longest` and a second is not seen: a `longest` that
///   is stated too short can pass a `tail` that is too short.
/// - A tail that is [`Tail::Unknown`] is asked again as silence goes by, for up to ten seconds. A
///   processor that gives no count at all is not compared with one that heard silence: of its
///   `is_at_rest` only this is tested, that the output is then silent and `advance` may stand for
///   silence. A tail that is [`Tail::Unbounded`] promises nothing, and nothing of it is tested.
/// - [`latency`](StatefulProcessor::latency) is not measured. One stated too long only makes the
///   waits longer; one stated too short shows where the tail does not cover the rest.
/// - The signal and every side-chain are given the same input, so an
///   [`is_at_rest`](StatefulProcessor::is_at_rest) or a tail that goes by one of them alone can
///   pass.
/// - A setting that [`changes`](ProcessorCheck::changes) sets must not take effect at once and
///   move where the processor rests, such as the threshold of an upward compressor:
///   [`advance`](StatefulProcessor::advance) does not answer for that.
///
/// The signals are the same each run. A test runs a few million frames for a tail of a second.
///
/// # Examples
///
/// ```
/// use tutti_dsp_processor::{StatefulProcessor, check_stateful_processor};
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
/// )
/// .changes(|gain| gain.0 = 0.25)
/// .changes_back(|gain| gain.0 = 0.5)
/// .run()?;
/// # Ok::<(), tutti_dsp_processor::Failure>(())
/// ```
pub fn check_stateful_processor<'a, P: StatefulProcessor>(
    build: impl FnMut() -> P + 'a,
    process: impl FnMut(&mut P, &[f32], &mut [f32]) + 'a,
) -> ProcessorCheck<'a, P> {
    ProcessorCheck {
        build: Box::new(build),
        process: Box::new(process),
        change: None,
        change_back: None,
        longest: Samples::ZERO,
        floor: Db::new(-90.0),
        resets_to: ResetsTo::Silence,
        rate: SampleRate::HZ_48000,
    }
}

impl<'a, P: StatefulProcessor> ProcessorCheck<'a, P> {
    /// Sets other settings during the check: ones that ramp, if the processor has any. A change
    /// that cannot be heard once it has arrived is refused.
    ///
    /// See [`check_stateful_processor`] for an example.
    pub fn changes(mut self, change: impl FnMut(&mut P) + 'a) -> Self {
        self.change = Some(Box::new(change));
        self
    }

    /// Sets how to go back from the settings of [`changes`](Self::changes) to the ones `build`
    /// gives, for a check in both directions. Without [`changes`](Self::changes) it does nothing.
    ///
    /// A change one way tests little of the other: what a delay, a cutoff or a release was while
    /// sound went in can bear on the tail after it has become shorter. With this, everything is
    /// checked again starting from the changed settings, and the tail also after the settings have
    /// moved away and back in silence.
    ///
    /// Set it for a processor whose tail depends on a setting that can go down, and choose settings
    /// far apart: a long delay and a short one, a low cutoff and a high one.
    ///
    /// The check takes more than twice as long with it.
    ///
    /// See [`check_stateful_processor`] for an example.
    pub fn changes_back(mut self, change_back: impl FnMut(&mut P) + 'a) -> Self {
        self.change_back = Some(Box::new(change_back));
        self
    }

    /// Says the longest time input can stay inside the processor without showing at the output:
    /// its longest delay line, window or look-ahead. It is at least the latency, and is taken as
    /// the latency where it is less.
    ///
    /// See [`check_stateful_processor`] for an example.
    pub fn longest(mut self, frames: Samples) -> Self {
        self.longest = frames;
        self
    }

    /// Sets the level under which two outputs count as the same, in decibels relative to full
    /// scale: under 0 and not under -140 dB, which is about what an `f32` output under full scale
    /// can show.
    ///
    /// See [`check_stateful_processor`] for an example.
    pub fn floor(mut self, floor: Db) -> Self {
        self.floor = floor;
        self
    }

    /// Says what [`reset`](StatefulProcessor::reset) gives. With [`ResetsTo::New`], `build` must
    /// not call `reset`, and must leave the processor as its constructor and settings do.
    ///
    /// See [`check_stateful_processor`] for an example.
    pub fn resets_to(mut self, resets_to: ResetsTo) -> Self {
        self.resets_to = resets_to;
        self
    }

    /// Says the rate the processor `build` makes runs at, so that "a second" is one.
    ///
    /// See [`check_stateful_processor`] for an example.
    pub fn sample_rate(mut self, rate: SampleRate) -> Self {
        self.rate = rate;
        self
    }

    /// Runs the check.
    ///
    /// # Errors
    ///
    /// Returns the first answer that is not true. It also fails if the floor is not under 0 dB or
    /// is under -140 dB, if nothing is heard during the past, if [`changes`](Self::changes) sets
    /// nothing new, and if the processor gives no tail and is never at rest, for then nothing says
    /// when it is done: use settings under which the sound ends.
    ///
    /// See [`check_stateful_processor`] for an example.
    pub fn run(self) -> Result<(), Failure> {
        flush_denormals::with_no_denormals(|| self.run_flushed())
    }

    fn run_flushed(mut self) -> Result<(), Failure> {
        let floor = self.floor;
        require!(floor.get() < 0.0, "a floor of {floor:?} passes everything");
        require!(
            floor.get() >= LOWEST_FLOOR.get(),
            "a floor of {floor:?} is under what an `f32` output under full scale can show: use {LOWEST_FLOOR:?} or more"
        );
        let fresh = (self.build)();
        let latency = fresh.latency().get().get();
        let claimed = fresh
            .tail(floor)
            .samples()
            .map_or(0, |tail| latency.saturating_add(tail.get()));
        // A second of frames at the rate, a part of a frame counted as one.
        let whole = self.rate.get() as usize;
        let frames_per_second = whole + usize::from((whole as f64) < self.rate.get());
        let longest = self.longest.get().max(latency);
        let unknown_frames = UNKNOWN_SECONDS.saturating_mul(frames_per_second);
        let mut harness = Harness {
            build: self.build,
            process: self.process,
            is_changed: self.change.is_some(),
            change: self.change.unwrap_or_else(|| Box::new(|_| {})),
            change_back: None,
            starts_changed: false,
            floor,
            frames_per_second,
            unknown_frames,
            heard: (frames_per_second / 4)
                .max(longest)
                .max(claimed.min(unknown_frames)),
            listen: frames_per_second.max(longest.saturating_add(QUIET)),
        };
        harness.answers(self.resets_to)?;
        if let Some(back) = self.change_back {
            harness.change_back = Some(back);
            harness.there_and_back_in_silence()?;
            // All of it again the other way: a change that lengthens what was heard says nothing
            // about one that shortens it.
            harness.turn_round();
            harness
                .answers(self.resets_to)
                .and_then(|()| harness.there_and_back_in_silence())
                .map_err(|Failure { message }| Failure {
                    message: format!("from the changed settings and back: {message}"),
                })?;
        }
        Ok(())
    }
}

/// What a processor has been given before the steps.
#[derive(Clone, Copy)]
enum Past {
    /// Nothing: it is as `build` made it.
    Nothing,
    /// The noise and the constant.
    Sound,
    /// Silence, then a block of noise, as long in all: a single burst with nothing before it, which
    /// a processor may not have brought to its output yet.
    Burst,
    /// As many frames of silence.
    Silence,
}

/// What is done to a processor after its past, in order.
#[derive(Clone, Copy)]
enum Step {
    Change,
    /// The change the other way.
    ChangeBack,
    Silence(usize),
    Advance(usize),
    Jump,
    Reset,
}

struct Harness<'a, P> {
    build: BuildProcessor<'a, P>,
    process: ProcessBlock<'a, P>,
    change: ChangeSettings<'a, P>,
    change_back: Option<ChangeSettings<'a, P>>,
    /// Whether each processor is built with the settings changed, and `change` goes back.
    starts_changed: bool,
    is_changed: bool,
    floor: Db,
    /// The frames of a second at the processor's rate.
    frames_per_second: usize,
    /// The silent frames waited for a tail that gives no count.
    unknown_frames: usize,
    /// The frames of each half of the past.
    heard: usize,
    /// The frames a probe's noise runs for.
    listen: usize,
}

impl<P: StatefulProcessor> Harness<'_, P> {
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
        let mut processor = self.built();
        match past {
            Past::Nothing => {}
            Past::Sound => {
                let heard = self.past();
                self.run(&mut processor, &heard);
            }
            Past::Burst => {
                let mut burst = vec![0.0; 2 * self.heard - BLOCK];
                burst.extend(noise(BLOCK, 0x1F12_3BB5));
                self.run(&mut processor, &burst);
            }
            Past::Silence => {
                self.run(&mut processor, &vec![0.0; 2 * self.heard]);
            }
        }
        for &step in steps {
            match step {
                Step::Change => (self.change)(&mut processor),
                Step::ChangeBack => {
                    if let Some(back) = &mut self.change_back {
                        back(&mut processor);
                    }
                }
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

    /// A processor with the settings it starts from and nothing heard.
    fn built(&mut self) -> P {
        let mut processor = (self.build)();
        if self.starts_changed
            && let Some(there) = &mut self.change_back
        {
            there(&mut processor);
            processor.jump_to_target();
        }
        processor
    }

    /// Builds each processor with the settings changed from here on, and has `change` go back.
    fn turn_round(&mut self) {
        if let Some(back) = &mut self.change_back {
            core::mem::swap(&mut self.change, back);
            self.starts_changed = true;
        }
    }

    fn answers(&mut self, resets_to: ResetsTo) -> Result<(), Failure> {
        self.sounds()?;
        self.ramps()?;
        self.tail_leaves_nothing()?;
        self.rest_leaves_nothing()?;
        self.reset_gives(resets_to)?;
        let before = self.done(Past::Sound, &[]);
        let changed = self.change_steps();
        let after = self.done(Past::Sound, changed);
        if let (Some(before), Some(after)) = (before, after) {
            self.advance_is_silence(Step::Silence(before.max(after)))?;
        }
        Ok(())
    }

    /// Asserts the tail of a processor whose settings moved away and back while its input was
    /// silent: what it passed through on the way counts.
    fn there_and_back_in_silence(&mut self) -> Result<(), Failure> {
        for past in [Past::Sound, Past::Burst] {
            // A ramp turned back early, and one that had time to arrive.
            for frames in [BLOCK, self.listen / 64, self.listen / 8, self.listen] {
                let way = [
                    Step::Change,
                    Step::Silence(frames),
                    Step::ChangeBack,
                    Step::Silence(BLOCK),
                ];
                // Counted from where the input fell silent, the whole way included.
                let silent = frames + BLOCK;
                let Some(done) = self.done_from(past, &way, silent) else {
                    continue;
                };
                let mut steps = way.to_vec();
                steps.extend([Step::Silence(done), Step::Jump]);
                self.agree(
                    (past, &steps),
                    (Past::Silence, &steps),
                    "`tail` is too short after a change of settings and back",
                )?;
            }
        }
        Ok(())
    }

    /// The change alone, if the check was given one.
    fn change_steps(&self) -> &'static [Step] {
        if self.is_changed {
            &[Step::Change]
        } else {
            &[]
        }
    }

    fn agree(
        &mut self,
        one: (Past, &[Step]),
        other: (Past, &[Step]),
        fault: &str,
    ) -> Result<(), Failure> {
        for level in PROBE_LEVELS {
            self.agree_at(level, one, other, fault)?;
        }
        Ok(())
    }

    fn agree_at(
        &mut self,
        level: f32,
        one: (Past, &[Step]),
        other: (Past, &[Step]),
        fault: &str,
    ) -> Result<(), Failure> {
        let mut probe = vec![0.0; QUIET];
        probe.extend(noise(self.listen, 0x2545_F491).iter().map(|x| x * level));
        let mut a = self.after(one.0, one.1);
        let mut b = self.after(other.0, other.1);
        // A ramp one of them still has may not show in a probe that starts with empty lines.
        let ramping = (a.is_ramping(), b.is_ramping());
        require!(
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
            require!(
                near,
                "{fault}: frame {frame} of the probe at {level} is {x} against {y}"
            );
        }
        Ok(())
    }

    /// Asserts that a processor that is done with its input gives silence for silence.
    fn quiet(&mut self, past: Past, steps: &[Step]) -> Result<(), Failure> {
        let mut processor = self.after(past, steps);
        let most = self.floor.to_amplitude().get();
        let silence = vec![0.0; self.listen];
        for (frame, &y) in self.run(&mut processor, &silence).iter().enumerate() {
            require!(
                f64::from(y.abs()) <= most,
                "silent input does not give silence when the processor is done: frame {frame} is {y}"
            );
        }
        Ok(())
    }

    /// A check that hears nothing tells nothing.
    fn sounds(&mut self) -> Result<(), Failure> {
        let mut processor = self.built();
        let mut heard = self.past();
        heard.extend(vec![0.0; self.listen]);
        let most = self.floor.to_amplitude().get();
        require!(
            self.run(&mut processor, &heard)
                .iter()
                .any(|y| f64::from(y.abs()) > most),
            "no sound comes out of the noise and the constant: nothing is tested"
        );
        Ok(())
    }

    /// The silent frames after `past` and `steps` at which the tail has run out, or `None` if
    /// the processor never gives a count. It is asked as a skipper asks it: again as the silence
    /// goes by, against all the silent frames so far.
    fn done(&mut self, past: Past, steps: &[Step]) -> Option<usize> {
        self.done_from(past, steps, 0)
    }

    /// As [`done`](Self::done), for steps that leave the input silent for `silent` frames: the
    /// frames still to run after them.
    fn done_from(&mut self, past: Past, steps: &[Step], mut silent: usize) -> Option<usize> {
        let mut processor = self.after(past, steps);
        let before = silent;
        loop {
            let frames = match silent_frames_left(&processor, self.floor, silent) {
                Some(0) => return Some(silent - before),
                Some(left) => left.min(BLOCK),
                None if processor.tail(self.floor) == Tail::Unbounded => return None,
                None if silent - before >= self.unknown_frames => return None,
                None => BLOCK,
            };
            self.run(&mut processor, &[0.0; BLOCK][..frames]);
            silent += frames;
        }
    }

    fn ramps(&mut self) -> Result<(), Failure> {
        if self.is_changed {
            // Jumped to its end, so that a ramp to what was set already counts as nothing too.
            let unchanged = self.agree(
                (Past::Sound, &[]),
                (Past::Sound, &[Step::Change, Step::Jump]),
                "",
            );
            require!(
                unchanged.is_err(),
                "`changes` changes nothing that can be heard: nothing is tested with it"
            );
        }
        let mut processor = self.after(Past::Sound, &[Step::Change]);
        if !processor.is_ramping() {
            self.agree(
                (Past::Sound, &[Step::Change]),
                (Past::Sound, &[Step::Change, Step::Jump]),
                "`is_ramping` is `false` with a ramp under way",
            )?;
        }
        let heard = noise(self.frames_per_second, 0x6C07_8965);
        self.run(&mut processor, &heard);
        require!(
            !processor.is_ramping(),
            "`is_ramping` is still `true` a second after the change"
        );
        let mut processor = self.after(Past::Sound, &[Step::Change]);
        processor.jump_to_target();
        require!(
            !processor.is_ramping(),
            "`jump_to_target` leaves a ramp under way"
        );
        Ok(())
    }

    fn tail_leaves_nothing(&mut self) -> Result<(), Failure> {
        let change = self.change_steps();
        for (past, first) in [Past::Sound, Past::Burst]
            .map(|past| [(past, &[][..]), (past, change)])
            .concat()
        {
            let Some(done) = self.done(past, first) else {
                continue;
            };
            let mut steps = first.to_vec();
            steps.extend([Step::Silence(done), Step::Jump]);
            self.agree(
                (past, &steps),
                (Past::Silence, &steps),
                "`tail` is too short",
            )?;
            self.quiet(past, &steps)?;
            self.advanced(past, first, done)?;
        }
        Ok(())
    }

    /// Asserts what `advance` promises once the processor is done, `done` silent frames after
    /// `first`: positions and ramps stand where silence leaves them, nothing of before sounds again
    /// whatever is set after, and the processor is at rest where one that heard only silence is.
    fn advanced(&mut self, past: Past, first: &[Step], done: usize) -> Result<(), Failure> {
        // One frame, and long enough for what counts its silent frames to have come to rest.
        for frames in [1, self.listen] {
            let skip = [Step::Silence(done), Step::Advance(frames), Step::Jump];
            let skipped = [first, &skip].concat();
            let run = [
                first,
                &[Step::Silence(done), Step::Silence(frames), Step::Jump],
            ]
            .concat();
            self.agree(
                (past, &run),
                (past, &skipped),
                "`advance` is not what processing silence is, once done",
            )?;
            require!(
                frames == 1
                    || self.after(past, &skipped).is_at_rest()
                    || !self.after(Past::Silence, &skipped).is_at_rest(),
                "`is_at_rest` is `false` after `advance` once done, and `true` for a \
                 processor that heard only silence: `advance` left something where it was"
            );
            if self.is_changed {
                // A new setting can reach what silence never wrote over, as a longer delay does:
                // so the one to compare with heard only silence.
                for jumped in [&[][..], &[Step::Jump][..]] {
                    let after_skip = [first, &skip, &[Step::Change], jumped].concat();
                    self.agree(
                        (Past::Silence, &after_skip),
                        (past, &after_skip),
                        "what was heard before `advance` sounds again after a change of settings",
                    )?;
                }
            }
        }
        Ok(())
    }

    fn rest_leaves_nothing(&mut self) -> Result<(), Failure> {
        let change = self.change_steps();
        for (past, first) in [Past::Sound, Past::Burst]
            .map(|past| [(past, &[][..]), (past, change)])
            .concat()
        {
            let done = self.done(past, first);
            let limit = done
                .unwrap_or(self.unknown_frames)
                .saturating_add(self.frames_per_second);
            let mut processor = self.after(past, first);
            let mut silent = 0;
            // Stop at the first block at which it says it is at rest: the hardest to be right at.
            while !processor.is_at_rest() && silent < limit {
                self.run(&mut processor, &[0.0; BLOCK]);
                silent += BLOCK;
            }
            if !processor.is_at_rest() {
                // An unbounded tail says itself that silence never ends it.
                require!(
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
                for frames in [1, 1000, self.frames_per_second] {
                    let processed = [&steps[..], &[Step::Silence(frames)]].concat();
                    let skipped = [&steps[..], &[Step::Advance(frames)]].concat();
                    self.agree(
                        (past, &processed),
                        (past, &skipped),
                        "`advance` is not what processing silence is, at rest",
                    )?;
                }
                self.quiet(past, &steps)?;
                continue;
            }
            steps.push(Step::Jump);
            self.agree(
                (past, &steps),
                (Past::Silence, &steps),
                "`is_at_rest` is `true` with something heard left",
            )?;
            self.quiet(past, &steps)?;
            // At rest is done too, often long before the tail: what a skip from here leaves in a
            // line, more silence has not yet written over.
            self.advanced(past, first, silent)?;
        }
        Ok(())
    }

    fn advance_is_silence(&mut self, died: Step) -> Result<(), Failure> {
        // Within a ramp, over several blocks, and past its end.
        for frames in [1, 17, 1000, self.frames_per_second] {
            self.agree(
                (Past::Sound, &[died, Step::Change, Step::Silence(frames)]),
                (Past::Sound, &[died, Step::Change, Step::Advance(frames)]),
                "`advance` is not what processing silence is",
            )?;
        }
        Ok(())
    }

    fn reset_gives(&mut self, resets_to: ResetsTo) -> Result<(), Failure> {
        let processor = self.after(Past::Sound, &[Step::Change, Step::Reset]);
        require!(!processor.is_ramping(), "`reset` leaves a ramp under way");
        let at_rest = processor.is_at_rest();
        let heard = [Step::Change, Step::Reset];
        let silent = [Step::Change, Step::Jump];
        if resets_to == ResetsTo::Silence {
            self.agree(
                (Past::Silence, &silent),
                (Past::Sound, &heard),
                "`reset` is not what long silence is",
            )?;
        } else {
            // Moved over the frames the other one heard, for the positions in time.
            let new = [Step::Advance(2 * self.heard), Step::Change, Step::Jump];
            self.agree(
                (Past::Nothing, &new),
                (Past::Sound, &heard),
                "`reset` is not what a new processor is",
            )?;
            let changed = self.change_steps();
            if at_rest && self.done(Past::Sound, changed).is_some() {
                self.agree(
                    (Past::Silence, &silent),
                    (Past::Sound, &heard),
                    "`is_at_rest` is `true` after a `reset` that silence has something to add to",
                )?;
            }
        }
        if at_rest {
            // A processor at rest may be advanced, however it got there.
            self.advance_is_silence(Step::Reset)?;
        } else if let Some(frames) = self.done(Past::Sound, &heard) {
            // What a skipper does after a reset: it processes silence until the tail has run.
            let run_out = [Step::Change, Step::Reset, Step::Silence(frames), Step::Jump];
            // The one that heard only silence runs as long, for the positions in time.
            let kept_silent = [Step::Change, Step::Silence(frames), Step::Jump];
            self.agree(
                (Past::Silence, &kept_silent),
                (Past::Sound, &run_out),
                "`tail` is too short after a `reset`",
            )?;
        }
        Ok(())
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
