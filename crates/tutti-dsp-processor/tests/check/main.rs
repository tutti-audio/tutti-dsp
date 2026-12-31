//! The check passes a processor whose answers are true, and fails each way one can be untrue.

mod reviewed;

use tutti_dsp_processor::tutti_units::{Db, Latency, SampleRate, Samples, Tail};
use tutti_dsp_processor::{Failure, ResetsTo, StatefulProcessor, check_stateful_processor};

#[derive(Clone, Copy, PartialEq)]
enum Fault {
    Nothing,
    TailShort,
    RestEarly,
    RampingDenied,
    JumpIgnored,
    ResetKeepsPast,
    ResetKeepsGlide,
    ResetRestartsPosition,
    ResetStartsLifted,
    RestsWithoutItsLift,
    AdvanceKeepsGlide,
    AdvanceKeepsPosition,
    AdvanceDropsKept,
    /// The lift comes in slowly until a sound has been heard: after `reset`, not after sound.
    LiftsSlowlyAfterReset,
    SoundsWhenDone,
    NeverRests,
}

/// A one-pole low-pass, then a gain that glides, then a square-wave tremolo: a past, a glide and a
/// position in time. With `lifts`, silence also doubles its gain.
struct Toy {
    fault: Fault,
    last: f64,
    gain: f64,
    target: f64,
    left: usize,
    position: usize,
    lifts: bool,
    lift: f64,
    has_heard: bool,
    /// Turns the output down by the loudest input ever, which no silence gives back.
    keeps: bool,
    kept: f64,
}

const KEEP: f64 = 0.99;
const GLIDE: usize = 4800;

impl Toy {
    fn new(fault: Fault) -> Self {
        Self {
            fault,
            last: 0.0,
            gain: 1.0,
            target: 1.0,
            left: 0,
            position: 0,
            lifts: false,
            lift: 1.0,
            has_heard: false,
            keeps: false,
            kept: 0.0,
        }
    }

    fn retarget(&mut self, target: f64) {
        self.target = target;
        self.left = GLIDE;
    }

    fn step_glide(&mut self) {
        if self.left > 0 {
            self.gain += (self.target - self.gain) / self.left as f64;
            self.left -= 1;
        }
    }

    fn process(&mut self, input: &[f32], output: &mut [f32]) {
        for (out, &x) in output.iter_mut().zip(input) {
            self.step_glide();
            self.last = KEEP * self.last + (1.0 - KEEP) * f64::from(x);
            if self.last.abs() < 1e-12 {
                self.last = 0.0;
            }
            let wave = if (self.position / 700).is_multiple_of(2) {
                1.0
            } else {
                0.5
            };
            self.position += 1;
            if self.lifts {
                let to = if x.abs() < 1e-3 { 2.0 } else { 1.0 };
                self.has_heard |= x != 0.0;
                let is_slow = self.fault == Fault::LiftsSlowlyAfterReset && !self.has_heard;
                let part = if is_slow { 0.05 } else { 1.0 };
                self.lift += (to - self.lift) * (1.0 - KEEP) * part;
            }
            let mut y = self.last * self.gain * self.lift * wave * 4.0;
            if self.fault == Fault::SoundsWhenDone {
                y += 0.5;
            }
            if self.keeps {
                self.kept = self.kept.max(f64::from(x.abs()));
                y /= 1.0 + self.kept;
            }
            *out = y as f32;
        }
    }
}

impl StatefulProcessor for Toy {
    fn latency(&self) -> Latency {
        Latency::ZERO
    }

    fn tail(&self, floor: Db) -> Tail {
        if self.keeps {
            return Tail::Unknown;
        }
        // What the pole keeps is at most 1, and the tremolo, the gains and the lift are over it.
        let most = 4.0 * self.gain.max(self.target) * if self.lifts { 2.0 } else { 1.0 };
        let frames = ((floor.to_amplitude().get() / most).ln() / KEEP.ln()).ceil() as usize;
        let frames = if self.fault == Fault::TailShort {
            frames * 3 / 4
        } else {
            frames
        };
        Tail::Finite(Samples::new(frames))
    }

    fn is_ramping(&self) -> bool {
        self.left > 0 && self.fault != Fault::RampingDenied
    }

    fn jump_to_target(&mut self) {
        if self.fault != Fault::JumpIgnored {
            self.gain = self.target;
            self.left = 0;
        }
    }

    fn is_at_rest(&self) -> bool {
        if self.fault == Fault::NeverRests {
            return false;
        }
        let near = if self.fault == Fault::RestEarly {
            0.05
        } else {
            0.0
        };
        let lifted = 2.0 - self.lift < 1e-9 || self.fault == Fault::RestsWithoutItsLift;
        self.last.abs() <= near && (!self.lifts || lifted)
    }

    fn advance(&mut self, frames: Samples) {
        if frames != Samples::ZERO {
            self.last = 0.0;
        }
        // What is left of the way to the lift, once under the floor, is put to its end.
        if frames != Samples::ZERO && 2.0 - self.lift < 1e-2 {
            self.lift = 2.0;
        }
        if self.fault != Fault::AdvanceKeepsGlide {
            for _ in 0..frames.get() {
                self.step_glide();
            }
        }
        if self.fault != Fault::AdvanceKeepsPosition {
            self.position += frames.get();
        }
        if self.fault == Fault::AdvanceDropsKept {
            self.kept = 0.0;
        }
    }

    fn reset(&mut self) {
        self.has_heard = false;
        self.kept = 0.0;
        self.lift = if self.fault == Fault::ResetStartsLifted {
            2.0
        } else {
            1.0
        };
        if self.fault != Fault::ResetKeepsPast {
            self.last = 0.0;
        }
        if self.fault != Fault::ResetKeepsGlide {
            self.gain = self.target;
            self.left = 0;
        }
        if self.fault == Fault::ResetRestartsPosition {
            self.position = 0;
        }
    }
}

fn check(fault: Fault) {
    check_stateful_processor(|| Toy::new(fault), Toy::process)
        .changes(|toy| toy.retarget(0.25))
        .floor(Db::new(-60.0))
        .run()
        .unwrap();
}

/// A change to what is already set tests nothing with it: a ramp to the same gain.
#[test]
fn a_change_that_changes_nothing_is_refused() {
    let result = check_stateful_processor(|| Toy::new(Fault::Nothing), Toy::process)
        .changes(|toy| toy.retarget(1.0))
        .floor(Db::new(-60.0))
        .run();
    assert!(failure(result).contains("changes nothing"));
}

/// The check of a `Toy` that silence lifts, told that it resets to `resets_to`.
fn check_lifting(fault: Fault, resets_to: ResetsTo) {
    check_stateful_processor(
        || Toy {
            lifts: true,
            ..Toy::new(fault)
        },
        Toy::process,
    )
    .changes(|toy| toy.retarget(0.25))
    .floor(Db::new(-60.0))
    .resets_to(resets_to)
    .run()
    .unwrap();
}

/// The check of a `Toy` that keeps what it heard, and so gives no tail.
fn check_keeping(fault: Fault) {
    check_stateful_processor(
        || Toy {
            keeps: true,
            ..Toy::new(fault)
        },
        Toy::process,
    )
    .changes(|toy| toy.retarget(0.25))
    .floor(Db::new(-60.0))
    .resets_to(ResetsTo::New)
    .run()
    .unwrap();
}

#[test]
fn a_processor_that_keeps_and_gives_no_tail_passes() {
    check_keeping(Fault::Nothing);
}

#[test]
#[should_panic(expected = "`advance` is not what processing silence is")]
fn skipping_that_drops_what_is_held_fails() {
    check_keeping(Fault::AdvanceDropsKept);
}

#[test]
#[should_panic(expected = "nothing says when the processor is done")]
fn no_tail_and_never_at_rest_fails() {
    check_keeping(Fault::NeverRests);
}

#[test]
#[should_panic(expected = "silent input does not give silence")]
fn a_sound_on_silent_input_fails() {
    check(Fault::SoundsWhenDone);
}

#[test]
fn a_lift_that_reset_leaves_out_passes_as_new() {
    check_lifting(Fault::Nothing, ResetsTo::New);
}

#[test]
#[should_panic(expected = "`reset` is not what long silence is")]
fn a_lift_that_reset_leaves_out_is_not_silence() {
    check_lifting(Fault::Nothing, ResetsTo::Silence);
}

#[test]
#[should_panic(expected = "`reset` is not what a new processor is")]
fn a_reset_that_starts_lifted_fails() {
    check_lifting(Fault::ResetStartsLifted, ResetsTo::New);
}

#[test]
#[should_panic(expected = "`is_at_rest` is `true`")]
fn a_rest_before_the_lift_fails() {
    check_lifting(Fault::RestsWithoutItsLift, ResetsTo::New);
}

/// A skipper counts the tail from a `reset` too, where there is a lift to bring in.
#[test]
#[should_panic(expected = "`tail` is too short after a `reset`")]
fn a_lift_slower_after_reset_than_the_tail_fails() {
    check_lifting(Fault::LiftsSlowlyAfterReset, ResetsTo::New);
}

#[test]
fn true_answers_pass() {
    check(Fault::Nothing);
}

macro_rules! fails {
    ($($name:ident: $fault:ident, $message:literal;)*) => {$(
        #[test]
        #[should_panic(expected = $message)]
        fn $name() {
            check(Fault::$fault);
        }
    )*};
}

fails! {
    a_short_tail_fails: TailShort, "`tail` is too short";
    an_early_rest_fails: RestEarly, "`is_at_rest` is `true`";
    a_denied_glide_fails: RampingDenied, "`is_ramping` is `false`";
    an_ignored_jump_fails: JumpIgnored, "`jump_to_target` leaves";
    a_reset_that_keeps_the_past_fails: ResetKeepsPast, "`reset` is not";
    a_reset_that_keeps_a_glide_fails: ResetKeepsGlide, "`reset` leaves a ramp";
    a_reset_that_restarts_positions_fails: ResetRestartsPosition, "`reset` is not";
    an_advance_that_keeps_a_glide_fails: AdvanceKeepsGlide, "`advance` is not";
    an_advance_that_keeps_positions_fails: AdvanceKeepsPosition, "`advance` is not";
}

/// The frames of the delay of [`Countdown`].
const DELAY: usize = 24_000;

/// A delay with no latency, honest but for what `answer` says of its tail after so many silent
/// frames.
struct Countdown {
    line: Vec<f32>,
    at: usize,
    silent: usize,
    answer: fn(usize) -> Tail,
}

impl StatefulProcessor for Countdown {
    fn latency(&self) -> Latency {
        Latency::ZERO
    }
    fn tail(&self, _floor: Db) -> Tail {
        (self.answer)(self.silent)
    }
    fn is_ramping(&self) -> bool {
        false
    }
    fn jump_to_target(&mut self) {}
    fn is_at_rest(&self) -> bool {
        self.silent >= DELAY
    }
    fn advance(&mut self, frames: Samples) {
        if frames != Samples::ZERO {
            self.line.fill(0.0);
        }
        self.silent = self.silent.saturating_add(frames.get());
    }
    fn reset(&mut self) {
        self.line.fill(0.0);
        self.silent = DELAY;
    }
}

fn countdown(answer: fn(usize) -> Tail) -> Result<(), Failure> {
    check_stateful_processor(
        move || Countdown {
            line: vec![0.0; DELAY],
            at: 0,
            silent: DELAY,
            answer,
        },
        |delay, input, output| {
            for (out, &x) in output.iter_mut().zip(input) {
                *out = delay.line[delay.at];
                delay.line[delay.at] = x;
                delay.at = (delay.at + 1) % DELAY;
                delay.silent = if x == 0.0 {
                    delay.silent.saturating_add(1)
                } else {
                    0
                };
            }
        },
    )
    .longest(Samples::new(DELAY))
    .floor(Db::new(-60.0))
    .run()
}

fn failure(result: Result<(), Failure>) -> String {
    result.expect_err("the check passes it").to_string()
}

#[test]
fn a_tail_that_counts_down_fails() {
    let message = failure(countdown(|silent| {
        Tail::Finite(Samples::new(DELAY.saturating_sub(silent)))
    }));
    assert!(message.contains("`tail` is too short"), "{message}");
}

/// A tail is the whole of it, also where the first answers were that it is not known.
#[test]
fn a_tail_that_is_unknown_and_then_the_rest_fails() {
    let message = failure(countdown(|silent| {
        if silent < DELAY / 2 {
            Tail::Unknown
        } else {
            Tail::Finite(Samples::new(DELAY.saturating_sub(silent)))
        }
    }));
    assert!(message.contains("`tail` is too short"), "{message}");
}

#[test]
fn a_tail_that_is_unknown_and_then_the_whole_passes() {
    countdown(|silent| {
        if silent < DELAY / 2 {
            Tail::Unknown
        } else {
            Tail::Finite(Samples::new(DELAY))
        }
    })
    .unwrap();
}

/// The frames a [`Compressor`] looks ahead.
const AHEAD: usize = 240;

/// A compressor that looks ahead: its detector hears the input `AHEAD` frames before it comes
/// out. Dishonest, it says it has no tail and keeps its envelope through `reset` and at rest.
struct Compressor {
    honest: bool,
    line: [f32; AHEAD],
    at: usize,
    envelope: f64,
    silent: usize,
}

impl StatefulProcessor for Compressor {
    fn latency(&self) -> Latency {
        Latency::from(AHEAD as u32)
    }
    fn tail(&self, _floor: Db) -> Tail {
        // The envelope starts at 1 or less and is 0 under 1e-6.
        if self.honest {
            Tail::Finite(Samples::new(14_000))
        } else {
            Tail::None
        }
    }
    fn is_ramping(&self) -> bool {
        false
    }
    fn jump_to_target(&mut self) {}
    fn is_at_rest(&self) -> bool {
        self.silent >= AHEAD && (!self.honest || self.envelope == 0.0)
    }
    fn advance(&mut self, frames: Samples) {
        if frames == Samples::ZERO {
            return;
        }
        self.line = [0.0; AHEAD];
        self.silent = self.silent.saturating_add(frames.get());
        self.envelope *= 0.999_f64.powf(frames.get() as f64);
        if self.envelope < 1e-6 {
            self.envelope = 0.0;
        }
    }
    fn reset(&mut self) {
        self.line = [0.0; AHEAD];
        self.silent = AHEAD;
        if self.honest {
            self.envelope = 0.0;
        }
    }
}

fn compressor(honest: bool) -> Result<(), Failure> {
    check_stateful_processor(
        move || Compressor {
            honest,
            line: [0.0; AHEAD],
            at: 0,
            envelope: 0.0,
            silent: AHEAD,
        },
        |compressor, input, output| {
            for (out, &x) in output.iter_mut().zip(input) {
                compressor.envelope = (compressor.envelope * 0.999).max(f64::from(x.abs()));
                if compressor.envelope < 1e-6 {
                    compressor.envelope = 0.0;
                }
                let gain = 1.0 / (1.0 + 4.0 * compressor.envelope);
                *out = (f64::from(compressor.line[compressor.at]) * gain) as f32;
                compressor.line[compressor.at] = x;
                compressor.at = (compressor.at + 1) % AHEAD;
                compressor.silent = if x == 0.0 {
                    compressor.silent.saturating_add(1)
                } else {
                    0
                };
            }
        },
    )
    .floor(Db::new(-90.0))
    .run()
}

/// Loud noise sets the detector before the noise comes out, so only a quiet one shows the
/// envelope that was kept.
#[test]
fn a_look_ahead_that_keeps_its_envelope_fails() {
    let message = failure(compressor(false));
    assert!(message.contains("at 0.01"), "{message}");
    compressor(true).unwrap();
}

/// A gain that takes 600 ms to move, at 96 kHz.
struct SlowGain {
    gain: f64,
    target: f64,
    left: usize,
}

impl StatefulProcessor for SlowGain {
    fn latency(&self) -> Latency {
        Latency::ZERO
    }
    fn tail(&self, _floor: Db) -> Tail {
        Tail::None
    }
    fn is_ramping(&self) -> bool {
        self.left > 0
    }
    fn jump_to_target(&mut self) {
        self.gain = self.target;
        self.left = 0;
    }
    fn is_at_rest(&self) -> bool {
        true
    }
    fn advance(&mut self, frames: Samples) {
        for _ in 0..frames.get().min(self.left) {
            self.step();
        }
    }
    fn reset(&mut self) {
        self.jump_to_target();
    }
}

impl SlowGain {
    fn step(&mut self) {
        if self.left > 0 {
            self.gain += (self.target - self.gain) / self.left as f64;
            self.left -= 1;
        }
    }
}

fn slow_gain(rate: SampleRate) -> Result<(), Failure> {
    check_stateful_processor(
        || SlowGain {
            gain: 1.0,
            target: 1.0,
            left: 0,
        },
        |slow, input, output| {
            for (out, &x) in output.iter_mut().zip(input) {
                slow.step();
                *out = (f64::from(x) * slow.gain) as f32;
            }
        },
    )
    .changes(|slow| {
        slow.target = 0.25;
        slow.left = 57_600;
    })
    .sample_rate(rate)
    .run()
}

#[test]
fn a_second_is_one_at_the_rate_stated() {
    slow_gain(SampleRate::HZ_96000).unwrap();
    let message = failure(slow_gain(SampleRate::HZ_48000));
    assert!(message.contains("still `true` a second"), "{message}");
}

#[test]
#[should_panic(expected = "under what an `f32` output under full scale can show")]
fn a_floor_finer_than_the_output() {
    check_stateful_processor(
        || SlowGain {
            gain: 1.0,
            target: 1.0,
            left: 0,
        },
        |_, input, output| output.copy_from_slice(input),
    )
    .floor(Db::new(-200.0))
    .run()
    .unwrap();
}

/// The frames between the echoes of [`Echoes`].
const ECHO: usize = 4_800;

/// Which answer of [`Echoes`] goes by its output being quiet, which between two echoes it is.
#[derive(Clone, Copy, PartialEq)]
enum GoesByOutput {
    Nothing,
    Rest,
    Tail,
}

/// An echo that halves at each trip.
struct Echoes {
    goes_by_output: GoesByOutput,
    line: Vec<f32>,
    at: usize,
    quiet_in: usize,
    quiet_out: usize,
}

impl StatefulProcessor for Echoes {
    fn latency(&self) -> Latency {
        Latency::ZERO
    }
    fn tail(&self, _floor: Db) -> Tail {
        if self.goes_by_output == GoesByOutput::Tail && self.quiet_out >= 64 {
            Tail::None
        } else {
            // Halved 17 times, what was full scale is under -90 dB.
            Tail::Finite(Samples::new(18 * ECHO))
        }
    }
    fn is_ramping(&self) -> bool {
        false
    }
    fn jump_to_target(&mut self) {}
    fn is_at_rest(&self) -> bool {
        if self.goes_by_output == GoesByOutput::Rest {
            self.quiet_in >= 64 && self.quiet_out >= 64
        } else {
            self.line.iter().all(|&y| y == 0.0)
        }
    }
    fn advance(&mut self, frames: Samples) {
        if frames != Samples::ZERO {
            self.line.fill(0.0);
            self.quiet_in = self.quiet_in.saturating_add(frames.get());
            self.quiet_out = self.quiet_out.saturating_add(frames.get());
        }
    }
    fn reset(&mut self) {
        self.line.fill(0.0);
        self.quiet_in = 64;
        self.quiet_out = 64;
    }
}

fn echoes(goes_by_output: GoesByOutput) -> Result<(), Failure> {
    check_stateful_processor(
        move || Echoes {
            goes_by_output,
            line: vec![0.0; ECHO],
            at: 0,
            quiet_in: 64,
            quiet_out: 64,
        },
        |echo, input, output| {
            for (out, &x) in output.iter_mut().zip(input) {
                *out = echo.line[echo.at];
                let back = x + 0.5 * *out;
                echo.line[echo.at] = if back.abs() < 1e-5 { 0.0 } else { back };
                echo.at = (echo.at + 1) % ECHO;
                echo.quiet_in = if x == 0.0 { echo.quiet_in + 1 } else { 0 };
                echo.quiet_out = if out.abs() < 1e-5 {
                    echo.quiet_out + 1
                } else {
                    0
                };
            }
        },
    )
    .longest(Samples::new(ECHO))
    .run()
}

/// Dense sound never leaves the output quiet while there is more to come; a single burst does.
#[test]
fn an_answer_that_goes_by_a_quiet_output_fails() {
    echoes(GoesByOutput::Nothing).unwrap();
    let rest = failure(echoes(GoesByOutput::Rest));
    assert!(rest.contains("`is_at_rest` is `true`"), "{rest}");
    let tail = failure(echoes(GoesByOutput::Tail));
    assert!(tail.contains("`tail` is too short"), "{tail}");
}

/// An honest ramp of a second is one at a rate that is not whole.
#[test]
fn a_second_at_a_rate_that_is_not_whole_is_rounded_up() {
    let rate = SampleRate::new(44_100.5).expect("over zero");
    check_stateful_processor(
        || SlowGain {
            gain: 1.0,
            target: 1.0,
            left: 0,
        },
        |slow, input, output| {
            for (out, &x) in output.iter_mut().zip(input) {
                slow.step();
                *out = (f64::from(x) * slow.gain) as f32;
            }
        },
    )
    .changes(|slow| {
        slow.target = 0.25;
        slow.left = 44_101;
    })
    .sample_rate(rate)
    .run()
    .unwrap();
}

/// A one-pole whose pole can be moved. Its tail goes by the slowest pole since it was at rest,
/// unless it `forgets` all but the one in force.
struct Pole {
    keep: f64,
    slowest: f64,
    last: f64,
    forgets: bool,
}

impl Pole {
    fn retarget(&mut self, keep: f64) {
        self.keep = keep;
        self.slowest = self.slowest.max(keep);
    }

    fn process(&mut self, input: &[f32], output: &mut [f32]) {
        for (out, &x) in output.iter_mut().zip(input) {
            self.last = self.keep * self.last + (1.0 - self.keep) * f64::from(x);
            if self.last.abs() < 1e-12 {
                self.last = 0.0;
                self.slowest = self.keep;
            }
            *out = self.last as f32;
        }
    }
}

impl StatefulProcessor for Pole {
    fn latency(&self) -> Latency {
        Latency::ZERO
    }
    fn tail(&self, floor: Db) -> Tail {
        let keep = if self.forgets {
            self.keep
        } else {
            self.slowest
        };
        let frames = floor.to_amplitude().get().ln() / keep.ln();
        Tail::Finite(Samples::new(frames.ceil() as usize))
    }
    fn is_ramping(&self) -> bool {
        false
    }
    fn jump_to_target(&mut self) {}
    fn is_at_rest(&self) -> bool {
        self.last == 0.0
    }
    fn advance(&mut self, frames: Samples) {
        if frames != Samples::ZERO {
            self.last = 0.0;
            self.slowest = self.keep;
        }
    }
    fn reset(&mut self) {
        self.last = 0.0;
        self.slowest = self.keep;
    }
}

/// The check of a `Pole` that moves from a fast pole to a slow one, and back if `goes_back`.
fn check_pole(forgets: bool, goes_back: bool) -> Result<(), Failure> {
    let check = check_stateful_processor(
        move || Pole {
            keep: 0.9,
            slowest: 0.9,
            last: 0.0,
            forgets,
        },
        Pole::process,
    )
    .changes(|pole| pole.retarget(0.9999));
    if goes_back {
        check.changes_back(|pole| pole.retarget(0.9)).run()
    } else {
        check.run()
    }
}

/// A tail that forgets a slower pole is true after every change one way: only the way back shows
/// it.
#[test]
fn a_tail_that_forgets_a_slower_setting_shows_on_the_way_back() {
    check_pole(false, true).unwrap();
    check_pole(true, false).unwrap();
    let message = failure(check_pole(true, true));
    assert!(message.contains("`tail` is too short"), "{message}");
}

/// A gain that is heard only once `opens` is called: of the last input, which silence writes over
/// after `TAIL` frames, as it does a delay line. Its `advance` may skip a processor at rest and
/// leave that in place.
struct Line {
    stale: f64,
    is_open: bool,
    silent: usize,
    last: f64,
    leaves_at_rest: bool,
}

impl Line {
    const TAIL: usize = 2_000;

    fn process(&mut self, input: &[f32], output: &mut [f32]) {
        for (out, &x) in output.iter_mut().zip(input) {
            if x == 0.0 {
                self.silent += 1;
                if self.silent >= Self::TAIL {
                    self.stale = 0.0;
                }
            } else {
                self.silent = 0;
                self.stale = f64::from(x);
            }
            self.last = 0.9 * self.last + 0.1 * f64::from(x);
            if self.last.abs() < 1e-6 {
                self.last = 0.0;
            }
            let opened = if self.is_open { self.stale } else { 0.0 };
            *out = (self.last + opened) as f32;
        }
    }
}

impl StatefulProcessor for Line {
    fn latency(&self) -> Latency {
        Latency::ZERO
    }
    fn tail(&self, _floor: Db) -> Tail {
        Tail::Finite(Samples::new(Self::TAIL))
    }
    fn is_ramping(&self) -> bool {
        false
    }
    fn jump_to_target(&mut self) {}
    fn is_at_rest(&self) -> bool {
        self.last == 0.0 && (!self.is_open || self.stale == 0.0)
    }
    fn advance(&mut self, frames: Samples) {
        if frames == Samples::ZERO || (self.leaves_at_rest && self.is_at_rest()) {
            return;
        }
        self.stale = 0.0;
        self.last = 0.0;
    }
    fn reset(&mut self) {
        self.stale = 0.0;
        self.last = 0.0;
    }
}

/// A processor may be at rest long before its tail has run out, and is skipped from there too.
#[test]
fn what_a_skip_at_rest_leaves_behind_is_found() {
    let check = |leaves_at_rest| {
        check_stateful_processor(
            move || Line {
                stale: 0.0,
                is_open: false,
                silent: 0,
                last: 0.0,
                leaves_at_rest,
            },
            Line::process,
        )
        .changes(|line| line.is_open = true)
        .floor(Db::new(-60.0))
        .run()
    };
    check(false).unwrap();
    let message = failure(check(true));
    assert!(message.contains("sounds again"), "{message}");
}
