//! The check passes a processor whose answers are true, and fails each way one can be untrue.

mod reviewed;

use tutti_dsp_processor::tutti_units::{Db, Latency, Samples, Tail};
use tutti_dsp_processor::{ResetsTo, StatefulProcessor, check_stateful_processor};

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
                self.lift += (to - self.lift) * (1.0 - KEEP);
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
    check_stateful_processor(
        || Toy::new(fault),
        Toy::process,
        |toy| toy.retarget(0.25),
        Samples::ZERO,
        Db::new(-60.0),
        ResetsTo::Silence,
    );
}

/// The check of a `Toy` that silence lifts, told that it resets to `resets_to`.
fn check_lifting(fault: Fault, resets_to: ResetsTo) {
    check_stateful_processor(
        || Toy {
            lifts: true,
            ..Toy::new(fault)
        },
        Toy::process,
        |toy| toy.retarget(0.25),
        Samples::ZERO,
        Db::new(-60.0),
        resets_to,
    );
}

/// The check of a `Toy` that keeps what it heard, and so gives no tail.
fn check_keeping(fault: Fault) {
    check_stateful_processor(
        || Toy {
            keeps: true,
            ..Toy::new(fault)
        },
        Toy::process,
        |toy| toy.retarget(0.25),
        Samples::ZERO,
        Db::new(-60.0),
        ResetsTo::New,
    );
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
