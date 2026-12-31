//! Three processors written from the trait's docs alone, each honest and broken: a one-pole, an
//! echo whose delay ramps, and a tremolo with two kinds of ramp.

use tutti_dsp_processor::tutti_units::{Db, Latency, Samples, Tail};
use tutti_dsp_processor::{StatefulProcessor, check_stateful_processor};

const FLOOR: Db = Db::new(-60.0);
/// The echo's longest delay: a second at 48 kHz.
const LINE: usize = 48_000;

#[derive(Clone, Copy, PartialEq)]
enum Lie {
    Nothing,
    TailThreeQuarters,
    TailNothing,
    AlwaysAtRest,
    ResetKeepsLine,
    RampNeverEnds,
    /// `reset` keeps the state once more than 30000 frames of sound have gone in.
    ResetFailsWhenFull,
}

struct OnePole {
    lie: Lie,
    keep: f64,
    target: f64,
    last: f64,
    /// The frames of input that were not 0.
    sounded: usize,
}

impl OnePole {
    fn process(&mut self, input: &[f32], output: &mut [f32]) {
        for (out, &x) in output.iter_mut().zip(input) {
            self.keep = self.target;
            self.sounded += usize::from(x != 0.0);
            self.last = self.keep * self.last + (1.0 - self.keep) * f64::from(x);
            if self.last.abs() < 1e-12 {
                self.last = 0.0;
            }
            *out = self.last as f32;
        }
    }
}

impl StatefulProcessor for OnePole {
    fn latency(&self) -> Latency {
        Latency::ZERO
    }
    fn tail(&self, floor: Db) -> Tail {
        let frames = floor.to_amplitude().get().ln() / self.target.ln();
        let part = if self.lie == Lie::TailThreeQuarters {
            0.75
        } else {
            1.0
        };
        Tail::Finite(Samples::new((frames * part).ceil() as usize))
    }
    fn is_ramping(&self) -> bool {
        false
    }
    fn jump_to_target(&mut self) {
        self.keep = self.target;
    }
    fn is_at_rest(&self) -> bool {
        self.last == 0.0
    }
    fn advance(&mut self, frames: Samples) {
        if frames != Samples::ZERO {
            self.keep = self.target;
            self.last = 0.0;
        }
    }
    fn reset(&mut self) {
        self.keep = self.target;
        if self.lie != Lie::ResetFailsWhenFull || self.sounded <= 30_000 {
            self.last = 0.0;
        }
    }
}

fn one_pole(lie: Lie) {
    slow_pole(lie, 0.999, 0);
}

fn slow_pole(lie: Lie, keep: f64, longest: usize) {
    check_stateful_processor(
        || OnePole {
            lie,
            keep,
            target: keep,
            last: 0.0,
            sounded: 0,
        },
        OnePole::process,
    )
    .changes(|pole| pole.target = 0.99)
    .longest(Samples::new(longest))
    .floor(FLOOR)
    .run()
    .unwrap();
}

/// A delay that glides between lengths, with no feedback.
struct Echo {
    lie: Lie,
    line: Vec<f32>,
    at: usize,
    delay: f64,
    target: f64,
    /// The delay's ramp, in frames of delay a frame.
    step: f64,
    /// The frames since the last input that was not 0.
    quiet: usize,
}

impl Echo {
    fn new(lie: Lie) -> Self {
        Self {
            lie,
            line: vec![0.0; LINE + 1],
            at: 0,
            delay: LINE as f64,
            target: LINE as f64,
            step: 0.0,
            quiet: LINE + 1,
        }
    }

    fn retarget(&mut self, delay: f64) {
        self.target = delay;
        self.step = (delay - self.delay) / 4800.0;
    }

    fn ramp(&mut self) {
        if (self.target - self.delay).abs() <= self.step.abs() {
            self.delay = self.target;
            self.step = 0.0;
        } else {
            self.delay += self.step;
        }
    }

    fn write(&mut self, x: f32) {
        let len = self.line.len();
        self.line[self.at] = x;
        self.at = (self.at + 1) % len;
        self.quiet = if x == 0.0 {
            self.quiet.saturating_add(1)
        } else {
            0
        };
    }

    fn process(&mut self, input: &[f32], output: &mut [f32]) {
        for (out, &x) in output.iter_mut().zip(input) {
            self.ramp();
            self.write(x);
            let len = self.line.len();
            let back = self.delay.floor() as usize;
            let part = (self.delay - back as f64) as f32;
            let read = |back: usize| self.line[(self.at + 2 * len - 1 - back.min(LINE)) % len];
            *out = read(back) * (1.0 - part) + read(back + 1) * part;
        }
    }
}

impl StatefulProcessor for Echo {
    fn latency(&self) -> Latency {
        Latency::ZERO
    }
    fn tail(&self, _floor: Db) -> Tail {
        if self.lie == Lie::TailNothing {
            return Tail::None;
        }
        let longest = self.delay.max(self.target).ceil() as usize;
        Tail::Finite(Samples::new(longest + 1))
    }
    fn is_ramping(&self) -> bool {
        self.delay != self.target
    }
    fn jump_to_target(&mut self) {
        self.delay = self.target;
        self.step = 0.0;
    }
    fn is_at_rest(&self) -> bool {
        self.lie == Lie::AlwaysAtRest || self.quiet > LINE
    }
    fn advance(&mut self, frames: Samples) {
        for _ in 0..frames.get().min(4801) {
            self.ramp();
        }
        for _ in 0..frames.get().min(LINE + 1) {
            self.write(0.0);
        }
    }
    fn reset(&mut self) {
        self.jump_to_target();
        if self.lie != Lie::ResetKeepsLine {
            self.line.fill(0.0);
            self.quiet = LINE + 1;
        }
    }
}

/// `longest` is what the check is told, which may be less than the line.
fn echo(lie: Lie, longest: usize) {
    check_stateful_processor(|| Echo::new(lie), Echo::process)
        .changes(|echo| echo.retarget(24_000.0))
        .longest(Samples::new(longest))
        .floor(FLOOR)
        .run()
        .unwrap();
}

/// A tremolo whose depth ramps in a line, and whose rate closes in on its target by a part of what
/// is left at each frame.
struct Tremolo {
    lie: Lie,
    depth: f64,
    depth_target: f64,
    depth_left: usize,
    step: f64,
    step_target: f64,
    phase: f64,
}

impl Tremolo {
    fn frame(&mut self) -> f64 {
        if self.depth_left > 0 {
            self.depth += (self.depth_target - self.depth) / self.depth_left as f64;
            self.depth_left -= 1;
        }
        self.step += (self.step_target - self.step) * 0.002;
        if self.lie != Lie::RampNeverEnds && (self.step_target - self.step).abs() < 1e-9 {
            self.step = self.step_target;
        }
        self.phase = (self.phase + self.step).fract();
        1.0 - self.depth * self.phase
    }

    fn process(&mut self, input: &[f32], output: &mut [f32]) {
        for (out, &x) in output.iter_mut().zip(input) {
            *out = (f64::from(x) * self.frame()) as f32;
        }
    }
}

impl StatefulProcessor for Tremolo {
    fn latency(&self) -> Latency {
        Latency::ZERO
    }
    fn tail(&self, _floor: Db) -> Tail {
        Tail::None
    }
    fn is_ramping(&self) -> bool {
        self.depth_left > 0 || self.step != self.step_target
    }
    fn jump_to_target(&mut self) {
        self.depth = self.depth_target;
        self.depth_left = 0;
        self.step = self.step_target;
    }
    fn is_at_rest(&self) -> bool {
        true
    }
    fn advance(&mut self, frames: Samples) {
        for _ in 0..frames.get() {
            self.frame();
        }
    }
    fn reset(&mut self) {
        self.jump_to_target();
    }
}

fn tremolo(lie: Lie) {
    check_stateful_processor(
        || Tremolo {
            lie,
            depth: 0.5,
            depth_target: 0.5,
            depth_left: 0,
            step: 1e-4,
            step_target: 1e-4,
            phase: 0.0,
        },
        Tremolo::process,
    )
    .changes(|tremolo| {
        tremolo.depth_target = 1.0;
        tremolo.depth_left = 4800;
        tremolo.step_target = 2e-4;
    })
    .floor(FLOOR)
    .run()
    .unwrap();
}

/// A delay that is all latency: it reports 100 frames of it and no tail, and never says it is at
/// rest. What went in last comes out 100 frames later.
struct Lookahead {
    line: [f32; 100],
    at: usize,
}

impl StatefulProcessor for Lookahead {
    fn latency(&self) -> Latency {
        Latency::from(100_u32)
    }
    fn tail(&self, _floor: Db) -> Tail {
        Tail::None
    }
    fn is_ramping(&self) -> bool {
        false
    }
    fn jump_to_target(&mut self) {}
    fn is_at_rest(&self) -> bool {
        false
    }
    fn advance(&mut self, frames: Samples) {
        if frames != Samples::ZERO {
            self.line = [0.0; 100];
        }
    }
    fn reset(&mut self) {
        self.line = [0.0; 100];
    }
}

#[test]
fn latency_is_not_part_of_the_tail() {
    check_stateful_processor(
        || Lookahead {
            line: [0.0; 100],
            at: 0,
        },
        |delay, input, output| {
            for (out, &x) in output.iter_mut().zip(input) {
                *out = delay.line[delay.at];
                delay.line[delay.at] = x;
                delay.at = (delay.at + 1) % 100;
            }
        },
    )
    .longest(Samples::new(100))
    .floor(FLOOR)
    .run()
    .unwrap();
}

#[test]
fn the_honest_three_pass() {
    one_pole(Lie::Nothing);
    echo(Lie::Nothing, LINE);
    tremolo(Lie::Nothing);
}

#[test]
#[should_panic(expected = "`tail` is too short")]
fn a_one_pole_that_claims_three_quarters_of_its_tail() {
    one_pole(Lie::TailThreeQuarters);
}

/// Without `longest` stated: a second is listened to whatever is claimed.
#[test]
#[should_panic(expected = "`tail` is too short")]
fn an_echo_that_claims_no_tail() {
    echo(Lie::TailNothing, 0);
}

#[test]
#[should_panic(expected = "`is_at_rest` is `true`")]
fn an_echo_that_is_always_at_rest() {
    echo(Lie::AlwaysAtRest, 0);
}

#[test]
#[should_panic(expected = "`reset` is not what long silence is")]
fn an_echo_whose_reset_keeps_the_line() {
    echo(Lie::ResetKeepsLine, 0);
}

#[test]
#[should_panic(expected = "still `true` a second after the change")]
fn a_tremolo_whose_ramp_never_ends() {
    tremolo(Lie::RampNeverEnds);
}

/// The past is as long as `longest` says, so that a line or window has filled.
#[test]
#[should_panic(expected = "`reset` is not what long silence is")]
fn a_fault_that_takes_a_full_line_to_show() {
    slow_pole(Lie::ResetFailsWhenFull, 0.999, 48_000);
}

/// And as long as the tail claimed, 69000 frames here, with nothing said by `longest`.
#[test]
#[should_panic(expected = "`reset` is not what long silence is")]
fn a_fault_that_takes_as_long_as_the_tail_to_show() {
    slow_pole(Lie::ResetFailsWhenFull, 0.9999, 0);
}

#[test]
#[should_panic(expected = "no sound comes out")]
fn a_process_that_writes_silence() {
    check_stateful_processor(
        || OnePole {
            lie: Lie::Nothing,
            keep: 0.999,
            target: 0.999,
            last: 0.0,
            sounded: 0,
        },
        |_, _, output| output.fill(0.0),
    )
    .floor(FLOOR)
    .run()
    .unwrap();
}

#[test]
#[should_panic(expected = "passes everything")]
fn a_floor_over_full_scale() {
    check_stateful_processor(
        || OnePole {
            lie: Lie::Nothing,
            keep: 0.999,
            target: 0.999,
            last: 0.0,
            sounded: 0,
        },
        OnePole::process,
    )
    .floor(Db::new(6.0))
    .run()
    .unwrap();
}
