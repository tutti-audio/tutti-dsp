//! `SilenceSkipper` skips only what is done, counts again after a sound and after a change, and
//! never resets.

use tutti_dsp_processor::tutti_units::{Db, Latency, Samples, Tail};
use tutti_dsp_processor::{Input, Ran, SilenceSkipper, StatefulProcessor};

/// What it was asked to do: a tail of 8 frames, and whether it is ramping.
#[derive(Default)]
struct Told {
    latency: u32,
    ramping: bool,
    at_rest: bool,
    advanced: usize,
    resets: usize,
}

impl StatefulProcessor for Told {
    fn latency(&self) -> Latency {
        Latency::from(self.latency)
    }
    fn tail(&self, _floor: Db) -> Tail {
        Tail::Finite(Samples::new(8))
    }
    fn is_ramping(&self) -> bool {
        self.ramping
    }
    fn jump_to_target(&mut self) {
        self.ramping = false;
    }
    fn is_at_rest(&self) -> bool {
        self.at_rest
    }
    fn advance(&mut self, frames: Samples) {
        self.advanced += frames.get();
    }
    fn reset(&mut self) {
        self.resets += 1;
    }
}

fn run(skipper: &mut SilenceSkipper<Told>, input: Input) -> Ran {
    skipper.run(Samples::new(4), input, |_| {})
}

#[test]
fn skips_after_the_tail_and_counts_again() {
    let mut skipper = SilenceSkipper::new(Told::default(), Db::new(-120.0));
    let silent = |skipper: &mut SilenceSkipper<Told>| run(skipper, Input::Silent);
    let (processed, skipped) = (Ran::Processed, Ran::Skipped);
    assert_eq!(silent(&mut skipper), processed);
    assert_eq!(silent(&mut skipper), processed);
    assert_eq!(silent(&mut skipper), skipped);
    assert_eq!(skipper.processor().advanced, 4);

    assert_eq!(run(&mut skipper, Input::Sound), processed);
    assert_eq!(silent(&mut skipper), processed);
    assert_eq!(silent(&mut skipper), processed);
    assert_eq!(silent(&mut skipper), skipped);

    skipper.change(|_| {});
    assert_eq!(silent(&mut skipper), processed);
    assert_eq!(silent(&mut skipper), processed);
    assert_eq!(silent(&mut skipper), skipped);
    assert_eq!(skipper.into_inner().resets, 0);
}

#[test]
fn a_rest_skips_at_once_but_not_a_ramp_or_a_sound() {
    let mut skipper = SilenceSkipper::new(
        Told {
            at_rest: true,
            ..Told::default()
        },
        Db::new(-120.0),
    );
    assert_eq!(run(&mut skipper, Input::Silent), Ran::Skipped);
    assert_eq!(run(&mut skipper, Input::Sound), Ran::Processed);
    skipper.change(|told| told.ramping = true);
    assert_eq!(run(&mut skipper, Input::Silent), Ran::Processed);
}

/// What went in last comes out `latency` frames later, and only then does the tail begin.
#[test]
fn waits_for_the_latency_and_the_tail() {
    let mut skipper = SilenceSkipper::new(
        Told {
            latency: 8,
            ..Told::default()
        },
        Db::new(-120.0),
    );
    for _ in 0..4 {
        assert_eq!(run(&mut skipper, Input::Silent), Ran::Processed);
    }
    assert_eq!(run(&mut skipper, Input::Silent), Ran::Skipped);
}
