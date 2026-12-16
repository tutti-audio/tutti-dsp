//! A pole and a follower step per sample without allocating.

use assert_no_alloc::assert_no_alloc;
use tutti_dsp_section::{Follower, OnePole, OnePoleState};
use tutti_units::{Ballistics, SampleRate, Seconds};

#[test]
fn smoothing_and_following_step_without_allocating() {
    let rate = SampleRate::HZ_48000;
    let pole = OnePole::<f32>::from_time_constant(Seconds::new(0.01), rate);
    let follower = Follower::<f32>::new(
        Ballistics::new(Seconds::new(0.001), Seconds::new(0.1)).unwrap(),
        rate,
    );
    let mut smoothed = OnePoleState::ZERO;
    let mut followed = OnePoleState::ZERO;
    assert_no_alloc(|| {
        for i in 0..10_000 {
            let target = if (i / 500) % 2 == 0 { 1.0 } else { 0.0 };
            pole.step(&mut smoothed, target);
            follower.step(&mut followed, target);
        }
    });
    assert!(smoothed.get() > 0.0 && followed.get() > 0.0);
}
