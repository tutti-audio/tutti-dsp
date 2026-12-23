use super::*;
use crate::Position;
use tutti_units::ReadPosition;

fn samples(n: usize) -> Samples {
    Samples::new(n)
}

fn position(count: u64) -> Position {
    Position::new(ReadPosition::new(count))
}

/// A ramp by a rate takes `ceil(distance / rate)` steps from where it is, lands on the
/// target exactly, and is not restarted by a `retarget` at the target it already has;
/// `Fixed(0)` lands at once.
#[test]
fn a_rate_is_a_number_of_steps_from_the_distance() {
    let count = |g: &mut Ramp<f32>| {
        (0..100)
            .take_while(|_| {
                let moved = g.is_moving() && g.from != g.target;
                g.advance(samples(1));
                moved
            })
            .count()
    };
    let mut g = Ramp::new(0.0f32);
    g.retarget_by(2.5, Steps::Rate(1.0));
    assert_eq!(count(&mut g), 3);
    assert_eq!(g.now(), 2.5);
    // The same target again, mid-flight, leaves the ramp where it was: four of its
    // five steps remain.
    g.retarget_by(0.0, Steps::Fixed(samples(5)));
    g.advance(samples(1));
    g.retarget_by(0.0, Steps::Fixed(samples(5)));
    assert_eq!(count(&mut g), 4);
    g.retarget_by(1.5, Steps::Fixed(samples(0)));
    assert_eq!((g.now(), g.is_moving()), (1.5, false));
    // An exact multiple takes exactly that many steps.
    let mut h = Ramp::new(1.0f32);
    h.retarget_by(5.0, Steps::Rate(2.0));
    assert_eq!(count(&mut h), 2);
}

/// A rate of zero is the slowest ramp; a negative one or NaN lands at once.
#[test]
fn a_rate_of_zero_is_the_slowest_ramp_and_a_bad_rate_lands_at_once() {
    let mut slow = Ramp::new(0.0f64);
    slow.retarget_by(1.0, Steps::Rate(0.0));
    assert_eq!(slow.n, u32::MAX);
    for rate in [-1.0, f64::NAN] {
        let mut ramp = Ramp::new(0.0f64);
        ramp.retarget_by(1.0, Steps::Rate(rate));
        assert_eq!((ramp.n, ramp.now()), (0, 1.0), "rate {rate}");
    }
}

/// `value_at(k)` is the closed form `from + (to - from) * k / n` of the definition at every
/// step, the target itself from step `n` on, and the same value whether it is read
/// directly or after stepping there.
#[test]
fn a_step_reads_the_closed_form_and_lands_on_the_target() {
    let mut g = Ramp::new(2.0f32).with_steps(samples(8));
    g.retarget(10.0);
    for k in 0..8usize {
        let want = 2.0 + 8.0 * (k as f32 / 8.0);
        assert_eq!(g.value_at(samples(k)), want, "step {k}");
    }
    assert_eq!(g.value_at(samples(4)), 6.0, "half way from 2 to 10");
    assert_eq!(g.value_at(samples(8)).to_bits(), 10.0f32.to_bits());
    assert_eq!(g.value_at(samples(1_000)), 10.0);
    let direct = g.value_at(samples(5));
    g.advance(samples(5));
    assert_eq!(g.now(), direct);
    g.advance(samples(100));
    assert_eq!((g.k, g.now()), (8, 10.0));
}

/// A new target starts from the current value, not from the old start or target.
#[test]
fn a_retarget_mid_flight_starts_from_the_value_in_flight() {
    let mut g = Ramp::new(0.0f32).with_steps(samples(4));
    g.retarget(4.0);
    g.advance(samples(2));
    g.retarget(0.0);
    assert_eq!(g.value_at(samples(0)), 2.0);
    assert_eq!(g.value_at(samples(2)), 1.0);
}

/// A step count past `u32` is as long as a ramp gets; it does not wrap to a short one.
#[test]
fn a_count_past_u32_saturates() {
    let mut g = Ramp::new(0.0f32);
    g.retarget_in(1.0, samples(usize::MAX));
    assert_eq!(g.n, u32::MAX);
}

/// Of a ramp of `n` steps with `k` taken, the next `n - k - 1` frames blend and the frame of
/// step `n` reads the target; a ramp that starts on its target blends none.
#[test]
fn the_blended_frames_stop_one_short_of_the_last_step() {
    let mut g = Ramp::new(0.0f32).with_steps(samples(16));
    g.retarget(1.0);
    assert_eq!(g.block(samples(64)).blended(), samples(15));
    let mut g = Ramp::new(0.0f32).with_steps(samples(16));
    g.retarget(1.0);
    assert_eq!(g.block(samples(4)).blended(), samples(4));
    g.advance(samples(6));
    // Ten of sixteen steps are taken.
    assert_eq!(g.clone().block(samples(64)).blended(), samples(5));
    g.advance(samples(5));
    assert_eq!(g.block(samples(64)).blended(), samples(0));
    let mut same = Ramp::new(3.0f32).with_steps(samples(16));
    same.retarget(3.0);
    assert_eq!(same.block(samples(64)).blended(), samples(0));
}

/// The frames of a block read steps `1, 2, ..` of the blend, the last of them the target, and
/// the ramp has taken the block's steps when the block returns.
#[test]
fn a_block_reads_the_steps_after_the_taken_ones_and_takes_them() {
    let mut g = Ramp::new(0.0f32).with_steps(samples(4));
    g.retarget(1.0);
    let values: Vec<f32> = g.block(samples(6)).collect();
    assert_eq!(values, [0.25, 0.5, 0.75, 1.0, 1.0, 1.0]);
    assert_eq!((g.k, g.is_moving(), g.now()), (4, false, 1.0));
}

/// A block is a count of frames, whatever it is split into: the values over two blocks are the
/// values over one, so a render does not depend on its block size.
#[test]
fn the_values_do_not_depend_on_how_the_frames_are_split_into_blocks() {
    let whole = {
        let mut g = Ramp::new(-3.0f64).with_steps(samples(37));
        g.retarget(5.0);
        g.block(samples(60)).collect::<Vec<f64>>()
    };
    for split in [1, 7, 16, 36, 37, 38, 59] {
        let mut g = Ramp::new(-3.0f64).with_steps(samples(37));
        g.retarget(5.0);
        let mut parts: Vec<f64> = g.block(samples(split)).collect();
        parts.extend(g.block(samples(60 - split)));
        assert_eq!(parts, whole, "split at {split}");
    }
}

/// A block is a copy: the ramp can be retargeted while its values are still read, and the block's
/// length and target do not change.
#[test]
fn a_block_is_a_copy_of_the_ramp_as_it_was() {
    let mut g = Ramp::new(0.0f32).with_steps(samples(4));
    g.retarget(4.0);
    let block = g.block(samples(2));
    g.retarget(100.0);
    assert_eq!(block.target(), 4.0);
    assert_eq!(block.len(), 2);
    assert_eq!(block.collect::<Vec<_>>(), [1.0, 2.0]);
}

/// `Lerp` lands on the far end to the bit where `a + (b - a) t` would round off it, and `value_at(n)` is
/// the target whatever the blend between.
#[test]
fn a_ramp_lands_on_its_target_to_the_bit() {
    let (a, b) = (1.0e8_f32, 1.0_f32);
    let mut g = Ramp::new(a).with_steps(samples(3));
    g.retarget(b);
    assert_eq!(g.value_at(samples(3)).to_bits(), b.to_bits());
    assert_eq!(g.value_at(samples(0)).to_bits(), a.to_bits());
}

#[test]
fn a_position_ramp_lands_on_the_target_and_reads_the_closed_form_between() {
    let (from, to) = (position(10_u64 << 32), position((30_u64 << 32) + 3));
    let mut ramp = Ramp::new(from);
    ramp.retarget_in(to, samples(8));
    assert_eq!(ramp.value_at(samples(0)), from);
    assert_eq!(ramp.value_at(samples(8)), to);
    // 20 frames and 3 quanta over 8 steps: step 4 is the halfway point, truncated.
    assert_eq!(ramp.value_at(samples(4)).get().get(), (20_u64 << 32) + 1);
    assert_eq!(ramp.value_at(samples(2)).get().get(), 15_u64 << 32);
}

#[test]
fn a_position_ramp_retargeted_by_rate_takes_the_distance_over_the_rate_in_steps() {
    let mut ramp = Ramp::new(position(100_u64 << 32));
    // 20 frames at no more than 0.5 a step: 40 steps.
    ramp.retarget_by(position(120_u64 << 32), Steps::Rate(0.5));
    assert_eq!(ramp.value_at(samples(20)).get().get(), 110_u64 << 32);
    assert!(ramp.value_at(samples(39)).get().get() < (120_u64 << 32));
    assert_eq!(ramp.value_at(samples(40)).get().get(), 120_u64 << 32);
    // A ramp runs backwards too.
    let mut back = Ramp::new(position(100_u64 << 32));
    back.retarget_by(position(90_u64 << 32), Steps::Fixed(samples(10)));
    assert_eq!(back.value_at(samples(5)).get().get(), 95_u64 << 32);
}

/// `jump_to_target` skips the remaining steps: the value is the target, nothing is left to take,
/// and `target` reports it throughout.
#[test]
fn jumping_to_the_target_finishes_the_ramp() {
    let mut g = Ramp::new(0.0f32).with_steps(samples(100));
    g.retarget(8.0);
    g.advance(samples(10));
    assert_eq!(g.target(), 8.0);
    assert!(g.now() < 8.0 && g.is_moving());
    g.jump_to_target();
    assert_eq!((g.now(), g.target(), g.is_moving()), (8.0, 8.0, false));
    assert_eq!(g.block(samples(3)).blended(), samples(0));
}

/// Setting the target a ramp already has leaves it where it is, whichever method sets it: a ramp
/// at rest stays at rest, and one in flight keeps its remaining steps.
#[test]
fn a_target_the_ramp_already_has_leaves_it_as_it_is() {
    let mut rest = Ramp::new(1.0f32).with_steps(samples(50));
    rest.retarget(1.0);
    rest.retarget_in(1.0, samples(9));
    rest.retarget_by(1.0, Steps::Fixed(samples(9)));
    assert_eq!(rest, Ramp::new(1.0f32).with_steps(samples(50)));
    assert!(!rest.is_moving());
    let mut g = Ramp::new(0.0f32).with_steps(samples(8));
    g.retarget(8.0);
    g.advance(samples(2));
    let in_flight = g;
    g.retarget(8.0);
    g.retarget_in(8.0, samples(100));
    g.retarget_by(8.0, Steps::Rate(0.001));
    assert_eq!(g, in_flight);
    assert_eq!(g.now(), 2.0);
}

/// A target that is not finite is ignored by every method, in `f32` and `f64`, and the ramp goes
/// on to the next good target without a frame that is not finite: a NaN or an infinity does not
/// latch.
#[test]
fn a_target_that_is_not_finite_is_ignored() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut g = Ramp::new(0.0f64).with_steps(samples(4));
        g.retarget(bad);
        g.retarget_in(bad, samples(3));
        g.retarget_by(bad, Steps::Fixed(samples(3)));
        g.retarget_by(bad, Steps::Rate(1.0));
        assert_eq!((g.now(), g.target(), g.is_moving()), (0.0, 0.0, false));
        g.retarget(1.0);
        g.advance(samples(2));
        g.retarget(bad);
        let values: Vec<f64> = g.block(samples(4)).collect();
        assert_eq!(values, [0.75, 1.0, 1.0, 1.0], "{bad}");
        let mut f = Ramp::new(0.0f32).with_steps(samples(4));
        f.retarget(bad as f32);
        f.retarget(1.0);
        assert_eq!(
            f.block(samples(4)).collect::<Vec<_>>(),
            [0.25, 0.5, 0.75, 1.0]
        );
    }
}

/// `distance` is the absolute difference of floats and the frames between two positions, and is
/// not finite when an end is not.
#[test]
fn the_distance_is_the_absolute_difference_in_the_values_own_unit() {
    assert_eq!(1.0f32.distance(&-1.5), 2.5);
    assert_eq!(3.0f64.distance(&-1.5), 4.5);
    assert_eq!(
        position(100_u64 << 32).distance(&position(90_u64 << 32)),
        10.0
    );
    assert_eq!(
        position(90_u64 << 32).distance(&position(100_u64 << 32)),
        10.0
    );
    assert!(1.0f64.distance(&f64::NAN).is_nan());
    assert!(1.0f32.distance(&f32::INFINITY).is_infinite());
}

/// A block is fused: once it is exhausted it stays so.
#[test]
fn a_block_that_ended_stays_ended() {
    let mut g = Ramp::new(0.0f32).with_steps(samples(4));
    g.retarget(1.0);
    let mut block = g.block(samples(2));
    assert_eq!(
        (block.next(), block.next(), block.next()),
        (Some(0.25), Some(0.5), None)
    );
    assert_eq!(block.next(), None);
}

/// A ramp over a float `F: Real` with no `Lerp` bound lands exactly on its target, for ends where
/// `a + (b - a) t` would miss it, and reads the start before its first step.
#[test]
fn a_ramp_over_any_real_lands_exactly_on_its_target() {
    fn check<F: Real>(from: F, to: F) {
        let mut ramp = Ramp::new(from).with_steps(samples(7));
        ramp.retarget(to);
        assert_eq!(ramp.value_at(samples(0)), from);
        let last = ramp.block(samples(7)).last().unwrap();
        assert_eq!(last, to);
        assert_eq!(ramp.value_at(samples(7)), to);
    }
    check(1.0e8_f32, 1.0);
    check(1.0e8_f64, 1.0e-3);
    check(-0.3_f32, 0.7);
}

/// `advance` over no frames leaves a ramp as it is, also one sent back to the value it is passing:
/// every value of that ramp is the same, and its steps still count.
#[test]
fn advance_over_no_frames_takes_no_step() {
    let mut g = Ramp::new(0.0f32).with_steps(samples(4));
    g.retarget(1.0);
    g.advance(samples(2));
    g.retarget(0.5);
    assert!(g.is_moving());
    g.advance(samples(0));
    assert!(g.is_moving());
    assert_eq!(g.block(samples(0)).blended(), samples(0));
    assert!(g.is_moving());
    g.advance(samples(1));
    assert!(
        !g.is_moving(),
        "from the value to itself, the first step ends it"
    );
}
