use core::num::NonZeroUsize;

use tutti_dsp_delay_line::{AllPassFilter, AllPassForm};
use tutti_dsp_fixtures::{dtft_magnitude, impulse, noise};
use tutti_units::AllPassCoefficient;

use super::*;

fn level(delay: usize, gain: f64) -> AllPass {
    AllPass {
        delay: NonZeroUsize::new(delay).unwrap(),
        gain: AllPassCoefficient::new(gain).unwrap(),
    }
}

fn response(nest: &mut NestedAllPass<f64>, frames: usize) -> Vec<f64> {
    impulse::<f64>(frames)
        .into_iter()
        .map(|x| nest.tick(x))
        .collect()
}

/// Closed form of two levels: with `P = z^-D0 (z^-D1 - g1) / (1 - g1 z^-D1)` the response is
/// `-g0` at 0 and `(1 - g0^2) p[n]` below `2 D0`, `p` being `P`'s response: `-g1` at `D0`, then
/// `(1 - g1^2) g1^(k - 1)` at `D0 + k D1`.
#[test]
fn the_impulse_response_of_two_levels_is_the_closed_form() {
    let (d0, d1, g0, g1) = (11, 3, 0.6, -0.4);
    let mut nest = NestedAllPass::<f64>::new(level(d0, g0), &[level(d1, g1)]);
    let h = response(&mut nest, 2 * d0);
    let mut want = vec![0.0; 2 * d0];
    want[0] = -g0;
    want[d0] = (1.0 - g0 * g0) * -g1;
    for k in 1..=(d0 - 1) / d1 {
        want[d0 + k * d1] = (1.0 - g0 * g0) * (1.0 - g1 * g1) * g1.powi(k as i32 - 1);
    }
    tutti_dsp_fixtures::assert_close(&h, &want, 1e-15);
}

/// The nest has unit magnitude at every frequency: the DTFT of its impulse response (rendered until it
/// is far below the precision checked) is one, and so is its energy.
#[test]
fn the_magnitude_response_is_one_at_every_frequency() {
    for levels in [
        vec![level(7, 0.5)],
        vec![level(23, 0.5), level(11, -0.4)],
        vec![
            level(113, 0.7),
            level(41, 0.6),
            level(17, -0.5),
            level(5, 0.3),
        ],
    ] {
        let mut nest = NestedAllPass::<f64>::new(levels[0], &levels[1..]);
        let h = response(&mut nest, 120_000);
        assert!(h[100_000..].iter().all(|y| y.abs() < 1e-12), "{levels:?}");
        let energy: f64 = h.iter().map(|y| y * y).sum();
        assert!((energy - 1.0).abs() < 1e-9, "{levels:?}: {energy}");
        for k in 0..64 {
            let w = core::f64::consts::PI * (k as f64 + 0.37) / 64.0;
            let magnitude = dtft_magnitude(&h, w);
            assert!(
                (magnitude - 1.0).abs() < 1e-9,
                "{levels:?} at {w}: {magnitude}"
            );
        }
    }
}

/// One level is Schroeder's lattice all-pass of `tutti-dsp-delay-line`, bit for bit.
#[test]
fn one_level_is_the_lattice_all_pass() {
    let x = noise(500, 8);
    let mut nest = NestedAllPass::<f64>::new(level(37, 0.62), &[]);
    let mut lattice = AllPassFilter::<f64>::new(
        AllPassForm::Lattice,
        NonZeroUsize::new(37).unwrap(),
        AllPassCoefficient::new(0.62).unwrap(),
    );
    for &s in &x {
        assert_eq!(nest.tick(s), lattice.tick(s));
    }
}

/// The tail is where the rest of the response's magnitudes add up to the floor: no input within
/// full scale sounds over it later, and one frame sooner one could.
#[test]
fn the_tail_covers_whatever_the_input_left() {
    for levels in [
        vec![level(31, 0.5), level(13, 0.4)],
        vec![level(101, 0.8), level(29, -0.7), level(7, 0.6)],
    ] {
        let mut nest = NestedAllPass::<f64>::new(levels[0], &levels[1..]);
        let floor = tutti_units::Db::new(-60.0);
        let Tail::Finite(tail) = nest.tail(floor) else {
            panic!("finite")
        };
        let (tail, floor) = (tail.get(), floor.to_amplitude().get());
        let h = response(&mut nest, 8 * tail + 1_000);
        let rest = |from: usize| h[from..].iter().map(|y| y.abs()).sum::<f64>();
        assert!(
            rest(tail) <= floor && rest(tail - 1) > floor,
            "{levels:?}: {tail}"
        );
        // The input that winds the output up the most at the first frame the tail is over.
        nest.reset();
        let mut block: Vec<f64> = h[tail..].iter().rev().map(|y| y.signum()).collect();
        let input = block.len();
        block.resize(input + 2 * tail, 0.0);
        nest.process(&mut block);
        assert!(
            block[input + tail..].iter().all(|y| y.abs() <= floor),
            "{levels:?}: rings past {tail}"
        );
    }
}

/// At a low floor the frames of a slow decay that are each far under the floor add up to more than
/// it: the response is summed here from its far end.
#[test]
fn the_tail_is_long_enough_at_a_low_floor() {
    let mut nest = NestedAllPass::<f64>::new(level(39, -0.95), &[level(29, 0.98)]);
    let floor = tutti_units::Db::new(-138.0);
    let Tail::Finite(tail) = nest.tail(floor) else {
        panic!("finite")
    };
    let h = response(&mut nest, 3 * tail.get());
    let rest: f64 = h[tail.get()..].iter().rev().map(|y| y.abs()).sum();
    assert!(rest <= floor.to_amplitude().get(), "{tail:?}: {rest:e}");
}

/// A NaN is passed on in the block that wrote it, and the next block starts from silence.
#[test]
fn a_non_finite_input_is_passed_on_and_the_next_block_is_silent() {
    let mut nest = NestedAllPass::<f32>::new(level(9, 0.5), &[level(4, 0.3)]);
    let mut block = [0.0f32; 40];
    block[3] = f32::NAN;
    nest.process(&mut block);
    assert!(block[3..].iter().any(|y| y.is_nan()));
    assert!(nest.is_finite());
    let mut silence = [0.0f32; 40];
    nest.process(&mut silence);
    assert!(silence.iter().all(|&y| y == 0.0));
}

/// A frozen coefficient of a long delay makes no tail it cannot state: a nest too slow to fall in the
/// frames measured has an unbounded tail.
#[test]
fn a_nest_that_does_not_fall_to_the_floor_has_an_unbounded_tail() {
    let nest = NestedAllPass::<f64>::new(level(1, 0.999_999_9), &[]);
    assert_eq!(nest.tail(tutti_units::Db::new(-60.0)), Tail::Unbounded);
}
