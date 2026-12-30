use tutti_buffers::{ChannelIndex, MAX_CHANNELS, Planes, PlanesMut};
use tutti_dsp_fixtures::impulse;
use tutti_units::Gain;

use super::*;

fn tap(delay: f64, gain: f64, channel: usize) -> Tap {
    Tap {
        delay: SampleSpan::new(delay).unwrap(),
        gain: Gain::new(gain),
        channel: ChannelIndex::new(channel).unwrap(),
    }
}

/// `input` (planar, `width` channels) through `er` in blocks of `block`, one vector per output channel.
fn run(er: &mut EarlyReflections<f64>, input: &[f64], width: usize, block: usize) -> Vec<Vec<f64>> {
    let frames = input.len() / width;
    let channels = er.width();
    let mut out = vec![Vec::new(); channels.count()];
    for start in (0..frames).step_by(block) {
        let end = (start + block).min(frames);
        let n = end - start;
        let mut x = Vec::new();
        for c in 0..width {
            x.extend_from_slice(&input[c * frames + start..c * frames + end]);
        }
        let mut y = vec![0.0; channels.count() * n];
        er.process(
            &mut Block::new(
                Planes::new(&x, ChannelCount::clamped(width)).unwrap(),
                PlanesMut::new(&mut y, channels).unwrap(),
            )
            .unwrap(),
        )
        .unwrap();
        for (c, o) in out.iter_mut().enumerate() {
            o.extend_from_slice(&y[c * n..(c + 1) * n]);
        }
    }
    out
}

/// The impulse response of a stage is `h_c[n] = sum of the gains of the taps of channel c at delay
/// n`, whatever the block size: a unit impulse puts exactly each tap's gain at its delay, two taps on
/// one frame add, and a tap at delay 0 is the direct path.
#[test]
fn an_impulse_gives_each_taps_gain_at_its_delay_at_any_block_size() {
    let taps = [
        tap(0.0, 0.25, 0),
        tap(5.0, -0.5, 0),
        tap(5.0, 0.125, 0),
        tap(70.0, 0.75, 1),
        tap(129.0, -1.0, 1),
        tap(200.0, 0.5, 2),
    ];
    let mut want = vec![vec![0.0; 256]; 3];
    for t in &taps {
        want[t.channel.get()][t.delay.get() as usize] += t.gain.get();
    }
    for block in [1, 7, 64, 65, 256] {
        let mut er = EarlyReflections::<f64>::new(&taps).unwrap();
        assert_eq!(er.width().count(), 3);
        assert_eq!(run(&mut er, &impulse(256), 1, block), want, "block {block}");
    }
}

/// A delay `n + f` is the blend of the frames around it: an impulse puts `g (1 - f)` at `n` and
/// `g f` at `n + 1`, and the two weights sum to the tap's gain.
#[test]
fn a_fractional_delay_splits_the_gain_between_the_frames_around_it() {
    let mut er = EarlyReflections::<f64>::new(&[tap(3.25, -0.8, 0)]).unwrap();
    let y = &run(&mut er, &impulse(8), 1, 8)[0];
    assert_eq!((y[3], y[4]), (-0.8 * 0.75, -0.8 * 0.25));
    assert_eq!(y.iter().filter(|v| **v != 0.0).count(), 2);
}

/// The input channels are averaged: a unit step on one of two channels is half a step.
#[test]
fn the_input_channels_are_averaged() {
    let mut er = EarlyReflections::<f64>::new(&[tap(2.0, 1.0, 0)]).unwrap();
    let mut x = vec![1.0; 6];
    x.extend(vec![0.0; 6]);
    let y = &run(&mut er, &x, 2, 6)[0];
    assert_eq!(y, &[0.0, 0.0, 0.5, 0.5, 0.5, 0.5]);
}

/// The tail is the last tap's delay rounded up and a frame (a fractional read spreads it), the
/// width is the highest channel and one, no tap is silence, and past the tail nothing sounds.
/// A reset drops what is in flight.
#[test]
fn the_tail_is_the_last_tap_and_the_width_is_the_highest_channel() {
    let mut er = EarlyReflections::<f64>::new(&[tap(2.0, 1.0, 0), tap(9.5, 1.0, 3)]).unwrap();
    assert_eq!(
        (er.tail(tutti_units::Db::new(-60.0)), er.width().count()),
        (Tail::Finite(Samples::new(11)), 4)
    );
    let y = run(&mut er, &impulse(40), 1, 40);
    assert!(y.iter().all(|c| c[11..].iter().all(|&s| s == 0.0)));
    assert!(y[1].iter().chain(&y[2]).all(|&s| s == 0.0));
    er.reset();
    let mut x = vec![1.0; 3];
    x.extend(vec![0.0; 20]);
    run(&mut er, &x[..3], 1, 3);
    er.reset();
    assert!(
        run(&mut er, &[0.0; 20], 1, 20)
            .iter()
            .all(|c| c.iter().all(|&s| s == 0.0))
    );
    let none = EarlyReflections::<f64>::new(&[]).unwrap();
    assert_eq!(
        (none.tail(tutti_units::Db::new(-60.0)), none.width().count()),
        (Tail::None, 1)
    );
}

/// A tap that cannot run is refused with its index, and a block of another width is refused whole.
#[test]
fn a_tap_that_cannot_run_is_refused_with_its_index() {
    let refusal = |taps: &[Tap]| EarlyReflections::<f32>::new(taps).err();
    assert_eq!(
        refusal(&[tap(1.0, 1.0, 0), tap(1.0, f64::NAN, 0)]),
        Some(EarlyReflectionsError::Gain { index: 1 })
    );
    assert_eq!(
        refusal(&[tap(1.0, 1.0, MAX_CHANNELS)]),
        Some(EarlyReflectionsError::Channel {
            index: 0,
            channel: MAX_CHANNELS
        })
    );
    assert!(matches!(
        refusal(&[tap(2_000_000.0, 1.0, 0)]),
        Some(EarlyReflectionsError::Delay { index: 0, .. })
    ));
    assert_eq!(refusal(&[tap(1_920_000.0, 1.0, 0)]), None);
    let mut er = EarlyReflections::<f32>::new(&[tap(1.0, 1.0, 1)]).unwrap();
    let mut out = [0.0f32; 4];
    let err = er
        .process(&mut Block::new(Planes::mono(&[0.0; 4]), PlanesMut::mono(&mut out)).unwrap())
        .unwrap_err();
    assert!(matches!(err, BlockMismatch::Output { .. }));
}

/// A NaN in the input does not latch: it reaches the taps and leaves the line after `d_max` frames.
#[test]
fn a_non_finite_input_leaves_after_the_longest_delay() {
    let mut er = EarlyReflections::<f64>::new(&[tap(5.0, 1.0, 0), tap(8.0, -1.0, 0)]).unwrap();
    let mut x = vec![0.0; 40];
    x[3] = f64::NAN;
    let y = &run(&mut er, &x, 1, 40)[0];
    assert!(y[3 + 5].is_nan() && y[3 + 8].is_nan());
    assert!(y[3 + 9..].iter().all(|&s| s == 0.0));
}
