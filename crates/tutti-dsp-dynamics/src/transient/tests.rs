use tutti_buffers::{BlockMismatch, Planes, PlanesMut};
use tutti_dsp_fixtures::noise;

use super::*;
use crate::testing::{CUTS, db, render};

const RATE: SampleRate = SampleRate::HZ_48000;
const FAST: f64 = 0.001; // 48 frames
const SLOW: f64 = 0.02; // 960 frames

fn shaper<F: Float + Lerp>(width: ChannelCount, attack: f64, sustain: f64) -> TransientShaper<F> {
    let mut s = TransientShaper::new(
        width,
        RATE,
        Seconds::new(FAST),
        Seconds::new(SLOW),
        Samples::new(240),
    )
    .unwrap();
    s.retarget(&TransientControls {
        attack: Db::new(attack),
        sustain: Db::new(sustain),
    })
    .unwrap();
    s.jump_to_target();
    s
}

fn gains(s: &mut TransientShaper<f64>, input: &[f64]) -> Vec<f64> {
    let out = render(ChannelCount::MONO, input, usize::MAX, |_, block| {
        s.process(block).unwrap();
    });
    out.iter().zip(input).map(|(&y, &x)| db(y / x)).collect()
}

/// A step from silence to a constant: both envelopes are one-pole rises, `f = 1 - e^(-k / tf)` and
/// `s = 1 - e^(-k / ts)`, so the gain in dB at frame `k` (the envelopes after `k + 1` steps) is
/// `attack * (1 - s / f)` while the fast one leads, which it does throughout.
#[test]
fn the_onset_gain_follows_the_two_envelopes() {
    let mut s = shaper::<f64>(ChannelCount::MONO, 9.0, -6.0);
    let g = gains(&mut s, &vec![1.0; 2_000]);
    for k in [0usize, 10, 47, 200, 960, 1_999] {
        let n = (k + 1) as f64;
        let fast = 1.0 - (-n / 48.0).exp();
        let slow = 1.0 - (-n / 960.0).exp();
        let want = 9.0 * (1.0 - slow / fast);
        assert!(
            (g[k] - want).abs() < 1e-9,
            "frame {k}: {} against {want}",
            g[k]
        );
    }
    // The onset is lifted by most of the attack amount early and by next to nothing once both agree.
    assert!(g[10] > 7.0 && g[1_999] < 1.5);
}

/// A fall of the level from 1 to 0.5: the fast envelope falls first, so the slow one is over it and
/// the sustain amount applies, `sustain * (1 - f / s)`.
#[test]
fn the_decay_gain_follows_the_two_envelopes() {
    let mut s = shaper::<f64>(ChannelCount::MONO, 9.0, -6.0);
    let mut input = vec![1.0; 20_000];
    input[10_000..].fill(0.5);
    let g = gains(&mut s, &input);
    assert!(
        g[9_999].abs() < 1e-3,
        "a steady level changes nothing: {}",
        g[9_999]
    );
    // The envelopes at the fall are the onset's after 10 000 frames, and then fall toward 0.5.
    let (fast0, slow0) = (
        1.0 - (-10_000.0f64 / 48.0).exp(),
        1.0 - (-10_000.0f64 / 960.0).exp(),
    );
    for k in [0usize, 20, 100, 500, 3_000] {
        let n = (k + 1) as f64;
        let fast = 0.5 + (fast0 - 0.5) * (-n / 48.0).exp();
        let slow = 0.5 + (slow0 - 0.5) * (-n / 960.0).exp();
        let want = -6.0 * (1.0 - fast / slow);
        assert!(
            (g[10_000 + k] - want).abs() < 1e-9,
            "frame {k}: {} against {want}",
            g[10_000 + k]
        );
    }
    assert!(g[10_000 + 100] < -1.0, "the decay is cut");
}

/// With both amounts 0 dB the output is the input, bit for bit.
#[test]
fn no_amount_is_no_change() {
    let mut s = shaper::<f32>(ChannelCount::STEREO, 0.0, 0.0);
    let input: Vec<f32> = noise(2 * 700, 2).iter().map(|&x| x as f32).collect();
    let out = render(ChannelCount::STEREO, &input, usize::MAX, |_, b| {
        s.process(b).unwrap()
    });
    assert_eq!(out, input);
}

/// The gain is one for the loudest channel and scales both: a quiet channel beside a loud one is
/// shaped by the loud one's envelopes.
#[test]
fn the_gain_is_linked_across_channels() {
    let mut s = shaper::<f64>(ChannelCount::STEREO, 12.0, 0.0);
    let mut input = vec![1.0; 200];
    input.extend(vec![0.01; 200]);
    let out = render(ChannelCount::STEREO, &input, usize::MAX, |_, b| {
        s.process(b).unwrap()
    });
    for k in [5usize, 50, 150] {
        let ratio = out[200 + k] / out[k] / 0.01;
        assert!((ratio - 1.0).abs() < 1e-12, "frame {k}: {ratio}");
    }
}

/// The amounts ramp in a line over the steps: the gain at the first onset frame moves with them.
#[test]
fn the_amounts_ramp_over_the_steps() {
    let mut s = shaper::<f64>(ChannelCount::MONO, 0.0, 0.0);
    s.retarget(&TransientControls {
        attack: Db::new(12.0),
        sustain: Db::new(0.0),
    })
    .unwrap();
    let g = gains(&mut s, &vec![1.0; 400]);
    for k in [0usize, 59, 119, 239] {
        let n = (k + 1) as f64;
        let fast = 1.0 - (-n / 48.0).exp();
        let slow = 1.0 - (-n / 960.0).exp();
        let want = 12.0 * n / 240.0 * (1.0 - slow / fast);
        assert!(
            (g[k] - want).abs() < 1e-9,
            "frame {k}: {} against {want}",
            g[k]
        );
    }
}

/// Any cut of the stream into blocks renders the same bits, with the amounts in flight.
#[test]
fn the_output_does_not_depend_on_how_the_stream_is_cut() {
    let input: Vec<f32> = noise(2 * 800, 6).iter().map(|&x| x as f32).collect();
    let cut_render = |cut: usize| {
        let mut s = shaper::<f32>(ChannelCount::STEREO, 3.0, -3.0);
        s.retarget(&TransientControls {
            attack: Db::new(12.0),
            sustain: Db::new(6.0),
        })
        .unwrap();
        render(ChannelCount::STEREO, &input, cut, |_, b| {
            s.process(b).unwrap()
        })
    };
    let whole = cut_render(usize::MAX);
    assert!(whole != input);
    for cut in CUTS {
        assert_eq!(cut_render(cut), whole, "cut {cut}");
    }
}

/// A NaN reads as quiet: it comes out as NaN, and the gain after it is the finite signal's. An
/// infinity reads as the largest `f32` level, which the envelopes then take seriously; it comes out
/// as itself, scaled, and every frame after it is finite.
#[test]
fn a_non_finite_sample_does_not_latch() {
    let mut s = shaper::<f32>(ChannelCount::MONO, 6.0, 6.0);
    let mut input = vec![0.5f32; 6_000];
    input[100] = f32::NAN;
    let out = render(ChannelCount::MONO, &input, usize::MAX, |_, b| {
        s.process(b).unwrap()
    });
    assert!(out[100].is_nan());
    assert!(out[101..].iter().all(|y| y.is_finite()));
    assert!(db(f64::from(out[5_999] / 0.5)).abs() < 0.5);

    let mut s = shaper::<f32>(ChannelCount::MONO, 6.0, 6.0);
    input[100] = f32::INFINITY;
    input[200] = f32::NEG_INFINITY;
    let out = render(ChannelCount::MONO, &input, usize::MAX, |_, b| {
        s.process(b).unwrap()
    });
    for (i, y) in out.iter().enumerate() {
        assert_eq!(y.is_finite(), i != 100 && i != 200, "frame {i}: {y}");
    }
}

/// Controls and times that cannot run are refused by name and change nothing; another width is
/// refused.
#[test]
fn what_cannot_run_is_refused() {
    let mut s = shaper::<f32>(ChannelCount::MONO, 3.0, 3.0);
    let before = (s.attack.target(), s.sustain.target());
    for bad in [
        TransientControls {
            attack: Db::new(25.0),
            ..TransientControls::DEFAULT
        },
        TransientControls {
            sustain: Db::new(-25.0),
            ..TransientControls::DEFAULT
        },
        TransientControls {
            attack: Db::new(f64::NAN),
            ..TransientControls::DEFAULT
        },
    ] {
        assert!(s.retarget(&bad).is_err(), "{bad:?}");
        assert_eq!((s.attack.target(), s.sustain.target()), before);
    }
    for (fast, slow) in [(-1.0, 0.1), (0.1, f64::NAN), (f64::INFINITY, 0.1)] {
        assert!(
            TransientShaper::<f32>::new(
                ChannelCount::MONO,
                RATE,
                Seconds::new(fast),
                Seconds::new(slow),
                Samples::new(1)
            )
            .is_err()
        );
    }
    let stereo = [0.0f32; 8];
    let mut out = [7.0f32; 8];
    let mut block = Block::new(
        Planes::new(&stereo, ChannelCount::STEREO).unwrap(),
        PlanesMut::new(&mut out, ChannelCount::STEREO).unwrap(),
    )
    .unwrap();
    assert!(matches!(
        s.process(&mut block),
        Err(BlockMismatch::Input { .. })
    ));
    assert_eq!((s.latency(), s.tail()), (Latency::ZERO, Tail::None));
}
