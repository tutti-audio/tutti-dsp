use tutti_buffers::{BlockMismatch, Planes, PlanesMut};
use tutti_dsp_fixtures::noise;
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_units::Seconds;

use super::*;
use crate::TransientTime;
use crate::testing::{CUTS, db, render};

const RATE: SampleRate = SampleRate::HZ_48000;
const FAST: f64 = 0.001; // 48 frames
const SLOW: f64 = 0.02; // 960 frames

fn shaper<F: Float>(width: ChannelCount, attack: f64, sustain: f64) -> TransientShaper<F> {
    let time = |t| TransientTime::new(Seconds::new(t)).unwrap();
    let times = TransientTimes::new(time(FAST), time(SLOW)).unwrap();
    let mut s = TransientShaper::new(width, RATE, times, Samples::new(240));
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

/// A NaN or an infinity reads as quiet: it comes out as itself, scaled, and the gain after it is the
/// finite signal's, every frame after it finite.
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
    assert_eq!(s.latency(), Latency::ZERO);
}

/// The amounts' ramps are the ramp's own business: an amount sent again every block does not restart
/// them, and a NaN amount is refused with them left where they were, so the render is the one of a
/// single retarget.
#[test]
fn a_repeated_or_nan_amount_leaves_the_ramps_alone() {
    let controls = |attack, sustain| TransientControls {
        attack: Db::new(attack),
        sustain: Db::new(sustain),
    };
    let input: Vec<f32> = noise(2_000, 4).iter().map(|&x| 0.5 * x as f32).collect();
    let time = |t| TransientTime::new(Seconds::new(t)).unwrap();
    let times = TransientTimes::new(time(FAST), time(SLOW)).unwrap();
    let once = {
        let mut s = TransientShaper::<f32>::new(ChannelCount::MONO, RATE, times, Samples::new(240));
        s.retarget(&controls(9.0, -6.0)).unwrap();
        render(ChannelCount::MONO, &input, 100, |_, b| {
            s.process(b).unwrap()
        })
    };
    let mut s = TransientShaper::<f32>::new(ChannelCount::MONO, RATE, times, Samples::new(240));
    let again = render(ChannelCount::MONO, &input, 100, |_, b| {
        s.retarget(&controls(9.0, -6.0)).unwrap();
        for bad in [f64::NAN, f64::INFINITY] {
            assert!(s.retarget(&controls(bad, -6.0)).is_err());
            assert!(s.retarget(&controls(9.0, bad)).is_err());
        }
        s.process(b).unwrap();
    });
    assert_eq!(again, once);
}

/// `retarget_clamped` takes controls `retarget` accepts exactly as it does, and an amount `retarget`
/// refuses at the nearest edge of its range, with nothing refused.
#[test]
fn retarget_clamped_is_retarget_inside_the_range_and_the_nearest_edge_outside() {
    let input = noise(4_800, 11);
    let render_with = |apply: &dyn Fn(&mut TransientShaper<f64>)| {
        let mut s = shaper::<f64>(ChannelCount::MONO, 0.0, 0.0);
        apply(&mut s);
        s.jump_to_target();
        render(ChannelCount::MONO, &input, usize::MAX, |_, block| {
            s.process(block).unwrap();
        })
    };
    let with = |attack: f64, sustain: f64| TransientControls {
        attack: Db::new(attack),
        sustain: Db::new(sustain),
    };
    for inside in [with(9.0, -6.0), with(24.0, -24.0), with(-24.0, 24.0)] {
        assert_eq!(
            render_with(&|s| s.retarget(&inside).unwrap()),
            render_with(&|s| s.retarget_clamped(&inside)),
        );
    }
    let nan = f64::NAN;
    for (asked, edge) in [
        (with(25.0, 0.0), with(24.0, 0.0)),
        (with(0.0, -1e9), with(0.0, -24.0)),
        (with(-30.0, 99.0), with(-24.0, 24.0)),
        (with(f64::INFINITY, f64::NEG_INFINITY), with(24.0, -24.0)),
        (with(nan, 6.0), with(0.0, 6.0)),
        (with(6.0, nan), with(6.0, 0.0)),
    ] {
        let mut probe = shaper::<f64>(ChannelCount::MONO, 0.0, 0.0);
        assert!(probe.retarget(&asked).is_err(), "{asked:?}");
        assert_eq!(
            render_with(&|s| s.retarget_clamped(&asked)),
            render_with(&|s| s.retarget(&edge).unwrap()),
            "{asked:?}"
        );
    }
}

fn shaper_with_times(fast: f64, slow: f64, steps: usize) -> TransientShaper<f64> {
    let time = |t| TransientTime::new(Seconds::new(t)).unwrap();
    let times = TransientTimes::new(time(fast), time(slow)).unwrap();
    let mut s = TransientShaper::new(ChannelCount::MONO, RATE, times, Samples::new(steps));
    s.retarget(&TransientControls {
        attack: Db::new(6.0),
        sustain: Db::new(-6.0),
    })
    .unwrap();
    s.jump_to_target();
    s
}

/// A constant input of 1 settles both envelopes at 1; after it stops, the frames until both are within
/// `floor` of their level are no more than the tail, and the tail is no more than 3 frames longer (the
/// frame the pole's ceiling adds, and the rounding of the logarithm).
#[test]
fn the_tail_covers_the_fall_of_the_envelopes_and_is_close_to_it() {
    for floor in [Db::new(-60.0), Db::new(-120.0)] {
        let mut s = shaper_with_times(FAST, SLOW, 240);
        let tail = s.tail(floor).samples().expect("a finite tail").get();
        let lead = vec![1.0; 20_000];
        render(ChannelCount::MONO, &lead, usize::MAX, |_, b| {
            s.process(b).unwrap();
        });
        let (fast_at, slow_at) = (s.fast_level.get(), s.slow_level.get());
        assert!((fast_at - 1.0).abs() < 1e-9 && (slow_at - 1.0).abs() < 1e-9);
        let bound = floor.to_amplitude().get();
        let mut measured = None;
        for n in 1..=tail + 16 {
            render(ChannelCount::MONO, &[0.0], usize::MAX, |_, b| {
                s.process(b).unwrap();
            });
            let level = s.fast_level.get().max(s.slow_level.get());
            if measured.is_none() && level <= bound {
                measured = Some(n);
            }
        }
        let measured =
            measured.expect("the envelopes fall within the floor in the frames rendered");
        assert!(measured <= tail, "{floor:?}: {measured} > {tail}");
        assert!(tail <= measured + 3, "{floor:?}: {tail} vs {measured}");
    }
}

/// A longer time constant gives a longer tail, the slower of the two counts, and an amount's ramp that is
/// still moving counts its length.
#[test]
fn a_longer_time_gives_a_longer_tail_and_a_moving_ramp_counts() {
    let tail = |s: &TransientShaper<f64>| s.tail(TAIL_FLOOR).samples().unwrap().get();
    let base = tail(&shaper_with_times(FAST, SLOW, 240));
    assert!(tail(&shaper_with_times(FAST, 2.0 * SLOW, 240)) > base);
    // The fast time is the shorter and does not set the figure.
    assert_eq!(tail(&shaper_with_times(2.0 * FAST, SLOW, 240)), base);
    let mut moving = shaper_with_times(FAST, SLOW, 100_000);
    assert_eq!(tail(&moving), base);
    moving
        .retarget(&TransientControls {
            attack: Db::new(-6.0),
            sustain: Db::new(6.0),
        })
        .unwrap();
    assert_eq!(tail(&moving), 100_000);
}
