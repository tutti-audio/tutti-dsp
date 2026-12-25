use tutti_buffers::{BlockMismatch, Planes, PlanesMut};
use tutti_dsp_fixtures::noise;
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_units::Seconds;

use super::*;
use crate::TransientTime;
use crate::testing::{CUTS, Rested, assert_resumes_as_rested, decibels, linear, render};

const RATE: SampleRate = SampleRate::HZ_48000;
const FAST: f64 = 0.001; // 48 frames
const SLOW: f64 = 0.02; // 960 frames

/// Runs a block with nothing driving an amount.
fn still<F: Float>(
    shaper: &mut TransientShaper<F>,
    block: &mut Block<'_, F>,
) -> Result<(), BlockMismatch> {
    let zeros = vec![F::ZERO; block.frames().get()];
    let zeros = linear(&zeros);
    let signals = TransientSignals {
        attack: zeros,
        sustain: zeros,
    };
    shaper.process(signals, block)
}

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
        still(s, block).unwrap();
    });
    out.iter()
        .zip(input)
        .map(|(&y, &x)| decibels(y / x))
        .collect()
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
        still(&mut s, b).unwrap()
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
        still(&mut s, b).unwrap()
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
            still(&mut s, b).unwrap()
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
        still(&mut s, b).unwrap()
    });
    assert!(out[100].is_nan());
    assert!(out[101..].iter().all(|y| y.is_finite()));
    assert!(decibels(f64::from(out[5_999] / 0.5)).abs() < 0.5);

    let mut s = shaper::<f32>(ChannelCount::MONO, 6.0, 6.0);
    input[100] = f32::INFINITY;
    input[200] = f32::NEG_INFINITY;
    let out = render(ChannelCount::MONO, &input, usize::MAX, |_, b| {
        still(&mut s, b).unwrap()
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
        still(&mut s, &mut block),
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
            still(&mut s, b).unwrap()
        })
    };
    let mut s = TransientShaper::<f32>::new(ChannelCount::MONO, RATE, times, Samples::new(240));
    let again = render(ChannelCount::MONO, &input, 100, |_, b| {
        s.retarget(&controls(9.0, -6.0)).unwrap();
        for bad in [f64::NAN, f64::INFINITY] {
            assert!(s.retarget(&controls(bad, -6.0)).is_err());
            assert!(s.retarget(&controls(9.0, bad)).is_err());
        }
        still(&mut s, b).unwrap();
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
            still(&mut s, block).unwrap();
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

/// A constant input of 1 brings both envelopes to 1; after it stops, both are within `floor` of
/// their level inside the tail, and a step that comes back is within `floor` of what a shaper with
/// no history makes of it once the tail has run and not much before: the tail is no more than half
/// the slow time constant over the silence that takes.
#[test]
fn the_tail_covers_what_the_envelopes_leave_and_is_close_to_it() {
    for floor in [Db::new(-60.0), Db::new(-100.0)] {
        let mut s = shaper_with_times(FAST, SLOW, 240);
        let tail = s.tail(floor).samples().expect("a finite tail").get();
        let lead = vec![1.0; 20_000];
        gains(&mut s, &lead);
        let bound = floor.to_amplitude().get();
        let mut silent = s.clone();
        render(ChannelCount::MONO, &vec![0.0; tail], usize::MAX, |_, b| {
            still(&mut silent, b).unwrap();
        });
        assert!(silent.fast_level.get().max(silent.slow_level.get()) <= bound);

        let step = vec![1.0; 2_400];
        let resumed = |silence: usize| {
            let mut moved = s.clone();
            render(
                ChannelCount::MONO,
                &vec![0.0; silence],
                usize::MAX,
                |_, b| {
                    still(&mut moved, b).unwrap();
                },
            );
            let mut fresh = shaper_with_times(FAST, SLOW, 240);
            let out = |s: &mut TransientShaper<f64>| {
                render(ChannelCount::MONO, &step, usize::MAX, |_, b| {
                    still(s, b).unwrap();
                })
            };
            out(&mut moved)
                .iter()
                .zip(out(&mut fresh))
                .fold(0.0f64, |most, (a, b)| most.max((a - b).abs()))
        };
        assert!(resumed(tail) <= bound, "{floor:?}");
        let slow_frames = (SLOW * RATE.get()) as usize;
        assert!(
            resumed(tail - slow_frames / 2) > bound,
            "{floor:?}: a silence of {tail} frames less half the slow time is already enough"
        );
    }
}

/// A longer time, slow or fast, gives a longer tail, and an amount's ramp
/// that is still moving counts its length.
#[test]
fn a_longer_time_gives_a_longer_tail_and_a_moving_ramp_counts() {
    let tail = |s: &TransientShaper<f64>| s.tail(TAIL_FLOOR).samples().unwrap().get();
    let base = tail(&shaper_with_times(FAST, SLOW, 240));
    assert!(tail(&shaper_with_times(FAST, 2.0 * SLOW, 240)) > base);
    // A slower fast envelope takes a smaller first step when the sound comes back, against which
    // more of the old envelopes is heard.
    assert!(tail(&shaper_with_times(2.0 * FAST, SLOW, 240)) > base);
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

/// The gain per frame of a mono shaper on `input` under attack and sustain offsets, in blocks of
/// `cut`.
fn driven_gains(
    s: &mut TransientShaper<f64>,
    input: &[f64],
    attack: &[f64],
    sustain: &[f64],
    cut: usize,
) -> Vec<f64> {
    render(ChannelCount::MONO, input, cut, |range, block| {
        let signals = TransientSignals {
            attack: linear(&attack[range.clone()]),
            sustain: linear(&sustain[range]),
        };
        s.process(signals, block).unwrap();
    })
    .iter()
    .zip(input)
    .map(|(&y, &x)| decibels(y / x))
    .collect()
}

/// An offset is added to its amount at its own frame: the shaper with an amount of 9 dB and an offset
/// of -5 dB from a frame on gives, from that frame, the gain of a shaper set to 4 dB, and the sum is
/// clamped into 24 dB either way.
#[test]
fn an_amount_offset_is_added_at_its_frame() {
    let input: Vec<f64> = (0..3_000)
        .map(|i| if i < 1_500 { 1.0 } else { 0.01 })
        .collect();
    let zeros = vec![0.0; 3_000];
    let mut attack = zeros.clone();
    attack[100..].fill(-5.0);
    let mut sustain = zeros.clone();
    sustain[2_000..].fill(2.0);
    let run = |a: f64, s: f64| gains(&mut shaper(ChannelCount::MONO, a, s), &input);
    let mut s = shaper::<f64>(ChannelCount::MONO, 9.0, -6.0);
    let got = driven_gains(&mut s, &input, &attack, &sustain, usize::MAX);
    let (base, low) = (run(9.0, -6.0), run(4.0, -4.0));
    assert_eq!(got[..100], base[..100]);
    for i in (100..1_500).chain(2_000..3_000) {
        assert!((got[i] - low[i]).abs() < 1e-9, "frame {i}");
    }
    let huge = vec![1e9; 3_000];
    let mut s = shaper::<f64>(ChannelCount::MONO, 9.0, -6.0);
    let got = driven_gains(&mut s, &input, &huge, &zeros, usize::MAX);
    let top = run(24.0, -6.0);
    assert!((got[10] - top[10]).abs() < 1e-9, "{} {}", got[10], top[10]);
}

/// Moving offsets render the same bits at any cut, offsets that are not finite give the bits of a
/// call that reads none, a short signal is refused, and the tail is not known after a driven call.
#[test]
fn an_offset_signal_is_cut_independent_checked_and_marks_the_tail() {
    let input = noise(2_000, 4);
    let offsets: Vec<f64> = (0..2_000).map(|i| ((i / 7) % 5) as f64 - 2.0).collect();
    let zeros = vec![0.0; 2_000];
    let run = |a: &[f64], b: &[f64], cut: usize| {
        let mut s = shaper::<f64>(ChannelCount::MONO, 9.0, -6.0);
        driven_gains(&mut s, &input, a, b, cut)
    };
    let whole = run(&offsets, &offsets, usize::MAX);
    for cut in [1, 17, 64, 512] {
        assert_eq!(run(&offsets, &offsets, cut), whole, "cut {cut}");
    }
    let wild: Vec<f64> = (0..2_000)
        .map(|i| [f64::NAN, f64::INFINITY, f64::NEG_INFINITY][i % 3])
        .collect();
    assert_eq!(run(&wild, &wild, 64), run(&zeros, &zeros, 64));

    let mut s = shaper::<f64>(ChannelCount::MONO, 9.0, -6.0);
    let figure = s.tail(TAIL_FLOOR);
    let input = [1.0f64; 8];
    let mut output = [7.0f64; 8];
    let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
    for (a, b) in [(7, 8), (8, 7)] {
        let signals = TransientSignals {
            attack: linear(&zeros[..a]),
            sustain: linear(&zeros[..b]),
        };
        assert!(s.process(signals, &mut block).is_err());
    }
    assert_eq!(output, [7.0; 8]);
    for signal in [(true, false), (false, true)] {
        let pick = |on: bool| if on { &offsets[..8] } else { &zeros[..8] };
        driven_gains(&mut s, &input, pick(signal.0), pick(signal.1), usize::MAX);
        assert_eq!(s.tail(TAIL_FLOOR), Tail::Unknown);
        driven_gains(&mut s, &input, &zeros[..8], &zeros[..8], usize::MAX);
        assert_eq!(s.tail(TAIL_FLOOR), figure);
        driven_gains(&mut s, &input, pick(signal.0), pick(signal.1), usize::MAX);
        s.reset();
        assert_eq!(s.tail(TAIL_FLOOR), figure);
    }
}

/// A shaper that has been reset, given new amounts and then advanced gives the bits of one that
/// ran the silence, wherever in the ramps the skip ends; a driven call before it leaves no mark.
#[test]
fn advance_matches_rendering_silence_with_the_amounts_ramping() {
    fn check<F: Float>() {
        let tone: Vec<F> = noise(512, 5)
            .iter()
            .map(|&x| F::from_design(0.5 * x))
            .collect();
        let sound = |s: &mut TransientShaper<F>| {
            render(ChannelCount::MONO, &tone, 61, |_, block| {
                still(s, block).unwrap();
            })
        };
        for skipped in [0usize, 1, 7, 239, 240, 241, 5_003] {
            let mut s = shaper::<F>(ChannelCount::MONO, 9.0, -6.0);
            sound(&mut s);
            s.reset();
            // A call that drove an amount, over silence: the envelopes stay at 0.
            let zeros = [F::ZERO; 4];
            let up = [F::ONE; 4];
            let mut out = [F::ZERO; 4];
            let mut block = Block::new(Planes::mono(&zeros), PlanesMut::mono(&mut out)).unwrap();
            let signals = TransientSignals {
                attack: linear(&up),
                sustain: linear(&zeros),
            };
            s.process(signals, &mut block).unwrap();
            assert_eq!(s.tail(TAIL_FLOOR), Tail::Unknown);
            s.retarget(&TransientControls {
                attack: Db::new(-12.0),
                sustain: Db::new(3.0),
            })
            .unwrap();
            assert!(s.is_ramping());
            let mut ran = s.clone();
            render(
                ChannelCount::MONO,
                &vec![F::ZERO; skipped],
                100,
                |_, block| {
                    still(&mut ran, block).unwrap();
                },
            );
            s.advance(Samples::new(skipped));
            // A skip of no frames is no call of zeros: the driven mark stays.
            assert_eq!(s.is_ramping(), ran.is_ramping(), "{skipped}");
            assert_eq!(s.tail(TAIL_FLOOR), ran.tail(TAIL_FLOOR), "{skipped}");
            assert!(sound(&mut s) == sound(&mut ran), "{skipped}");
        }
    }
    check::<f32>();
    check::<f64>();
}

/// The shaper says it is ramping while either amount moves, each on its own.
#[test]
fn either_amount_moving_is_ramping() {
    for (attack, sustain) in [(3.0, -6.0), (9.0, 3.0)] {
        let mut s = shaper::<f64>(ChannelCount::MONO, 9.0, -6.0);
        assert!(!s.is_ramping());
        s.retarget(&TransientControls {
            attack: Db::new(attack),
            sustain: Db::new(sustain),
        })
        .unwrap();
        assert!(s.is_ramping(), "{attack} {sustain}");
        s.jump_to_target();
        assert!(!s.is_ramping());
    }
}

#[test]
fn a_signal_resumed_after_the_tail_is_within_the_floor_of_one_that_rested() {
    let loud = vec![1.0; 9_600];
    for (what, attack, sustain) in [
        ("a lifted attack", 12.0, -12.0),
        ("a lifted sustain", -12.0, 12.0),
    ] {
        assert_resumes_as_rested(
            what,
            shaper::<f64>(ChannelCount::MONO, attack, sustain),
            shaper::<f64>(ChannelCount::MONO, attack, sustain),
            [&loud, &loud, &loud],
            (Db::new(-100.0), Rested::Unheard),
            TransientShaper::tail,
            |s, input, _| {
                render(ChannelCount::MONO, input, usize::MAX, |_, b| {
                    still(s, b).unwrap();
                })
            },
        );
    }
}
