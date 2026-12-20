use tutti_buffers::{BlockMismatch, PlanesMut};
use tutti_dsp_fixtures::noise;
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_units::Hz;

use super::*;
use crate::testing::{CUTS, amp, db, render};

const RATE: SampleRate = SampleRate::HZ_48000;
const STEPS: Samples = Samples::new(240);

fn times(attack: f64, release: f64) -> Ballistics {
    Ballistics::new(Seconds::new(attack), Seconds::new(release)).unwrap()
}

fn gate<F: Float>(controls: &GateControls) -> Gate<F> {
    let mut g = Gate::new(ChannelCount::MONO, RATE, STEPS);
    g.retarget(controls).unwrap();
    g.jump_to_target();
    g
}

fn hard(threshold: f64, range: f64) -> GateControls {
    GateControls {
        threshold: Db::new(threshold),
        range: Db::new(range),
        ..GateControls::default()
    }
}

/// Renders a constant input `x` against a `key` through a mono gate and returns the gain per frame.
fn gains(g: &mut Gate<f64>, x: f64, key: &[f64]) -> Vec<f64> {
    let input = vec![x; key.len()];
    render(ChannelCount::MONO, &input, usize::MAX, |range, block| {
        g.process(GateSignals::default(), Planes::mono(&key[range]), block)
            .unwrap();
    })
    .iter()
    .map(|&y| y / x)
    .collect()
}

/// With instant times a key at or over the threshold passes the signal whole and one under it
/// leaves the range's gain, whatever the level under.
#[test]
fn the_gate_is_open_over_the_threshold_and_at_its_range_under_it() {
    let mut g = gate::<f64>(&hard(-30.0, -40.0));
    let key: Vec<f64> = [-10.0, -29.0, -31.0, -80.0, -29.5]
        .iter()
        .map(|&d| amp(d))
        .collect();
    let gain = gains(&mut g, 0.5, &key);
    let closed = amp(-40.0);
    for (got, want) in gain.iter().zip([1.0, 1.0, closed, closed, 1.0]) {
        assert!((got - want).abs() < 1e-12, "{gain:?}");
    }
}

/// The attack and the release are one-pole time constants on the open fraction: after one attack
/// time constant of frames the gate is `1 - 1/e` of the way from closed to open, and after the
/// release time constant it is `1/e` of the way back, the gain being `range + fraction (1 - range)`.
#[test]
fn the_attack_and_release_cover_one_minus_inverse_e_of_the_way() {
    let tau = 480; // 10 ms
    let mut g = gate::<f64>(&GateControls {
        times: times(0.010, 0.010),
        ..hard(-30.0, -40.0)
    });
    let mut key = vec![1.0; 4_000];
    key[2_000..].fill(0.0);
    let gain = gains(&mut g, 1.0, &key);
    let range = amp(-40.0);
    let after = |fraction: f64| range + fraction * (1.0 - range);
    assert!(
        (gain[tau - 1] - after(1.0 - (-1.0f64).exp())).abs() < 1e-9,
        "{}",
        gain[tau - 1]
    );
    // The key falls at frame 2000; one release time constant later the fraction is 1/e of the value it
    // had then, which is the fraction after 2000 - 0 frames of attack (nearly 1).
    let fraction = 1.0 - (-(2_000.0f64) / tau as f64).exp();
    assert!((gain[2_000 + tau - 1] - after(fraction * (-1.0f64).exp())).abs() < 1e-9);
}

/// After the key falls under the threshold the gate holds for exactly `hold` frames (the hold
/// floored to whole frames), then releases.
#[test]
fn the_gate_stays_open_for_the_hold_then_closes() {
    let hold = Seconds::new(0.0025); // 120 frames
    let mut g = gate::<f64>(&GateControls {
        hold,
        ..hard(-30.0, -40.0)
    });
    let mut key = vec![1.0; 500];
    key[100..].fill(0.0);
    let gain = gains(&mut g, 1.0, &key);
    assert!(
        gain[..220].iter().all(|&x| x == 1.0),
        "open through frame 219"
    );
    let closed = amp(-40.0);
    assert!(
        gain[220..].iter().all(|&x| (x - closed).abs() < 1e-12),
        "closed from frame 220"
    );
}

/// A ratio is an expander: a key `u` dB under the threshold has the gain `-(ratio - 1) u`
/// dB, floored at the range, with instant times.
#[test]
fn a_finite_ratio_expands_down_to_the_range() {
    let mut g = gate::<f64>(&GateControls {
        ratio: Some(CompressionRatio::new(3.0).unwrap()),
        ..hard(-30.0, -24.0)
    });
    for under in [1.0, 4.0, 8.0, 12.0, 30.0] {
        let key = vec![amp(-30.0 - under); 8];
        let gain = gains(&mut g, 1.0, &key);
        let want = (-(3.0 - 1.0) * under).max(-24.0);
        assert!(
            (db(gain[7]) - want).abs() < 1e-9,
            "{under}: {}",
            db(gain[7])
        );
    }
}

/// A key nobody feeds is silence: it holds the gate closed. A gate whose threshold is at or under
/// the floor opens on silence.
#[test]
fn an_unconnected_key_holds_the_gate_closed() {
    let mut g = gate::<f32>(&hard(-30.0, -40.0));
    let input = vec![0.5f32; 32];
    let out = render(ChannelCount::MONO, &input, usize::MAX, |_, block| {
        g.process(GateSignals::default(), Planes::default(), block)
            .unwrap();
    });
    assert!((out[31] - 0.5 * amp(-40.0) as f32).abs() < 1e-7);
    let mut open = gate::<f32>(&hard(-144.0, -40.0));
    let out = render(ChannelCount::MONO, &input, usize::MAX, |_, block| {
        open.process(GateSignals::default(), Planes::default(), block)
            .unwrap();
    });
    assert_eq!(out[31], 0.5);
}

/// The detector listens to the signal itself (`block.input()`), to a side-chain, or to nothing, as
/// the caller passes. A signal at -40 dB under a -30 dB threshold is closed to the range's -40 dB
/// on its own key and open on a loud side-chain, and its own key is bit for bit a side-chain that
/// carries a copy of it.
#[test]
fn the_detector_hears_the_signal_itself_or_a_sidechain() {
    let input = vec![amp(-40.0); 64];
    let mut own = gate::<f64>(&hard(-30.0, -40.0));
    let on_itself = render(ChannelCount::MONO, &input, usize::MAX, |_, block| {
        own.process(GateSignals::default(), block.input(), block)
            .unwrap();
    });
    assert!((on_itself[63] - amp(-40.0) * amp(-40.0)).abs() < 1e-12);

    let mut copy = gate::<f64>(&hard(-30.0, -40.0));
    let on_copy = render(ChannelCount::MONO, &input, usize::MAX, |_, block| {
        copy.process(GateSignals::default(), Planes::mono(&input), block)
            .unwrap();
    });
    assert_eq!(on_copy, on_itself);

    let loud = vec![1.0; 64];
    let mut keyed = gate::<f64>(&hard(-30.0, -40.0));
    let on_loud = render(ChannelCount::MONO, &input, usize::MAX, |_, block| {
        keyed
            .process(GateSignals::default(), Planes::mono(&loud), block)
            .unwrap();
    });
    assert!((on_loud[63] - amp(-40.0)).abs() < 1e-12);
}

/// A threshold driven per frame decides each frame: a key at -20 dB is under a -10 dB threshold
/// signal and over a -30 dB one.
#[test]
fn a_driven_threshold_decides_each_frame() {
    let mut g = gate::<f64>(&hard(-60.0, -40.0));
    let key = [amp(-20.0); 6];
    let threshold = [-10.0, -30.0, f64::NAN, -10.0, -30.0];
    let input = vec![1.0; 6];
    let out = render(ChannelCount::MONO, &input, usize::MAX, |range, block| {
        let signals = GateSignals {
            threshold: Some(&threshold),
        };
        g.process(signals, Planes::mono(&key[range]), block)
            .unwrap();
    });
    let closed = amp(-40.0);
    let want = [closed, 1.0, 1.0, closed, 1.0, 1.0];
    for (i, (&got, want)) in out.iter().zip(want).enumerate() {
        assert!((got - want).abs() < 1e-12, "frame {i}: {out:?}");
    }
}

/// The range ramps in a line in dB over the steps it was built with.
#[test]
fn the_range_ramps_over_the_steps() {
    let mut g = gate::<f64>(&hard(-30.0, 0.0));
    g.retarget(&hard(-30.0, -24.0)).unwrap();
    let key = vec![0.0; 300];
    let gain = gains(&mut g, 1.0, &key);
    for k in [0usize, 119, 238] {
        assert!(
            (db(gain[k]) + 24.0 * (k + 1) as f64 / 240.0).abs() < 1e-9,
            "{k}"
        );
    }
    assert!((db(gain[299]) + 24.0).abs() < 1e-9);
}

/// Any cut of the stream into blocks renders the same bits, with the range in flight, a hold and
/// an expander ratio.
#[test]
fn the_output_does_not_depend_on_how_the_stream_is_cut() {
    let input: Vec<f32> = noise(2 * 900, 11).iter().map(|&x| 0.5 * x as f32).collect();
    let render_cut = |cut: usize| {
        let mut g = Gate::<f32>::new(ChannelCount::STEREO, RATE, STEPS);
        let controls = GateControls {
            times: times(0.002, 0.01),
            hold: Seconds::new(0.004),
            ratio: Some(CompressionRatio::new(2.5).unwrap()),
            key_filter: KeyFilter::high_pass(Hz::new(300.0)),
            ..hard(-18.0, -30.0)
        };
        g.retarget(&controls).unwrap();
        g.jump_to_target();
        g.retarget(&GateControls {
            range: Db::new(-50.0),
            ..controls
        })
        .unwrap();
        render(ChannelCount::STEREO, &input, cut, |_, block| {
            g.process(GateSignals::default(), block.input(), block)
                .unwrap();
        })
    };
    let whole = render_cut(usize::MAX);
    let silent = whole.iter().filter(|&&y| y == 0.0).count();
    assert!(silent < whole.len());
    for cut in CUTS {
        assert_eq!(render_cut(cut), whole, "cut {cut}");
    }
}

/// A NaN or an infinity in the key reads as quiet, and nothing latches: the gate after the bad
/// frames follows the finite key.
#[test]
fn a_non_finite_key_sample_does_not_latch() {
    let mut g = gate::<f32>(&hard(-30.0, -40.0));
    let input = vec![1.0f32; 16];
    let mut key = vec![0.5f32; 16];
    key[3] = f32::NAN;
    key[5] = f32::INFINITY;
    let out = render(ChannelCount::MONO, &input, usize::MAX, |_, block| {
        g.process(GateSignals::default(), Planes::mono(&key), block)
            .unwrap();
    });
    assert!(out.iter().all(|y| y.is_finite()));
    assert!(
        (out[3] - amp(-40.0) as f32).abs() < 1e-7,
        "a NaN key is quiet: closed"
    );
    assert!(
        (out[5] - amp(-40.0) as f32).abs() < 1e-7,
        "an infinite key is quiet too: closed"
    );
    assert_eq!(out[15], 1.0);
}

/// A block of another width and a key at another frame count are refused; controls that cannot run
/// are refused by name and change nothing.
#[test]
fn what_cannot_run_is_refused() {
    let mut g = gate::<f32>(&hard(-30.0, -40.0));
    let input = [0.5f32; 16];
    let mut output = [7.0f32; 16];
    let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
    let short = [0.0f32; 4];
    assert!(matches!(
        g.process(GateSignals::default(), Planes::mono(&short), &mut block),
        Err(BlockMismatch::Frames { .. })
    ));
    let mut stereo = gate::<f32>(&hard(-30.0, -40.0));
    stereo.width = ChannelCount::STEREO;
    assert!(matches!(
        stereo.process(GateSignals::default(), Planes::default(), &mut block),
        Err(BlockMismatch::Input { .. })
    ));
    assert!(output.iter().all(|&y| y == 7.0));

    let before = g.design;
    for bad in [
        GateControls {
            range: Db::new(3.0),
            ..GateControls::default()
        },
        GateControls {
            range: Db::new(-401.0),
            ..GateControls::default()
        },
        GateControls {
            range: Db::new(f64::NEG_INFINITY),
            ..GateControls::default()
        },
        GateControls {
            hold: Seconds::new(f64::INFINITY),
            ..GateControls::default()
        },
        GateControls {
            hold: Seconds::new(-1.0),
            ..GateControls::default()
        },
        GateControls {
            threshold: Db::new(f64::NAN),
            ..GateControls::default()
        },
        GateControls {
            key_filter: KeyFilter::high_pass(Hz::new(24_000.0)),
            ..GateControls::default()
        },
    ] {
        assert!(g.retarget(&bad).is_err(), "{bad:?}");
        assert_eq!(g.design, before);
    }
    assert_eq!(g.latency(), Latency::ZERO);
    assert_eq!(g.tail(TAIL_FLOOR), Tail::None);
}

/// The range ramp is the ramp's own business: a range sent again every block does not restart it,
/// and a NaN range is refused with the ramp left where it was, so the render is the one of a single
/// retarget.
#[test]
fn a_repeated_or_nan_range_leaves_the_ramp_alone() {
    let controls = |range| GateControls {
        range: Db::new(range),
        ..GateControls::default()
    };
    let input = vec![1.0f32; 600];
    let silent = vec![0.0f32; 600];
    let once = {
        let mut g = Gate::<f32>::new(ChannelCount::MONO, RATE, STEPS);
        g.retarget(&controls(-24.0)).unwrap();
        render(ChannelCount::MONO, &input, 100, |range, block| {
            g.process(GateSignals::default(), Planes::mono(&silent[range]), block)
                .unwrap();
        })
    };
    let mut g = Gate::<f32>::new(ChannelCount::MONO, RATE, STEPS);
    let again = render(ChannelCount::MONO, &input, 100, |range, block| {
        g.retarget(&controls(-24.0)).unwrap();
        for bad in [f64::NAN, f64::NEG_INFINITY] {
            assert!(g.retarget(&controls(bad)).is_err());
        }
        g.process(GateSignals::default(), Planes::mono(&silent[range]), block)
            .unwrap();
    });
    assert_eq!(again, once);
    // A closed gate (a silent key, an instant release) is the range: a line over `STEPS` frames.
    assert!((db(f64::from(once[59])) + 24.0 * 60.0 / 240.0).abs() < 1e-4);
    assert!((db(f64::from(once[599])) + 24.0).abs() < 1e-4);
}

/// The hold is a whole number of frames, rounded down: a hold of 10.5 frames keeps the gate open
/// through the 10 frames after the one that opened it, and the 11th after it is closed.
#[test]
fn a_hold_of_half_a_frame_more_rounds_down() {
    let mut g = gate::<f64>(&GateControls {
        hold: Seconds::new(10.5 / 48_000.0),
        ..hard(-30.0, -40.0)
    });
    let mut key = vec![0.0f64; 40];
    key[5] = 0.5; // -6 dB: over the threshold
    let gain = gains(&mut g, 1.0, &key);
    let closed = amp(-40.0);
    for (i, &y) in gain.iter().enumerate() {
        let want = if (5..=15).contains(&i) { 1.0 } else { closed };
        assert!((y - want).abs() < 1e-12, "frame {i}: {y} against {want}");
    }
}

/// A ratio of `None` has no limit, as the infinity it replaces: the gate closes fully, to the range,
/// at a key that is 0.01 dB under the threshold, where a ratio of 3 has hardly moved from open.
#[test]
fn a_ratio_of_none_closes_fully_under_the_threshold() {
    let controls = hard(-30.0, -24.0);
    assert_eq!(controls.ratio, None);
    let mut full = gate::<f64>(&controls);
    let mut expander = gate::<f64>(&GateControls {
        ratio: Some(CompressionRatio::new(3.0).unwrap()),
        ..controls
    });
    let key = vec![amp(-30.01); 8];
    assert!((db(gains(&mut full, 1.0, &key)[7]) - -24.0).abs() < 1e-9);
    assert!(db(gains(&mut expander, 1.0, &key)[7]) > -0.1);
}

/// A mono gate over a constant input of 1: the key at `loud` for `lead` frames, then silent. The gate
/// gain at each frame from the first silent one.
fn gain_after_silence(g: &mut Gate<f64>, loud: f64, lead: usize, frames: usize) -> Vec<f64> {
    let key: Vec<f64> = (0..lead + frames)
        .map(|n| if n < lead { loud } else { 0.0 })
        .collect();
    gains(g, 1.0, &key)[lead..].to_vec()
}

/// The steps from the first silent frame until the gain is within `floor` of the closed gain, as a
/// fraction of the distance it had at the moment of silence.
fn steps_to_close(gain: &[f64], closed: f64, floor: Db) -> usize {
    let bound = floor.to_amplitude().get() * (1.0 - closed);
    1 + gain
        .iter()
        .position(|g| (g - closed).abs() <= bound)
        .expect("the gain comes within the floor in the frames rendered")
}

/// After the key goes silent the gate holds, then the gain comes within `floor` of the closed gain
/// inside the tail, which is no more than a few frames longer than the measured count, for a gate
/// and for a downward expander.
#[test]
fn the_tail_covers_the_hold_and_the_release_and_is_close_to_it() {
    for ratio in [None, Some(CompressionRatio::new(2.0).unwrap())] {
        for floor in [Db::new(-60.0), Db::new(-120.0)] {
            let controls = GateControls {
                times: times(0.0, 0.02),
                hold: Seconds::new(0.01),
                ratio,
                ..hard(-30.0, -60.0)
            };
            let mut g = gate::<f64>(&controls);
            let tail = g.tail(floor).samples().expect("a finite tail").get();
            let gain = gain_after_silence(&mut g, 1.0, 64, tail + 16);
            let measured = steps_to_close(&gain, amp(-60.0), floor);
            assert!(measured <= tail, "{ratio:?} {floor:?}: {measured} > {tail}");
            assert!(
                tail <= measured + 3,
                "{ratio:?} {floor:?}: {tail} vs {measured}"
            );
        }
    }
}

/// The hold and the release both lengthen the tail, and a gate that opens on silence has the
/// attack's.
#[test]
fn a_longer_hold_or_release_gives_a_longer_tail_and_a_gate_open_on_silence_follows_the_attack() {
    let tail = |controls: GateControls| {
        gate::<f64>(&controls)
            .tail(TAIL_FLOOR)
            .samples()
            .unwrap()
            .get()
    };
    let base = GateControls {
        times: times(0.5, 0.02),
        hold: Seconds::new(0.01),
        ..hard(-30.0, -60.0)
    };
    let longer_release = GateControls {
        times: times(0.5, 0.04),
        ..base
    };
    let longer_hold = GateControls {
        hold: Seconds::new(0.05),
        ..base
    };
    assert!(tail(longer_release) > tail(base));
    assert!(tail(longer_hold) > tail(base));
    // The attack does not count for a gate that closes on silence.
    let faster_attack = GateControls {
        times: times(0.0, 0.02),
        ..base
    };
    assert_eq!(tail(faster_attack), tail(base));
    // At or under the floor the gate opens on silence, with the attack.
    let opens = |attack: f64| GateControls {
        times: times(attack, 0.02),
        hold: Seconds::new(0.5),
        ..hard(Db::FLOOR.get(), -60.0)
    };
    assert!(tail(opens(0.2)) > tail(opens(0.02)));
    assert_eq!(tail(opens(0.0)), 0);
}

/// `retarget_clamped` takes controls `retarget` accepts exactly as it does, and a threshold, range,
/// hold or key filter `retarget` refuses at the nearest edge of its range, with nothing refused.
#[test]
fn retarget_clamped_is_retarget_inside_the_ranges_and_the_nearest_edge_outside() {
    use tutti_dsp_section::Svf;
    use tutti_units::Q;

    let key: Vec<f64> = (0..4_800)
        .map(|n| amp(-70.0 + f64::from(n % 1_200) * 0.06))
        .collect();
    let render_with = |apply: &dyn Fn(&mut Gate<f64>)| {
        let mut g = Gate::<f64>::new(ChannelCount::MONO, RATE, STEPS);
        apply(&mut g);
        g.jump_to_target();
        (gains(&mut g, 0.5, &key), g.design)
    };
    let base = GateControls {
        times: times(0.001, 0.02),
        hold: Seconds::new(0.005),
        ..hard(-30.0, -40.0)
    };
    let with = |threshold: f64, range: f64, hold: f64, key_filter: KeyFilter| GateControls {
        threshold: Db::new(threshold),
        range: Db::new(range),
        hold: Seconds::new(hold),
        key_filter,
        ..base
    };
    let high = |cutoff: f64| KeyFilter::HighPass {
        cutoff: Hz::new(cutoff),
        q: Q::BUTTERWORTH,
    };
    let nyquist_edge = Svf::<f64>::cutoff_range(RATE).end().get();
    for inside in [
        with(-30.0, -40.0, 0.005, KeyFilter::Off),
        with(-400.0, -400.0, 0.0, high(120.0)),
        with(400.0, 0.0, 10.0, KeyFilter::Off),
    ] {
        assert_eq!(
            render_with(&|g| g.retarget(&inside).unwrap()),
            render_with(&|g| g.retarget_clamped(&inside)),
        );
    }
    let pairs = [
        (
            with(401.0, -40.0, 0.005, KeyFilter::Off),
            with(400.0, -40.0, 0.005, KeyFilter::Off),
        ),
        (
            with(f64::NEG_INFINITY, -40.0, 0.005, KeyFilter::Off),
            with(-400.0, -40.0, 0.005, KeyFilter::Off),
        ),
        (
            with(f64::NAN, -40.0, 0.005, KeyFilter::Off),
            with(0.0, -40.0, 0.005, KeyFilter::Off),
        ),
        (
            with(-30.0, -500.0, 0.005, KeyFilter::Off),
            with(-30.0, -400.0, 0.005, KeyFilter::Off),
        ),
        (
            with(-30.0, 6.0, 0.005, KeyFilter::Off),
            with(-30.0, 0.0, 0.005, KeyFilter::Off),
        ),
        (
            with(-30.0, f64::NAN, 0.005, KeyFilter::Off),
            with(-30.0, 0.0, 0.005, KeyFilter::Off),
        ),
        (
            with(-30.0, -40.0, -1.0, KeyFilter::Off),
            with(-30.0, -40.0, 0.0, KeyFilter::Off),
        ),
        (
            with(-30.0, -40.0, f64::NAN, KeyFilter::Off),
            with(-30.0, -40.0, 0.0, KeyFilter::Off),
        ),
        (
            with(-30.0, -40.0, f64::INFINITY, KeyFilter::Off),
            with(-30.0, -40.0, f64::MAX, KeyFilter::Off),
        ),
        (
            with(-30.0, -40.0, 0.005, high(30_000.0)),
            with(-30.0, -40.0, 0.005, high(nyquist_edge)),
        ),
    ];
    for (asked, edge) in pairs {
        let mut probe = Gate::<f64>::new(ChannelCount::MONO, RATE, STEPS);
        assert!(probe.retarget(&asked).is_err(), "{asked:?}");
        assert_eq!(
            render_with(&|g| g.retarget_clamped(&asked)),
            render_with(&|g| g.retarget(&edge).unwrap()),
            "{asked:?}"
        );
    }
}
