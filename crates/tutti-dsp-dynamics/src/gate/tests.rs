use tutti_buffers::{BlockMismatch, PlanesMut};
use tutti_dsp_fixtures::{noise, sine};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_dsp_section::{Svf, SvfCoefficients, SvfState};
use tutti_units::{CompressionRatio, Hz, Q};

use super::*;
use crate::testing::{
    CUTS, Rested, amplitude, assert_resumes_as_rested, decibels, exact_floor, flush_frames, linear,
    octaves, render, silence_frames,
};

const RATE: SampleRate = SampleRate::HZ_48000;
const STEPS: Samples = Samples::new(240);

fn times(attack: f64, release: f64) -> Ballistics {
    Ballistics::new(Seconds::new(attack), Seconds::new(release)).unwrap()
}

/// Runs a block with nothing driving a control.
fn still<F: Float>(
    gate: &mut Gate<F>,
    key: Planes<'_, F>,
    block: &mut Block<'_, F>,
) -> Result<(), BlockMismatch> {
    let zeros = vec![F::ZERO; block.frames().get()];
    let zeros = linear(&zeros);
    let signals = GateSignals {
        threshold: zeros,
        attack: zeros,
        release: zeros,
        hold: zeros,
        range: zeros,
    };
    gate.process(signals, key, block)
}

/// The offsets of a whole stream, a frame each: the threshold, the hold and the range added, the
/// times in octaves.
struct Drive<F> {
    threshold: Vec<F>,
    attack: Vec<F>,
    release: Vec<F>,
    hold: Vec<F>,
    range: Vec<F>,
}

impl<F: Float> Drive<F> {
    fn zeros(frames: usize) -> Self {
        let zeros = vec![F::ZERO; frames];
        Self {
            threshold: zeros.clone(),
            attack: zeros.clone(),
            release: zeros.clone(),
            hold: zeros.clone(),
            range: zeros,
        }
    }

    fn all(&mut self) -> [&mut Vec<F>; 5] {
        [
            &mut self.threshold,
            &mut self.attack,
            &mut self.release,
            &mut self.hold,
            &mut self.range,
        ]
    }

    fn signals(&self, range: core::ops::Range<usize>) -> GateSignals<'_, F> {
        GateSignals {
            threshold: linear(&self.threshold[range.clone()]),
            attack: octaves(&self.attack[range.clone()]),
            release: octaves(&self.release[range.clone()]),
            hold: linear(&self.hold[range.clone()]),
            range: linear(&self.range[range]),
        }
    }

    /// The mono `input` through `gate` against `key` under these offsets, in blocks of `cut`.
    fn render(&self, gate: &mut Gate<F>, input: &[F], key: &[F], cut: usize) -> Vec<F> {
        render(ChannelCount::MONO, input, cut, |range, block| {
            gate.process(
                self.signals(range.clone()),
                Planes::mono(&key[range]),
                block,
            )
            .unwrap();
        })
    }
}

/// The gain per frame of a mono gate on a constant 1 against `key` under `drive`.
fn driven_gains(g: &mut Gate<f64>, key: &[f64], drive: &Drive<f64>) -> Vec<f64> {
    drive.render(g, &vec![1.0; key.len()], key, usize::MAX)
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
        still(g, Planes::mono(&key[range]), block).unwrap();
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
        .map(|&d| amplitude(d))
        .collect();
    let gain = gains(&mut g, 0.5, &key);
    let closed = amplitude(-40.0);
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
    let range = amplitude(-40.0);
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
    let closed = amplitude(-40.0);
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
        let key = vec![amplitude(-30.0 - under); 8];
        let gain = gains(&mut g, 1.0, &key);
        let want = (-(3.0 - 1.0) * under).max(-24.0);
        assert!(
            (decibels(gain[7]) - want).abs() < 1e-9,
            "{under}: {}",
            decibels(gain[7])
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
        still(&mut g, Planes::default(), block).unwrap();
    });
    assert!((out[31] - 0.5 * amplitude(-40.0) as f32).abs() < 1e-7);
    let mut open = gate::<f32>(&hard(-144.0, -40.0));
    let out = render(ChannelCount::MONO, &input, usize::MAX, |_, block| {
        still(&mut open, Planes::default(), block).unwrap();
    });
    assert_eq!(out[31], 0.5);
}

/// The detector listens to the signal itself (`block.input()`), to a side-chain, or to nothing, as
/// the caller passes. A signal at -40 dB under a -30 dB threshold is closed to the range's -40 dB
/// on its own key and open on a loud side-chain, and its own key is bit for bit a side-chain that
/// carries a copy of it.
#[test]
fn the_detector_hears_the_signal_itself_or_a_sidechain() {
    let input = vec![amplitude(-40.0); 64];
    let mut own = gate::<f64>(&hard(-30.0, -40.0));
    let on_itself = render(ChannelCount::MONO, &input, usize::MAX, |_, block| {
        still(&mut own, block.input(), block).unwrap();
    });
    assert!((on_itself[63] - amplitude(-40.0) * amplitude(-40.0)).abs() < 1e-12);

    let mut copy = gate::<f64>(&hard(-30.0, -40.0));
    let on_copy = render(ChannelCount::MONO, &input, usize::MAX, |_, block| {
        still(&mut copy, Planes::mono(&input), block).unwrap();
    });
    assert_eq!(on_copy, on_itself);

    let loud = vec![1.0; 64];
    let mut keyed = gate::<f64>(&hard(-30.0, -40.0));
    let on_loud = render(ChannelCount::MONO, &input, usize::MAX, |_, block| {
        still(&mut keyed, Planes::mono(&loud), block).unwrap();
    });
    assert!((on_loud[63] - amplitude(-40.0)).abs() < 1e-12);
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
            (decibels(gain[k]) + 24.0 * (k + 1) as f64 / 240.0).abs() < 1e-9,
            "{k}"
        );
    }
    assert!((decibels(gain[299]) + 24.0).abs() < 1e-9);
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
            still(&mut g, block.input(), block).unwrap();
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
        still(&mut g, Planes::mono(&key), block).unwrap();
    });
    assert!(out.iter().all(|y| y.is_finite()));
    assert!(
        (out[3] - amplitude(-40.0) as f32).abs() < 1e-7,
        "a NaN key is quiet: closed"
    );
    assert!(
        (out[5] - amplitude(-40.0) as f32).abs() < 1e-7,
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
        still(&mut g, Planes::mono(&short), &mut block),
        Err(BlockMismatch::Frames { .. })
    ));
    let mut stereo = gate::<f32>(&hard(-30.0, -40.0));
    stereo.width = ChannelCount::STEREO;
    assert!(matches!(
        still(&mut stereo, Planes::default(), &mut block),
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
            still(&mut g, Planes::mono(&silent[range]), block).unwrap();
        })
    };
    let mut g = Gate::<f32>::new(ChannelCount::MONO, RATE, STEPS);
    let again = render(ChannelCount::MONO, &input, 100, |range, block| {
        g.retarget(&controls(-24.0)).unwrap();
        for bad in [f64::NAN, f64::NEG_INFINITY] {
            assert!(g.retarget(&controls(bad)).is_err());
        }
        still(&mut g, Planes::mono(&silent[range]), block).unwrap();
    });
    assert_eq!(again, once);
    // A closed gate (a silent key, an instant release) is the range: a line over `STEPS` frames.
    assert!((decibels(f64::from(once[59])) + 24.0 * 60.0 / 240.0).abs() < 1e-4);
    assert!((decibels(f64::from(once[599])) + 24.0).abs() < 1e-4);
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
    let closed = amplitude(-40.0);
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
    let key = vec![amplitude(-30.01); 8];
    assert!((decibels(gains(&mut full, 1.0, &key)[7]) - -24.0).abs() < 1e-9);
    assert!(decibels(gains(&mut expander, 1.0, &key)[7]) > -0.1);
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
            let measured = steps_to_close(&gain, amplitude(-60.0), floor);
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
        .map(|n| amplitude(-70.0 + f64::from(n % 1_200) * 0.06))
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

// The rest: where the gate comes to while the key is silent.

/// `frames` frames of a silent key on a constant input.
fn silence<F: Float>(g: &mut Gate<F>, frames: usize) {
    let key = vec![F::ZERO; frames];
    let input = vec![F::ONE; frames];
    render(ChannelCount::MONO, &input, usize::MAX, |range, block| {
        still(g, Planes::mono(&key[range]), block).unwrap();
    });
}

/// `frames` frames of a loud key.
fn loud<F: Float>(g: &mut Gate<F>, frames: usize) {
    let key = vec![F::ONE; frames];
    let input = vec![F::ONE; frames];
    render(ChannelCount::MONO, &input, usize::MAX, |range, block| {
        still(g, Planes::mono(&key[range]), block).unwrap();
    });
}

/// The output of `g` on a tone at -20 dB that is its own key, once the sound is back.
fn sound_back<F: Float>(g: &mut Gate<F>) -> Vec<F> {
    let tone: Vec<F> = sine(2_048, Hz::new(1_000.0), RATE)
        .iter()
        .map(|&x| F::from_design(0.1 * x))
        .collect();
    render(ChannelCount::MONO, &tone, usize::MAX, |_, block| {
        still(g, block.input(), block).unwrap();
    })
}

/// The frames of silence, in steps of 64, until `g` is at rest, or `None` past `limit`.
fn frames_to_rest<F: Float>(g: &mut Gate<F>, limit: usize) -> Option<usize> {
    (0..=limit / 64).find_map(|n| {
        if g.is_at_rest() {
            return Some(n * 64);
        }
        silence(g, 64);
        None
    })
}

/// The gates the rest tests run: one that opens on silence, an expander and a gate proper, each with a
/// hold, with times of 0 and real ones.
fn rest_gates() -> Vec<GateControls> {
    let mut all = Vec::new();
    for (attack, release) in [(0.0, 0.0), (0.002, 0.05), (0.05, 0.002)] {
        for (threshold, ratio) in [(-400.0, None), (-100.0, Some(2.0)), (-30.0, None)] {
            all.push(GateControls {
                times: times(attack, release),
                hold: Seconds::new(0.01),
                ratio: ratio.map(|r| CompressionRatio::new(r).unwrap()),
                ..hard(threshold, -40.0)
            });
        }
    }
    all
}

/// A gate that has run silence until `is_at_rest`, and is then skipped, gives the bits of one that ran
/// the silence on, once the sound is back: for a gate open on silence, an expander and a gate proper,
/// in both floats, under the flush-to-zero the nodes run in.
#[test]
fn a_gate_at_rest_skipped_gives_the_bits_of_rendering_silence() {
    fn check<F: Float>(controls: &GateControls) {
        flush_denormals::with_no_denormals(|| {
            let mut ran = gate::<F>(controls);
            loud(&mut ran, 4_800);
            let cap = silence_frames(ran.tail(exact_floor::<F>())).max(flush_frames(
                controls.times.attack().get(),
                controls.times.release().get(),
            ));
            let rest = frames_to_rest(&mut ran, cap + 64);
            assert!(rest.is_some(), "{controls:?}: not at rest in {cap}");
            let mut skipped = ran.clone();
            silence(&mut ran, 5_003);
            assert!(ran.is_at_rest());
            // Where it came to is its rest: 1 exactly, or within 1e-30 of 0 (the fixed point the pole stops at near the smallest floats).
            let open: f64 = skipped.open.get().into();
            assert!(
                (open - skipped.rest()).abs() < 1e-30,
                "{controls:?}: {open}"
            );
            assert!(
                sound_back(&mut ran) == sound_back(&mut skipped),
                "{controls:?}"
            );
        });
    }
    for controls in rest_gates() {
        check::<f64>(&controls);
        check::<f32>(&controls);
    }
}

/// When `is_at_rest` is true one more frame of silence changes no bit of the gate's state, which its
/// `Debug` shows whole.
#[test]
fn a_silent_frame_changes_nothing_of_a_gate_at_rest() {
    flush_denormals::with_no_denormals(|| {
        for controls in rest_gates() {
            let mut g = gate::<f32>(&controls);
            loud(&mut g, 4_800);
            let cap = silence_frames(g.tail(exact_floor::<f32>())).max(flush_frames(
                controls.times.attack().get(),
                controls.times.release().get(),
            ));
            assert!(frames_to_rest(&mut g, cap + 64).is_some());
            let before = std::format!("{g:?}");
            silence(&mut g, 1);
            assert_eq!(std::format!("{g:?}"), before, "{controls:?}");
        }
    });
}

/// A gate with a hold left is not at rest, though its fraction is: the hold is state a silent frame
/// moves; and one whose range is still ramping is not.
#[test]
fn a_hold_or_a_moving_range_is_not_at_rest() {
    let controls = GateControls {
        hold: Seconds::new(0.01),
        ..hard(-30.0, -40.0)
    };
    let mut g = gate::<f64>(&controls);
    assert!(g.is_at_rest());
    loud(&mut g, 100);
    silence(&mut g, 10);
    assert!(!g.is_at_rest(), "the hold runs");
    silence(&mut g, 500);
    assert!(g.is_at_rest());
    g.retarget(&GateControls {
        range: Db::new(-20.0),
        ..controls
    })
    .unwrap();
    assert!(!g.is_at_rest(), "the range ramps");
}

/// The tail counts the hold and the open fraction's travel to its rest, a gate open on silence
/// included (1 is its rest), and the exact landing is after the tail at -120 dB for a slow attack
/// and inside twice the float's precision.
#[test]
fn the_landing_is_after_the_tail_and_inside_the_cap() {
    let controls = GateControls {
        times: times(0.05, 0.002),
        ..hard(-400.0, -40.0)
    };
    let mut g = gate::<f64>(&controls);
    let tail = g
        .tail(Db::new(-120.0))
        .samples()
        .expect("a finite tail")
        .get();
    let cap = silence_frames(g.tail(exact_floor::<f64>())) + 64;
    let landed = flush_denormals::with_no_denormals(|| frames_to_rest(&mut g, cap + 64));
    let landed = landed.expect("the gate comes to rest");
    assert!(tail < landed && landed <= cap + 64, "{tail} {landed} {cap}");
}

/// `reset` puts the range on its target at once, as it empties the follower: a gate whose range was
/// ramping is not at rest before it and is after, and closes to the new range from the first frame.
#[test]
fn reset_rests_a_ramping_range_on_its_target() {
    let mut g = gate::<f64>(&hard(-30.0, -40.0));
    g.retarget(&hard(-30.0, -20.0)).unwrap();
    assert!(!g.is_at_rest(), "the range ramps");
    g.reset();
    assert!(g.is_at_rest());
    let closed = gains(&mut g, 1.0, &[0.0; 4]);
    assert!(
        closed.iter().all(|&x| (x - amplitude(-20.0)).abs() < 1e-12),
        "{closed:?}"
    );
}

/// The hold starts once the key filter's ring is under the threshold, so the stated tail is the
/// ring, the hold and the release, for the worst key: signed as the filter's response reversed.
#[test]
fn the_tail_covers_the_key_filters_ring_for_the_worst_key() {
    let (cutoff, q) = (Hz::new(100.0), Q::new(16.0).unwrap());
    let section: SvfCoefficients<f64> = Svf::bandpass(cutoff, q, RATE).unwrap().into();
    let mut state = SvfState::default();
    let h: Vec<f64> = (0..120_000)
        .map(|n| section.tick(&mut state, if n == 0 { 1.0 } else { 0.0 }))
        .collect();
    let controls = GateControls {
        key_filter: KeyFilter::BandPass { cutoff, q },
        times: times(0.0, 0.005),
        hold: Seconds::new(0.01),
        ..hard(-130.0, -80.0)
    };
    let fresh = gate::<f64>(&controls);
    let closed = Db::new(-80.0).to_amplitude().get();
    for floor in [Db::new(-60.0), Db::new(-120.0)] {
        let tail = fresh.tail(floor).samples().expect("a finite tail").get();
        for at in [0, tail] {
            let mut key = tutti_dsp_fixtures::ring_longest_input(&h, at, 30_000);
            let lead = key.len();
            key.resize(lead + tail + 2_000, 0.0);
            let gain = gains(&mut fresh.clone(), 1.0, &key);
            let left = gain[lead + tail..]
                .iter()
                .fold(0.0f64, |m, g| m.max((g - closed).abs()));
            assert!(
                left <= floor.to_amplitude().get() * (1.0 - closed),
                "{floor:?} at {at}: {left} after {tail}"
            );
        }
    }
}

/// With a key filter on, a gate whose silence is not what the levels under [`Db::FLOOR`] ask has no
/// tail: one that opens on silence, and an expander that has not reached its range at the floor.
#[test]
fn a_gate_that_moves_under_the_floor_has_no_tail_behind_a_key_filter() {
    let filter = KeyFilter::high_pass(Hz::new(100.0));
    let opens = hard(-150.0, -80.0);
    let expands = GateControls {
        ratio: Some(CompressionRatio::new(2.0).unwrap()),
        ..hard(-143.0, -80.0)
    };
    for controls in [opens, expands] {
        assert_ne!(gate::<f64>(&controls).tail(TAIL_FLOOR), Tail::Unknown);
        let keyed = GateControls {
            key_filter: filter,
            ..controls
        };
        assert_eq!(
            gate::<f64>(&keyed).tail(TAIL_FLOOR),
            Tail::Unknown,
            "{keyed:?}"
        );
    }
    let reaches = GateControls {
        ratio: Some(CompressionRatio::new(2.0).unwrap()),
        key_filter: filter,
        ..hard(-40.0, -80.0)
    };
    assert_ne!(gate::<f64>(&reaches).tail(TAIL_FLOOR), Tail::Unknown);
}

/// A threshold offset is added at its own frame: a key at -20 dB is under a threshold of -30 + 20 dB
/// and over one of -30 + 0 dB, and a step of the offset opens or closes the gate at that frame.
#[test]
fn a_threshold_offset_decides_each_frame() {
    let mut g = gate::<f64>(&hard(-30.0, -40.0));
    let key = [amplitude(-20.0); 7];
    let mut drive = Drive::zeros(7);
    drive.threshold = vec![20.0, 0.0, 0.0, f64::NAN, 20.0, -5.0, 11.0];
    let got = driven_gains(&mut g, &key, &drive);
    let closed = amplitude(-40.0);
    let want = [closed, 1.0, 1.0, 1.0, closed, 1.0, closed];
    for (i, (&got, want)) in got.iter().zip(want).enumerate() {
        assert!((got - want).abs() < 1e-12, "frame {i}: {got}");
    }
}

/// Attack and release offsets in octaves change the step of the open fraction at their frame,
/// following `o += (target - o) (1 - exp(-1 / (tau 2^offset fs)))`; a range offset is added to the
/// ramped range at its frame, and the gain is `range + o (1 - range)`.
#[test]
fn time_and_range_offsets_move_at_their_frame() {
    let (attack, release) = (0.002, 0.004);
    let mut drive = Drive::zeros(600);
    for i in 0..600 {
        let step = [0.0, 1.0, -2.0][i / 50 % 3];
        drive.attack[i] = step;
        drive.release[i] = -step;
        drive.range[i] = [0.0, 10.0, -5.0][i / 70 % 3];
    }
    let mut g = gate::<f64>(&GateControls {
        times: times(attack, release),
        ..hard(-30.0, -40.0)
    });
    let mut key = vec![1.0; 600];
    key[300..].fill(0.0);
    let got = driven_gains(&mut g, &key, &drive);
    let mut open = 0.0f64;
    for i in 0..600 {
        let (target, tau) = if i < 300 {
            (1.0, attack * 2f64.powf(drive.attack[i]))
        } else {
            (0.0, release * 2f64.powf(drive.release[i]))
        };
        open += (target - open) * (1.0 - (-1.0 / (tau * 48_000.0)).exp());
        let range = amplitude(-40.0 + drive.range[i]);
        let want = range + open * (1.0 - range);
        assert!((got[i] - want).abs() < 1e-9, "frame {i}: {} {want}", got[i]);
    }
}

/// A hold offset is added to the hold an open frame starts: with a base hold of 10 frames and the
/// last open frame offset by 20 frames the gate stays open 30 frames after the key falls.
#[test]
fn a_hold_offset_lengthens_the_hold_an_open_frame_starts() {
    let controls = GateControls {
        hold: Seconds::new(10.0 / 48_000.0),
        ..hard(-30.0, -40.0)
    };
    let mut key = vec![0.0; 64];
    key[..5].fill(1.0);
    let open_frames = |drive: &Drive<f64>| {
        let mut g = gate::<f64>(&controls);
        driven_gains(&mut g, &key, drive)
            .iter()
            .filter(|&&y| y == 1.0)
            .count()
    };
    let mut drive = Drive::zeros(64);
    assert_eq!(open_frames(&drive), 5 + 10);
    drive.hold[4] = 20.5 / 48_000.0;
    assert_eq!(open_frames(&drive), 5 + 30);
    // A sum under 0 is no hold.
    drive.hold[4] = -1.0;
    assert_eq!(open_frames(&drive), 5);

    // A hold the offsets started runs out after them, and the tail counts its frames.
    let mut g = gate::<f64>(&controls);
    let mut long = Drive::zeros(8);
    long.hold.fill(1_000.0 / 48_000.0);
    driven_gains(&mut g, &[1.0; 8], &long);
    assert_eq!(g.tail(TAIL_FLOOR), Tail::Unknown);
    driven_gains(&mut g, &[0.0; 1], &Drive::zeros(1));
    let figure = silence_frames(g.tail(TAIL_FLOOR));
    assert!((1_009..1_012).contains(&figure), "{figure}");
}

/// Each sum is clamped into its domain: the threshold into 400 dB either way, the range into 0 to
/// -400 dB.
#[test]
fn the_sums_are_clamped_into_their_domains() {
    let gain = |drive: &Drive<f64>, key: f64| {
        let mut g = gate::<f64>(&hard(-30.0, -40.0));
        driven_gains(&mut g, &[key], drive)[0]
    };
    let mut drive = Drive::zeros(1);
    drive.range[0] = 1e9;
    assert_eq!(gain(&drive, 0.0), 1.0);
    drive.range[0] = -1e9;
    assert!((decibels(gain(&drive, 0.0)) + 400.0).abs() < 1e-9);
    drive.range[0] = 0.0;
    // The threshold at -400 dB: a key of -390 dB is over it, and at 400 dB a key of 390 is under.
    drive.threshold[0] = -1e9;
    assert_eq!(gain(&drive, amplitude(-390.0)), 1.0);
    drive.threshold[0] = 1e9;
    assert!((decibels(gain(&drive, amplitude(390.0))) + 40.0).abs() < 1e-9);
}

/// The offsets of each control, over noise and a key filter: the same bits however the stream is
/// cut, in both floats, and offsets that are not finite give the bits of the loop that reads none.
#[test]
fn varying_offsets_render_the_same_at_any_cut() {
    fn check<F: Float>() {
        let input: Vec<F> = noise(2_000, 5).into_iter().map(F::from_design).collect();
        let key: Vec<F> = noise(2_000, 6).into_iter().map(F::from_design).collect();
        let controls = GateControls {
            times: times(0.0007, 0.003),
            hold: Seconds::new(0.0005),
            ratio: Some(CompressionRatio::new(3.0).unwrap()),
            key_filter: KeyFilter::high_pass(Hz::new(200.0)),
            ..hard(-12.3, -37.0)
        };
        let run = |drive: &Drive<F>, cut: usize| {
            let mut g = gate::<F>(&hard(-30.0, 0.0));
            g.retarget(&controls).unwrap();
            drive.render(&mut g, &input, &key, cut)
        };
        let mut drive = Drive::<F>::zeros(2_000);
        for i in 0..2_000 {
            drive.threshold[i] = F::from_design(((i / 3) % 11) as f64 - 5.0);
            drive.attack[i] = F::from_design(((i / 13) % 3) as f64 - 1.0);
            drive.release[i] = F::from_design(((i / 29) % 3) as f64 - 1.0);
            drive.hold[i] = F::from_design(((i / 101) % 3) as f64 * 1e-4);
            drive.range[i] = F::from_design(((i / 41) % 5) as f64 - 2.0);
        }
        let whole = run(&drive, usize::MAX);
        for cut in [1, 17, 64, 512] {
            assert_eq!(run(&drive, cut), whole, "cut {cut}");
        }
        let mut wild = Drive::<F>::zeros(2_000);
        for signal in wild.all() {
            for (i, x) in signal.iter_mut().enumerate() {
                *x = [F::NAN, F::INFINITY, -F::INFINITY][i % 3];
            }
        }
        assert_eq!(run(&wild, 64), run(&Drive::zeros(2_000), 64));
    }
    check::<f32>();
    check::<f64>();
}

/// A signal shorter than the block is refused, whichever it is, and nothing runs.
#[test]
fn a_short_signal_is_refused_and_nothing_runs() {
    let input = [1.0f64; 32];
    let mut g = gate::<f64>(&hard(-30.0, -40.0));
    for short in 0..5 {
        let mut drive = Drive::zeros(32);
        drive.all()[short].pop();
        let mut output = [7.0f64; 32];
        let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
        let signals = GateSignals {
            threshold: linear(&drive.threshold),
            attack: octaves(&drive.attack),
            release: octaves(&drive.release),
            hold: linear(&drive.hold),
            range: linear(&drive.range),
        };
        assert_eq!(
            g.process(signals, block.input(), &mut block),
            Err(BlockMismatch::Frames {
                expected: Samples::new(32),
                found: Samples::new(31),
            }),
            "signal {short}"
        );
        assert_eq!(output, [7.0; 32]);
    }
}

/// While an offset of the last call moved a control the tail is not known, whichever the control; a
/// call of zeros or a reset gives a figure again.
#[test]
fn the_tail_is_unknown_after_a_call_that_was_driven() {
    let mut g = gate::<f64>(&GateControls {
        times: times(0.001, 0.01),
        ..hard(-30.0, -40.0)
    });
    let figure = g.tail(TAIL_FLOOR);
    assert!(matches!(figure, Tail::Finite(_)));
    for which in 0..5 {
        let mut drive = Drive::zeros(16);
        drive.all()[which][3] = 1.0;
        driven_gains(&mut g, &[0.0; 16], &drive);
        assert_eq!(g.tail(TAIL_FLOOR), Tail::Unknown, "signal {which}");
        driven_gains(&mut g, &[0.0; 16], &Drive::zeros(16));
        assert_eq!(g.tail(TAIL_FLOOR), figure);
        driven_gains(&mut g, &[0.0; 16], &drive);
        g.reset();
        assert_eq!(g.tail(TAIL_FLOOR), figure);
    }
}

/// The range says it is ramping from a retarget that moves it until the frame the ramp lands, and
/// not after a jump.
#[test]
fn the_range_says_it_is_ramping_until_it_lands() {
    let mut g = gate::<f64>(&hard(-30.0, -40.0));
    assert!(!g.is_range_ramping());
    g.retarget(&hard(-30.0, -40.0)).unwrap();
    assert!(!g.is_range_ramping());
    g.retarget(&hard(-30.0, -12.0)).unwrap();
    silence(&mut g, STEPS.get() - 1);
    assert!(g.is_range_ramping());
    silence(&mut g, 1);
    assert!(!g.is_range_ramping());
    g.retarget(&hard(-30.0, -40.0)).unwrap();
    g.jump_to_target();
    assert!(!g.is_range_ramping());
}

#[test]
fn a_signal_resumed_after_the_tail_is_within_the_floor_of_one_that_rested() {
    let floor = Db::new(-100.0);
    let base = GateControls {
        times: times(0.01, 0.02),
        hold: Seconds::new(0.01),
        ..hard(-30.0, -60.0)
    };
    let expander = GateControls {
        ratio: Some(CompressionRatio::new(2.0).unwrap()),
        ..base
    };
    let loud = vec![1.0; 4_800];
    for (what, c) in [("a gate", base), ("an expander", expander)] {
        // Heard with a silent key: the gain left in the gate shows on the signal.
        assert_resumes_as_rested(
            what,
            gate::<f64>(&c),
            gate::<f64>(&c),
            [&loud, &loud, &vec![0.0; loud.len()]],
            (floor, Rested::Unheard),
            Gate::tail,
            |g, input, key| {
                render(ChannelCount::MONO, input, usize::MAX, |range, block| {
                    still(g, Planes::mono(&key[range]), block).unwrap();
                })
            },
        );
    }
}

/// A downward expander's gain is never above 1: at the threshold's amplitude and each of the 4
/// floats either side of it, for thresholds over the whole working span and ratios up to the
/// largest.
fn never_above_unity<F: Float>(amplitude_near: impl Fn(f64, i64) -> F) {
    let thresholds = (0..1_200).map(|i| -100.0 + f64::from(i) * 0.0837);
    let ratios = [1.0, 1.5, 4.0, 1e3, 1e6, 1e8, 1e15, 1e17, f64::MAX];
    for threshold in thresholds {
        for ratio in ratios {
            let controls = GateControls {
                ratio: CompressionRatio::new(ratio),
                ..hard(threshold, -80.0)
            };
            let mut g = gate::<F>(&controls);
            for ulps in -4..=4 {
                let x = [amplitude_near(threshold, ulps)];
                let mut y = [F::ZERO];
                let mut block = Block::new(Planes::mono(&x), PlanesMut::mono(&mut y)).unwrap();
                still(&mut g, Planes::mono(&x), &mut block).unwrap();
                let (got, at): (f64, f64) = (y[0].into(), x[0].into());
                assert!(
                    got <= at,
                    "threshold {threshold} ratio {ratio:e} {ulps} ulp: {got:e} from {at:e}"
                );
            }
        }
    }
}

#[test]
fn an_expanders_gain_is_never_above_unity_at_the_threshold_in_f32() {
    never_above_unity::<f32>(|db, ulps| {
        let at = Db::new(db).to_amplitude().get() as f32;
        f32::from_bits((i64::from(at.to_bits()) + ulps) as u32)
    });
}

#[test]
fn an_expanders_gain_is_never_above_unity_at_the_threshold_in_f64() {
    never_above_unity::<f64>(|db, ulps| {
        let at = Db::new(db).to_amplitude().get();
        f64::from_bits(at.to_bits().wrapping_add_signed(ulps))
    });
}
