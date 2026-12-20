use tutti_buffers::{BlockMismatch, PlanesMut};
use tutti_dsp_fixtures::{noise, sine};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_dsp_section::Svf;
use tutti_units::{CompressionRatio, Hz, Q};

use super::*;
use crate::curve::{CompressorCurve, UpwardCompressorCurve, UpwardExpanderCurve};
use crate::testing::{CUTS, amp, db, render};

const RATE: SampleRate = SampleRate::HZ_48000;
const STEPS: Samples = Samples::new(240);

fn times(attack: f64, release: f64) -> Ballistics {
    Ballistics::new(Seconds::new(attack), Seconds::new(release)).unwrap()
}

type Controls = DynamicsControls<CompressorCurve>;

fn curve(threshold: f64, ratio: f64, knee: f64) -> CompressorCurve {
    CompressorCurve::new(
        Db::new(threshold),
        Some(CompressionRatio::new(ratio).unwrap()),
        Db::new(knee),
    )
    .unwrap()
}

fn controls(threshold: f64, ratio: f64, attack: f64, release: f64) -> Controls {
    DynamicsControls {
        times: times(attack, release),
        ..DynamicsControls::new(curve(threshold, ratio, 0.0))
    }
}

fn compressor<F: Float>(width: ChannelCount, controls: &Controls) -> Dynamics<F, CompressorCurve> {
    let mut c = Dynamics::new(width, RATE, STEPS, controls.curve);
    c.retarget(controls).unwrap();
    c.jump_to_target();
    c
}

/// The gain, in dB, a mono compressor gives a constant input `x` by its own key over `frames`.
fn gains_db(c: &mut Dynamics<f64, CompressorCurve>, x: f64, frames: usize) -> Vec<f64> {
    let input = vec![x; frames];
    render(ChannelCount::MONO, &input, usize::MAX, |_, block| {
        c.process(DynamicsSignals::default(), block.input(), block)
            .unwrap();
    })
    .iter()
    .map(|&y| db(y / x))
    .collect()
}

/// With instant times the gain is the static curve, written out here from its definition
/// (see `curve::tests::knee_curve`) independently of the code: a constant input at `x` dB over a threshold `T` at ratio `R`
/// and knee `W` comes out at the curve's output level. Hard and soft knees, four ratios.
#[test]
fn a_steady_level_comes_out_at_the_static_curve() {
    for (t, r, w) in [
        (-20.0, 4.0, 0.0),
        (-20.0, 4.0, 8.0),
        (-30.0, 2.0, 12.0),
        (-10.0, 20.0, 0.0),
    ] {
        for x_db in [-60.0, -34.0, -26.0, -20.0, -16.0, -6.0, 0.0] {
            let mut c =
                compressor::<f64>(ChannelCount::MONO, &DynamicsControls::new(curve(t, r, w)));
            let x = amp(x_db);
            let out_db = *gains_db(&mut c, x, 8).last().unwrap() + x_db;
            let want = if 2.0 * (x_db - t) < -w || (w == 0.0 && x_db <= t) {
                x_db
            } else if 2.0 * (x_db - t).abs() <= w {
                x_db + (1.0 / r - 1.0) * (x_db - t + w / 2.0).powi(2) / (2.0 * w)
            } else {
                t + (x_db - t) / r
            };
            assert!(
                (out_db - want).abs() < 1e-9,
                "T {t} R {r} W {w} x {x_db}: {out_db} against {want}"
            );
        }
    }
}

/// The attack's time constant: for a step from silence to a level whose reduction is 15 dB, the
/// reduction after one attack time constant of frames is `1 - 1/e` of 15 dB. The release is the
/// same for the fall, measured with a key that goes quiet while the signal is constant.
#[test]
fn the_attack_and_release_cover_one_minus_inverse_e_in_one_time_constant() {
    let tau_frames = 480; // 10 ms at 48 kHz
    let mut c = compressor::<f64>(ChannelCount::MONO, &controls(-20.0, 4.0, 0.010, 0.010));
    let reduction: Vec<f64> = gains_db(&mut c, 1.0, 2 * tau_frames)
        .iter()
        .map(|g| -g)
        .collect();
    let covered = 15.0 * (1.0 - (-1.0f64).exp());
    assert!(
        (reduction[tau_frames - 1] - covered).abs() < 1e-9,
        "{}",
        reduction[tau_frames - 1]
    );
    assert!((reduction[0] - 15.0 * (1.0 - (-1.0f64 / 480.0).exp())).abs() < 1e-9);

    // The release: the key is 0 dB for 5000 frames, then silent; the signal is constant at 0.5.
    let mut c = compressor::<f64>(ChannelCount::MONO, &controls(-20.0, 4.0, 0.0, 0.010));
    let input = vec![0.5f64; 6_000];
    let mut key = vec![1.0f64; 6_000];
    key[5_000..].fill(0.0);
    let out = render(ChannelCount::MONO, &input, usize::MAX, |range, block| {
        c.process(DynamicsSignals::default(), Planes::mono(&key[range]), block)
            .unwrap();
    });
    let reduction = |i: usize| -db(out[i] / 0.5);
    assert!((reduction(4_999) - 15.0).abs() < 1e-9);
    // After one release time constant of frames the reduction has fallen to 1/e of 15 dB.
    assert!((reduction(5_000 + tau_frames - 1) - 15.0 * (-1.0f64).exp()).abs() < 1e-9);
}

/// One gain scales every channel: a loud side drives the reduction of a quiet side too, so the
/// two channels keep their ratio.
#[test]
fn the_gain_is_linked_across_channels() {
    let mut c = compressor::<f32>(ChannelCount::STEREO, &controls(-20.0, 4.0, 0.0, 0.0));
    let mut input = vec![1.0f32; 64];
    input.extend(vec![0.01f32; 64]);
    let out = render(ChannelCount::STEREO, &input, usize::MAX, |_, block| {
        c.process(DynamicsSignals::default(), block.input(), block)
            .unwrap();
    });
    let want = amp(-15.0) as f32;
    assert!((out[63] - want).abs() < 1e-5);
    assert!(
        (out[127] - 0.01 * want).abs() < 1e-7,
        "the quiet channel is reduced as the loud one"
    );
}

/// A key that is not connected is silence and compresses nothing; a key that is wired drives the
/// reduction of a signal that is itself quiet.
#[test]
fn a_sidechain_key_drives_the_reduction_and_none_means_none() {
    let mut c = compressor::<f32>(ChannelCount::MONO, &controls(-20.0, 4.0, 0.0, 0.0));
    let input = vec![0.5f32; 64];
    let none = render(ChannelCount::MONO, &input, usize::MAX, |_, block| {
        c.process(DynamicsSignals::default(), Planes::default(), block)
            .unwrap();
    });
    assert!(
        none.iter().all(|&y| y == 0.5),
        "an unconnected key compresses nothing"
    );
    let key = vec![1.0f32; 64];
    let keyed = render(ChannelCount::MONO, &input, usize::MAX, |_, block| {
        c.process(DynamicsSignals::default(), Planes::mono(&key), block)
            .unwrap();
    });
    assert!((keyed[63] - 0.5 * amp(-15.0) as f32).abs() < 1e-6);
}

/// A threshold driven per frame is the threshold of that frame: the same input with the threshold
/// signal at -20 dB equals the control at -20 dB, and a frame past the signal's end or one that is
/// not finite reads the control.
#[test]
fn a_driven_threshold_is_read_per_frame() {
    let input = vec![1.0f64; 64];
    let mut set = compressor::<f64>(ChannelCount::MONO, &controls(-20.0, 4.0, 0.0, 0.0));
    let want = render(ChannelCount::MONO, &input, usize::MAX, |_, block| {
        set.process(DynamicsSignals::default(), block.input(), block)
            .unwrap();
    });
    let mut driven = compressor::<f64>(ChannelCount::MONO, &controls(0.0, 4.0, 0.0, 0.0));
    let mut threshold = vec![-20.0f64; 64];
    threshold[10] = f64::NAN;
    threshold[20..].fill(-20.0);
    let got = render(ChannelCount::MONO, &input, usize::MAX, |_, block| {
        let signals = DynamicsSignals {
            threshold: Some(&threshold[..40]),
        };
        driven.process(signals, block.input(), block).unwrap();
    });
    // The NaN frame and the frames past the signal read the set threshold of 0 dB: no reduction.
    assert_eq!(got[10], 1.0);
    assert!(got[40..].iter().all(|&y| y == 1.0));
    assert_eq!(got[..10], want[..10]);
    assert_eq!(got[20..40], want[20..40]);
}

/// A makeup ramps to its target over the ramp it was built with and then holds: the gain steps
/// from 0 dB to 6 dB in a line over 240 frames, at frame `k` by `6 k / 240` dB.
#[test]
fn the_makeup_ramps_in_a_line_over_the_ramp() {
    let mut c = compressor::<f64>(ChannelCount::MONO, &controls(0.0, 1.0, 0.0, 0.0));
    c.retarget(&DynamicsControls {
        makeup: Db::new(6.0),
        ..controls(0.0, 1.0, 0.0, 0.0)
    })
    .unwrap();
    let gain = gains_db(&mut c, 0.25, 300);
    for k in [0usize, 59, 119, 238] {
        assert!(
            (gain[k] - 6.0 * (k + 1) as f64 / 240.0).abs() < 1e-9,
            "{k}: {}",
            gain[k]
        );
    }
    assert!((gain[239] - 6.0).abs() < 1e-9 && (gain[299] - 6.0).abs() < 1e-9);
}

/// A key filter keeps what the detector hears under the corner away from it: a 100 Hz key
/// through a 200 Hz Butterworth high-pass is `0.25 / sqrt(1 + 0.0625)` of itself, 12.3 dB down, so
/// the reduction it drives is that of a level 12.3 dB lower. Off, it drives the full reduction.
#[test]
fn a_high_pass_key_filter_takes_the_bass_out_of_what_the_detector_hears() {
    let key: Vec<f64> = sine(48_000, Hz::new(100.0), RATE);
    let reduction = |filter: KeyFilter| {
        let mut c = compressor::<f64>(
            ChannelCount::MONO,
            &DynamicsControls {
                key_filter: filter,
                ..controls(-40.0, 8.0, 0.0, 5.0)
            },
        );
        let input = vec![1.0f64; key.len()];
        let out = render(ChannelCount::MONO, &input, usize::MAX, |range, block| {
            c.process(DynamicsSignals::default(), Planes::mono(&key[range]), block)
                .unwrap();
        });
        -db(out[out.len() - 1])
    };
    let off = reduction(KeyFilter::Off);
    let filtered = reduction(KeyFilter::HighPass {
        cutoff: Hz::new(200.0),
        q: Q::BUTTERWORTH,
    });
    // The instant attack and slow release hold the reduction at the key's peak, 0 dB: 35 dB over -40.
    assert!((off - (1.0 - 1.0 / 8.0) * 40.0).abs() < 0.05, "{off}");
    let level = db(0.25 / (1.0f64 + 0.0625).sqrt());
    let want = (1.0 - 1.0 / 8.0) * (level + 40.0);
    assert!((filtered - want).abs() < 0.2, "{filtered} against {want}");
}

/// Any cut of the stream into blocks renders the same bits, with the makeup in flight and a key
/// filter on.
#[test]
fn the_output_does_not_depend_on_how_the_stream_is_cut() {
    let input: Vec<f32> = noise(2 * 700, 7).iter().map(|&x| 0.8 * x as f32).collect();
    let render_cut = |cut: usize| {
        let mut c = compressor::<f32>(
            ChannelCount::STEREO,
            &DynamicsControls {
                key_filter: KeyFilter::high_pass(Hz::new(120.0)),
                curve: curve(-24.0, 6.0, 6.0),
                ..controls(-24.0, 6.0, 0.003, 0.05)
            },
        );
        c.retarget(&DynamicsControls {
            makeup: Db::new(4.0),
            key_filter: KeyFilter::high_pass(Hz::new(120.0)),
            curve: curve(-24.0, 6.0, 6.0),
            ..controls(-24.0, 6.0, 0.003, 0.05)
        })
        .unwrap();
        render(ChannelCount::STEREO, &input, cut, |_, block| {
            c.process(DynamicsSignals::default(), block.input(), block)
                .unwrap();
        })
    };
    let whole = render_cut(usize::MAX);
    assert!(whole.iter().any(|&y| y != 0.0));
    for cut in CUTS {
        assert_eq!(render_cut(cut), whole, "cut {cut}");
    }
}

/// A NaN or an infinity in the key reads as quiet and never latches: the reduction after it is the
/// reduction of the finite key.
#[test]
fn a_non_finite_key_sample_does_not_latch() {
    let mut c = compressor::<f32>(ChannelCount::MONO, &controls(-20.0, 4.0, 0.0, 0.0));
    let input = vec![1.0f32; 32];
    let mut key = vec![0.5f32; 32];
    key[3] = f32::NAN;
    key[4] = f32::INFINITY;
    key[5] = f32::NEG_INFINITY;
    let out = render(ChannelCount::MONO, &input, usize::MAX, |_, block| {
        c.process(DynamicsSignals::default(), Planes::mono(&key), block)
            .unwrap();
    });
    assert!(out.iter().all(|y| y.is_finite()));
    assert_eq!(
        out[3], 1.0,
        "NaN reads as quiet: no reduction on an instant release"
    );
    assert_eq!(out[4], 1.0, "an infinity reads as quiet too");
    assert_eq!(out[5], 1.0);
    let steady = 10f32.powf(-0.75 * (db(0.5) + 20.0) as f32 / 20.0);
    assert!((out[31] - steady).abs() < 1e-5);
    assert!(
        (out[6] - steady).abs() < 1e-5,
        "the reduction after the bad frames is the finite key's"
    );
}

/// One infinite key sample does not hold the detector. The key sits at the threshold, so the
/// reduction is 0 dB throughout, and the gain stays at unity through and after the infinity even at
/// a release of 100 ms, where a key read as the largest `f32` level (770 dB over the threshold)
/// would hold about 577 dB of reduction and take 0.87 s to let go.
#[test]
fn an_infinite_key_sample_does_not_hold_the_detector() {
    for bad in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        let mut c = compressor::<f32>(ChannelCount::MONO, &controls(-20.0, 4.0, 0.0, 0.1));
        let input = vec![1.0f32; 4_000];
        let mut key = vec![0.1f32; 4_000]; // -20 dB: at the threshold
        key[1_000] = bad;
        let out = render(ChannelCount::MONO, &input, usize::MAX, |_, block| {
            c.process(DynamicsSignals::default(), Planes::mono(&key), block)
                .unwrap();
        });
        for (i, y) in out.iter().enumerate() {
            assert!((y - 1.0).abs() < 1e-6, "{bad} at 1000: frame {i} is {y}");
        }
        assert_eq!(c.take_deepest(), Db::new(0.0), "{bad}");
    }
}

/// A block of other channels than the compressor's, or a key at another frame count, is refused
/// before a sample moves.
#[test]
fn a_block_of_another_shape_is_refused() {
    let mut c = compressor::<f32>(ChannelCount::STEREO, &controls(-20.0, 4.0, 0.0, 0.0));
    let input = [0.5f32; 16];
    let mut output = [7.0f32; 16];
    let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
    assert!(matches!(
        c.process(DynamicsSignals::default(), Planes::default(), &mut block),
        Err(BlockMismatch::Input { .. })
    ));
    let mut c = compressor::<f32>(ChannelCount::MONO, &controls(-20.0, 4.0, 0.0, 0.0));
    let key = [0.0f32; 9];
    assert!(matches!(
        c.process(DynamicsSignals::default(), Planes::mono(&key), &mut block),
        Err(BlockMismatch::Frames { .. })
    ));
    assert!(output.iter().all(|&y| y == 7.0));
}

/// Controls that cannot run are refused by name and change nothing; the key filter's cutoff is
/// refused where the rate cannot place it. A threshold, ratio or knee that cannot run never gets as
/// far: the curve that carries them refuses them when it is built.
#[test]
fn controls_that_cannot_run_are_refused_and_leave_the_compressor_as_it_was() {
    let mut c = compressor::<f32>(ChannelCount::MONO, &controls(-20.0, 4.0, 0.0, 0.0));
    let before = c.design;
    let bad = [
        Controls {
            makeup: Db::new(401.0),
            ..Controls::default()
        },
        Controls {
            makeup: Db::new(f64::NAN),
            ..Controls::default()
        },
        Controls {
            key_filter: KeyFilter::high_pass(Hz::new(30_000.0)),
            ..Controls::default()
        },
    ];
    for controls in &bad {
        assert!(c.retarget(controls).is_err(), "{controls:?}");
        assert_eq!(c.design, before);
    }
    assert!(matches!(c.retarget(&bad[2]), Err(ControlsError::Design(_))));
    assert!(
        CompressorCurve::new(
            Db::new(f64::NAN),
            Some(CompressionRatio::new(4.0).unwrap()),
            Db::new(0.0)
        )
        .is_err()
    );
}

/// The reduction meter reads the deepest reduction and clears.
#[test]
fn the_meter_reads_the_deepest_reduction_and_clears() {
    let mut c = compressor::<f64>(ChannelCount::MONO, &controls(-20.0, 4.0, 0.0, 0.0));
    gains_db(&mut c, 1.0, 16);
    assert!((c.take_deepest().get() - 15.0).abs() < 1e-9);
    assert_eq!(c.take_deepest(), Db::UNITY);
    assert_eq!(c.latency(), Latency::ZERO);
    assert_eq!(c.tail(TAIL_FLOOR), Tail::None);
}

/// The makeup ramp is the ramp's own business: a makeup sent again every block does not restart it,
/// and a NaN makeup is refused with the ramp left where it was, so the render is the one of a single
/// retarget.
#[test]
fn a_repeated_or_nan_makeup_leaves_the_ramp_alone() {
    let makeup = |db| Controls {
        makeup: Db::new(db),
        ..Controls::default()
    };
    let input = vec![1.0f32; 600];
    let once = {
        let mut c =
            Dynamics::<f32, _>::new(ChannelCount::MONO, RATE, STEPS, CompressorCurve::default());
        c.retarget(&makeup(12.0)).unwrap();
        render(ChannelCount::MONO, &input, 100, |_, block| {
            c.process(DynamicsSignals::default(), Planes::default(), block)
                .unwrap();
        })
    };
    let mut c =
        Dynamics::<f32, _>::new(ChannelCount::MONO, RATE, STEPS, CompressorCurve::default());
    let again = render(ChannelCount::MONO, &input, 100, |range, block| {
        c.retarget(&makeup(12.0)).unwrap();
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(c.retarget(&makeup(bad)).is_err(), "frame {}", range.start);
        }
        c.process(DynamicsSignals::default(), Planes::default(), block)
            .unwrap();
    });
    assert_eq!(again, once);
    // The ramp is a line over `STEPS` frames from 0 dB to 12 dB: a quarter of the way at 60 frames.
    assert!((db(f64::from(once[59])) - 12.0 * 60.0 / 240.0).abs() < 1e-4);
    assert!((db(f64::from(once[599])) - 12.0).abs() < 1e-4);
}

// The upward curves in the processor: the gain they ask for, and the follower that smooths it.

/// An upward compressor under `threshold` at `ratio` with a hard knee, lifting at most `range`.
fn upward_compressor(threshold: f64, ratio: f64, range: f64) -> UpwardCompressorCurve {
    UpwardCompressorCurve::new(
        Db::new(threshold),
        Some(CompressionRatio::new(ratio).unwrap()),
        Db::new(0.0),
        Db::new(range),
    )
    .unwrap()
}

/// An upward expander over `threshold` at `ratio` with a hard knee, lifting at most `range`.
fn upward_expander(threshold: f64, ratio: f64, range: f64) -> UpwardExpanderCurve {
    UpwardExpanderCurve::new(
        Db::new(threshold),
        CompressionRatio::new(ratio).unwrap(),
        Db::new(0.0),
        Db::new(range),
    )
    .unwrap()
}

fn dynamics<C: GainCurve>(curve: C, attack: f64, release: f64) -> Dynamics<f64, C> {
    let mut d = Dynamics::new(ChannelCount::MONO, RATE, STEPS, curve);
    d.retarget(&DynamicsControls {
        times: times(attack, release),
        ..DynamicsControls::new(curve)
    })
    .unwrap();
    d.jump_to_target();
    d
}

/// The gain in dB each frame of a constant input of 0.5 gets from `d` keyed by a signal of the
/// levels `key_db`, one a frame.
fn gains_keyed<C: GainCurve>(d: &mut Dynamics<f64, C>, key_db: &[f64]) -> Vec<f64> {
    let key: Vec<f64> = key_db.iter().map(|&l| amp(l)).collect();
    let input = vec![0.5f64; key.len()];
    render(ChannelCount::MONO, &input, usize::MAX, |range, block| {
        d.process(DynamicsSignals::default(), Planes::mono(&key[range]), block)
            .unwrap();
    })
    .iter()
    .map(|&y| db(y / 0.5))
    .collect()
}

/// The gain in dB a steady 1 kHz tone of amplitude 0.1 gets from `d` keyed at the constant level
/// `key_db`: the RMS of the last 50 whole cycles of the output over the input's.
fn tone_gain_db<C: GainCurve>(d: &mut Dynamics<f64, C>, key_db: f64) -> f64 {
    let frames = 4_800;
    let tone: Vec<f64> = sine(frames, Hz::new(1_000.0), RATE)
        .iter()
        .map(|x| 0.1 * x)
        .collect();
    let key = vec![amp(key_db); frames];
    let out = render(ChannelCount::MONO, &tone, usize::MAX, |range, block| {
        d.process(DynamicsSignals::default(), Planes::mono(&key[range]), block)
            .unwrap();
    });
    let rms = |x: &[f64]| (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64).sqrt();
    let last = frames - 2_400..frames;
    db(rms(&out[last.clone()]) / rms(&tone[last]))
}

/// **A steady tone under an upward compressor's threshold is lifted by the curve's amount.** At 2:1
/// under -40 dB with a hard knee the lift is `(1 - 1/2)` dB for each dB under the threshold, worked by
/// hand: a key at -50 dB lifts the tone by 5 dB, at -60 dB by 10 dB, at -80 dB by 20 dB; a key over the
/// threshold lifts nothing. With a 4:1 ratio and a 6 dB soft knee, a key at the threshold is in the
/// knee, where the lift is `(1 - 1/R) (T + W/2 - x)^2 / 2W = 0.75 * 3^2 / 12 = 0.5625` dB.
#[test]
fn an_upward_compressor_lifts_a_steady_tone_by_the_curves_amount() {
    let mut d = dynamics(upward_compressor(-40.0, 2.0, 60.0), 0.0, 0.0);
    for (key, lift) in [
        (-30.0, 0.0),
        (-40.0, 0.0),
        (-50.0, 5.0),
        (-60.0, 10.0),
        (-80.0, 20.0),
    ] {
        let got = tone_gain_db(&mut d, key);
        assert!((got - lift).abs() < 1e-6, "key {key}: {got} against {lift}");
    }
    let soft = UpwardCompressorCurve::new(
        Db::new(-40.0),
        Some(CompressionRatio::new(4.0).unwrap()),
        Db::new(6.0),
        Db::new(60.0),
    )
    .unwrap();
    let got = tone_gain_db(&mut dynamics(soft, 0.0, 0.0), -40.0);
    assert!((got - 0.5625).abs() < 1e-6, "{got}");
}

/// **A steady tone over an upward expander's threshold is lifted by the curve's amount.** At 2:1 over
/// -30 dB with a hard knee the lift is 1 dB for each dB over the threshold: a key at -20 dB lifts the
/// tone by 10 dB, at -10 dB by 20 dB; a key under the threshold lifts nothing.
#[test]
fn an_upward_expander_lifts_a_steady_tone_by_the_curves_amount() {
    let mut d = dynamics(upward_expander(-30.0, 2.0, 60.0), 0.0, 0.0);
    for (key, lift) in [
        (-60.0, 0.0),
        (-30.0, 0.0),
        (-20.0, 10.0),
        (-10.0, 20.0),
        (0.0, 30.0),
    ] {
        let got = tone_gain_db(&mut d, key);
        assert!((got - lift).abs() < 1e-6, "key {key}: {got} against {lift}");
    }
}

/// **The boost cap holds.** The line of a 4:1 upward compressor under -40 dB asks 45 dB of a key at
/// -100 dB; a range of 12 dB holds the lift there, at that key and at every key under it, and an
/// unconnected key (silence) is lifted by the range too. The line of a 3:1 upward expander over
/// -30 dB asks 60 dB of a key at 0 dB; a range of 12 dB holds it there. Inside the range the lift is
/// the line's: 6 dB at 8 dB under the compressor's threshold, 6 dB at 3 dB over the expander's.
#[test]
fn the_boost_cap_of_an_upward_curve_holds_in_the_processor() {
    let mut compressor = dynamics(upward_compressor(-40.0, 4.0, 12.0), 0.0, 0.0);
    for (key, lift) in [(-48.0, 6.0), (-56.0, 12.0), (-100.0, 12.0), (-300.0, 12.0)] {
        let got = tone_gain_db(&mut compressor, key);
        assert!((got - lift).abs() < 1e-6, "key {key}: {got} against {lift}");
    }
    let input = vec![0.5f64; 64];
    let unkeyed = render(ChannelCount::MONO, &input, usize::MAX, |_, block| {
        compressor
            .process(DynamicsSignals::default(), Planes::default(), block)
            .unwrap();
    });
    assert!((db(unkeyed[63] / 0.5) - 12.0).abs() < 1e-6);

    let mut expander = dynamics(upward_expander(-30.0, 3.0, 12.0), 0.0, 0.0);
    for (key, lift) in [(-27.0, 6.0), (-24.0, 12.0), (0.0, 12.0)] {
        let got = tone_gain_db(&mut expander, key);
        assert!((got - lift).abs() < 1e-6, "key {key}: {got} against {lift}");
    }
}

/// **The attack holds while the lift deepens and the release while it eases.** An upward compressor
/// (2:1 under -40 dB, 10 ms attack, 100 ms release): the key falls from -30 dB (no lift) to -60 dB
/// (10 dB of lift), and the lift covers `1 - 1/e` of its 10 dB in one attack time constant of frames
/// (and `1 - exp(-1/480)` after the first); the key rises back and the lift is `1/e` of its 10 dB one
/// release time constant of frames after.
#[test]
fn an_upward_compressor_attacks_as_the_lift_deepens_and_releases_as_it_eases() {
    let (attack, release) = (480, 4_800);
    let mut d = dynamics(upward_compressor(-40.0, 2.0, 60.0), 0.010, 0.100);
    let hold = 40_000;
    let mut key = vec![-60.0; hold];
    key.extend(vec![-30.0; 2 * release]);
    let gain = gains_keyed(&mut d, &key);
    assert!((gain[0] - 10.0 * (1.0 - (-1.0f64 / 480.0).exp())).abs() < 1e-9);
    assert!((gain[attack - 1] - 10.0 * (1.0 - (-1.0f64).exp())).abs() < 1e-9);
    assert!((gain[hold - 1] - 10.0).abs() < 1e-6);
    assert!((gain[hold + release - 1] - 10.0 * (-1.0f64).exp()).abs() < 1e-9);
    assert!((d.take_deepest().get() - 10.0).abs() < 1e-6);
}

/// The same for an upward expander (2:1 over -30 dB, 5 ms attack, 50 ms release): the key rises from
/// -40 dB (no lift) to -20 dB (10 dB of lift), and the lift covers `1 - 1/e` of its 10 dB in one attack
/// time constant of frames; the key falls back and the lift is `1/e` of it one release time constant
/// after.
#[test]
fn an_upward_expander_attacks_as_the_lift_deepens_and_releases_as_it_eases() {
    let (attack, release) = (240, 2_400);
    let mut d = dynamics(upward_expander(-30.0, 2.0, 60.0), 0.005, 0.050);
    let hold = 20_000;
    let mut key = vec![-20.0; hold];
    key.extend(vec![-40.0; 2 * release]);
    let gain = gains_keyed(&mut d, &key);
    assert!((gain[attack - 1] - 10.0 * (1.0 - (-1.0f64).exp())).abs() < 1e-9);
    assert!((gain[hold - 1] - 10.0).abs() < 1e-6);
    assert!((gain[hold + release - 1] - 10.0 * (-1.0f64).exp()).abs() < 1e-9);
}

/// The smoothing is the same for a cut and a lift: a compressor (4:1 over -20 dB) and an upward
/// compressor (4:1 under -20 dB) given keys mirrored about the threshold ask equal and opposite
/// changes (11.25 dB either way for a key 15 dB over or under), and their gains, at 3 ms attack and 40 ms
/// release, are equal and opposite at every frame.
#[test]
fn a_cut_and_a_lift_of_the_same_size_are_smoothed_alike() {
    let mut cut = dynamics(curve(-20.0, 4.0, 0.0), 0.003, 0.04);
    let mut lift = dynamics(upward_compressor(-20.0, 4.0, 60.0), 0.003, 0.04);
    let over: Vec<f64> = (0..6_000)
        .map(|n| if n % 3_000 < 1_500 { -5.0 } else { -40.0 })
        .collect();
    let under: Vec<f64> = over.iter().map(|&l| -40.0 - l).collect();
    let cuts = gains_keyed(&mut cut, &over);
    let lifts = gains_keyed(&mut lift, &under);
    assert!((cuts[1_499] + 11.25).abs() < 1e-3, "{}", cuts[1_499]);
    for (n, (c, l)) in cuts.iter().zip(&lifts).enumerate() {
        assert!((c + l).abs() < 1e-9, "frame {n}: {c} and {l}");
    }
}

/// `retarget_clamped` takes controls `retarget` accepts exactly as it does, and a makeup or key
/// filter `retarget` refuses at the nearest edge of its range, with nothing refused.
#[test]
fn retarget_clamped_is_retarget_inside_the_ranges_and_the_nearest_edge_outside() {
    let render_with = |apply: &dyn Fn(&mut Dynamics<f64, CompressorCurve>)| {
        let mut c =
            Dynamics::<f64, _>::new(ChannelCount::MONO, RATE, STEPS, CompressorCurve::default());
        apply(&mut c);
        c.jump_to_target();
        let input: Vec<f64> = sine(4_800, Hz::new(1_000.0), RATE);
        render(ChannelCount::MONO, &input, usize::MAX, |_, block| {
            c.process(DynamicsSignals::default(), block.input(), block)
                .unwrap();
        })
    };
    let base = controls(-20.0, 4.0, 0.002, 0.05);
    let with = |makeup: f64, key_filter: KeyFilter| Controls {
        makeup: Db::new(makeup),
        key_filter,
        ..base
    };
    let high = |cutoff: f64, q: f64| KeyFilter::HighPass {
        cutoff: Hz::new(cutoff),
        q: Q::new(q).unwrap(),
    };
    let nyquist_edge = Svf::<f64>::cutoff_range(RATE).end().get();
    // Inside: the same bits.
    for inside in [
        with(6.0, KeyFilter::Off),
        with(-400.0, high(120.0, 0.7)),
        with(400.0, high(120.0, 12.0)),
    ] {
        assert_eq!(
            render_with(&|c| c.retarget(&inside).unwrap()),
            render_with(&|c| c.retarget_clamped(&inside)),
        );
    }
    // Outside: refused by `retarget`, the edge for `retarget_clamped`.
    let pairs = [
        (with(500.0, KeyFilter::Off), with(400.0, KeyFilter::Off)),
        (
            with(f64::NEG_INFINITY, KeyFilter::Off),
            with(-400.0, KeyFilter::Off),
        ),
        (with(f64::NAN, KeyFilter::Off), with(0.0, KeyFilter::Off)),
        (
            with(0.0, high(30_000.0, 0.7)),
            with(0.0, high(nyquist_edge, 0.7)),
        ),
        (with(0.0, high(-5.0, 0.7)), with(0.0, high(1.0, 0.7))),
    ];
    for (asked, edge) in pairs {
        let mut probe =
            Dynamics::<f64, _>::new(ChannelCount::MONO, RATE, STEPS, CompressorCurve::default());
        assert!(probe.retarget(&asked).is_err(), "{asked:?}");
        assert_eq!(
            render_with(&|c| c.retarget_clamped(&asked)),
            render_with(&|c| c.retarget(&edge).unwrap()),
            "{asked:?}",
        );
    }
    // A `Q` past the range is not refused, which is a `Q` as good as any, but limited when clamped.
    let loud = with(0.0, high(120.0, 1e9));
    assert!(
        Dynamics::<f64, _>::new(ChannelCount::MONO, RATE, STEPS, CompressorCurve::default())
            .retarget(&loud)
            .is_ok()
    );
    assert_eq!(
        render_with(&|c| c.retarget_clamped(&loud)),
        render_with(&|c| c.retarget(&with(0.0, high(120.0, 1000.0))).unwrap()),
    );
}

/// Drives a mono processor with a key at `loud` for `lead` frames and then a silent key for the
/// rest, over a constant input of 1, and returns the gain in dB at each frame from the first
/// silent one (the makeup being 0 dB).
fn gain_after_silence<C: GainCurve>(
    c: &mut Dynamics<f64, C>,
    loud: f64,
    lead: usize,
    frames: usize,
) -> Vec<f64> {
    let key: Vec<f64> = (0..lead + frames)
        .map(|n| if n < lead { loud } else { 0.0 })
        .collect();
    let input = vec![1.0; key.len()];
    let out = render(ChannelCount::MONO, &input, usize::MAX, |range, block| {
        c.process(DynamicsSignals::default(), Planes::mono(&key[range]), block)
            .unwrap();
    });
    out[lead..].iter().map(|&y| db(y)).collect()
}

/// The frames, counted in steps from the first silent frame, until the gain is within `floor` of its
/// rest value `rest` dB, measured against the distance `start` dB it had at the moment of silence.
fn steps_to_come_within(gain: &[f64], rest: f64, start: f64, floor: Db) -> usize {
    let bound = floor.to_amplitude().get() * (start - rest).abs();
    1 + gain
        .iter()
        .position(|g| (g - rest).abs() <= bound)
        .expect("the gain comes within the floor in the frames rendered")
}

fn release_tail_frames(c: &Controls, floor: Db) -> usize {
    let c = compressor::<f64>(ChannelCount::MONO, c);
    c.tail(floor).samples().expect("a finite tail").get()
}

/// After the key goes silent the gain comes within `floor` of 0 dB inside the tail, at -60 and -120
/// dB, and the tail is no more than a few frames longer than the measured count.
#[test]
fn the_tail_covers_the_gain_coming_back_to_rest_and_is_close_to_it() {
    for release in [0.01, 0.05, 0.2] {
        for floor in [Db::new(-60.0), Db::new(-120.0)] {
            let c = controls(-20.0, 4.0, 0.0, release);
            let mut proc = compressor::<f64>(ChannelCount::MONO, &c);
            let tail = proc.tail(floor).samples().expect("a finite tail").get();
            // 20 dB over the threshold at 4:1 cuts 15 dB.
            let gain = gain_after_silence(&mut proc, 1.0, 64, tail + 16);
            let measured = steps_to_come_within(&gain, 0.0, -15.0, floor);
            assert!(
                measured <= tail,
                "release {release}, floor {floor:?}: {measured} > {tail}"
            );
            assert!(
                tail <= measured + 2,
                "release {release}, floor {floor:?}: {tail} vs {measured}"
            );
        }
    }
}

/// The same in `f32`, the session's format, at the usual floor.
#[test]
fn the_tail_covers_the_gain_coming_back_to_rest_in_f32() {
    let c = controls(-20.0, 4.0, 0.0, 0.05);
    let mut proc = compressor::<f32>(ChannelCount::MONO, &c);
    let tail = proc
        .tail(TAIL_FLOOR)
        .samples()
        .expect("a finite tail")
        .get();
    let key: Vec<f32> = (0..64 + tail + 16)
        .map(|n| if n < 64 { 1.0 } else { 0.0 })
        .collect();
    let input = vec![1.0f32; key.len()];
    let out = render(ChannelCount::MONO, &input, usize::MAX, |range, block| {
        proc.process(DynamicsSignals::default(), Planes::mono(&key[range]), block)
            .unwrap();
    });
    let gain: Vec<f64> = out[64..].iter().map(|&y| db(f64::from(y))).collect();
    assert!(steps_to_come_within(&gain, 0.0, -15.0, TAIL_FLOOR) <= tail);
}

/// A longer release gives a longer tail, and so does a deeper floor.
#[test]
fn a_longer_release_and_a_deeper_floor_give_a_longer_tail() {
    let mut last = 0;
    for release in [0.005, 0.01, 0.05, 0.2, 1.0] {
        let frames = release_tail_frames(&controls(-20.0, 4.0, 0.0, release), TAIL_FLOOR);
        assert!(frames > last, "release {release}");
        last = frames;
    }
    let c = controls(-20.0, 4.0, 0.0, 0.05);
    assert!(release_tail_frames(&c, Db::new(-120.0)) > release_tail_frames(&c, Db::new(-60.0)));
}

/// A cut ignores the attack in its tail (the gain only eases back), and a lift counts the slower
/// of the two: an upward compressor lifts toward its range at silence, which is a move deeper
/// from 0 dB, with the attack.
#[test]
fn the_tail_is_the_release_for_a_cut_and_the_slower_time_for_a_lift() {
    let slow_attack = controls(-20.0, 4.0, 0.5, 0.01);
    let fast_attack = controls(-20.0, 4.0, 0.0, 0.01);
    assert_eq!(
        release_tail_frames(&slow_attack, TAIL_FLOOR),
        release_tail_frames(&fast_attack, TAIL_FLOOR)
    );

    let upward = UpwardCompressorCurve::new(
        Db::new(-40.0),
        Some(CompressionRatio::new(2.0).unwrap()),
        Db::new(0.0),
        Db::new(12.0),
    )
    .unwrap();
    let lift = |attack: f64, release: f64| {
        let mut c = Dynamics::<f64, _>::new(ChannelCount::MONO, RATE, STEPS, upward);
        c.retarget(&DynamicsControls {
            times: times(attack, release),
            ..DynamicsControls::new(upward)
        })
        .unwrap();
        c.jump_to_target();
        c
    };
    let floor = Db::new(-60.0);
    let mut proc = lift(0.02, 0.001);
    let tail = proc.tail(floor).samples().expect("a finite tail").get();
    // A loud key leaves no lift; silence lifts by the range, 12 dB.
    let gain = gain_after_silence(&mut proc, 1.0, 4_800, tail + 16);
    let measured = steps_to_come_within(&gain, 12.0, 0.0, floor);
    assert!(
        measured <= tail && tail <= measured + 2,
        "{tail} vs {measured}"
    );
    assert!(tail > release_tail_frames(&controls(-20.0, 4.0, 0.0, 0.001), floor));
}

/// The makeup ramp counts while it moves, and nothing once it has arrived.
#[test]
fn the_makeup_ramp_counts_in_the_tail_until_it_has_arrived() {
    let mut c =
        Dynamics::<f64, _>::new(ChannelCount::MONO, RATE, STEPS, CompressorCurve::default());
    assert_eq!(c.tail(TAIL_FLOOR), Tail::None);
    c.retarget(&Controls {
        makeup: Db::new(6.0),
        ..Controls::default()
    })
    .unwrap();
    assert_eq!(c.tail(TAIL_FLOOR), Tail::Finite(STEPS));
    c.jump_to_target();
    assert_eq!(c.tail(TAIL_FLOOR), Tail::None);
}
