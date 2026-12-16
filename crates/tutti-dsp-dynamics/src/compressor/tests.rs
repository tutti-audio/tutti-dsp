use tutti_buffers::{BlockMismatch, PlanesMut};
use tutti_dsp_fixtures::{noise, sine};
use tutti_units::{Hz, Q};

use super::*;
use crate::testing::{CUTS, amp, db, render};

const RATE: SampleRate = SampleRate::HZ_48000;
const STEPS: Samples = Samples::new(240);

fn times(attack: f64, release: f64) -> Ballistics {
    Ballistics::new(Seconds::new(attack), Seconds::new(release)).unwrap()
}

fn controls(threshold: f64, ratio: f64, attack: f64, release: f64) -> CompressorControls {
    CompressorControls {
        threshold: Db::new(threshold),
        ratio: CompressionRatio::new(ratio),
        times: times(attack, release),
        ..CompressorControls::default()
    }
}

fn compressor<F: Float + Lerp>(
    width: ChannelCount,
    controls: &CompressorControls,
) -> Compressor<F> {
    let mut c = Compressor::new(width, RATE, STEPS);
    c.retarget(controls).unwrap();
    c.jump_to_target();
    c
}

/// The gain, in dB, a mono compressor gives a constant input `x` by its own key over `frames`.
fn gains_db(c: &mut Compressor<f64>, x: f64, frames: usize) -> Vec<f64> {
    let input = vec![x; frames];
    render(ChannelCount::MONO, &input, usize::MAX, |_, block| {
        c.process(CompressorSignals::default(), block.input(), block)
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
            let mut c = compressor::<f64>(
                ChannelCount::MONO,
                &CompressorControls {
                    knee: Db::new(w),
                    ..controls(t, r, 0.0, 0.0)
                },
            );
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
        c.process(
            CompressorSignals::default(),
            Planes::mono(&key[range]),
            block,
        )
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
        c.process(CompressorSignals::default(), block.input(), block)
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
        c.process(CompressorSignals::default(), Planes::default(), block)
            .unwrap();
    });
    assert!(
        none.iter().all(|&y| y == 0.5),
        "an unconnected key compresses nothing"
    );
    let key = vec![1.0f32; 64];
    let keyed = render(ChannelCount::MONO, &input, usize::MAX, |_, block| {
        c.process(CompressorSignals::default(), Planes::mono(&key), block)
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
        set.process(CompressorSignals::default(), block.input(), block)
            .unwrap();
    });
    let mut driven = compressor::<f64>(ChannelCount::MONO, &controls(0.0, 4.0, 0.0, 0.0));
    let mut threshold = vec![-20.0f64; 64];
    threshold[10] = f64::NAN;
    threshold[20..].fill(-20.0);
    let got = render(ChannelCount::MONO, &input, usize::MAX, |_, block| {
        let signals = CompressorSignals {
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
    c.retarget(&CompressorControls {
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
            &CompressorControls {
                key_filter: filter,
                ..controls(-40.0, 8.0, 0.0, 5.0)
            },
        );
        let input = vec![1.0f64; key.len()];
        let out = render(ChannelCount::MONO, &input, usize::MAX, |range, block| {
            c.process(
                CompressorSignals::default(),
                Planes::mono(&key[range]),
                block,
            )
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
            &CompressorControls {
                key_filter: KeyFilter::high_pass(Hz::new(120.0)),
                knee: Db::new(6.0),
                ..controls(-24.0, 6.0, 0.003, 0.05)
            },
        );
        c.retarget(&CompressorControls {
            makeup: Db::new(4.0),
            key_filter: KeyFilter::high_pass(Hz::new(120.0)),
            knee: Db::new(6.0),
            ..controls(-24.0, 6.0, 0.003, 0.05)
        })
        .unwrap();
        render(ChannelCount::STEREO, &input, cut, |_, block| {
            c.process(CompressorSignals::default(), block.input(), block)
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
        c.process(CompressorSignals::default(), Planes::mono(&key), block)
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
            c.process(CompressorSignals::default(), Planes::mono(&key), block)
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
        c.process(CompressorSignals::default(), Planes::default(), &mut block),
        Err(BlockMismatch::Input { .. })
    ));
    let mut c = compressor::<f32>(ChannelCount::MONO, &controls(-20.0, 4.0, 0.0, 0.0));
    let key = [0.0f32; 9];
    assert!(matches!(
        c.process(CompressorSignals::default(), Planes::mono(&key), &mut block),
        Err(BlockMismatch::Frames { .. })
    ));
    assert!(output.iter().all(|&y| y == 7.0));
}

/// Controls that cannot run are refused by name and change nothing; the key filter's cutoff is
/// refused where the rate cannot place it.
#[test]
fn controls_that_cannot_run_are_refused_and_leave_the_compressor_as_it_was() {
    let mut c = compressor::<f32>(ChannelCount::MONO, &controls(-20.0, 4.0, 0.0, 0.0));
    let before = c.design;
    let bad = [
        CompressorControls {
            ratio: CompressionRatio::new(0.5),
            ..CompressorControls::default()
        },
        CompressorControls {
            makeup: Db::new(401.0),
            ..CompressorControls::default()
        },
        CompressorControls {
            threshold: Db::new(f64::NAN),
            ..CompressorControls::default()
        },
        CompressorControls {
            key_filter: KeyFilter::high_pass(Hz::new(30_000.0)),
            ..CompressorControls::default()
        },
    ];
    for controls in &bad {
        assert!(c.retarget(controls).is_err(), "{controls:?}");
        assert_eq!(c.design, before);
    }
    assert!(matches!(c.retarget(&bad[3]), Err(ControlsError::Design(_))));
}

/// The reduction meter reads the deepest reduction and clears.
#[test]
fn the_meter_reads_the_deepest_reduction_and_clears() {
    let mut c = compressor::<f64>(ChannelCount::MONO, &controls(-20.0, 4.0, 0.0, 0.0));
    gains_db(&mut c, 1.0, 16);
    assert!((c.take_deepest().get() - 15.0).abs() < 1e-9);
    assert_eq!(c.take_deepest(), Db::UNITY);
    assert_eq!(c.latency(), Latency::ZERO);
    assert_eq!(c.tail(), Tail::None);
}

/// The makeup ramp is the ramp's own business: a makeup sent again every block does not restart it,
/// and a NaN makeup is refused with the ramp left where it was, so the render is the one of a single
/// retarget.
#[test]
fn a_repeated_or_nan_makeup_leaves_the_ramp_alone() {
    let makeup = |db| CompressorControls {
        makeup: Db::new(db),
        ..CompressorControls::default()
    };
    let input = vec![1.0f32; 600];
    let once = {
        let mut c = Compressor::<f32>::new(ChannelCount::MONO, RATE, STEPS);
        c.retarget(&makeup(12.0)).unwrap();
        render(ChannelCount::MONO, &input, 100, |_, block| {
            c.process(CompressorSignals::default(), Planes::default(), block)
                .unwrap();
        })
    };
    let mut c = Compressor::<f32>::new(ChannelCount::MONO, RATE, STEPS);
    let again = render(ChannelCount::MONO, &input, 100, |range, block| {
        c.retarget(&makeup(12.0)).unwrap();
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(c.retarget(&makeup(bad)).is_err(), "frame {}", range.start);
        }
        c.process(CompressorSignals::default(), Planes::default(), block)
            .unwrap();
    });
    assert_eq!(again, once);
    // The ramp is a line over `STEPS` frames from 0 dB to 12 dB: a quarter of the way at 60 frames.
    assert!((db(f64::from(once[59])) - 12.0 * 60.0 / 240.0).abs() < 1e-4);
    assert!((db(f64::from(once[599])) - 12.0).abs() < 1e-4);
}
