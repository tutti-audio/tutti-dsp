use tutti_buffers::{BlockMismatch, PlanesMut};
use tutti_dsp_fixtures::{noise, sine};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_dsp_section::{Svf, SvfCoefficients, SvfState};
use tutti_units::{CompressionRatio, Hz, Q};

use super::*;
use crate::curve::{CompressorCurve, UpwardCompressorCurve, UpwardExpanderCurve};
use crate::testing::{
    CUTS, Rested, amplitude, assert_resumes_as_rested, decibels, exact_floor, flush_frames,
    followed, linear, octaves, render, silence_frames,
};

const RATE: SampleRate = SampleRate::HZ_48000;
const STEPS: Samples = Samples::new(240);

fn times(attack: f64, release: f64) -> Ballistics {
    Ballistics::new(Seconds::new(attack), Seconds::new(release)).unwrap()
}

type Controls = DynamicsControls<CompressorCurve>;

/// Runs a block with nothing driving a control.
fn still<F: Float, C: GainCurve>(
    processor: &mut Dynamics<F, C>,
    key: Planes<'_, F>,
    block: &mut Block<'_, F>,
) -> Result<(), BlockMismatch> {
    let zeros = vec![F::ZERO; block.frames().get()];
    let zeros = linear(&zeros);
    let signals = DynamicsSignals {
        threshold: zeros,
        makeup: zeros,
        attack: zeros,
        release: zeros,
    };
    processor.process(signals, key, block)
}

/// The offsets of a whole stream, a frame each: the threshold and the makeup added, the times in
/// octaves.
#[derive(Clone)]
struct Drive<F> {
    threshold: Vec<F>,
    makeup: Vec<F>,
    attack: Vec<F>,
    release: Vec<F>,
}

impl<F: Float> Drive<F> {
    fn zeros(frames: usize) -> Self {
        let zeros = vec![F::ZERO; frames];
        Self {
            threshold: zeros.clone(),
            makeup: zeros.clone(),
            attack: zeros.clone(),
            release: zeros,
        }
    }

    fn signals(&self, range: core::ops::Range<usize>) -> DynamicsSignals<'_, F> {
        DynamicsSignals {
            threshold: linear(&self.threshold[range.clone()]),
            makeup: linear(&self.makeup[range.clone()]),
            attack: octaves(&self.attack[range.clone()]),
            release: octaves(&self.release[range]),
        }
    }

    /// The mono `input` through `processor` keyed by itself under these offsets, in blocks of `cut`.
    fn render<C: GainCurve>(
        &self,
        processor: &mut Dynamics<F, C>,
        input: &[F],
        cut: usize,
    ) -> Vec<F> {
        render(ChannelCount::MONO, input, cut, |range, block| {
            processor
                .process(self.signals(range), block.input(), block)
                .unwrap();
        })
    }
}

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
        still(c, block.input(), block).unwrap();
    })
    .iter()
    .map(|&y| decibels(y / x))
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
            let x = amplitude(x_db);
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
        still(&mut c, Planes::mono(&key[range]), block).unwrap();
    });
    let reduction = |i: usize| -decibels(out[i] / 0.5);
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
        still(&mut c, block.input(), block).unwrap();
    });
    let want = amplitude(-15.0) as f32;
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
        still(&mut c, Planes::default(), block).unwrap();
    });
    assert!(
        none.iter().all(|&y| y == 0.5),
        "an unconnected key compresses nothing"
    );
    let key = vec![1.0f32; 64];
    let keyed = render(ChannelCount::MONO, &input, usize::MAX, |_, block| {
        still(&mut c, Planes::mono(&key), block).unwrap();
    });
    assert!((keyed[63] - 0.5 * amplitude(-15.0) as f32).abs() < 1e-6);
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

/// A makeup retargeted over its own number of frames moves in a line over them, the tail counts that
/// length, and the next `retarget_clamped` ramps over the built one again. A makeup that is already
/// the target keeps its ramp.
#[test]
fn a_makeup_ramps_over_the_frames_its_retarget_asks_for() {
    let base = controls(0.0, 1.0, 0.0, 0.0);
    let with_makeup = |makeup: f64| DynamicsControls {
        makeup: Db::new(makeup),
        ..base
    };
    let mut c = compressor::<f64>(ChannelCount::MONO, &base);
    c.retarget_clamped_in(&with_makeup(6.0), Samples::new(600));
    assert_eq!(c.tail(TAIL_FLOOR), Tail::Finite(Samples::new(600)));
    // The same makeup over another length changes nothing.
    c.retarget_clamped_in(&with_makeup(6.0), Samples::new(8));
    let got = gains_db(&mut c, 0.25, 700);
    for k in [0usize, 299, 598] {
        assert!(
            (got[k] - 6.0 * (k + 1) as f64 / 600.0).abs() < 1e-9,
            "{k}: {}",
            got[k]
        );
    }
    assert!((got[599] - 6.0).abs() < 1e-9);
    c.retarget_clamped(&with_makeup(0.0));
    assert_eq!(c.tail(TAIL_FLOOR), Tail::Finite(STEPS));
    let got = gains_db(&mut c, 0.25, 300);
    assert!((got[119] - 3.0).abs() < 1e-9, "{}", got[119]);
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
            still(&mut c, Planes::mono(&key[range]), block).unwrap();
        });
        -decibels(out[out.len() - 1])
    };
    let off = reduction(KeyFilter::Off);
    let filtered = reduction(KeyFilter::HighPass {
        cutoff: Hz::new(200.0),
        q: Q::BUTTERWORTH,
    });
    // The instant attack and slow release hold the reduction at the key's peak, 0 dB: 35 dB over -40.
    assert!((off - (1.0 - 1.0 / 8.0) * 40.0).abs() < 0.05, "{off}");
    let level = decibels(0.25 / (1.0f64 + 0.0625).sqrt());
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
            still(&mut c, block.input(), block).unwrap();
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
        still(&mut c, Planes::mono(&key), block).unwrap();
    });
    assert!(out.iter().all(|y| y.is_finite()));
    assert_eq!(
        out[3], 1.0,
        "NaN reads as quiet: no reduction on an instant release"
    );
    assert_eq!(out[4], 1.0, "an infinity reads as quiet too");
    assert_eq!(out[5], 1.0);
    let steady = 10f32.powf(-0.75 * (decibels(0.5) + 20.0) as f32 / 20.0);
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
            still(&mut c, Planes::mono(&key), block).unwrap();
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
        still(&mut c, Planes::default(), &mut block),
        Err(BlockMismatch::Input { .. })
    ));
    let mut c = compressor::<f32>(ChannelCount::MONO, &controls(-20.0, 4.0, 0.0, 0.0));
    let key = [0.0f32; 9];
    assert!(matches!(
        still(&mut c, Planes::mono(&key), &mut block),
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
            still(&mut c, Planes::default(), block).unwrap();
        })
    };
    let mut c =
        Dynamics::<f32, _>::new(ChannelCount::MONO, RATE, STEPS, CompressorCurve::default());
    let again = render(ChannelCount::MONO, &input, 100, |range, block| {
        c.retarget(&makeup(12.0)).unwrap();
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(c.retarget(&makeup(bad)).is_err(), "frame {}", range.start);
        }
        still(&mut c, Planes::default(), block).unwrap();
    });
    assert_eq!(again, once);
    // The ramp is a line over `STEPS` frames from 0 dB to 12 dB: a quarter of the way at 60 frames.
    assert!((decibels(f64::from(once[59])) - 12.0 * 60.0 / 240.0).abs() < 1e-4);
    assert!((decibels(f64::from(once[599])) - 12.0).abs() < 1e-4);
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

/// As [`dynamics`], with the gain at 0 dB and not at the rest of a curve that lifts silence: one
/// frame of the key at `key_db`, where the curve asks nothing, has passed with instant times.
fn dynamics_at_unity<C: GainCurve>(
    curve: C,
    attack: f64,
    release: f64,
    key_db: f64,
) -> Dynamics<f64, C> {
    let mut d = dynamics(curve, 0.0, 0.0);
    gains_keyed(&mut d, &[key_db]);
    d.retarget(&DynamicsControls {
        times: times(attack, release),
        ..DynamicsControls::new(curve)
    })
    .unwrap();
    d
}

/// The gain in dB each frame of a constant input of 0.5 gets from `d` keyed by a signal of the
/// levels `key_db`, one a frame.
fn gains_keyed<C: GainCurve>(d: &mut Dynamics<f64, C>, key_db: &[f64]) -> Vec<f64> {
    let key: Vec<f64> = key_db.iter().map(|&l| amplitude(l)).collect();
    let input = vec![0.5f64; key.len()];
    render(ChannelCount::MONO, &input, usize::MAX, |range, block| {
        still(d, Planes::mono(&key[range]), block).unwrap();
    })
    .iter()
    .map(|&y| decibels(y / 0.5))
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
    let key = vec![amplitude(key_db); frames];
    let out = render(ChannelCount::MONO, &tone, usize::MAX, |range, block| {
        still(d, Planes::mono(&key[range]), block).unwrap();
    });
    let rms = |x: &[f64]| (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64).sqrt();
    let last = frames - 2_400..frames;
    decibels(rms(&out[last.clone()]) / rms(&tone[last]))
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
        still(&mut compressor, Planes::default(), block).unwrap();
    });
    assert!((decibels(unkeyed[63] / 0.5) - 12.0).abs() < 1e-6);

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
    let mut d = dynamics_at_unity(upward_compressor(-40.0, 2.0, 60.0), 0.010, 0.100, -30.0);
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
    let mut lift = dynamics_at_unity(upward_compressor(-20.0, 4.0, 60.0), 0.003, 0.04, -5.0);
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
            still(&mut c, block.input(), block).unwrap();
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
        still(c, Planes::mono(&key[range]), block).unwrap();
    });
    out[lead..].iter().map(|&y| decibels(y)).collect()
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
            // Within the floor of the output: a gain 15 dB away is counted past the floor of
            // its distance.
            let measured = steps_to_come_within(&gain, 0.0, -15.0, followed(floor, 15.0, 0.0));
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
        still(&mut proc, Planes::mono(&key[range]), block).unwrap();
    });
    let gain: Vec<f64> = out[64..].iter().map(|&y| decibels(f64::from(y))).collect();
    let far = followed(TAIL_FLOOR, 15.0, 0.0);
    assert!(steps_to_come_within(&gain, 0.0, -15.0, far) <= tail);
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
    // The lift rests 12 dB up, which the floor of the output counts too.
    let measured = steps_to_come_within(&gain, 12.0, 0.0, followed(floor, 12.0, 12.0));
    assert!(
        measured <= tail && tail <= measured + 2,
        "{tail} vs {measured}"
    );
    assert!(tail > release_tail_frames(&controls(-20.0, 4.0, 0.0, 0.001), floor));
}

/// After the tail the signal resumed comes out within the floor of what a processor that never
/// rested makes of it against one that did: a cut of 57 dB, and a lift of 24 dB with 12 dB of
/// makeup, whose gains are more than 8.7 dB from their rest, where the floor of the distance alone
/// is over the floor of the output.
#[test]
fn a_signal_resumed_after_the_tail_is_within_the_floor_of_one_that_rested() {
    let loud = vec![1.0; 4_800];
    // Heard with a silent key: the gain left in the runner shows on the signal.
    let check = |what: &str, at_rest: Dynamics<f64, _>| {
        assert_resumes_as_rested(
            what,
            at_rest.clone(),
            at_rest,
            [&loud, &[1.0; 64], &[0.0; 64]],
            (Db::new(-100.0), Rested::Unheard),
            Dynamics::tail,
            |c, input, key| {
                render(ChannelCount::MONO, input, usize::MAX, |range, block| {
                    still(c, Planes::mono(&key[range]), block).unwrap();
                })
            },
        );
    };
    let deep = controls(-60.0, 20.0, 0.0, 0.01);
    check("a cut", compressor::<f64>(ChannelCount::MONO, &deep));

    let upward =
        UpwardCompressorCurve::new(Db::new(-24.0), None, Db::new(0.0), Db::new(24.0)).unwrap();
    let mut lift = Dynamics::<f64, _>::new(ChannelCount::MONO, RATE, STEPS, upward);
    lift.retarget(&DynamicsControls {
        times: times(0.01, 0.01),
        makeup: Db::new(12.0),
        ..DynamicsControls::new(upward)
    })
    .unwrap();
    lift.jump_to_target();
    let check = |what: &str, at_rest: Dynamics<f64, _>| {
        assert_resumes_as_rested(
            what,
            at_rest.clone(),
            at_rest,
            [&loud, &[1.0; 64], &[0.0; 64]],
            (Db::new(-100.0), Rested::Unheard),
            Dynamics::tail,
            |c, input, key| {
                render(ChannelCount::MONO, input, usize::MAX, |range, block| {
                    still(c, Planes::mono(&key[range]), block).unwrap();
                })
            },
        );
    };
    check("a lift", lift);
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

// The rest: where the gain goes while the key is silent.

/// A loud key for `lead` frames: the processor's state at the moment the key goes silent.
fn after_loud_key<F: Float, C: GainCurve>(d: &mut Dynamics<F, C>, lead: usize) {
    let key = vec![F::ONE; lead];
    let input = vec![F::ONE; lead];
    render(ChannelCount::MONO, &input, usize::MAX, |range, block| {
        still(d, Planes::mono(&key[range]), block).unwrap();
    });
}

/// `frames` frames of a silent key on a constant input.
fn silence<F: Float, C: GainCurve>(d: &mut Dynamics<F, C>, frames: usize) {
    let key = vec![F::ZERO; frames];
    let input = vec![F::ONE; frames];
    render(ChannelCount::MONO, &input, usize::MAX, |range, block| {
        still(d, Planes::mono(&key[range]), block).unwrap();
    });
}

/// The output of `d` on a tone that is its own key, once the sound is back.
fn sound_back<F: Float, C: GainCurve>(d: &mut Dynamics<F, C>) -> Vec<F> {
    let tone: Vec<F> = sine(2_048, Hz::new(1_000.0), RATE)
        .iter()
        .map(|&x| F::from_design(0.5 * x))
        .collect();
    render(ChannelCount::MONO, &tone, usize::MAX, |_, block| {
        still(d, block.input(), block).unwrap();
    })
}

/// A processor built on `curve` with the times and the key filter, after a loud key.
fn after_lead<F: Float, C: GainCurve>(
    curve: C,
    attack: f64,
    release: f64,
    key_filter: KeyFilter,
) -> Dynamics<F, C> {
    let mut d = Dynamics::<F, C>::new(ChannelCount::MONO, RATE, STEPS, curve);
    d.retarget(&DynamicsControls {
        times: times(attack, release),
        key_filter,
        ..DynamicsControls::new(curve)
    })
    .unwrap();
    d.jump_to_target();
    after_loud_key(&mut d, 4_800);
    d
}

/// The frames of silence, in steps of 64, until `d` is at rest, or `None` past `limit`.
fn frames_to_rest<F: Float, C: GainCurve>(d: &mut Dynamics<F, C>, limit: usize) -> Option<usize> {
    (0..=limit / 64).find_map(|n| {
        if d.is_at_rest() {
            return Some(n * 64);
        }
        silence(d, 64);
        None
    })
}

/// The frames of `tail` at twice the float's precision, or where the rest is 0 dB the 745 time
/// constants the change takes to fall to the smallest floats: where a run of silence is at rest by.
fn cap<F: Float, C: GainCurve>(d: &Dynamics<F, C>, attack: f64, release: f64) -> usize {
    (silence_frames(d.tail(exact_floor::<F>())) + 64).max(if d.rest() == Db::UNITY {
        flush_frames(attack, release)
    } else {
        0
    })
}

/// A processor that has run silence until `is_at_rest`, and then is skipped, gives the bits of
/// one that ran the silence on, once the sound is back: for an upward compressor (which lifts silence),
/// a compressor whose threshold is under the level of silence (which cuts it), an upward expander
/// (which leaves it alone) and one with a key filter, with times of 0 and real ones, in both floats,
/// run under the flush-to-zero the nodes run in. A skipped call is the processor itself: nothing moves
/// it, as nothing moves a processor at rest.
#[test]
fn a_processor_at_rest_skipped_gives_the_bits_of_rendering_silence() {
    fn check<F: Float, C: GainCurve>(curve: C, key_filter: KeyFilter) {
        for (attack, release) in [(0.0, 0.0), (0.02, 0.001), (0.001, 0.02), (0.005, 0.005)] {
            flush_denormals::with_no_denormals(|| {
                let mut ran = after_lead::<F, C>(curve, attack, release, key_filter);
                // The key filter's ring (a 100 Hz high-pass) is not in the tail.
                let cap = cap(&ran, attack, release)
                    + if key_filter == KeyFilter::Off {
                        0
                    } else {
                        100_000
                    };
                assert!(!ran.is_at_rest() || cap == 64, "{attack} {release}");
                let rest = frames_to_rest(&mut ran, cap + 64).expect("it comes to rest");
                assert!(rest <= cap + 64, "{attack} {release}: {rest} > {cap}");
                let mut skipped = ran.clone();
                silence(&mut ran, 5_003);
                assert!(ran.is_at_rest() && skipped.is_at_rest());
                assert!(
                    sound_back(&mut ran) == sound_back(&mut skipped),
                    "{attack} {release}"
                );
            });
        }
    }
    let high = KeyFilter::HighPass {
        cutoff: Hz::new(100.0),
        q: Q::BUTTERWORTH,
    };
    check::<f64, _>(upward_compressor(-40.0, 2.0, 12.0), KeyFilter::Off);
    check::<f32, _>(upward_compressor(-40.0, 2.0, 12.0), KeyFilter::Off);
    check::<f64, _>(curve(-200.0, 2.0, 0.0), KeyFilter::Off);
    check::<f32, _>(curve(-200.0, 2.0, 0.0), KeyFilter::Off);
    check::<f64, _>(upward_expander(-60.0, 2.0, 9.0), KeyFilter::Off);
    check::<f32, _>(upward_expander(-60.0, 2.0, 9.0), high);
}

/// When `is_at_rest` is true one more frame of silence changes no bit of the processor's state, which the
/// whole of its `Debug` shows (the meter of `take_deepest` apart).
#[test]
fn a_silent_frame_changes_nothing_of_a_processor_at_rest() {
    flush_denormals::with_no_denormals(|| {
        let lift = upward_compressor(-40.0, 2.0, 12.0);
        let mut d = after_lead::<f32, _>(lift, 0.02, 0.001, KeyFilter::Off);
        assert!(!d.is_at_rest());
        let rest = frames_to_rest(&mut d, 400_000);
        assert!(rest.is_some());
        d.take_deepest();
        let before = std::format!("{d:?}");
        silence(&mut d, 1);
        d.take_deepest();
        assert_eq!(std::format!("{d:?}"), before);
    });
}

/// The gain change lands exactly on a rest that is not 0 dB (the pole keeps the remainder of each
/// step, so it does not stop short), but not at `tail`: a processor that has run for the tail at
/// -120 dB is within a millionth of the distance of it and not on it, and the exact landing, where
/// `is_at_rest` turns true, is later, inside twice the float's precision. A rest of 0 dB lands
/// too, under the flush-to-zero the nodes run in.
#[test]
fn the_landing_is_after_the_tail_for_a_slow_pole_and_inside_the_cap() {
    fn lands<F: Float, C: GainCurve>(curve: C, attack: f64, release: f64) -> (usize, usize, usize) {
        flush_denormals::with_no_denormals(|| {
            let mut d = after_lead::<F, C>(curve, attack, release, KeyFilter::Off);
            let tail = d.tail(Db::new(-120.0)).samples().map_or(0, |s| s.get());
            let cap = cap(&d, attack, release);
            let landed = frames_to_rest(&mut d, cap + 64).expect("the processor comes to rest");
            (tail, landed, cap)
        })
    }
    for (attack, release) in [(0.02, 0.001), (0.001, 0.02), (0.005, 0.005)] {
        for (tail, landed, cap) in [
            lands::<f64, _>(upward_compressor(-40.0, 2.0, 12.0), attack, release),
            lands::<f32, _>(upward_compressor(-40.0, 2.0, 12.0), attack, release),
            lands::<f64, _>(curve(-200.0, 2.0, 0.0), attack, release),
            lands::<f32, _>(curve(-200.0, 2.0, 0.0), attack, release),
            lands::<f64, _>(upward_expander(-60.0, 2.0, 9.0), attack, release),
            lands::<f32, _>(upward_expander(-60.0, 2.0, 9.0), attack, release),
        ] {
            assert!(
                landed <= cap + 64,
                "{attack} {release}: {landed} > {cap} ({tail})"
            );
        }
    }
    // The slow pole's direction is the one that lands after the tail: a lift on a slow attack and a
    // cut on a slow release.
    let (tail, landed, _) = lands::<f64, _>(upward_compressor(-40.0, 2.0, 12.0), 0.02, 0.001);
    assert!(tail < landed, "{tail} {landed}");
    let (tail, landed, _) = lands::<f32, _>(curve(-200.0, 2.0, 0.0), 0.001, 0.02);
    assert!(tail < landed, "{tail} {landed}");
}

/// The tail counts the gain's travel to its rest, 12 dB up and not to 0 dB, and a processor that
/// has come to rest has no tail left to run.
#[test]
fn the_tail_is_to_the_rest_and_not_to_0_db() {
    let lift = upward_compressor(-40.0, 2.0, 12.0);
    for floor in [Db::new(-60.0), Db::new(-120.0)] {
        let mut d = dynamics(lift, 0.02, 0.001);
        let tail = d.tail(floor).samples().expect("a finite tail").get();
        after_loud_key(&mut d, 4_800);
        let key = vec![0.0; tail + 64];
        let input = vec![1.0; tail + 64];
        let gain: Vec<f64> = render(ChannelCount::MONO, &input, usize::MAX, |range, block| {
            still(&mut d, Planes::mono(&key[range]), block).unwrap();
        })
        .iter()
        .map(|&y| decibels(y))
        .collect();
        // The lift rests 12 dB up, which the floor of the output counts too.
        let measured = steps_to_come_within(&gain, 12.0, 0.0, followed(floor, 12.0, 12.0));
        assert!(measured <= tail, "{floor:?}: {measured} > {tail}");
        assert!(gain[0] < 12.0 - 0.1, "the gain started away from its rest");
    }
}

/// A curve that leaves silence alone has the rest 0 dB; one that lifts it has the lift.
#[test]
fn the_rest_is_the_curve_at_the_level_of_silence() {
    assert_eq!(
        dynamics(curve(-20.0, 4.0, 6.0), 0.01, 0.1).rest(),
        Db::UNITY
    );
    assert_eq!(
        dynamics(upward_compressor(-40.0, 2.0, 12.0), 0.01, 0.1).rest(),
        Db::new(12.0)
    );
    assert_eq!(
        dynamics(curve(-200.0, 2.0, 0.0), 0.01, 0.1).rest(),
        Db::new(-28.0)
    );
}

/// The floor the landing is measured to is twice the float's precision at 6.02 dB a bit: -277 dB for `f32`
/// (23 bits) and -626 dB for `f64` (52).
#[test]
fn the_exact_floor_is_twice_the_floats_precision() {
    assert!((exact_floor::<f32>().get() + 276.9).abs() < 0.1);
    assert!((exact_floor::<f64>().get() + 626.1).abs() < 0.1);
}

/// The key filter rings after the key stops and the detector reads the ring, so the gain starts to
/// ease only after it: the stated tail is the ring then the release. The worst key is the one
/// signed as the filter's response reversed, which leaves the most ring at a chosen frame.
#[test]
fn the_tail_covers_the_key_filters_ring_for_the_worst_key() {
    let (cutoff, q) = (Hz::new(100.0), Q::new(16.0).unwrap());
    for key_filter in [
        KeyFilter::BandPass { cutoff, q },
        KeyFilter::HighPass { cutoff, q },
    ] {
        let section: SvfCoefficients<f64> = match key_filter {
            KeyFilter::BandPass { .. } => Svf::bandpass(cutoff, q, RATE).unwrap().into(),
            _ => Svf::highpass(cutoff, q, RATE).unwrap().into(),
        };
        let mut state = SvfState::default();
        let h: Vec<f64> = (0..120_000)
            .map(|n| section.tick(&mut state, if n == 0 { 1.0 } else { 0.0 }))
            .collect();
        // A threshold far under the ring, so that any of it left keeps the gain down.
        let controls = DynamicsControls {
            key_filter,
            ..controls(-130.0, 4.0, 0.0, 0.005)
        };
        let fresh = compressor::<f64>(ChannelCount::MONO, &controls);
        for floor in [Db::new(-60.0), Db::new(-120.0)] {
            let tail = fresh.tail(floor).samples().expect("a finite tail").get();
            assert_eq!(
                fresh.tail_at(&controls, floor),
                Tail::Finite(Samples::new(tail))
            );
            for at in [0, tail] {
                let mut key = tutti_dsp_fixtures::ring_longest_input(&h, at, 30_000);
                let lead = key.len();
                key.resize(lead + tail + 2_000, 0.0);
                let input = vec![1.0; key.len()];
                let mut c = fresh.clone();
                let gain: Vec<f64> = render(ChannelCount::MONO, &input, 4_096, |range, block| {
                    still(&mut c, Planes::mono(&key[range]), block).unwrap();
                })
                .iter()
                .map(|&y| decibels(y))
                .collect();
                let deepest = gain[..lead].iter().fold(0.0f64, |m, g| m.max(g.abs()));
                let left = gain[lead + tail..]
                    .iter()
                    .fold(0.0f64, |m, g| m.max(g.abs()));
                assert!(
                    left <= floor.to_amplitude().get() * deepest,
                    "{key_filter:?} {floor:?} at {at}: {left} dB of {deepest} after {tail}"
                );
            }
        }
    }
}

/// With a key filter on, a curve that still moves under [`Db::FLOOR`] has no tail: the ring reads
/// levels there before it is 0. One that has reached its range by then, or has no key filter, has.
#[test]
fn a_curve_that_moves_under_the_floor_has_no_tail_behind_a_key_filter() {
    let keyed = |curve: UpwardCompressorCurve, key_filter| {
        let mut d = dynamics(curve, 0.0, 0.01);
        let controls = DynamicsControls {
            key_filter,
            ..DynamicsControls::new(curve)
        };
        let asked = d.tail_at(&controls, TAIL_FLOOR);
        d.retarget(&controls).unwrap();
        assert_eq!(d.tail(TAIL_FLOOR), asked);
        asked
    };
    let filter = KeyFilter::high_pass(Hz::new(100.0));
    // Under -20 dB at 2:1 the lift at -144 dB is 62 dB: a range of 400 leaves it moving.
    let open = upward_compressor(-20.0, 2.0, 400.0);
    let capped = upward_compressor(-20.0, 2.0, 12.0);
    assert_eq!(keyed(open, filter), Tail::Unknown);
    assert_ne!(keyed(open, KeyFilter::Off), Tail::Unknown);
    assert_ne!(keyed(capped, filter), Tail::Unknown);
}

/// The gain, in dB, a mono compressor gives a constant input `x` under `drive`.
fn driven_db(c: &mut Dynamics<f64, CompressorCurve>, x: f64, drive: &Drive<f64>) -> Vec<f64> {
    let input = vec![x; drive.threshold.len()];
    drive
        .render(c, &input, usize::MAX)
        .iter()
        .map(|&y| decibels(y / x))
        .collect()
}

/// A threshold offset is added to the threshold at its own frame: with instant times the gain at
/// each frame is the static curve at `T + offset`, and a step of -8 dB takes the reduction of a 0 dB
/// input over -20 dB at 4:1 from 15 dB to 21 dB at exactly the frame of the step.
#[test]
fn a_threshold_offset_moves_the_knee_at_its_frame() {
    let mut c = compressor::<f64>(ChannelCount::MONO, &controls(-20.0, 4.0, 0.0, 0.0));
    let mut drive = Drive::zeros(64);
    drive.threshold[30..].fill(-8.0);
    let got = driven_db(&mut c, 1.0, &drive);
    assert!(got[..30].iter().all(|g| (g + 15.0).abs() < 1e-9), "{got:?}");
    assert!(got[30..].iter().all(|g| (g + 21.0).abs() < 1e-9), "{got:?}");

    for (i, offset) in drive.threshold.iter_mut().enumerate() {
        *offset = i as f64 / 4.0;
    }
    let got = driven_db(&mut c, 1.0, &drive);
    for (i, g) in got.iter().enumerate() {
        let want = -0.75 * (0.0 - (-20.0 + i as f64 / 4.0)).max(0.0);
        assert!((g - want).abs() < 1e-9, "frame {i}: {g} against {want}");
    }
}

/// A makeup offset is added after the ramp and is not ramped: at frame `k` of a ramp from 0 to 6 dB
/// over 240 frames the gain is `6 (k + 1) / 240` dB plus the frame's offset.
#[test]
fn a_makeup_offset_is_added_to_the_ramping_makeup() {
    let mut c = compressor::<f64>(ChannelCount::MONO, &controls(0.0, 1.0, 0.0, 0.0));
    c.retarget(&DynamicsControls {
        makeup: Db::new(6.0),
        ..controls(0.0, 1.0, 0.0, 0.0)
    })
    .unwrap();
    let mut drive = Drive::zeros(300);
    for (i, offset) in drive.makeup.iter_mut().enumerate() {
        *offset = if i % 2 == 0 { -3.0 } else { 1.5 };
    }
    let got = driven_db(&mut c, 0.25, &drive);
    for (i, g) in got.iter().enumerate() {
        let want = (6.0 * (i + 1) as f64 / 240.0).min(6.0) + drive.makeup[i];
        assert!((g - want).abs() < 1e-9, "frame {i}: {g} against {want}");
    }
}

/// An attack or release offset in octaves changes the follower's step at its own frame: the gain
/// change follows `c += (target - c) (1 - exp(-1 / (tau 2^offset fs)))`, computed here apart from the
/// dsp, with +1 octave from frame 100 and -2 octaves from frame 200, falling and then recovering.
#[test]
fn a_time_offset_changes_the_followers_step_at_its_frame() {
    let (attack, release) = (0.002, 0.004);
    let offset = |i: usize| match i % 400 {
        0..100 => 0.0,
        100..200 => 1.0,
        200..300 => -2.0,
        _ => 0.5,
    };
    let mut drive = Drive::zeros(800);
    for i in 0..800 {
        drive.attack[i] = offset(i);
        drive.release[i] = -offset(i);
    }
    let mut c = compressor::<f64>(ChannelCount::MONO, &controls(-20.0, 4.0, attack, release));
    // 0 dB for 400 frames, then far under the threshold.
    let level = |i: usize| if i < 400 { 1.0 } else { 0.001 };
    let input: Vec<f64> = (0..800).map(level).collect();
    let got = drive.render(&mut c, &input, usize::MAX);
    let mut change = 0.0f64;
    for i in 0..800 {
        let target = if i < 400 { -15.0 } else { 0.0 };
        let tau = if i < 400 {
            attack * 2f64.powf(drive.attack[i])
        } else {
            release * 2f64.powf(drive.release[i])
        };
        change += (target - change) * (1.0 - (-1.0 / (tau * 48_000.0)).exp());
        let at = decibels(got[i] / input[i]);
        assert!(
            (at - change).abs() < 1e-9,
            "frame {i}: {at} against {change}"
        );
    }
}

/// The offsets of each control, over noise and a key filter: the same bits however the stream is cut,
/// in both floats.
#[test]
fn varying_offsets_render_the_same_at_any_cut() {
    fn check<F: Float>() {
        let input: Vec<F> = noise(2_000, 5).into_iter().map(F::from_design).collect();
        let mut drive = Drive::<F>::zeros(input.len());
        for i in 0..input.len() {
            drive.threshold[i] = F::from_design(((i / 3) % 11) as f64 - 5.0);
            drive.makeup[i] = F::from_design(((i / 7) % 5) as f64);
            drive.attack[i] = F::from_design(((i / 13) % 3) as f64 - 1.0);
            drive.release[i] = F::from_design(((i / 29) % 3) as f64 - 1.0);
        }
        let run = |cut: usize| {
            let mut c = compressor::<F>(
                ChannelCount::MONO,
                &DynamicsControls {
                    key_filter: KeyFilter::high_pass(Hz::new(200.0)),
                    ..controls(-20.0, 4.0, 0.001, 0.01)
                },
            );
            c.retarget(&DynamicsControls {
                makeup: Db::new(3.0),
                key_filter: KeyFilter::high_pass(Hz::new(200.0)),
                ..controls(-20.0, 4.0, 0.001, 0.01)
            })
            .unwrap();
            drive.render(&mut c, &input, cut)
        };
        let whole = run(usize::MAX);
        for cut in [1, 17, 64, 512] {
            assert_eq!(run(cut), whole, "cut {cut}");
        }
    }
    check::<f32>();
    check::<f64>();
}

/// A frame that is not finite is an offset of 0, on the loop that reads the signals: signals of NaN
/// and infinities give the bits of signals of zeros, which take the loop that reads none, and so does
/// a signal whose every frame a law maps to the control (a time of 0 in octaves).
#[test]
fn a_frame_that_is_not_finite_reads_the_control_bit_for_bit() {
    let input: Vec<f32> = noise(1_000, 9).into_iter().map(|x| x as f32).collect();
    let controls = DynamicsControls {
        makeup: Db::new(2.5),
        key_filter: KeyFilter::high_pass(Hz::new(100.0)),
        ..controls(-18.3, 3.0, 0.0017, 0.029)
    };
    let run = |drive: &Drive<f32>| {
        let mut c = compressor::<f32>(ChannelCount::MONO, &controls);
        drive.render(&mut c, &input, 64)
    };
    let zeros = run(&Drive::zeros(input.len()));
    let mut wild = Drive::zeros(input.len());
    for signal in [
        &mut wild.threshold,
        &mut wild.makeup,
        &mut wild.attack,
        &mut wild.release,
    ] {
        for (i, frame) in signal.iter_mut().enumerate() {
            *frame = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY][i % 3];
        }
    }
    assert_eq!(run(&wild), zeros);

    let instant = self::controls(-18.3, 3.0, 0.0, 0.0);
    let run = |drive: &Drive<f32>| {
        let mut c = compressor::<f32>(ChannelCount::MONO, &instant);
        drive.render(&mut c, &input, 64)
    };
    let mut octaves = Drive::zeros(input.len());
    octaves.attack.fill(1.0);
    octaves.release.fill(-1.0);
    assert_eq!(run(&octaves), run(&Drive::zeros(input.len())));
}

/// Each sum is clamped into its domain: a threshold and a makeup into 400 dB either way, a time to 0
/// or more. A time past the floats is not finite and reads the control.
#[test]
fn the_sums_are_clamped_into_their_domains() {
    let gain = |drive: &Drive<f64>, controls: &Controls| {
        let mut c = compressor::<f64>(ChannelCount::MONO, controls);
        *driven_db(&mut c, 1.0, drive).last().unwrap()
    };
    let set = controls(-20.0, 4.0, 0.0, 0.0);
    let mut drive = Drive::zeros(8);
    // The threshold at -400 dB: (1 - 1/4) * 400 = 300 dB of reduction.
    drive.threshold.fill(-1e9);
    assert!((gain(&drive, &set) + 300.0).abs() < 1e-9);
    drive.threshold.fill(1e9);
    assert!(gain(&drive, &set).abs() < 1e-9);
    drive.threshold.fill(0.0);
    drive.makeup.fill(1e9);
    assert!((gain(&drive, &set) - (400.0 - 15.0)).abs() < 1e-9);
    drive.makeup.fill(-1e9);
    assert!((gain(&drive, &set) + 415.0).abs() < 1e-9);
    drive.makeup.fill(0.0);

    // A linear offset that takes a 10 ms attack under 0 is an instant attack, and an offset of
    // 2000 octaves is not finite, so the attack stays at 10 ms.
    let slow = controls(-20.0, 4.0, 0.01, 0.01);
    let input = [1.0f64; 8];
    let zeros = [0.0f64; 8];
    let first = |attack: Modulation<'_, f64>| {
        let mut c = compressor::<f64>(ChannelCount::MONO, &slow);
        let out = render(ChannelCount::MONO, &input, usize::MAX, |_, block| {
            let signals = DynamicsSignals {
                threshold: linear(&zeros),
                makeup: linear(&zeros),
                attack,
                release: linear(&zeros),
            };
            c.process(signals, block.input(), block).unwrap();
        });
        decibels(out[0])
    };
    assert!((first(linear(&[-1.0; 8])) + 15.0).abs() < 1e-9);
    let base = first(linear(&zeros));
    assert!(base > -0.1, "{base}");
    assert_eq!(first(octaves(&[2000.0; 8])), base);
}

/// A signal shorter than the block is refused, whichever it is, and nothing runs: the output is left
/// as it was and the next block renders as a fresh processor's.
#[test]
fn a_short_signal_is_refused_and_nothing_runs() {
    let input = [1.0f64; 32];
    let controls = controls(-20.0, 4.0, 0.001, 0.01);
    let mut c = compressor::<f64>(ChannelCount::MONO, &controls);
    for short in 0..4 {
        let mut drive = Drive::zeros(32);
        [
            &mut drive.threshold,
            &mut drive.makeup,
            &mut drive.attack,
            &mut drive.release,
        ][short]
            .pop();
        let lengths = [
            drive.threshold.len(),
            drive.makeup.len(),
            drive.attack.len(),
            drive.release.len(),
        ];
        let mut output = [7.0f64; 32];
        let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
        let signals = DynamicsSignals {
            threshold: linear(&drive.threshold),
            makeup: linear(&drive.makeup),
            attack: octaves(&drive.attack),
            release: octaves(&drive.release),
        };
        assert_eq!(
            c.process(signals, block.input(), &mut block),
            Err(BlockMismatch::Frames {
                expected: Samples::new(32),
                found: Samples::new(31),
            }),
            "{lengths:?}"
        );
        assert_eq!(output, [7.0; 32]);
    }
    let mut fresh = compressor::<f64>(ChannelCount::MONO, &controls);
    assert_eq!(gains_db(&mut c, 1.0, 32), gains_db(&mut fresh, 1.0, 32));
}

/// While an offset of the last call moved a control the tail is not known, whichever the control; a
/// call of zeros or a reset gives the figure of the controls again.
#[test]
fn the_tail_is_unknown_after_a_call_that_was_driven() {
    let controls = controls(-20.0, 4.0, 0.001, 0.01);
    let mut c = compressor::<f64>(ChannelCount::MONO, &controls);
    let figure = c.tail(TAIL_FLOOR);
    assert!(matches!(figure, Tail::Finite(_)));
    for which in 0..4 {
        let mut drive = Drive::zeros(16);
        [
            &mut drive.threshold,
            &mut drive.makeup,
            &mut drive.attack,
            &mut drive.release,
        ][which][3] = 1.0;
        driven_db(&mut c, 1.0, &drive);
        assert_eq!(c.tail(TAIL_FLOOR), Tail::Unknown, "signal {which}");
        assert_eq!(c.tail_at(&controls, TAIL_FLOOR), Tail::Unknown);
        driven_db(&mut c, 1.0, &Drive::zeros(16));
        assert_eq!(c.tail(TAIL_FLOOR), figure);
        driven_db(&mut c, 1.0, &drive);
        c.reset();
        assert_eq!(c.tail(TAIL_FLOOR), figure);
    }
}

// Skipping.

/// `frames` frames of a silent key on a constant input, in blocks of `cut`.
fn silence_cut<F: Float, C: GainCurve>(d: &mut Dynamics<F, C>, frames: usize, cut: usize) {
    let key = vec![F::ZERO; frames];
    let input = vec![F::ONE; frames];
    render(ChannelCount::MONO, &input, cut, |range, block| {
        still(d, Planes::mono(&key[range]), block).unwrap();
    });
}

/// Compares `skip`, which advances over `frames`, with `ran`, which runs them in blocks of `cut`:
/// the ramp, the tail, the meter and the bits of the sound that follows.
fn assert_advanced<F: Float, C: GainCurve>(
    mut ran: Dynamics<F, C>,
    mut skip: Dynamics<F, C>,
    frames: usize,
    cut: usize,
) {
    silence_cut(&mut ran, frames, cut);
    skip.advance(Samples::new(frames));
    let at = (frames, cut);
    assert_eq!(skip.is_makeup_ramping(), ran.is_makeup_ramping(), "{at:?}");
    assert_eq!(skip.tail(TAIL_FLOOR), ran.tail(TAIL_FLOOR), "{at:?}");
    assert_eq!(skip.take_deepest(), ran.take_deepest(), "{at:?}");
    assert!(sound_back(&mut skip) == sound_back(&mut ran), "{at:?}");
}

/// The frames skipped: none, a few, the ramp's length and either side of it, and far past it.
const SKIPS: [usize; 8] = [0, 1, 7, 64, 239, 240, 241, 5_003];

/// A compressor that has been reset and is given a new makeup, then advanced, gives the bits of
/// one that ran the silence, however the silence was cut and wherever in the ramp it ends, with
/// and without a key filter.
#[test]
fn advance_replays_the_makeup_ramp_of_a_reset_compressor() {
    fn check<F: Float>(key_filter: KeyFilter) {
        for skipped in SKIPS {
            for cut in CUTS {
                flush_denormals::with_no_denormals(|| {
                    let mut d = after_lead::<F, _>(curve(-20.0, 4.0, 6.0), 0.005, 0.02, key_filter);
                    d.reset();
                    d.take_deepest();
                    d.retarget(&DynamicsControls {
                        times: times(0.005, 0.02),
                        key_filter,
                        makeup: Db::new(12.0),
                        ..DynamicsControls::new(curve(-20.0, 4.0, 6.0))
                    })
                    .unwrap();
                    assert!(d.is_makeup_ramping());
                    assert_advanced(d.clone(), d, skipped, cut);
                });
            }
        }
    }
    check::<f64>(KeyFilter::Off);
    check::<f32>(KeyFilter::high_pass(Hz::new(100.0)));
}

/// An upward compressor at rest on its lift, given a new makeup: advancing replays the ramp, and
/// the meter reads the lift it rests at, as after the run.
#[test]
fn advance_replays_the_makeup_ramp_over_a_rest_that_lifts() {
    fn check<F: Float>() {
        for skipped in SKIPS {
            flush_denormals::with_no_denormals(|| {
                let lift = upward_compressor(-40.0, 2.0, 12.0);
                let mut d = after_lead::<F, _>(lift, 0.005, 0.005, KeyFilter::Off);
                let cap = cap(&d, 0.005, 0.005);
                frames_to_rest(&mut d, cap + 64).expect("it comes to rest");
                d.take_deepest();
                d.retarget(&DynamicsControls {
                    times: times(0.005, 0.005),
                    makeup: Db::new(-9.0),
                    ..DynamicsControls::new(lift)
                })
                .unwrap();
                assert_advanced(d.clone(), d, skipped, 100);
            });
        }
    }
    check::<f64>();
    check::<f32>();
}

/// After a call that drove a control, silence at offsets of zero gives the tail back, and so does
/// advancing over it.
#[test]
fn advance_is_frames_of_offsets_of_zero() {
    let mut d = compressor::<f64>(ChannelCount::MONO, &controls(-20.0, 4.0, 0.005, 0.02));
    let drive = Drive {
        threshold: vec![-3.0; 4],
        ..Drive::zeros(4)
    };
    drive.render(&mut d, &[0.0; 4], usize::MAX);
    assert_eq!(d.tail(TAIL_FLOOR), Tail::Unknown);
    assert_advanced(d.clone(), d, 64, usize::MAX);
}

/// Silence through the largest lift and makeup is silence: a gain of 800 dB is over `f32`, and is
/// limited to what the float can express before it multiplies the zero. The driven path is the same.
#[test]
fn silence_under_the_largest_lift_and_makeup_is_silent() {
    fn check<F: Float>() {
        let curve =
            UpwardCompressorCurve::new(Db::new(400.0), None, Db::new(0.0), Db::new(400.0)).unwrap();
        let controls = DynamicsControls {
            makeup: Db::new(400.0),
            ..DynamicsControls::new(curve)
        };
        let mut c = Dynamics::<F, _>::new(ChannelCount::MONO, RATE, STEPS, curve);
        c.retarget(&controls).unwrap();
        c.jump_to_target();
        let silence = vec![F::ZERO; 512];
        let mut drive = Drive::zeros(512);
        for moved in [F::ZERO, F::lit(-1.0)] {
            drive.threshold.fill(moved);
            for y in drive.render(&mut c, &silence, 64) {
                assert!(y == F::ZERO, "{}", y.into());
            }
        }
    }
    check::<f32>();
    check::<f64>();
}
