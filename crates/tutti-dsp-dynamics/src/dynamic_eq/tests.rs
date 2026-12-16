use tutti_buffers::{BlockMismatch, PlanesMut};
use tutti_dsp_fixtures::{assert_tail_covers, noise, sine, tail_stimuli};

use super::*;
use crate::testing::{CUTS, amp, db, render};

const RATE: SampleRate = SampleRate::HZ_48000;

fn controls(mode: DynamicMode, threshold: f64, ratio: f64) -> DynamicEqControls {
    DynamicEqControls {
        centre: Hz::new(1_000.0),
        q: Q::new(2.0).unwrap(),
        mode,
        threshold: Db::new(threshold),
        ratio: CompressionRatio::new(ratio),
        times: Ballistics::new(Seconds::new(0.005), Seconds::new(0.005)).unwrap(),
        range: Db::new(12.0),
        ..DynamicEqControls::default()
    }
}

fn eq<F: Float + Lerp>(c: &DynamicEqControls) -> DynamicEq<F> {
    let mut e = DynamicEq::new(ChannelCount::MONO, RATE, Samples::new(16)).unwrap();
    e.retarget(c).unwrap();
    e.jump_to_target();
    e
}

fn run(e: &mut DynamicEq<f64>, input: &[f64]) -> Vec<f64> {
    render(ChannelCount::MONO, input, usize::MAX, |_, b| {
        e.process(b.input(), b).unwrap();
    })
}

fn rms(x: &[f64]) -> f64 {
    (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64).sqrt()
}

/// A tone through the band at `frequency` and `level` dBFS for a second, and the gain it settles at
/// (the RMS of the last 100 ms against the input's), in dB.
fn settled_gain(c: &DynamicEqControls, frequency: f64, level: f64) -> f64 {
    let mut e = eq::<f64>(c);
    let input: Vec<f64> = sine(48_000, Hz::new(frequency), RATE)
        .iter()
        .map(|&x| amp(level) * x)
        .collect();
    let out = run(&mut e, &input);
    db(rms(&out[43_200..]) / rms(&input[43_200..]))
}

/// A band that does nothing leaves the signal bit for bit: the bell at 0 dB is the identity, with a
/// threshold never reached, in either mode.
#[test]
fn a_band_that_never_acts_is_the_identity() {
    let input: Vec<f64> = noise(4_000, 8).iter().map(|&x| 0.5 * x).collect();
    for (mode, threshold) in [
        (DynamicMode::Downward, 300.0),
        (DynamicMode::Upward, -300.0),
    ] {
        let mut e = eq::<f64>(&controls(mode, threshold, 4.0));
        assert_eq!(run(&mut e, &input), input, "{mode:?}");
        assert_eq!(e.gain(), Db::UNITY);
    }
    // And a ratio of 1, whatever the threshold.
    let mut e = eq::<f64>(&controls(DynamicMode::Downward, -100.0, 1.0));
    assert_eq!(run(&mut e, &input), input);
}

/// A tone at the band's centre over the threshold is turned down by what the compressor's curve
/// gives for its level (Giannoulis, Massberg and Reiss, hard knee: `(1 - 1/R)(x - T)`), the bell's
/// gain at its centre being its design gain; and held to the range when the curve asks for more.
#[test]
fn a_tone_at_the_centre_is_turned_down_by_the_curve_and_held_to_the_range() {
    let c = controls(DynamicMode::Downward, -20.0, 4.0);
    let want = -0.75 * (-6.0206 + 20.0);
    let got = settled_gain(&c, 1_000.0, -6.0206);
    assert!((got - want).abs() < 0.1, "{got} against {want}");
    // 0 dBFS asks for 15 dB, the range is 12.
    let got = settled_gain(&c, 1_000.0, 0.0);
    assert!((got + 12.0).abs() < 0.1, "{got}");
    // Under the threshold nothing is done.
    let got = settled_gain(&c, 1_000.0, -30.0);
    assert!(got.abs() < 0.01, "{got}");
}

/// The upward band lifts a tone under the threshold by the curve mirrored about it: a tone 15 dB
/// under a threshold of -20 dB is given `(1 - 1/R)` of the 15 dB it is under, 11.25 dB at 4:1.
#[test]
fn the_upward_band_lifts_what_is_under_the_threshold() {
    let c = controls(DynamicMode::Upward, -20.0, 4.0);
    let got = settled_gain(&c, 1_000.0, -35.0);
    assert!((got - 0.75 * 15.0).abs() < 0.1, "{got}");
    assert!(
        settled_gain(&c, 1_000.0, -10.0).abs() < 0.01,
        "a loud tone is left alone"
    );
}

/// The detector hears the band only: a loud tone far from the centre is 30 dB down in the
/// band-pass, under the threshold, and the output is the input.
#[test]
fn a_loud_tone_outside_the_band_does_not_move_it() {
    let c = controls(DynamicMode::Downward, -20.0, 4.0);
    let input: Vec<f64> = sine(24_000, Hz::new(15_000.0), RATE)
        .iter()
        .map(|&x| 0.9 * x)
        .collect();
    let mut e = eq::<f64>(&c);
    assert_eq!(run(&mut e, &input), input);
}

/// Any cut of the stream into blocks renders the same bits, in both modes, with the gain moving.
#[test]
fn the_output_does_not_depend_on_how_the_stream_is_cut() {
    let input: Vec<f32> = noise(2 * 1_500, 5)
        .iter()
        .map(|&x| 0.6 * x as f32)
        .collect();
    for (mode, threshold) in [(DynamicMode::Downward, -50.0), (DynamicMode::Upward, -18.0)] {
        let make = || {
            let mut e =
                DynamicEq::<f32>::new(ChannelCount::STEREO, RATE, Samples::new(16)).unwrap();
            e.retarget(&controls(mode, threshold, 5.0)).unwrap();
            e.jump_to_target();
            e
        };
        let whole = {
            let mut e = make();
            render(ChannelCount::STEREO, &input, usize::MAX, |_, b| {
                e.process(b.input(), b).unwrap()
            })
        };
        assert!(whole != input);
        for cut in CUTS {
            let mut e = make();
            let got = render(ChannelCount::STEREO, &input, cut, |_, b| {
                e.process(b.input(), b).unwrap()
            });
            assert_eq!(got, whole, "{mode:?} cut {cut}");
        }
    }
}

/// The band rings for the tail it reports, at its largest boost or cut, for an impulse, a noise burst
/// and a step.
#[test]
fn the_tail_covers_the_ring_out() {
    for mode in [DynamicMode::Downward, DynamicMode::Upward] {
        for (name, input) in tail_stimuli(400) {
            let mut e = DynamicEq::<f32>::new(ChannelCount::MONO, RATE, Samples::new(16)).unwrap();
            e.retarget(&controls(mode, -150.0, 20.0)).unwrap();
            e.jump_to_target();
            let Tail::Finite(tail) = e.tail() else {
                panic!("a finite tail");
            };
            let mut padded = input.clone();
            padded.resize(input.len() + tail.get() + 4_000, 0.0);
            let out = render(ChannelCount::MONO, &padded, usize::MAX, |_, b| {
                e.process(b.input(), b).unwrap()
            });
            assert_tail_covers(
                name,
                input.len(),
                tail.get(),
                tutti_dsp_lti::TAIL_FLOOR,
                &[&out],
            );
        }
    }
}

/// A NaN or an infinity in the signal passes and the bell's channel resets after the block: the
/// output after it is the finite signal's.
#[test]
fn a_non_finite_sample_does_not_latch() {
    let mut e = eq::<f32>(&controls(DynamicMode::Downward, -20.0, 4.0));
    let wave: Vec<f32> = sine(30_000, Hz::new(1_000.0), RATE)
        .iter()
        .map(|&x| 0.5 * x as f32)
        .collect();
    let mut input = wave.clone();
    input[100] = f32::NAN;
    input[200] = f32::INFINITY;
    let mut out = render(ChannelCount::MONO, &input, 1_000, |_, b| {
        e.process(b.input(), b).unwrap()
    });
    let tail = out.split_off(10_000);
    assert!(tail.iter().all(|y| y.is_finite()), "the bell recovers");
}

/// Controls that cannot run are refused by name and change nothing; the interval is 1 to 64 frames;
/// another width or a key at another frame count is refused.
#[test]
fn what_cannot_run_is_refused() {
    assert!(DynamicEq::<f32>::new(ChannelCount::MONO, RATE, Samples::new(0)).is_err());
    assert!(DynamicEq::<f32>::new(ChannelCount::MONO, RATE, Samples::new(65)).is_err());
    let mut e = eq::<f32>(&controls(DynamicMode::Downward, -20.0, 4.0));
    let before = e.design;
    for bad in [
        DynamicEqControls {
            centre: Hz::new(24_000.0),
            ..DynamicEqControls::default()
        },
        DynamicEqControls {
            centre: Hz::new(0.0),
            ..DynamicEqControls::default()
        },
        DynamicEqControls {
            range: Db::new(101.0),
            ..DynamicEqControls::default()
        },
        DynamicEqControls {
            range: Db::new(-1.0),
            ..DynamicEqControls::default()
        },
        DynamicEqControls {
            ratio: CompressionRatio::new(0.5),
            ..DynamicEqControls::default()
        },
        DynamicEqControls {
            threshold: Db::new(f64::NAN),
            ..DynamicEqControls::default()
        },
    ] {
        assert!(e.retarget(&bad).is_err(), "{bad:?}");
        assert_eq!(e.design, before);
    }
    let input = [0.5f32; 16];
    let mut out = [7.0f32; 16];
    let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut out)).unwrap();
    let key = [0.0f32; 3];
    assert!(matches!(
        e.process(Planes::mono(&key), &mut block),
        Err(BlockMismatch::Frames { .. })
    ));
    assert_eq!(out, [7.0; 16]);
    assert_eq!(e.latency(), Latency::ZERO);
}
