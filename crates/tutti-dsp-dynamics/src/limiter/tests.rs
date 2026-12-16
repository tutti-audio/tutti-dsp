use tutti_buffers::{BlockMismatch, PlanesMut};
use tutti_dsp_fixtures::{noise, tail_stimuli};
use tutti_test_support::range_contract::{RangeContract, check_range_contract};

use super::*;
use crate::testing::{CUTS, amp, render, true_peak};

const RATE: SampleRate = SampleRate::HZ_48000;

fn lookahead(seconds: f64) -> Lookahead {
    Lookahead::new(Seconds::new(seconds)).unwrap()
}

fn controls(threshold: f64, ceiling: f64, release: f64) -> LimiterControls {
    LimiterControls {
        threshold: Db::new(threshold),
        ceiling: Db::new(ceiling),
        release: Seconds::new(release),
    }
}

fn limiter<F: Float + Lerp>(channels: ChannelCount, controls: &LimiterControls) -> Limiter<F> {
    let mut l = Limiter::new(channels, lookahead(0.002), RATE);
    l.retarget(controls).unwrap();
    l
}

fn run<F: Float + Lerp>(l: &mut Limiter<F>, channels: ChannelCount, input: &[F]) -> Vec<F> {
    render(channels, input, usize::MAX, |_, block| {
        l.process(LimiterSignals::default(), block).unwrap();
    })
}

/// A burst of loud material: noise at +14 dB with a few full-scale spikes and a sine at +9 dB.
fn loud(frames: usize) -> Vec<f64> {
    let mut x: Vec<f64> = noise(frames, 5).iter().map(|&v| 5.0 * v).collect();
    for k in (100..frames).step_by(713) {
        x[k] = 8.0;
        x[k + 1] = -7.0;
    }
    for (i, v) in x.iter_mut().enumerate().skip(frames / 2) {
        *v += 2.8 * (core::f64::consts::TAU * 3_000.0 * i as f64 / 48_000.0).sin();
    }
    x
}

/// After the lookahead, no output sample is over the ceiling, for noise, spikes and a loud sine, on
/// both channels of a pair at different levels, in `f64` and in `f32`, at ceilings from -12 to 0 dB.
#[test]
fn the_output_never_exceeds_the_ceiling() {
    for ceiling in [-12.0, -6.0, -1.0, 0.0] {
        let c = controls(-20.0, ceiling, 0.05);
        let mut l = limiter::<f64>(ChannelCount::STEREO, &c);
        let mut input = loud(6_000);
        input.extend(loud(6_000).iter().map(|v| 0.4 * v));
        let out = run(&mut l, ChannelCount::STEREO, &input);
        let top = out.iter().fold(0.0f64, |p, &y| p.max(y.abs()));
        let limit = amp(ceiling);
        assert!(
            top <= limit * (1.0 + 1e-12),
            "{ceiling} dB: {top} over {limit}"
        );
        assert!(
            top > 0.9 * limit,
            "the limiter reaches the ceiling and does not sit far below it"
        );

        let mut l = limiter::<f32>(ChannelCount::STEREO, &c);
        let narrow: Vec<f32> = input.iter().map(|&v| v as f32).collect();
        let out = run(&mut l, ChannelCount::STEREO, &narrow);
        let top = out.iter().fold(0.0f32, |p, &y| p.max(y.abs()));
        assert!(
            f64::from(top) <= limit * (1.0 + 1e-6),
            "f32 {ceiling} dB: {top}"
        );
    }
}

/// A signal under the threshold is moved by the drive, `ceiling - threshold`, and by nothing else:
/// 14 dB under the threshold, 5 dB of drive.
#[test]
fn a_quiet_signal_is_moved_by_the_drive_only() {
    let mut l = limiter::<f64>(ChannelCount::MONO, &controls(-6.0, -1.0, 0.1));
    let input = vec![amp(-20.0); 2_000];
    let out = run(&mut l, ChannelCount::MONO, &input);
    let latency = l.latency().samples().get();
    assert!(
        out[..latency].iter().all(|&y| y == 0.0),
        "silent for the lookahead"
    );
    for &y in &out[latency..] {
        assert!((y - amp(-15.0)).abs() < 1e-12, "{y}");
    }
}

/// The signal is delayed by exactly the latency: an impulse under the threshold, with no drive,
/// comes out at that frame and nowhere else.
#[test]
fn the_signal_is_delayed_by_the_lookahead() {
    for ms in [0.0005, 0.002, 0.005] {
        let mut l = Limiter::<f64>::new(ChannelCount::MONO, lookahead(ms), RATE);
        l.retarget(&controls(0.0, 0.0, 0.1)).unwrap();
        let mut input = vec![0.0; 1_000];
        input[3] = 0.5;
        let out = run(&mut l, ChannelCount::MONO, &input);
        let frames = Seconds::new(ms).to_samples_ceil(RATE).get();
        assert_eq!(l.latency().samples().get(), frames);
        assert_eq!(out[3 + frames], 0.5);
        assert_eq!(out.iter().filter(|&&y| y != 0.0).count(), 1);
    }
}

/// The attack is instant and the release is a one-pole time constant: after a spike the gain
/// recovers as `1 - (1 - g0) e^(-t / tau)`, so one time constant later it has covered `1 - 1/e` of
/// the way back to unity. The gain is read off a constant quiet signal after the spike's window.
#[test]
fn the_gain_recovers_with_the_release_time_constant() {
    let tau = 0.010; // 480 frames
    let mut l = limiter::<f64>(ChannelCount::MONO, &controls(0.0, 0.0, tau));
    let mut input = vec![0.1; 3_000];
    input[0] = 4.0;
    let out = run(&mut l, ChannelCount::MONO, &input);
    let latency = l.latency().samples().get();
    let g0 = 1.0 / 4.0;
    for k in [1usize, 100, 480, 1_000] {
        let want = 1.0 - (1.0 - g0) * (-(k as f64) / 480.0).exp();
        let got = out[latency + k] / 0.1;
        assert!((got - want).abs() < 1e-9, "k {k}: {got} against {want}");
    }
    // The spike itself comes out at the ceiling, 0 dB.
    assert!((out[latency] - 1.0).abs() < 1e-12);
}

/// Any cut of the stream into blocks renders the same bits, in both detection modes.
#[test]
fn the_output_does_not_depend_on_how_the_stream_is_cut() {
    let input: Vec<f32> = loud(3_000).iter().map(|&v| v as f32).collect();
    let stereo: Vec<f32> = input.iter().chain(input.iter().rev()).copied().collect();
    for true_peak in [false, true] {
        let make = || {
            let mut l = if true_peak {
                Limiter::<f32>::true_peak(ChannelCount::STEREO, lookahead(0.002), RATE).unwrap()
            } else {
                Limiter::<f32>::new(ChannelCount::STEREO, lookahead(0.002), RATE)
            };
            l.retarget(&controls(-12.0, -3.0, 0.02)).unwrap();
            l
        };
        let whole = {
            let mut l = make();
            run(&mut l, ChannelCount::STEREO, &stereo)
        };
        assert!(whole.iter().any(|&y| y != 0.0));
        for cut in CUTS {
            let mut l = make();
            let got = render(ChannelCount::STEREO, &stereo, cut, |_, block| {
                l.process(LimiterSignals::default(), block).unwrap();
            });
            assert_eq!(got, whole, "true peak {true_peak}, cut {cut}");
        }
    }
}

/// The inter-sample-peak test of ITU-R BS.1770 Annex 2, Attachment 1: a tone at a quarter of the
/// sample rate whose samples all fall 45 degrees from its peaks reads 3 dB under its true peak on a
/// sample meter. A sine of amplitude 2 (+6 dB) has the samples `+-sqrt 2` and a true peak of 2. A
/// sample-peak limiter holds the samples to the ceiling and leaves the true peak 3 dB over it; a
/// true-peak limiter holds the true peak to the ceiling, within the oversampler's margin.
#[test]
fn a_true_peak_limiter_holds_the_inter_sample_peak_a_sample_limiter_leaves() {
    let quarter: Vec<f64> = (0..8_000)
        .map(|n| {
            2.0 * (core::f64::consts::FRAC_PI_2 * n as f64 + core::f64::consts::FRAC_PI_4).sin()
        })
        .collect();
    let sample_peak = quarter.iter().fold(0.0f64, |p, &v| p.max(v.abs()));
    assert!(
        (sample_peak - 2.0 * core::f64::consts::FRAC_PI_4.sin()).abs() < 1e-9,
        "samples are 3 dB under the peak"
    );
    assert!((true_peak(&quarter, 64) - 2.0).abs() < 0.01);

    let c = controls(-20.0, 0.0, 0.001);
    let mut sample = limiter::<f64>(ChannelCount::MONO, &c);
    let out = run(&mut sample, ChannelCount::MONO, &quarter);
    let settle = 2_000;
    let sample_top = out[settle..].iter().fold(0.0f64, |p, &y| p.max(y.abs()));
    assert!(sample_top <= 1.0 + 1e-12);
    assert!(
        true_peak(&out[settle..], 64) > 1.3,
        "the true peak is over the ceiling by 3 dB"
    );

    let mut exact = Limiter::<f64>::true_peak(ChannelCount::MONO, lookahead(0.0001), RATE).unwrap();
    exact.retarget(&c).unwrap();
    let out = run(&mut exact, ChannelCount::MONO, &quarter);
    let top = true_peak(&out[settle..], 64);
    let margin = Limiter::<f64>::TRUE_PEAK_MARGIN.to_amplitude().get();
    assert!(top <= margin, "{top} over {margin}");
    assert!(top > 0.9, "and not far under the ceiling: {top}");
}

/// The true-peak limiter holds the true peak of loud, broadband material to the ceiling plus the
/// margin, and its latency covers the oversampler's up delay.
#[test]
fn a_true_peak_limiter_holds_the_reconstructed_peak_of_loud_material() {
    let limit = amp(-3.0) * Limiter::<f64>::TRUE_PEAK_MARGIN.to_amplitude().get();
    for release in [0.001, 0.01, 0.1] {
        let mut l = Limiter::<f64>::true_peak(ChannelCount::MONO, lookahead(0.0001), RATE).unwrap();
        l.retarget(&controls(-12.0, -3.0, release)).unwrap();
        // The 100 us request is under what the oversampler needs: the latency is longer.
        assert!(l.latency().samples().get() > 5);
        let out = run(&mut l, ChannelCount::MONO, &loud(8_000));
        let top = true_peak(&out[1_000..7_000], 64);
        assert!(top <= limit, "release {release}: {top} over {limit}");
        assert!(top > amp(-3.0) * 0.9, "release {release}: {top}");
    }
}

/// A NaN reads as quiet and comes out as NaN; an infinity comes out finite; the gain after them is
/// the finite signal's.
#[test]
fn a_non_finite_sample_does_not_latch() {
    for true_peak in [false, true] {
        let mut l = if true_peak {
            Limiter::<f32>::true_peak(ChannelCount::MONO, lookahead(0.001), RATE).unwrap()
        } else {
            Limiter::<f32>::new(ChannelCount::MONO, lookahead(0.001), RATE)
        };
        l.retarget(&controls(-6.0, -1.0, 0.002)).unwrap();
        let mut input = vec![0.1f32; 4_000];
        input[100] = f32::NAN;
        input[200] = f32::INFINITY;
        input[300] = f32::NEG_INFINITY;
        let out = run(&mut l, ChannelCount::MONO, &input);
        let latency = l.latency().samples().get();
        assert!(out[100 + latency].is_nan());
        assert!(out[200 + latency].is_finite() && out[300 + latency].is_finite());
        assert!(out[200 + latency] >= 0.0 && out[300 + latency] <= 0.0);
        assert!(out[3_900].is_finite());
        assert!(
            (out[3_900] - 0.1 * amp(5.0) as f32).abs() < 1e-5,
            "{}",
            out[3_900]
        );
    }
}

/// A ceiling driven per frame is the ceiling of that frame, and a threshold driven per frame moves
/// the drive: with the threshold signal at -6 and ceiling signal at -1, the curve is the set one.
#[test]
fn a_driven_ceiling_is_read_per_frame() {
    let mut l = limiter::<f64>(ChannelCount::MONO, &controls(-6.0, 0.0, 0.01));
    let input = vec![0.5; 400];
    let ceiling = vec![-1.0; 400];
    let out = render(ChannelCount::MONO, &input, usize::MAX, |_, block| {
        let signals = LimiterSignals {
            threshold: None,
            ceiling: Some(&ceiling),
        };
        l.process(signals, block).unwrap();
    });
    // A peak of -6.02 dB sits at the -6 dB threshold: the gain is the drive, ceiling - threshold = 5 dB.
    let top = out.iter().fold(0.0f64, |p, &y| p.max(y.abs()));
    assert!(top <= amp(-1.0) * (1.0 + 1e-12), "{top}");
    assert!(top > amp(-1.0) * 0.99);
}

/// The limiter has no tail: once its latency is compensated, the output ends with the input, for an
/// impulse, a noise burst and a step, and the last input frame is still there.
#[test]
fn there_is_no_tail_past_the_latency() {
    for (name, input) in tail_stimuli(300) {
        let mut l = Limiter::<f32>::new(ChannelCount::MONO, lookahead(0.002), RATE);
        l.retarget(&controls(0.0, 0.0, 0.01)).unwrap();
        assert_eq!(l.tail(), Tail::None);
        let mut padded = input.clone();
        padded.resize(input.len() + 1_000, 0.0);
        let out = run(&mut l, ChannelCount::MONO, &padded);
        let latency = l.latency().samples().get();
        let n = input.len();
        assert!(out[latency + n..].iter().all(|&y| y == 0.0), "{name}");
        assert_eq!(out[latency + n - 1], input[n - 1], "{name}");
    }
}

/// A block of other channels is refused before anything moves; controls that cannot run are refused
/// by name.
#[test]
fn what_cannot_run_is_refused() {
    let mut l = limiter::<f32>(ChannelCount::STEREO, &controls(-6.0, -1.0, 0.1));
    let input = [0.5f32; 16];
    let mut output = [7.0f32; 16];
    let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
    assert!(matches!(
        l.process(LimiterSignals::default(), &mut block),
        Err(BlockMismatch::Input { .. })
    ));
    assert!(output.iter().all(|&y| y == 7.0));
    let before = l.design;
    for bad in [
        controls(f64::NAN, -1.0, 0.1),
        controls(-6.0, f64::INFINITY, 0.1),
        controls(-6.0, -1.0, 0.0005),
        controls(-6.0, -1.0, f64::NAN),
    ] {
        assert!(l.retarget(&bad).is_err(), "{bad:?}");
        assert_eq!(l.design, before);
    }
}

/// The lookahead is above 0 and at most one second.
#[test]
fn a_lookahead_keeps_the_range_checked_shape() {
    check_range_contract(&RangeContract {
        new: Lookahead::new,
        get: Lookahead::get,
        valid: &[
            Seconds::new(1e-6),
            Seconds::new(0.005),
            Seconds::new(0.5),
            Seconds::new(1.0),
        ],
        invalid: &[
            Seconds::new(0.0),
            Seconds::new(-0.1),
            Seconds::new(1.000_001),
            Seconds::new(2.0),
            Seconds::new(f64::NAN),
            Seconds::new(f64::INFINITY),
            Seconds::new(f64::NEG_INFINITY),
        ],
    });
}
