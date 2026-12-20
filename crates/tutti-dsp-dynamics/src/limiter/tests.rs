use tutti_buffers::{BlockMismatch, PlanesMut};
use tutti_dsp_fixtures::{noise, tail_stimuli};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_test_support::range_contract::{RangeContract, check_range_contract};

use super::*;
use crate::testing::{CUTS, amp, render, true_peak};

const RATE: SampleRate = SampleRate::HZ_48000;

/// The default lookahead is 5 ms, from `Default` and the constant alike.
#[test]
fn the_default_lookahead_is_five_milliseconds() {
    assert_eq!(Lookahead::default(), Lookahead::DEFAULT);
    assert_eq!(Lookahead::DEFAULT.get(), Seconds::new(0.005));
    assert_eq!(
        Lookahead::new(Seconds::new(0.005)),
        Some(Lookahead::DEFAULT)
    );
}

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

fn limiter<F: Float>(channels: ChannelCount, controls: &LimiterControls) -> Limiter<F> {
    let mut l = Limiter::new(channels, RATE, lookahead(0.002));
    l.retarget(controls).unwrap();
    l
}

fn run<F: Float>(l: &mut Limiter<F>, channels: ChannelCount, input: &[F]) -> Vec<F> {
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
            f64::from(top) <= limit * (1.0 + 2.0 * f64::from(f32::EPSILON)),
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
    let latency = l.latency().get().get();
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
        let mut l = Limiter::<f64>::new(ChannelCount::MONO, RATE, lookahead(ms));
        l.retarget(&controls(0.0, 0.0, 0.1)).unwrap();
        let mut input = vec![0.0; 1_000];
        input[3] = 0.5;
        let out = run(&mut l, ChannelCount::MONO, &input);
        let frames = Seconds::new(ms).to_samples_ceil(RATE).get();
        assert_eq!(l.latency().get().get(), frames);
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
    let latency = l.latency().get().get();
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
                Limiter::<f32>::true_peak(ChannelCount::STEREO, RATE, lookahead(0.002)).unwrap()
            } else {
                Limiter::<f32>::new(ChannelCount::STEREO, RATE, lookahead(0.002))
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
    let warmup = 2_000;
    let sample_top = out[warmup..].iter().fold(0.0f64, |p, &y| p.max(y.abs()));
    assert!(sample_top <= 1.0 + 1e-12);
    assert!(
        true_peak(&out[warmup..], 64) > 1.3,
        "the true peak is over the ceiling by 3 dB"
    );

    let mut exact = Limiter::<f64>::true_peak(ChannelCount::MONO, RATE, lookahead(0.0001)).unwrap();
    exact.retarget(&c).unwrap();
    let out = run(&mut exact, ChannelCount::MONO, &quarter);
    let top = true_peak(&out[warmup..], 64);
    let margin = amp(1.0);
    assert!(top <= margin, "{top} over {margin}");
    assert!(top > 0.9, "and not far under the ceiling: {top}");
}

/// The true-peak limiter holds the true peak of loud, broadband material to the ceiling plus the
/// margin, and its latency covers the oversampler's up delay.
#[test]
fn a_true_peak_limiter_holds_the_reconstructed_peak_of_loud_material() {
    let limit = amp(-3.0) * amp(1.0);
    for release in [0.001, 0.01, 0.1] {
        let mut l = Limiter::<f64>::true_peak(ChannelCount::MONO, RATE, lookahead(0.0001)).unwrap();
        l.retarget(&controls(-12.0, -3.0, release)).unwrap();
        // The 100 us request is under what the oversampler needs: the latency is longer.
        assert!(l.latency().get().get() > 5);
        let out = run(&mut l, ChannelCount::MONO, &loud(8_000));
        let top = true_peak(&out[1_000..7_000], 64);
        assert!(top <= limit, "release {release}: {top} over {limit}");
        assert!(top > amp(-3.0) * 0.9, "release {release}: {top}");
    }
}

/// The margin is the figure the documentation states, 1 dB: 0.69 dB of a four times oversampled
/// detector at half the sample rate and the rest the gain's motion.
#[test]
fn the_true_peak_margin_is_one_decibel() {
    assert_eq!(Limiter::<f64>::TRUE_PEAK_MARGIN, Db::new(1.0));
    // 20 log10 cos(pi f / n) at f = 1/2, n = 4: BS.1770-5 Annex 2, Attachment 1.
    let under_read = -20.0 * (core::f64::consts::PI / 8.0).cos().log10();
    assert!((under_read - 0.688).abs() < 1e-3, "{under_read}");
    assert!(under_read < Limiter::<f64>::TRUE_PEAK_MARGIN.get());
}

/// The documented rule: the lookahead of a true-peak limiter is at least the oversampler's
/// `up_delay` plus one frame, and what is asked for when that is more. The oversampler's own plan
/// states the delay.
#[test]
fn the_true_peak_lookahead_is_the_up_delay_plus_one_frame() {
    for rate in [
        SampleRate::HZ_44100,
        SampleRate::HZ_48000,
        SampleRate::HZ_96000,
    ] {
        let up_delay = Oversampling::new(OversamplingFactor::X4)
            .plan(rate)
            .unwrap()
            .up_delay()
            .get();
        let least = up_delay.ceil() as usize + 1;
        assert!(
            least > 10,
            "the oversampler delays by tens of frames: {least}"
        );
        let short = Limiter::<f32>::true_peak(ChannelCount::MONO, rate, lookahead(0.0001)).unwrap();
        assert_eq!(short.latency().get().get(), least, "{rate:?}");
        // A lookahead past what the oversampler needs is what is asked for, whole frames.
        let long = Limiter::<f32>::true_peak(ChannelCount::MONO, rate, lookahead(0.01)).unwrap();
        assert_eq!(
            long.latency().get().get(),
            (0.01 * rate.get()).ceil() as usize
        );
        assert!(long.latency().get().get() >= least);
    }
}

/// A NaN reads as quiet and comes out as NaN; an infinity comes out finite; the gain after them is
/// the finite signal's.
#[test]
fn a_non_finite_sample_does_not_latch() {
    for true_peak in [false, true] {
        let mut l = if true_peak {
            Limiter::<f32>::true_peak(ChannelCount::MONO, RATE, lookahead(0.001)).unwrap()
        } else {
            Limiter::<f32>::new(ChannelCount::MONO, RATE, lookahead(0.001))
        };
        l.retarget(&controls(-6.0, -1.0, 0.002)).unwrap();
        let mut input = vec![0.1f32; 4_000];
        input[100] = f32::NAN;
        input[200] = f32::INFINITY;
        input[300] = f32::NEG_INFINITY;
        let out = run(&mut l, ChannelCount::MONO, &input);
        let latency = l.latency().get().get();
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

/// An infinite sample is limited to `f32::MAX` and the gain it asks for, about `1e-38`, recovers as
/// every limiter gain does, with the release's time constant: five of them after the sliding window
/// has let it go, the gain is within 1 % of the steady one (`1 - e^-5` of the way). The recovery is
/// the one a finite sample of `1e30` has, not a longer one.
#[test]
fn a_gain_ducked_by_an_infinity_recovers_in_a_few_release_constants() {
    let release = 0.01; // 480 frames
    for true_peak in [false, true] {
        let mut l = if true_peak {
            Limiter::<f32>::true_peak(ChannelCount::MONO, RATE, lookahead(0.001)).unwrap()
        } else {
            Limiter::<f32>::new(ChannelCount::MONO, RATE, lookahead(0.001))
        };
        l.retarget(&controls(-6.0, -1.0, release)).unwrap();
        let mut input = vec![0.1f32; 6_000];
        input[200] = f32::INFINITY;
        let out = run(&mut l, ChannelCount::MONO, &input);
        let steady = 0.1 * amp(5.0) as f32;
        // The window that holds the minimum is at most the lookahead plus the oversampler's reach.
        let window = l.latency().get().get() + 16;
        let at = 200 + l.latency().get().get() + window + 5 * 480;
        assert!(
            out[200 + l.latency().get().get() + 3] < 0.01 * steady,
            "the infinity ducks the gain"
        );
        assert!(
            (out[at] - steady).abs() < 0.01 * steady,
            "true peak {true_peak}: {} against {steady}",
            out[at]
        );
        assert!(out[5_999].is_finite() && (out[5_999] - steady).abs() < 1e-4 * steady);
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

/// The signal has no tail past the latency: once it is compensated, the output ends with the input, for
/// an impulse, a noise burst and a step, and the last input frame is still there.
#[test]
fn there_is_no_tail_past_the_latency() {
    for (name, input) in tail_stimuli(300) {
        let mut l = Limiter::<f32>::new(ChannelCount::MONO, RATE, lookahead(0.002));
        l.retarget(&controls(0.0, 0.0, 0.01)).unwrap();
        let mut padded = input.clone();
        padded.resize(input.len() + 1_000, 0.0);
        let out = run(&mut l, ChannelCount::MONO, &padded);
        let latency = l.latency().get().get();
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

/// `retarget_clamped` takes controls `retarget` accepts exactly as it does, and a threshold, ceiling or
/// release `retarget` refuses at the nearest edge of its range, with nothing refused.
#[test]
fn retarget_clamped_is_retarget_inside_the_ranges_and_the_nearest_edge_outside() {
    let design = |apply: &dyn Fn(&mut Limiter<f64>)| {
        let mut l = Limiter::<f64>::new(ChannelCount::MONO, RATE, Lookahead::DEFAULT);
        apply(&mut l);
        l.design
    };
    for inside in [
        controls(-6.0, -0.3, 0.1),
        controls(-400.0, 400.0, 0.001),
        controls(400.0, -400.0, 1.0e6),
    ] {
        assert_eq!(
            design(&|l| l.retarget(&inside).unwrap()),
            design(&|l| l.retarget_clamped(&inside)),
        );
    }
    let nan = f64::NAN;
    for (asked, edge) in [
        (controls(401.0, -1.0, 0.1), controls(400.0, -1.0, 0.1)),
        (controls(-1.0e9, -1.0, 0.1), controls(-400.0, -1.0, 0.1)),
        (
            controls(f64::INFINITY, -1.0, 0.1),
            controls(400.0, -1.0, 0.1),
        ),
        (controls(nan, nan, 0.1), controls(0.0, 0.0, 0.1)),
        (
            controls(-6.0, f64::INFINITY, 0.1),
            controls(-6.0, f64::MAX, 0.1),
        ),
        (
            controls(-6.0, f64::NEG_INFINITY, 0.1),
            controls(-6.0, f64::MIN, 0.1),
        ),
        (controls(-6.0, -1.0, 0.0), controls(-6.0, -1.0, 0.001)),
        (controls(-6.0, -1.0, nan), controls(-6.0, -1.0, 0.001)),
        (
            controls(-6.0, -1.0, f64::INFINITY),
            controls(-6.0, -1.0, f64::MAX),
        ),
    ] {
        let mut probe = Limiter::<f64>::new(ChannelCount::MONO, RATE, Lookahead::DEFAULT);
        assert!(probe.retarget(&asked).is_err(), "{asked:?}");
        assert_eq!(
            design(&|l| l.retarget_clamped(&asked)),
            design(&|l| l.retarget(&edge).unwrap()),
            "{asked:?}"
        );
    }
}

fn gain_frames(l: &Limiter<f64>, floor: Db) -> usize {
    l.tail(floor).samples().expect("a finite tail").get()
}

/// A spike of 4 (12 dB over the ceiling) then a quiet constant 0.1: the gain applied to each frame,
/// the output over the input it delays, from the spike's exit (frame 0 of the result is the spike).
fn gain_after_spike(l: &mut Limiter<f64>, frames: usize) -> Vec<f64> {
    let mut input = vec![0.1; frames];
    input[0] = 4.0;
    let out = run(l, ChannelCount::MONO, &input);
    let latency = l.latency().get().get();
    out[latency..]
        .iter()
        .zip(&input)
        .map(|(y, x)| y / x)
        .collect()
}

/// After a peak the gain comes within `floor` of the distance it fell, back to its rest, inside the
/// tail and no more than 4 frames before it, in a sample-peak and a true-peak limiter and at two
/// releases. The frames are counted from the first frame after the peak, as the gate's are.
#[test]
fn the_tail_covers_the_recovery_of_the_gain_and_is_close_to_it() {
    for true_peak in [false, true] {
        for release in [0.005, 0.02] {
            for floor in [Db::new(-60.0), Db::new(-120.0)] {
                let mut l = if true_peak {
                    Limiter::<f64>::true_peak(ChannelCount::MONO, RATE, lookahead(0.002)).unwrap()
                } else {
                    Limiter::<f64>::new(ChannelCount::MONO, RATE, lookahead(0.002))
                };
                l.retarget(&controls(0.0, 0.0, release)).unwrap();
                let tail = gain_frames(&l, floor);
                let latency = l.latency().get().get();
                let gain = gain_after_spike(&mut l, tail + latency + 2_000);
                // The gain at the spike's exit is its lowest (a quarter, or less where the detector
                // reads the true peak between samples); the rest is 1.
                let fall = 1.0 - gain[0];
                assert!(fall >= 0.75 - 1e-9, "{}", gain[0]);
                let bound = floor.to_amplitude().get() * fall;
                // Frame 0 is the peak itself, so the count from the first frame after it is the index.
                let measured = gain
                    .iter()
                    .rposition(|g| (g - 1.0).abs() > bound)
                    .map_or(0, |n| n + 1)
                    + latency;
                let what = format!("true peak {true_peak}, release {release}, {floor:?}");
                assert!(measured <= tail, "{what}: {measured} > {tail}");
                assert!(tail <= measured + 4, "{what}: {tail} vs {measured}");
            }
        }
    }
}

/// A longer release and a longer lookahead each give a longer tail, and the tail starts at the
/// lookahead's frames.
#[test]
fn a_longer_release_or_lookahead_gives_a_longer_tail() {
    let tail = |ahead: f64, release: f64| {
        let mut l = Limiter::<f64>::new(ChannelCount::MONO, RATE, lookahead(ahead));
        l.retarget(&controls(0.0, 0.0, release)).unwrap();
        gain_frames(&l, TAIL_FLOOR)
    };
    let base = tail(0.002, 0.01);
    assert!(tail(0.002, 0.02) > base);
    assert!(tail(0.004, 0.01) > base);
    assert_eq!(tail(0.004, 0.01) - base, 96);
}
