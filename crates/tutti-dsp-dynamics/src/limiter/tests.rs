use tutti_buffers::{BlockMismatch, PlanesMut};
use tutti_dsp_fixtures::{noise, tail_stimuli};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_test_support::range_contract::{RangeContract, check_range_contract};

use super::*;
use crate::TruePeakMeter;
use crate::testing::{
    CUTS, Rested, amplitude, assert_resumes_as_rested, decibels, linear, octaves, render, true_peak,
};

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

/// Runs a block with nothing driving a control.
fn still<F: Float>(
    limiter: &mut Limiter<F>,
    block: &mut Block<'_, F>,
) -> Result<(), BlockMismatch> {
    let zeros = vec![F::ZERO; block.frames().get()];
    let zeros = linear(&zeros);
    let signals = LimiterSignals {
        threshold: zeros,
        ceiling: zeros,
        release: zeros,
    };
    limiter.process(signals, block)
}

/// The offsets of a whole stream, a frame each: the threshold and the ceiling added, the release in
/// octaves.
struct Drive<F> {
    threshold: Vec<F>,
    ceiling: Vec<F>,
    release: Vec<F>,
}

impl<F: Float> Drive<F> {
    fn zeros(frames: usize) -> Self {
        let zeros = vec![F::ZERO; frames];
        Self {
            threshold: zeros.clone(),
            ceiling: zeros.clone(),
            release: zeros,
        }
    }

    fn all(&mut self) -> [&mut Vec<F>; 3] {
        [&mut self.threshold, &mut self.ceiling, &mut self.release]
    }

    fn signals(&self, range: core::ops::Range<usize>) -> LimiterSignals<'_, F> {
        LimiterSignals {
            threshold: linear(&self.threshold[range.clone()]),
            ceiling: linear(&self.ceiling[range.clone()]),
            release: octaves(&self.release[range]),
        }
    }

    fn render(&self, limiter: &mut Limiter<F>, input: &[F], cut: usize) -> Vec<F> {
        render(ChannelCount::MONO, input, cut, |range, block| {
            limiter.process(self.signals(range), block).unwrap();
        })
    }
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
        still(l, block).unwrap();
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
        let limit = amplitude(ceiling);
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
    let input = vec![amplitude(-20.0); 2_000];
    let out = run(&mut l, ChannelCount::MONO, &input);
    let latency = l.latency().get().get();
    assert!(
        out[..latency].iter().all(|&y| y == 0.0),
        "silent for the lookahead"
    );
    for &y in &out[latency..] {
        assert!((y - amplitude(-15.0)).abs() < 1e-12, "{y}");
    }
}

/// The signal is delayed by exactly the latency: an impulse under the threshold, with no drive,
/// comes out at that frame and nowhere else.
#[test]
fn the_signal_is_delayed_by_the_lookahead() {
    for seconds in [0.0005, 0.002, 0.005] {
        let mut l = Limiter::<f64>::new(ChannelCount::MONO, RATE, lookahead(seconds));
        l.retarget(&controls(0.0, 0.0, 0.1)).unwrap();
        let mut input = vec![0.0; 1_000];
        input[3] = 0.5;
        let out = run(&mut l, ChannelCount::MONO, &input);
        let frames = Seconds::new(seconds).to_samples_ceil(RATE).get();
        assert_eq!(l.latency().get().get(), frames);
        assert_eq!(out[3 + frames], 0.5);
        assert_eq!(out.iter().filter(|&&y| y != 0.0).count(), 1);
    }
}

/// The attack is a linear ramp over the lookahead: on a steady 0.5, a sample of 4 pulls the gain
/// from 1 to 1/4 by the same step, a `D + 1`th of the fall, over the `D` frames before it and its
/// own, and not before. A lookahead of one frame is a ramp of two steps.
#[test]
fn the_gain_ramps_down_over_the_lookahead_and_reaches_the_target_at_the_peak() {
    for frames in [1usize, 96, 240] {
        let seconds = frames as f64 / 48_000.0;
        let mut l = Limiter::<f64>::new(ChannelCount::MONO, RATE, lookahead(seconds - 1e-9));
        l.retarget(&controls(0.0, 0.0, 0.1)).unwrap();
        assert_eq!(l.latency().get().get(), frames);
        let peak = 1_000;
        let mut input = vec![0.5; 2_000];
        input[peak] = 4.0;
        let out = run(&mut l, ChannelCount::MONO, &input);
        let gain = |n: usize| out[n + frames] / input[n];
        for n in 0..peak - frames {
            assert!(
                (gain(n) - 1.0).abs() < 1e-12,
                "D {frames}, frame {n}: {}",
                gain(n)
            );
        }
        for k in 0..=frames {
            let want = 1.0 - 0.75 * (frames - k + 1) as f64 / (frames + 1) as f64;
            let got = gain(peak - k);
            assert!(
                (got - want).abs() < 1e-12,
                "D {frames}, {k} before: {got} against {want}"
            );
        }
    }
}

/// The signals a gain is measured on: a step, the lone spike on a steady level, two peaks closer
/// than the lookahead, a peak on another's release, and loud seeded noise.
fn transients() -> [(&'static str, Vec<f64>); 5] {
    let steady = |spikes: &[(usize, f64)]| {
        let mut x = vec![0.5; 6_000];
        for &(at, v) in spikes {
            x[at] = v;
        }
        x
    };
    let mut step = vec![0.1; 6_000];
    step[2_400..].fill(4.0);
    [
        ("step", step),
        ("spike", steady(&[(2_400, 4.0)])),
        (
            "two peaks",
            steady(&[(2_400, 4.0), (2_431, -9.0), (3_000, 9.0), (3_001, 2.0)]),
        ),
        ("peak on a release", steady(&[(2_400, 8.0), (2_900, 3.0)])),
        ("noise", noise(6_000, 9).iter().map(|&v| 6.0 * v).collect()),
    ]
}

/// The gain never moves by more than the deepest fall over the ramp's `L + 1` frames in one frame,
/// for a lookahead of `L` frames, sample peak and true peak alike, at 5 ms and at the shortest
/// lookahead, one frame. A sliding minimum alone takes the fall in one step.
#[test]
fn the_gain_falls_along_a_ramp() {
    for (true_peak, ahead, frames) in [
        (false, 0.005, 240),
        (false, 1e-9, 1),
        (true, 0.005, 240),
        (true, 1e-9, 1),
    ] {
        for (name, input) in transients() {
            let mut l = if true_peak {
                Limiter::<f64>::true_peak(ChannelCount::MONO, RATE, lookahead(ahead)).unwrap()
            } else {
                Limiter::<f64>::new(ChannelCount::MONO, RATE, lookahead(ahead))
            };
            l.retarget(&controls(0.0, 0.0, 0.002)).unwrap();
            let delay = l.latency().get().get();
            let out = run(&mut l, ChannelCount::MONO, &input);
            let gains: Vec<f64> = (0..input.len() - delay)
                .map(|n| out[n + delay] / input[n])
                .collect();
            let least = gains.iter().fold(1.0f64, |m, &g| m.min(g));
            assert!(least < 0.3, "{name}: the signal is limited: {least}");
            let bound = (1.0 - least) / (frames + 1) as f64 + 1e-12;
            for (n, pair) in gains.windows(2).enumerate() {
                let step = (pair[1] - pair[0]).abs();
                assert!(
                    step <= bound,
                    "{name}, true peak {true_peak}, {frames} frames, frame {n}: {step} over {bound}"
                );
            }
        }
    }
}

/// The ramp keeps the ceiling: no sample of the step, the spikes, the close peaks or the noise is
/// over it, at lookaheads from one frame to 5 ms.
#[test]
fn the_ramp_keeps_the_ceiling() {
    let ceiling = amplitude(-1.0);
    for seconds in [0.00002, 0.0005, 0.005] {
        for (name, input) in transients() {
            let mut l = Limiter::<f32>::new(ChannelCount::MONO, RATE, lookahead(seconds));
            l.retarget(&controls(-6.0, -1.0, 0.002)).unwrap();
            let narrow: Vec<f32> = input.iter().map(|&v| v as f32).collect();
            let out = run(&mut l, ChannelCount::MONO, &narrow);
            let top = out.iter().fold(0.0f32, |p, &y| p.max(y.abs()));
            assert!(
                f64::from(top) <= ceiling * (1.0 + 2.0 * f64::from(f32::EPSILON)),
                "{name}, {seconds} s: {top}"
            );
        }
    }
}

/// The recovery is a one-pole time constant, smoothed by the ramp's `D + 1` frames: `k` frames
/// after a spike the gain is the mean of the envelope `g(t) = 1 - (1 - g0) e^(-t / tau)` over
/// `t = k - D ..= k` (`t` under 0 is the peak's own `g0`), so from `k = D` on it approaches unity
/// with the same time constant. The gain is read off a constant quiet signal.
#[test]
fn the_gain_recovers_with_the_release_time_constant() {
    let tau = 0.010; // 480 frames
    let mut l = limiter::<f64>(ChannelCount::MONO, &controls(0.0, 0.0, tau));
    let mut input = vec![0.1; 3_000];
    input[0] = 4.0;
    let out = run(&mut l, ChannelCount::MONO, &input);
    let latency = l.latency().get().get();
    let g0 = 1.0 / 4.0;
    for k in [1usize, latency, 480, 1_000] {
        let want = (0..=latency)
            .map(|j| 1.0 - (1.0 - g0) * (-(k.saturating_sub(j) as f64) / 480.0).exp())
            .sum::<f64>()
            / (latency + 1) as f64;
        let got = out[latency + k] / 0.1;
        assert!((got - want).abs() < 1e-9, "k {k}: {got} against {want}");
    }
    // The spike itself comes out at the ceiling, 0 dB.
    assert!((out[latency] - 1.0).abs() < 1e-12);
}

/// The reading is the deepest the gain went under the drive since the last one: a peak 12.04 dB
/// over a threshold of -6 dB is 18.04 dB of reduction, whatever the ceiling's drive; a quiet signal
/// reads 0; reading clears it, and a reading in the recovery is of what is left.
#[test]
fn the_deepest_reduction_is_read_and_cleared() {
    for true_peak in [false, true] {
        let mut l = if true_peak {
            Limiter::<f64>::true_peak(ChannelCount::MONO, RATE, lookahead(0.002)).unwrap()
        } else {
            Limiter::<f64>::new(ChannelCount::MONO, RATE, lookahead(0.002))
        };
        l.retarget(&controls(-6.0, -1.0, 0.01)).unwrap();
        run(&mut l, ChannelCount::MONO, &[0.1; 500]);
        assert_eq!(l.take_deepest(), Db::UNITY, "true peak {true_peak}");

        // A step to 4 and back, read two calls later: the deepest of both.
        run(&mut l, ChannelCount::MONO, &[4.0; 300]);
        run(&mut l, ChannelCount::MONO, &[0.1; 10]);
        let deepest = l.take_deepest().get();
        let want = decibels(4.0) + 6.0;
        // The oversampled detector reads the step's edge a little over the level.
        let over = if true_peak { 1.5 } else { 1e-9 };
        assert!(
            deepest > want - 1e-9 && deepest < want + over,
            "true peak {true_peak}: {deepest} against {want}"
        );

        run(&mut l, ChannelCount::MONO, &[0.1; 100]);
        let recovering = l.take_deepest().get();
        assert!(recovering > 0.1 && recovering < deepest, "{recovering}");
        run(&mut l, ChannelCount::MONO, &[0.1; 20_000]);
        l.take_deepest();
        run(&mut l, ChannelCount::MONO, &[0.1; 100]);
        assert!(l.take_deepest().get() < 1e-9);

        run(&mut l, ChannelCount::MONO, &[4.0; 300]);
        l.reset();
        assert_eq!(l.take_deepest(), Db::UNITY, "reset forgets it");
    }
}

/// The reduction is under the drive of each frame's own controls: a ceiling offset that lowers the
/// drive of a quiet signal is no reduction, and a threshold offset deepens a loud one's by as much.
#[test]
fn a_moved_control_is_read_against_its_own_drive() {
    let mut l = limiter::<f64>(ChannelCount::MONO, &controls(-6.0, -1.0, 0.01));
    let mut drive = Drive::zeros(600);
    drive.ceiling.fill(-4.0);
    drive.render(&mut l, &[0.1; 600], usize::MAX);
    assert!(l.take_deepest().get() < 1e-9);
    drive.threshold.fill(-3.0);
    drive.render(&mut l, &[4.0; 600], usize::MAX);
    let got = l.take_deepest().get();
    let want = decibels(4.0) + 9.0;
    assert!((got - want).abs() < 1e-9, "{got} against {want}");
}

/// A limiter reset in a silence plays as one that ran through the silence, to the floor the tail is
/// counted to: with a drive an offset raises from the first sound, and with one the controls raise
/// after the reset, each is reached from the old rest by the release and not at once. A new limiter
/// rests at the controls of its first frame.
#[test]
fn a_reset_limiter_plays_as_one_that_ran_the_silence() {
    for raised_by_controls in [false, true] {
        let c = controls(-6.0, -1.0, 0.005);
        let mut ran = limiter::<f64>(ChannelCount::MONO, &c);
        let mut reset = limiter::<f64>(ChannelCount::MONO, &c);
        for l in [&mut ran, &mut reset] {
            run(l, ChannelCount::MONO, &loud(1_000));
        }
        run(&mut ran, ChannelCount::MONO, &[0.0; 48_000]);
        reset.reset();
        let input = vec![0.1; 600];
        let mut drive = Drive::zeros(600);
        if raised_by_controls {
            for l in [&mut ran, &mut reset] {
                l.retarget(&controls(-12.0, -1.0, 0.005)).unwrap();
            }
        } else {
            drive.ceiling.fill(6.0);
        }
        let a = drive.render(&mut ran, &input, usize::MAX);
        let b = drive.render(&mut reset, &input, usize::MAX);
        let latency = ran.latency().get().get();
        for (n, (x, y)) in a.iter().zip(&b).enumerate() {
            assert!(
                (x - y).abs() < 1e-9,
                "{raised_by_controls}, frame {n}: {x} against {y}"
            );
        }
        // The first sound is still near the old drive, 5 dB, and not at the raised one, 11 dB.
        let first = decibels(b[latency] / 0.1);
        assert!(first < 7.0, "{raised_by_controls}: {first} dB at once");
    }

    let mut late = Limiter::<f64>::new(ChannelCount::MONO, RATE, lookahead(0.002));
    late.reset();
    late.retarget(&controls(-12.0, -1.0, 0.005)).unwrap();
    let out = run(&mut late, ChannelCount::MONO, &[0.1; 600]);
    let latency = late.latency().get().get();
    assert!((decibels(out[latency] / 0.1) - 11.0).abs() < 1e-9);
}

/// Any cut of the stream into blocks renders the same bits, in both detection modes.
#[test]
fn the_output_does_not_depend_on_how_the_stream_is_cut() {
    let input: Vec<f32> = loud(3_000).iter().map(|&v| v as f32).collect();
    let stereo: Vec<f32> = input.iter().chain(input.iter().rev()).copied().collect();
    for true_peak in [false, true] {
        let fresh_limiter = || {
            let mut l = if true_peak {
                Limiter::<f32>::true_peak(ChannelCount::STEREO, RATE, lookahead(0.002)).unwrap()
            } else {
                Limiter::<f32>::new(ChannelCount::STEREO, RATE, lookahead(0.002))
            };
            l.retarget(&controls(-12.0, -3.0, 0.02)).unwrap();
            l
        };
        let whole = {
            let mut l = fresh_limiter();
            run(&mut l, ChannelCount::STEREO, &stereo)
        };
        assert!(whole.iter().any(|&y| y != 0.0));
        for cut in CUTS {
            let mut l = fresh_limiter();
            let got = render(ChannelCount::STEREO, &stereo, cut, |_, block| {
                still(&mut l, block).unwrap();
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
    let margin = amplitude(1.0);
    assert!(top <= margin, "{top} over {margin}");
    assert!(top > 0.9, "and not far under the ceiling: {top}");
}

/// The true-peak limiter holds the true peak of this loud, broadband material to within 1 dB of the
/// ceiling, and its latency covers the oversampler's up delay.
#[test]
fn a_true_peak_limiter_holds_the_reconstructed_peak_of_loud_material() {
    let limit = amplitude(-3.0) * amplitude(1.0);
    for release in [0.001, 0.01, 0.1] {
        let mut l = Limiter::<f64>::true_peak(ChannelCount::MONO, RATE, lookahead(0.0001)).unwrap();
        l.retarget(&controls(-12.0, -3.0, release)).unwrap();
        // The latency is the 100 us and the detector's delay.
        assert!(l.latency().get().get() > 5);
        let out = run(&mut l, ChannelCount::MONO, &loud(8_000));
        let top = true_peak(&out[1_000..7_000], 64);
        assert!(top <= limit, "release {release}: {top} over {limit}");
        assert!(top > amplitude(-3.0) * 0.9, "release {release}: {top}");
    }
}

/// The margin holds for noise as the BS.1770 meter reads it, at the shortest lookahead and release,
/// where the detector and the step of the gain leave the most: some frames read over 1 dB, none over
/// [`TRUE_PEAK_MARGIN`](Limiter::TRUE_PEAK_MARGIN).
#[test]
fn the_true_peak_of_noise_is_within_the_margin() {
    let margin = Limiter::<f64>::TRUE_PEAK_MARGIN.get();
    let ceiling = -1.0;
    let mut l = Limiter::<f64>::true_peak(ChannelCount::MONO, RATE, lookahead(1e-9)).unwrap();
    l.retarget(&controls(ceiling, ceiling, 0.001)).unwrap();
    let mut meter = TruePeakMeter::<f64>::new(ChannelCount::MONO);
    let input: Vec<f64> = noise(100_000, 3).iter().map(|&v| 4.0 * v).collect();
    let out = run(&mut l, ChannelCount::MONO, &input);
    meter.process(&Planes::mono(&out)).unwrap();
    let over = meter.peak().get() - ceiling;
    assert!(over <= margin, "{over} dB over {margin}");
    assert!(
        over > 1.0,
        "the signal reaches what the detector misses: {over} dB"
    );
}

/// The latency of a true-peak limiter is its lookahead and how late its detector reads a peak,
/// `ceil(up_delay) + 1` frames, the oversampler's own plan stating the delay. A sample-peak limiter's
/// is its lookahead.
#[test]
fn a_true_peak_limiter_adds_the_detector_delay_to_the_lookahead() {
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
        let late = up_delay.ceil() as usize + 1;
        assert!(
            late > 10,
            "the oversampler delays by tens of frames: {late}"
        );
        for seconds in [1e-9, 0.01] {
            let asked = ((seconds * rate.get()).ceil() as usize).max(1);
            let plain = Limiter::<f32>::new(ChannelCount::MONO, rate, lookahead(seconds));
            assert_eq!(plain.latency().get().get(), asked, "{rate:?}");
            let exact =
                Limiter::<f32>::true_peak(ChannelCount::MONO, rate, lookahead(seconds)).unwrap();
            assert_eq!(exact.latency().get().get(), asked + late, "{rate:?}");
        }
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
            (out[3_900] - 0.1 * amplitude(5.0) as f32).abs() < 1e-5,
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
        let steady = 0.1 * amplitude(5.0) as f32;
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
        still(&mut l, &mut block),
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
                    .map_or(0, |n| n + 1);
                let what = format!("true peak {true_peak}, release {release}, {floor:?}");
                assert!(measured <= tail, "{what}: {measured} > {tail}");
                assert!(tail <= measured + 4, "{what}: {tail} vs {measured}");
            }
        }
    }
}

/// A longer release and a longer lookahead each give a longer tail, and the tail does not count the
/// lookahead's own frames, which are the latency.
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
    // One frame, the release under the average of `D + 1` frames (summed here term by
    // term), and one frame for the step that crosses the floor.
    for delay in [96usize, 192] {
        let tau = 480.0;
        let spread = (0..=delay).map(|j| (j as f64 / tau).exp()).sum::<f64>() / (delay + 1) as f64;
        let floor = TAIL_FLOOR.to_amplitude().get();
        let release = ((spread / floor).ln() * tau).ceil() as usize + 1;
        let want = 1 + release;
        assert_eq!(
            tail(delay as f64 / 48_000.0 - 1e-9, 0.01),
            want,
            "D {delay}"
        );
    }
}

/// A threshold and a ceiling offset are of the frame that enters the detector: a constant quiet
/// signal is moved by the drive of that frame, `ceiling + offset - (threshold + offset)`, which plays
/// a latency later.
#[test]
fn a_level_offset_moves_the_drive_at_its_frame() {
    let mut l = limiter::<f64>(ChannelCount::MONO, &controls(-6.0, -1.0, 0.001));
    let latency = l.latency().get().get();
    let mut drive = Drive::zeros(1_000);
    drive.ceiling[..300].fill(-4.0);
    drive.ceiling[600..].fill(2.0);
    drive.threshold[600..].fill(-3.0);
    let out = drive.render(&mut l, &[0.01; 1_000], usize::MAX);
    // The gain falls at once at frame 0, is -4 dB under the drive of 5 dB until frame 300, rises
    // with the release, and is 2 + 3 dB over the drive from well after frame 600.
    assert!((decibels(out[latency + 10] / 0.01) - 1.0).abs() < 1e-9);
    assert!((decibels(out[latency + 599] / 0.01) - 5.0).abs() < 0.05);
    assert!((decibels(out[999] / 0.01) - 10.0).abs() < 0.05);
    // With no offset the drive is 5 dB from the first frame.
    l.reset();
    let base = Drive::zeros(1_000).render(&mut l, &[0.01; 1_000], usize::MAX);
    assert!((decibels(base[latency + 10] / 0.01) - 5.0).abs() < 1e-9);
    assert_ne!(out[latency + 310], base[latency + 310]);
}

/// The ceiling holds while it moves: with a ceiling offset that steps down, no output sample is over
/// the ceiling of the frame that entered the detector a latency before it.
#[test]
fn no_sample_is_over_a_moving_ceiling() {
    let mut l = limiter::<f64>(ChannelCount::MONO, &controls(-6.0, -1.0, 0.05));
    let latency = l.latency().get().get();
    let input = vec![4.0; 2_000];
    let mut drive = Drive::zeros(2_000);
    for (i, offset) in drive.ceiling.iter_mut().enumerate() {
        *offset = -((i / 100) as f64);
    }
    let out = drive.render(&mut l, &input, usize::MAX);
    for i in latency..2_000 {
        let ceiling = amplitude(-1.0 + drive.ceiling[i - latency]);
        assert!(out[i] <= ceiling * (1.0 + 1e-12), "frame {i}: {}", out[i]);
    }
}

/// A release offset in octaves changes the step of the recovery at its frame: after a peak the gain
/// follows `g += (1 - g) (1 - exp(-1 / (tau 2^offset fs)))`.
#[test]
fn a_release_offset_changes_the_recovery_at_its_frame() {
    let release = 0.01;
    let mut l = limiter::<f64>(ChannelCount::MONO, &controls(0.0, 0.0, release));
    let latency = l.latency().get().get();
    let mut input = vec![0.1; 2_000];
    input[0] = 4.0;
    let mut drive = Drive::zeros(2_000);
    for (i, offset) in drive.release.iter_mut().enumerate() {
        *offset = [0.0, 1.0, -2.0][i / 200 % 3];
    }
    let out = drive.render(&mut l, &input, usize::MAX);
    let mut envelope = vec![0.25f64];
    for i in 1..2_000 - latency {
        let tau = release * 2f64.powf(drive.release[i]);
        let last = envelope[i - 1];
        envelope.push(last + (1.0 - last) * (1.0 - (-1.0 / (tau * 48_000.0)).exp()));
        // The window that ends on a frame has its least, the oldest, envelope, and the ramp takes
        // the mean of the last `D + 1` of those: the envelope of the `D + 1` frames up to this one.
        let gain = (0..=latency)
            .map(|j| envelope[i.saturating_sub(j)])
            .sum::<f64>()
            / (latency + 1) as f64;
        let played = out[i + latency] / 0.1;
        assert!((played - gain).abs() < 1e-9, "frame {i}: {played} {gain}");
    }
    assert!(envelope[envelope.len() - 1] > 0.9);
}

/// A sum is clamped into its domain: the levels into 300 dB either way, the release to 1 ms or more.
#[test]
fn the_sums_are_clamped_into_their_domains() {
    let mut drive = Drive::zeros(600);
    drive.ceiling.fill(-1e9);
    let mut l = limiter::<f64>(ChannelCount::MONO, &controls(0.0, 0.0, 0.01));
    let latency = l.latency().get().get();
    let out = drive.render(&mut l, &[0.5; 600], usize::MAX);
    assert!((decibels(out[latency + 1] / 0.5) + 300.0).abs() < 1e-9);

    // A release offset far under 0 is the shortest release, 1 ms: the same bits as that release.
    let mut input = vec![0.1; 600];
    input[0] = 4.0;
    let mut fast = Drive::zeros(600);
    fast.release.fill(-40.0);
    let mut l = limiter::<f64>(ChannelCount::MONO, &controls(0.0, 0.0, 0.1));
    let moved = fast.render(&mut l, &input, usize::MAX);
    let mut l = limiter::<f64>(ChannelCount::MONO, &controls(0.0, 0.0, 0.001));
    assert_eq!(moved, run(&mut l, ChannelCount::MONO, &input));
}

/// The offsets of each control, over loud material: the same bits however the stream is cut, in
/// both detection modes, and offsets that are not finite give the bits of a call that reads none.
#[test]
fn varying_offsets_render_the_same_at_any_cut() {
    let input: Vec<f32> = loud(2_000).into_iter().map(|x| x as f32).collect();
    let mut drive = Drive::<f32>::zeros(2_000);
    for i in 0..2_000 {
        drive.threshold[i] = ((i / 3) % 11) as f32 - 5.0;
        drive.ceiling[i] = -(((i / 17) % 5) as f32);
        drive.release[i] = ((i / 29) % 3) as f32 - 1.0;
    }
    let mut wild = Drive::<f32>::zeros(2_000);
    for signal in wild.all() {
        for (i, x) in signal.iter_mut().enumerate() {
            *x = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY][i % 3];
        }
    }
    let rate = RATE;
    let detectors: [fn(SampleRate) -> Limiter<f32>; 2] = [
        |rate| Limiter::new(ChannelCount::MONO, rate, lookahead(0.002)),
        |rate| Limiter::true_peak(ChannelCount::MONO, rate, lookahead(0.002)).unwrap(),
    ];
    for new in detectors {
        let run = |drive: &Drive<f32>, cut: usize| {
            let mut l = new(rate);
            l.retarget(&controls(-6.3, -1.7, 0.013)).unwrap();
            drive.render(&mut l, &input, cut)
        };
        let whole = run(&drive, usize::MAX);
        for cut in [1, 17, 64, 512] {
            assert_eq!(run(&drive, cut), whole, "cut {cut}");
        }
        assert_eq!(run(&wild, 64), run(&Drive::zeros(2_000), 64));
    }
}

/// A signal shorter than the block is refused, whichever it is, and nothing runs.
#[test]
fn a_short_signal_is_refused_and_nothing_runs() {
    let input = [1.0f64; 32];
    let mut l = limiter::<f64>(ChannelCount::MONO, &controls(-6.0, 0.0, 0.01));
    for short in 0..3 {
        let mut drive = Drive::zeros(32);
        drive.all()[short].pop();
        let mut output = [7.0f64; 32];
        let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
        let signals = LimiterSignals {
            threshold: linear(&drive.threshold),
            ceiling: linear(&drive.ceiling),
            release: octaves(&drive.release),
        };
        assert_eq!(
            l.process(signals, &mut block),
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
/// call of zeros or a reset gives the figure of the controls again.
#[test]
fn the_tail_is_unknown_after_a_call_that_was_driven() {
    let mut l = limiter::<f64>(ChannelCount::MONO, &controls(-6.0, -1.0, 0.01));
    let figure = l.tail(TAIL_FLOOR);
    assert!(matches!(figure, Tail::Finite(_)));
    for which in 0..3 {
        let mut drive = Drive::zeros(16);
        drive.all()[which][3] = 1.0;
        drive.render(&mut l, &[0.0; 16], usize::MAX);
        assert_eq!(l.tail(TAIL_FLOOR), Tail::Unknown, "signal {which}");
        Drive::zeros(16).render(&mut l, &[0.0; 16], usize::MAX);
        assert_eq!(l.tail(TAIL_FLOOR), figure);
        drive.render(&mut l, &[0.0; 16], usize::MAX);
        l.reset();
        assert_eq!(l.tail(TAIL_FLOOR), figure);
    }
}

#[test]
fn a_signal_resumed_after_the_tail_is_within_the_floor_of_one_that_rested() {
    let c = controls(-12.0, -1.0, 0.05);
    let programme = loud(9_600);
    // What comes back is under the threshold: a gain left turned down shows on it, where a loud
    // signal would turn it down again at once.
    let quiet: Vec<f64> = programme.iter().map(|v| 0.01 * v).collect();
    assert_resumes_as_rested(
        "a limiter",
        limiter::<f64>(ChannelCount::MONO, &c),
        limiter::<f64>(ChannelCount::MONO, &c),
        [&programme, &quiet, &quiet],
        (Db::new(-100.0), Rested::Unheard),
        Limiter::tail,
        |l, input, _| run(l, ChannelCount::MONO, input),
    );
}

/// The ceiling holds for samples past `2^100`, where the true-peak detector reads no louder: the
/// audio is limited to the same level, so none leaves over it.
#[test]
fn a_true_peak_limiter_holds_its_ceiling_past_the_loudest_it_reads() {
    let ceiling = amplitude(-0.3) * (1.0 + 1e-6);
    for level in [1e31, 3e38] {
        let mut l = Limiter::<f32>::true_peak(ChannelCount::MONO, RATE, lookahead(0.005)).unwrap();
        l.retarget(&controls(-6.0, -0.3, 0.1)).unwrap();
        let input: Vec<f32> = (0..4_800)
            .map(|i| (level * (f64::from(i) * 0.13).sin()) as f32)
            .collect();
        let peak = run(&mut l, ChannelCount::MONO, &input)
            .iter()
            .fold(0.0f32, |m, v| m.max(v.abs()));
        assert!(f64::from(peak) <= ceiling, "{level:e}: {peak}");
    }
}

/// With a release far shorter than the look-ahead, the envelope has recovered and the delay is
/// empty while the windows still run over the cut gains: the limiter is at rest only when it is
/// done with those too, and is then as one that heard silence.
#[test]
fn it_is_at_rest_only_when_its_windows_are_past_the_cut() {
    let cut = controls(-20.0, -1.0, LimiterControls::MIN_RELEASE.get());
    let new = || {
        let mut l = Limiter::<f32>::new(ChannelCount::MONO, RATE, lookahead(0.1));
        l.retarget(&cut).unwrap();
        l
    };
    let mut heard = new();
    let x: Vec<f32> = loud(8_192).iter().map(|&v| v as f32).collect();
    run(&mut heard, ChannelCount::MONO, &x);
    let mut silent_frames = 0;
    while !heard.is_at_rest() {
        run(&mut heard, ChannelCount::MONO, &[0.0; 64]);
        silent_frames += 64;
        assert!(silent_frames < 48_000, "never at rest");
    }
    let mut fresh = new();
    run(
        &mut fresh,
        ChannelCount::MONO,
        &vec![0.0; x.len() + silent_frames],
    );
    // Quiet enough that the gain stays where it rests.
    let probe: Vec<f32> = x.iter().map(|&v| v * 0.001).collect();
    let after = run(&mut heard, ChannelCount::MONO, &probe);
    let expected = run(&mut fresh, ChannelCount::MONO, &probe);
    for (frame, (a, b)) in after.iter().zip(&expected).enumerate() {
        assert!((a - b).abs() <= 1e-6, "frame {frame}: {a} against {b}");
    }
}
