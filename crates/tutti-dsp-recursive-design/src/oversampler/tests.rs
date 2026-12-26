use super::*;
use tutti_dsp_fixtures::{impulse, lock_in, noise, sine};
use tutti_units::Hz;

const RATE: SampleRate = SampleRate::HZ_48000;
/// The frames of a measurement window: every tone is a whole number of periods in it.
const WINDOW: usize = 4096;
/// The frames the state is run for before a window is read.
const WARMUP: usize = 8192;
const FACTORS: [IirOversamplingFactor; 3] = [
    IirOversamplingFactor::X2,
    IirOversamplingFactor::X4,
    IirOversamplingFactor::X8,
];

fn attenuation(db: f64) -> StopbandAttenuation {
    StopbandAttenuation::new(Db::new(db)).unwrap()
}

fn plan(factor: IirOversamplingFactor, db: f64) -> IirOversamplingPlan {
    IirOversampling::new(factor)
        .with_attenuation(attenuation(db))
        .plan(RATE)
        .unwrap()
}

fn max_block(frames: usize) -> MaxBlock {
    MaxBlock::new(Samples::new(frames)).unwrap()
}

/// `input` (one channel) through the oversampler in blocks of `block`, each passed through
/// unchanged at the higher rate.
fn round_trip(oversampler: &mut IirOversampler<f64>, input: &[f64], block: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(input.len());
    for chunk in input.chunks(block) {
        oversampler.upsample(&Planes::mono(chunk)).unwrap();
        let (up, mut processed) = oversampler.oversampled();
        processed.plane_mut(0).copy_from_slice(up.plane(0));
        let mut y = vec![0.0; chunk.len()];
        oversampler
            .downsample(&mut PlanesMut::mono(&mut y))
            .unwrap();
        out.extend(y);
    }
    out
}

/// The sine of bin `k` of a `frames`-frame window at `rate`, for `total` frames.
fn tone(k: usize, frames: usize, total: usize, rate: SampleRate) -> (Hz, Vec<f64>) {
    let f = Hz::new(k as f64 * rate.get() / frames as f64);
    (f, sine(total, f, rate))
}

fn amplitude(x: &[f64], f: Hz, rate: SampleRate) -> f64 {
    let (re, im) = lock_in(x, f, rate);
    re.hypot(im)
}

fn decibels(x: f64) -> f64 {
    20.0 * x.log10()
}

/// Up then down keeps a tone of the passband at a gain between the two stages' worst ripples and
/// 1: each half-band's gain is at most 1 (it is a sum of two all-pass branches over two) and at
/// least `-ripple` dB over its passband, so a tone crosses `2 * stages` of them.
#[test]
fn the_round_trip_is_flat_to_the_designed_ripple() {
    for factor in FACTORS {
        let plan = plan(factor, 80.0);
        let os_rate = RATE;
        let worst: f64 = (0..factor.stages())
            .map(|j| 2.0 * plan.stage(j).unwrap().passband_ripple().get())
            .sum();
        let mut oversampler = plan.oversampler::<f64>(ChannelCount::MONO, max_block(512));
        let passband = IirPassband::DEFAULT.get();
        let top = (passband * WINDOW as f64 / 2.0) as usize;
        let mut lowest = 0.0f64;
        for k in (1..=top).step_by(37).chain([top]) {
            oversampler.reset();
            let (f, x) = tone(k, WINDOW, WARMUP + WINDOW, os_rate);
            let y = round_trip(&mut oversampler, &x, 512);
            let gain = decibels(amplitude(&y[WARMUP..], f, os_rate));
            assert!(gain <= 1e-6, "{factor:?} k={k}: {gain} dB");
            assert!(
                gain >= -worst - 1e-6,
                "{factor:?} k={k}: {gain} dB, floor {worst}"
            );
            lowest = lowest.min(gain);
        }
        // The ripple is the design's, not a looser one: the round trip does lose some gain.
        assert!(lowest < -1e-12, "{factor:?}");
    }
}

/// The images of a tone below the passband that up-sampling makes, at `m * base +- f`, are
/// `attenuation` below it.
#[test]
fn up_sampling_attenuates_every_image() {
    for factor in [IirOversamplingFactor::X2, IirOversamplingFactor::X4] {
        for wanted in [60.0, 80.0, 90.0] {
            let plan = plan(factor, wanted);
            let high = plan.high_rate();
            let ratio = factor.get();
            let mut oversampler = plan.oversampler::<f64>(ChannelCount::MONO, max_block(512));
            let top = (IirPassband::DEFAULT.get() * WINDOW as f64 / 2.0) as usize;
            for k in (top / 2..=top).step_by(11) {
                oversampler.reset();
                let (f, x) = tone(k, WINDOW, WARMUP + WINDOW, RATE);
                let mut up = Vec::new();
                for chunk in x.chunks(512) {
                    oversampler.upsample(&Planes::mono(chunk)).unwrap();
                    up.extend_from_slice(oversampler.oversampled().0.plane(0));
                }
                let window = &up[(WARMUP + WINDOW - WINDOW) * ratio..];
                assert!((amplitude(window, f, high) - 1.0).abs() < 1e-3);
                let mut m = 1.0f64;
                while m * RATE.get() - f.get() < high.get() / 2.0 {
                    for image in [m * RATE.get() - f.get(), m * RATE.get() + f.get()] {
                        if image < high.get() / 2.0 {
                            let a = decibels(amplitude(window, Hz::new(image), high));
                            assert!(
                                a <= -wanted + 1e-6,
                                "{factor:?} {wanted} k={k} image {image}: {a} dB"
                            );
                        }
                    }
                    m += 1.0;
                }
            }
        }
    }
}

/// A tone of the higher rate in a stopband folds into the base band, `attenuation` down.
#[test]
fn down_sampling_attenuates_every_alias() {
    for factor in [IirOversamplingFactor::X2, IirOversamplingFactor::X4] {
        let wanted = 80.0;
        let plan = plan(factor, wanted);
        let base = RATE.get();
        let stages = factor.stages();
        let mut oversampler = plan.oversampler::<f64>(ChannelCount::MONO, max_block(512));
        let passband = IirPassband::DEFAULT.get();
        // The stopband of stage `j`, in Hz, from `2^j base - p base / 2` to `2^j base`.
        for j in 0..stages {
            let top = f64::from(1u32 << j) * base;
            let lo = ((top - passband * base / 2.0) * WINDOW as f64 / base).ceil() as usize;
            let hi = (top * WINDOW as f64 / base) as usize;
            for k in (lo..=hi).step_by(13).chain([lo, hi - 1]) {
                oversampler.reset();
                let g = Hz::new(k as f64 * base / WINDOW as f64);
                let high = plan.high_rate();
                let ratio = factor.get();
                let x = sine((WARMUP + WINDOW) * ratio, g, high);
                let mut y = Vec::new();
                for chunk in x.chunks(512 * ratio) {
                    let n = chunk.len() / ratio;
                    oversampler
                        .open(Samples::new(n))
                        .unwrap()
                        .plane_mut(0)
                        .copy_from_slice(chunk);
                    let mut out = vec![0.0; n];
                    oversampler
                        .downsample(&mut PlanesMut::mono(&mut out))
                        .unwrap();
                    y.extend(out);
                }
                let folded = g.get() % base;
                let alias = Hz::new(folded.min(base - folded));
                let a = decibels(amplitude(&y[WARMUP..], alias, RATE).max(1e-300));
                assert!(a <= -wanted + 1e-6, "{factor:?} stage {j} k={k}: {a} dB");
            }
        }
    }
}

/// The reported latency is the centre of mass of the impulse response (the group delay at DC)
/// rounded up: the measured one is within 0.02 frames of the design's figure, and the latency is
/// the next whole frame.
#[test]
fn the_latency_is_the_centre_of_mass_rounded_up() {
    for factor in FACTORS {
        for (wanted, passband) in [(60.0, 0.8), (80.0, 0.9), (100.0, 0.8)] {
            let plan = IirOversampling::new(factor)
                .with_attenuation(attenuation(wanted))
                .with_passband(IirPassband::new(passband).unwrap())
                .plan(RATE)
                .unwrap();
            let mut oversampler = plan.oversampler::<f64>(ChannelCount::MONO, max_block(256));
            let h = round_trip(&mut oversampler, &impulse::<f64>(8192), 256);
            let mass: f64 = h.iter().sum();
            let centre = h
                .iter()
                .enumerate()
                .map(|(n, &v)| n as f64 * v)
                .sum::<f64>()
                / mass;
            assert!((mass - 1.0).abs() < 1e-3, "{factor:?}: DC gain {mass}");
            let latency = plan.latency().get().get() as f64;
            assert!(
                (centre - plan.delay().get()).abs() < 0.02,
                "{factor:?} {centre} {}",
                plan.delay().get()
            );
            assert!(
                latency >= centre - 0.02 && latency < centre + 1.0,
                "{factor:?} {latency} {centre}"
            );
        }
    }
}

/// Any split of the input into blocks gives the same bits, on every channel.
#[test]
fn block_splits_give_identical_output() {
    for factor in FACTORS {
        let plan = plan(factor, 80.0);
        let channels = ChannelCount::STEREO;
        let frames = 1000;
        let input: Vec<f64> = [noise(frames, 1), noise(frames, 2)].concat();
        let run = |block: usize| -> Vec<u64> {
            let mut oversampler = plan.oversampler::<f64>(channels, max_block(1000));
            let mut out = vec![0.0; 2 * frames];
            let mut start = 0;
            while start < frames {
                let n = block.min(frames - start);
                let chunk: Vec<f64> = (0..2)
                    .flat_map(|c| input[c * frames + start..][..n].to_vec())
                    .collect();
                oversampler
                    .upsample(&Planes::new(&chunk, channels).unwrap())
                    .unwrap();
                let (up, mut processed) = oversampler.oversampled();
                // A nonlinear process at the higher rate, so the stages are not a pass-through.
                for (p, &u) in processed.plane_mut(0).iter_mut().zip(up.plane(0)) {
                    *p = u * u.abs();
                }
                processed.plane_mut(1).copy_from_slice(up.plane(1));
                let mut y = vec![0.0; 2 * n];
                oversampler
                    .downsample(&mut PlanesMut::new(&mut y, channels).unwrap())
                    .unwrap();
                for c in 0..2 {
                    out[c * frames + start..][..n].copy_from_slice(&y[c * n..][..n]);
                }
                start += n;
            }
            out.iter().map(|v: &f64| v.to_bits()).collect()
        };
        let whole = run(1000);
        for block in [1, 2, 3, 7, 64, 333] {
            assert_eq!(run(block), whole, "{factor:?} block {block}");
        }
    }
}

/// A NaN or an infinity is passed on in its own block and the channel's state is clear after it:
/// the next block is what a fresh oversampler makes of it, and the other channel is untouched.
#[test]
fn a_non_finite_block_clears_the_state_after_it() {
    for factor in FACTORS {
        for bad in [f64::NAN, f64::INFINITY] {
            let plan = plan(factor, 80.0);
            let channels = ChannelCount::STEREO;
            let n = 64;
            let first: Vec<f64> = [noise(n, 3), noise(n, 4)].concat();
            let second: Vec<f64> = [noise(n, 5), noise(n, 6)].concat();
            let pass = |oversampler: &mut IirOversampler<f64>, x: &[f64]| -> Vec<f64> {
                oversampler
                    .upsample(&Planes::new(x, channels).unwrap())
                    .unwrap();
                let (up, mut p) = oversampler.oversampled();
                p.plane_mut(0).copy_from_slice(up.plane(0));
                p.plane_mut(1).copy_from_slice(up.plane(1));
                let mut y = vec![0.0; 2 * n];
                oversampler
                    .downsample(&mut PlanesMut::new(&mut y, channels).unwrap())
                    .unwrap();
                y
            };
            let mut oversampler = plan.oversampler::<f64>(channels, max_block(n));
            let mut poisoned = first.clone();
            poisoned[5] = bad;
            let out = pass(&mut oversampler, &poisoned);
            assert!(out[..n].iter().any(|y| !y.is_finite()), "{factor:?} {bad}");
            let after = pass(&mut oversampler, &second);
            // Channel 0 starts from silence again; channel 1 carries its state on.
            let mut fresh = plan.oversampler::<f64>(channels, max_block(n));
            let mut clean_first = first.clone();
            clean_first[..n].fill(0.0);
            let _ = pass(&mut fresh, &clean_first);
            let want = pass(&mut fresh, &second);
            let mut zero = plan.oversampler::<f64>(channels, max_block(n));
            let want0 = pass(&mut zero, &second);
            assert!(after.iter().all(|y| y.is_finite()), "{factor:?} {bad}");
            assert_eq!(&after[..n], &want0[..n], "{factor:?} {bad}: channel 0");
            assert_eq!(&after[n..], &want[n..], "{factor:?} {bad}: channel 1");
        }
    }
}

/// A non-finite value written at the higher rate is cleared from the down-sampling state too.
#[test]
fn a_non_finite_processed_block_clears_the_down_state() {
    let plan = plan(IirOversamplingFactor::X4, 80.0);
    let n = 32;
    let mut oversampler = plan.oversampler::<f64>(ChannelCount::MONO, max_block(n));
    let mut y = vec![0.0; n];
    let mut view = oversampler.open(Samples::new(n)).unwrap();
    view.plane_mut(0).fill(0.5);
    view.plane_mut(0)[4 * n - 1] = f64::NAN;
    oversampler
        .downsample(&mut PlanesMut::mono(&mut y))
        .unwrap();
    let mut view = oversampler.open(Samples::new(n)).unwrap();
    view.plane_mut(0).fill(0.25);
    oversampler
        .downsample(&mut PlanesMut::mono(&mut y))
        .unwrap();
    let mut fresh = plan.oversampler::<f64>(ChannelCount::MONO, max_block(n));
    let mut want = vec![0.0; n];
    fresh.open(Samples::new(n)).unwrap().plane_mut(0).fill(0.25);
    fresh.downsample(&mut PlanesMut::mono(&mut want)).unwrap();
    assert_eq!(y, want);
}

/// A reset starts from silence: the same block gives the same bits as on a new state.
#[test]
fn reset_returns_to_silence() {
    let plan = plan(IirOversamplingFactor::X4, 80.0);
    let x = noise(200, 9);
    let mut oversampler = plan.oversampler::<f64>(ChannelCount::MONO, max_block(200));
    let first = round_trip(&mut oversampler, &x, 200);
    oversampler.reset();
    assert_eq!(round_trip(&mut oversampler, &x, 200), first);
}

/// A stage has the order and the attenuation the half-band design gives for its transition, and the
/// filter's DC gain is 1: `H(0) = (1 + 1) / 2`.
#[test]
fn the_stages_are_the_designs_of_their_transitions() {
    let plan = plan(IirOversamplingFactor::X8, 90.0);
    for j in 0..3 {
        let d = plan.stage(j).unwrap();
        assert!(d.stopband_attenuation().get() >= 90.0, "stage {j}");
        let want = (f64::from(1u32 << j) - 0.9) / f64::from(2u32 << j);
        assert!((d.width().get() - want).abs() < 1e-15);
        let dc = d.response(Hz::new(0.0), RATE);
        assert!((dc.re - 1.0).abs() < 1e-12 && dc.im.abs() < 1e-12);
    }
    assert!(plan.stage(3).is_none());
    assert_eq!(plan.high_rate().get(), 8.0 * RATE.get());
}

/// Blocks the oversampler refuses, by name.
#[test]
fn a_wrong_block_is_refused_and_leaves_the_state() {
    let plan = plan(IirOversamplingFactor::X2, 80.0);
    let mut oversampler = plan.oversampler::<f32>(ChannelCount::STEREO, max_block(16));
    let mono = [0.0f32; 16];
    assert!(matches!(
        oversampler.upsample(&Planes::mono(&mono)),
        Err(IirOversamplerError::Width(_))
    ));
    let long = [0.0f32; 34];
    assert!(matches!(
        oversampler.upsample(&Planes::new(&long, ChannelCount::STEREO).unwrap()),
        Err(IirOversamplerError::TooLong(_))
    ));
    let eight = [0.0f32; 16];
    oversampler
        .upsample(&Planes::new(&eight, ChannelCount::STEREO).unwrap())
        .unwrap();
    let mut out = [0.0f32; 20];
    assert!(matches!(
        oversampler.downsample(&mut PlanesMut::new(&mut out, ChannelCount::STEREO).unwrap()),
        Err(IirOversamplerError::Length(_))
    ));
    assert!(oversampler.open(Samples::new(17)).is_err());
}

/// An attenuation no order reaches at the transition is an error, not a weaker filter.
#[test]
fn an_unreachable_design_is_an_error() {
    let result = IirOversampling::new(IirOversamplingFactor::X2)
        .with_attenuation(attenuation(150.0))
        .with_passband(IirPassband::new(0.999).unwrap())
        .plan(RATE);
    assert!(result.is_err());
}

#[test]
fn the_passband_is_a_range_checked_value() {
    use tutti_test_support::range_contract::{RangeContract, check_range_contract};
    check_range_contract(&RangeContract {
        new: IirPassband::new,
        get: IirPassband::get,
        valid: &[0.5, 0.9, 0.999],
        invalid: &[0.0, 1.0, -1.0, f64::NAN, f64::INFINITY],
    });
}

/// `f32` runs the same cascade: the round trip of a passband tone is within `f32` precision of 1.
#[test]
fn f32_holds_the_gain() {
    let plan = plan(IirOversamplingFactor::X4, 80.0);
    let mut oversampler = plan.oversampler::<f32>(ChannelCount::MONO, max_block(256));
    let (f, x) = tone(100, WINDOW, WARMUP + WINDOW, RATE);
    let mut y = Vec::new();
    for chunk in x.chunks(256) {
        let c: Vec<f32> = chunk.iter().map(|&v| v as f32).collect();
        oversampler.upsample(&Planes::mono(&c)).unwrap();
        let (up, mut p) = oversampler.oversampled();
        p.plane_mut(0).copy_from_slice(up.plane(0));
        let mut out = vec![0.0f32; c.len()];
        oversampler
            .downsample(&mut PlanesMut::mono(&mut out))
            .unwrap();
        y.extend(out.iter().map(|&v| f64::from(v)));
    }
    assert!((amplitude(&y[WARMUP..], f, RATE) - 1.0).abs() < 1e-3);
}

/// The widest transitions with the most attenuation: all-pass coefficients near 0 to 1, every one
/// inside, and a constant comes through at unit gain in `f32` and `f64`.
fn assert_a_constant_comes_through<F: Float>() {
    for factor in [
        IirOversamplingFactor::X2,
        IirOversamplingFactor::X4,
        IirOversamplingFactor::X8,
    ] {
        for db in [20.0, 80.0, 140.0, 150.0] {
            for passband in [1e-12, 1e-6, 1e-3, 0.5] {
                let plan = IirOversampling::new(factor)
                    .with_attenuation(attenuation(db))
                    .with_passband(IirPassband::new(passband).unwrap())
                    .plan(RATE)
                    .unwrap();
                let name = format!("{factor:?} {db} dB, passband {passband:e}");
                for j in 0..factor.stages() {
                    let a = plan.stage(j).unwrap().coefficients();
                    assert!(a.iter().all(|&a| a > 0.0 && a < 1.0), "{name}: {a:?}");
                }
                let mut oversampler = plan.oversampler::<F>(ChannelCount::MONO, max_block(256));
                let input = [F::ONE; 256];
                let mut output = [F::ZERO; 256];
                for _ in 0..8 {
                    oversampler.upsample(&Planes::mono(&input)).unwrap();
                    let (up, mut processed) = oversampler.oversampled();
                    processed.plane_mut(0).copy_from_slice(up.plane(0));
                    oversampler
                        .downsample(&mut PlanesMut::mono(&mut output))
                        .unwrap();
                }
                let worst = output
                    .iter()
                    .map(|&y| (y.into() - 1.0f64).abs())
                    .fold(0.0, f64::max);
                assert!(worst < 1e-5, "{name}: {worst}");
            }
        }
    }
}

#[test]
fn a_constant_comes_through_the_widest_transitions() {
    assert_a_constant_comes_through::<f32>();
    assert_a_constant_comes_through::<f64>();
}

/// A rate whose double is not a sample rate has no plan, as with the FIR oversampling: it is never
/// planned at the base rate.
#[test]
fn a_rate_that_cannot_be_scaled_is_refused() {
    let huge = SampleRate::new(f64::MAX).unwrap();
    assert_eq!(
        IirOversampling::new(IirOversamplingFactor::X2)
            .plan(huge)
            .unwrap_err(),
        HalfBandError::RateOverflow
    );
}
