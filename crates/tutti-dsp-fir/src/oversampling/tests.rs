use core::f64::consts::TAU;

use tutti_dsp_fixtures::{amplitude_at, noise};
use tutti_test_support::range_contract::{RangeContract, check_range_contract};
use tutti_units::{Hz, Real, SampleRate};

use super::*;

const RATE: SampleRate = SampleRate::HZ_48000;
const BASE: f64 = 48_000.0;
const FACTORS: [OversamplingFactor; 3] = [
    OversamplingFactor::X2,
    OversamplingFactor::X4,
    OversamplingFactor::X8,
];
/// The window of the spectral tests, in base frames; a tone at bin `k` is `k / WINDOW` of the base
/// rate and completes `k` periods in it.
const WINDOW: usize = 4096;
/// Frames run before a window, past the round trip's response (`2 * latency`, under 200).
const WARMUP: usize = 512;
/// The tone in the passband: bin 1500 is 0.73 of the base Nyquist, under the 0.9 edge.
const TONE_BIN: usize = 1500;
/// A half-band's ripple and stopband for the default 100 dB: `10^(-100/20)`.
const DELTA: f64 = 1e-5;
/// A margin on the images and aliases: they are at most `-attenuation + 3 dB`, so a loss of
/// rejection fails the test.
const MARGIN_DB: f64 = 3.0;

fn plan(factor: OversamplingFactor) -> OversamplingPlan {
    Oversampling::new(factor).plan(RATE).unwrap()
}

fn max_block(frames: usize) -> MaxBlock {
    MaxBlock::new(Samples::new(frames)).unwrap()
}

/// `frames` samples of a unit sine with `bin` whole cycles in every [`WINDOW`] samples.
fn sine(bin: usize, frames: usize) -> Vec<f32> {
    (0..frames)
        .map(|n| Real::sin(TAU * (bin * n) as f64 / WINDOW as f64) as f32)
        .collect()
}

fn decibels(amplitude: f64) -> f64 {
    20.0 * Real::log10(amplitude)
}

/// `x` up and down in blocks of `block`, `process` between at the high rate (the oversampled block
/// in, its processed form out).
fn through(
    oversampler: &mut Oversampler<f32>,
    x: &[f32],
    block: usize,
    mut process: impl FnMut(&[f32], &mut [f32]),
) -> Vec<f32> {
    let mut y = vec![0.0; x.len()];
    for (xs, ys) in x.chunks(block).zip(y.chunks_mut(block)) {
        oversampler.upsample(&Planes::mono(xs)).unwrap();
        let (high, mut out) = oversampler.oversampled();
        process(high.plane(0), out.plane_mut(0));
        oversampler.downsample(&mut PlanesMut::mono(ys)).unwrap();
    }
    y
}

fn pass_through(oversampler: &mut Oversampler<f32>, x: &[f32], block: usize) -> Vec<f32> {
    through(oversampler, x, block, |high, out| out.copy_from_slice(high))
}

/// Noise through up and down, with a nonlinear step at the high rate, renders the same bits whatever
/// the block size: the direct-form sums are in a fixed order, so a cut cannot change them.
#[test]
fn any_cut_of_the_stream_renders_the_same_bits() {
    let x: Vec<f32> = noise(2_000, 9).iter().map(|&v| v as f32).collect();
    for factor in FACTORS {
        let plan = plan(factor);
        let run = |block: usize| {
            let mut oversampler = plan.oversampler::<f32>(ChannelCount::MONO, max_block(block));
            through(&mut oversampler, &x, block, |high, out| {
                for (o, &h) in out.iter_mut().zip(high) {
                    *o = h * h.abs();
                }
            })
        };
        let whole = run(64);
        assert!(whole.iter().any(|&y| y != 0.0));
        for block in [1, 7, 33, 64] {
            let got = run(block);
            assert_eq!(
                got.iter().map(|y| y.to_bits()).collect::<Vec<_>>(),
                whole.iter().map(|y| y.to_bits()).collect::<Vec<_>>(),
                "{factor:?} block {block}"
            );
        }
    }
}

/// An impulse through up and down peaks exactly `latency()` frames later, in blocks of any size:
/// the reported latency is the measured group delay. The response sums to the unity DC gain, and it
/// is zero past its support, twice the latency.
#[test]
fn an_impulse_peaks_at_the_reported_latency() {
    for factor in FACTORS {
        let plan = plan(factor);
        let latency = plan.latency().get().get();
        for block in [1, 7, 64, 700] {
            let mut oversampler = plan.oversampler::<f32>(ChannelCount::MONO, max_block(block));
            assert_eq!(oversampler.latency(), plan.latency());
            let mut x = vec![0.0; 1024];
            x[0] = 1.0;
            let y = pass_through(&mut oversampler, &x, block);
            let peak = (0..y.len())
                .max_by(|&a, &b| y[a].abs().total_cmp(&y[b].abs()))
                .unwrap();
            assert_eq!(peak, latency, "{factor:?} block {block}");
            let dc: f64 = y.iter().map(|&s| f64::from(s)).sum();
            assert!(
                (dc - 1.0).abs() < 4.0 * 3.0 * DELTA,
                "{factor:?}: the response sums to {dc}, not the unity DC gain"
            );
            assert!(
                y[2 * latency + 1..].iter().all(|&s| s == 0.0),
                "{factor:?}: the response outlives twice the latency"
            );
        }
    }
}

/// The up-sampling half alone delays by `up_delay()`: an impulse read at the higher rate peaks at
/// `up_delay() * factor` frames there, and the two halves add up to the round trip.
#[test]
fn an_impulse_peaks_at_the_up_delay_at_the_higher_rate() {
    for factor in FACTORS {
        let plan = plan(factor);
        for block in [1, 5, 64] {
            let mut oversampler = plan.oversampler::<f32>(ChannelCount::MONO, max_block(block));
            let mut x = vec![0.0f32; 256];
            x[0] = 1.0;
            let mut high = Vec::new();
            through(&mut oversampler, &x, block, |h, out| {
                high.extend_from_slice(h);
                out.fill(0.0);
            });
            let peak = (0..high.len())
                .max_by(|&a, &b| high[a].abs().total_cmp(&high[b].abs()))
                .unwrap();
            let up = plan.up_delay().get() * factor.get() as f64;
            assert_eq!(peak as f64, up, "{factor:?} block {block}");
        }
        assert_eq!(
            plan.up_delay().get() + plan.down_delay().get(),
            plan.latency().get().get() as f64,
            "{factor:?}"
        );
    }
}

/// The round trip's response ends at twice the latency, so the tail past the onset is the latency:
/// the last frame that is not zero is at most `latency + tail`, and no more than a frame short of
/// it (the outermost taps of the last stage are under a float's resolution).
#[test]
fn the_tail_is_the_measured_support_past_the_latency() {
    for factor in FACTORS {
        let plan = plan(factor);
        let mut oversampler = plan.oversampler::<f32>(ChannelCount::MONO, max_block(64));
        let mut x = vec![0.0f32; 1024];
        x[0] = 1.0;
        let y = pass_through(&mut oversampler, &x, 64);
        let last = y.iter().rposition(|&s| s != 0.0).unwrap();
        let Tail::Finite(tail) = plan.tail() else {
            panic!("{factor:?}: the tail is not finite");
        };
        let end = plan.latency().get().get() + tail.get();
        assert!(
            (end - 1..=end).contains(&last),
            "{factor:?}: {last} vs {end}"
        );
    }
}

/// An output of another length than the block in flight is refused by name, whichever side opened
/// the block, and nothing is written.
#[test]
fn an_output_of_another_length_than_the_block_is_refused() {
    let mut oversampler =
        plan(OversamplingFactor::X2).oversampler::<f32>(ChannelCount::MONO, max_block(64));
    let error = |expected, found| {
        Err(OversamplerError::Length(BlockLengthMismatch {
            expected: Samples::new(expected),
            found: Samples::new(found),
        }))
    };
    oversampler.upsample(&Planes::mono(&[0.5f32; 32])).unwrap();
    for frames in [31, 33, 64] {
        let mut out = vec![7.0f32; frames];
        assert_eq!(
            oversampler.downsample(&mut PlanesMut::mono(&mut out)),
            error(32, frames)
        );
        assert!(out.iter().all(|&s| s == 7.0), "{frames}");
    }
    oversampler
        .downsample(&mut PlanesMut::mono(&mut [0.0f32; 32]))
        .unwrap();
    // A generator's block is the same.
    oversampler.open(Samples::new(16)).unwrap();
    assert_eq!(
        oversampler.downsample(&mut PlanesMut::mono(&mut [0.0f32; 17])),
        error(16, 17)
    );
}

/// The phase of a passband tone is the latency: a sine round-trips as itself delayed by
/// `latency()`, the error is the ripple of the `2 * stages` half-band passes it crosses, each
/// `10^(-100/20)`, times 2 for Kaiser's estimate.
#[test]
fn a_passband_sine_round_trips_delayed_within_the_ripple() {
    for factor in FACTORS {
        let stages = factor.get().trailing_zeros() as f64;
        let bound = 2.0 * 2.0 * stages * DELTA;
        let plan = plan(factor);
        let latency = plan.latency().get().get();
        for bin in [60, TONE_BIN, 1800] {
            let x = sine(bin, WARMUP + WINDOW);
            let mut oversampler = plan.oversampler::<f32>(ChannelCount::MONO, max_block(128));
            let y = pass_through(&mut oversampler, &x, 100);
            let worst = (WARMUP..x.len())
                .map(|n| (f64::from(y[n]) - f64::from(x[n - latency])).abs())
                .fold(0.0, f64::max);
            assert!(worst < bound, "{factor:?} bin {bin}: {worst} vs {bound}");
            let gain = amplitude_at(
                &y[WARMUP..],
                Hz::new(bin as f64 / WINDOW as f64 * BASE),
                RATE,
            );
            assert!(
                (gain - 1.0).abs() < bound,
                "{factor:?} bin {bin}: gain {gain}"
            );
        }
    }
}

/// The images of a tone `f` sit at `m * base +- f` in the oversampled signal, `m = 1, 2, ..` below
/// its Nyquist, and are at least `attenuation - 3 dB` under it; the tone itself is unity.
#[test]
fn the_up_sampler_rejects_its_images() {
    for factor in FACTORS {
        let f = TONE_BIN as f64 / WINDOW as f64 * BASE;
        let f_hi = BASE * factor.get() as f64;
        let x = sine(TONE_BIN, WARMUP + WINDOW);
        let mut oversampler = plan(factor).oversampler::<f32>(ChannelCount::MONO, max_block(256));
        let mut high = Vec::new();
        through(&mut oversampler, &x, 256, |h, out| {
            high.extend_from_slice(h);
            out.fill(0.0);
        });
        let window = &high[WARMUP * factor.get()..];
        assert!(
            (amplitude_at(window, Hz::new(f), SampleRate::new(f_hi).unwrap()) - 1.0).abs() < 1e-4,
            "{factor:?}"
        );
        let mut checked = 0;
        for m in 1..=factor.get() / 2 {
            for image in [m as f64 * BASE - f, m as f64 * BASE + f] {
                if image >= f_hi / 2.0 {
                    continue;
                }
                checked += 1;
                let level = decibels(amplitude_at(
                    window,
                    Hz::new(image),
                    SampleRate::new(f_hi).unwrap(),
                ));
                assert!(
                    level <= -100.0 + MARGIN_DB,
                    "{factor:?}: image at {image} Hz is {level} dB"
                );
            }
        }
        assert!(checked >= 2 * factor.get() / 2 - 1, "{factor:?}: {checked}");
    }
}

/// A tone in the oversampled signal that aliases onto `f` when decimated, `m * base - f` for each
/// `m` below the oversampled Nyquist, is at least `attenuation - 3 dB` down after the
/// down-sampler.
#[test]
fn the_down_sampler_rejects_what_would_alias() {
    for factor in FACTORS {
        let f = TONE_BIN as f64 / WINDOW as f64 * BASE;
        let f_hi = BASE * factor.get() as f64;
        for m in 1..=factor.get() / 2 {
            let g = m as f64 * BASE - f;
            let mut oversampler =
                plan(factor).oversampler::<f32>(ChannelCount::MONO, max_block(256));
            let mut n_hi = 0usize;
            let y = through(
                &mut oversampler,
                &vec![0.0; WARMUP + WINDOW],
                256,
                |_, out| {
                    for o in out.iter_mut() {
                        *o = Real::sin(TAU * g * n_hi as f64 / f_hi) as f32;
                        n_hi += 1;
                    }
                },
            );
            let level = decibels(amplitude_at(&y[WARMUP..], Hz::new(f), RATE));
            assert!(
                level <= -100.0 + MARGIN_DB,
                "{factor:?}: the tone at {g} Hz leaves {level} dB at {f} Hz"
            );
        }
    }
}

/// A generator that writes at the higher rate is delayed by `down_delay()` base frames: a sine at
/// the oversampled rate comes out as the same sine shifted by that many frames, with the ripple of
/// the `stages` half-bands it crosses.
#[test]
fn the_down_delay_is_the_delay_of_a_sine_written_at_the_higher_rate() {
    for factor in FACTORS {
        let plan = plan(factor);
        let delay = plan.down_delay().get();
        let stages = factor.get().trailing_zeros() as f64;
        let f = TONE_BIN as f64 / WINDOW as f64 * BASE;
        let f_hi = plan.high_rate().get();
        let mut oversampler = plan.oversampler::<f32>(ChannelCount::MONO, max_block(256));
        let mut n_hi = 0usize;
        let mut y = vec![0.0f32; WARMUP + WINDOW];
        for ys in y.chunks_mut(256) {
            let mut source = oversampler.open(Samples::new(ys.len())).unwrap();
            for o in source.plane_mut(0) {
                *o = Real::sin(TAU * f * n_hi as f64 / f_hi) as f32;
                n_hi += 1;
            }
            oversampler.downsample(&mut PlanesMut::mono(ys)).unwrap();
        }
        let worst = (WARMUP..y.len())
            .map(|n| {
                let want = Real::sin(TAU * f * (n as f64 - delay) / BASE);
                (f64::from(y[n]) - want).abs()
            })
            .fold(0.0, f64::max);
        assert!(worst < 2.0 * 2.0 * stages * DELTA, "{factor:?}: {worst}");
    }
}

/// Every channel is its own: a stereo oversampler gives each plane what a mono one gives that
/// signal, bit for bit.
#[test]
fn channels_are_independent() {
    let frames = 300;
    let left: Vec<f32> = noise(frames, 1).iter().map(|&x| x as f32).collect();
    let right: Vec<f32> = noise(frames, 2).iter().map(|&x| x as f32).collect();
    for factor in FACTORS {
        let plan = plan(factor);
        let mono = |x: &[f32]| {
            let mut oversampler = plan.oversampler::<f32>(ChannelCount::MONO, max_block(100));
            pass_through(&mut oversampler, x, 100)
        };
        let mut oversampler = plan.oversampler::<f32>(ChannelCount::STEREO, max_block(100));
        let mut out = vec![0.0f32; 2 * frames];
        for start in (0..frames).step_by(100) {
            let end = (start + 100).min(frames);
            let n = end - start;
            let input: Vec<f32> = [&left[start..end], &right[start..end]].concat();
            oversampler
                .upsample(&Planes::new(&input, ChannelCount::STEREO).unwrap())
                .unwrap();
            let (high, mut processed) = oversampler.oversampled();
            for c in 0..2 {
                processed.plane_mut(c).copy_from_slice(high.plane(c));
            }
            let mut block = vec![0.0f32; 2 * n];
            oversampler
                .downsample(&mut PlanesMut::new(&mut block, ChannelCount::STEREO).unwrap())
                .unwrap();
            out[start..end].copy_from_slice(&block[..n]);
            out[frames + start..frames + end].copy_from_slice(&block[n..]);
        }
        assert_eq!(&out[..frames], &mono(&left)[..], "{factor:?} left");
        assert_eq!(&out[frames..], &mono(&right)[..], "{factor:?} right");
    }
}

/// The oversampled block is `factor` times as long.
#[test]
fn a_block_has_factor_times_the_frames() {
    for factor in FACTORS {
        let mut oversampler = plan(factor).oversampler::<f32>(ChannelCount::STEREO, max_block(64));
        for frames in [1, 5, 64] {
            let input = vec![0.5f32; 2 * frames];
            oversampler
                .upsample(&Planes::new(&input, ChannelCount::STEREO).unwrap())
                .unwrap();
            let (high, processed) = oversampler.oversampled();
            assert_eq!(high.frames(), Samples::new(frames * factor.get()));
            assert_eq!(processed.frames(), high.frames());
            assert_eq!(high.channels(), ChannelCount::STEREO);
        }
    }
}

#[test]
fn a_block_past_the_prepared_maximum_is_refused_and_changes_nothing() {
    let plan = plan(OversamplingFactor::X4);
    let x = noise(48, 3).iter().map(|&x| x as f32).collect::<Vec<_>>();
    let long = vec![1.0f32; 49];
    let mut a = plan.oversampler::<f32>(ChannelCount::MONO, max_block(48));
    let mut b = a.clone();
    let err = a.upsample(&Planes::mono(&long)).unwrap_err();
    assert_eq!(
        err,
        OversamplerError::TooLong(BlockTooLong {
            frames: Samples::new(49),
            max: Samples::new(48)
        })
    );
    let mut out = vec![0.0f32; 49];
    assert!(matches!(
        a.downsample(&mut PlanesMut::mono(&mut out)),
        Err(OversamplerError::TooLong(_))
    ));
    assert!(out.iter().all(|&s| s == 0.0));
    assert!(a.open(Samples::new(49)).is_err());
    // What was refused left nothing behind.
    assert_eq!(pass_through(&mut a, &x, 48), pass_through(&mut b, &x, 48));
}

#[test]
fn a_block_of_another_width_is_refused() {
    let mut oversampler =
        plan(OversamplingFactor::X2).oversampler::<f32>(ChannelCount::STEREO, max_block(16));
    let mono = [0.0f32; 16];
    assert_eq!(
        oversampler.upsample(&Planes::mono(&mono)),
        Err(OversamplerError::Width(BlockMismatch::Input {
            expected: ChannelCount::STEREO,
            found: ChannelCount::MONO
        }))
    );
    let mut out = [0.0f32; 16];
    assert_eq!(
        oversampler.downsample(&mut PlanesMut::mono(&mut out)),
        Err(OversamplerError::Width(BlockMismatch::Output {
            expected: ChannelCount::STEREO,
            found: ChannelCount::MONO
        }))
    );
}

#[test]
fn a_reset_leaves_silence_exact() {
    for factor in FACTORS {
        let mut oversampler = plan(factor).oversampler::<f32>(ChannelCount::MONO, max_block(64));
        let loud: Vec<f32> = noise(64, 4).iter().map(|&x| x as f32).collect();
        pass_through(&mut oversampler, &loud, 64);
        oversampler.reset();
        let silent = pass_through(&mut oversampler, &[0.0; 64], 64);
        assert!(silent.iter().all(|&s| s == 0.0), "{factor:?}");
    }
}

/// A NaN or an infinity is passed on in its block and gone with it: the next block of a finite
/// input is, bit for bit, that of a new oversampler, at every factor, wherever in the block the
/// sample was, and whether it came in the input or was written to the second view.
#[test]
fn a_non_finite_block_is_passed_on_and_the_next_one_is_clean() {
    const BLOCK: usize = 256;
    let finite: Vec<f32> = noise(BLOCK, 4).iter().map(|&x| x as f32).collect();
    let next: Vec<f32> = noise(BLOCK, 5).iter().map(|&x| x as f32).collect();
    for factor in FACTORS {
        let new = || plan(factor).oversampler::<f32>(ChannelCount::MONO, max_block(BLOCK));
        let fresh = pass_through(&mut new(), &next, BLOCK);
        for poison in [f32::NAN, f32::INFINITY] {
            for at in [0, 31, BLOCK - 1] {
                let mut oversampler = new();
                pass_through(&mut oversampler, &finite, BLOCK);
                let mut bad = finite.clone();
                bad[at] = poison;
                let passed = pass_through(&mut oversampler, &bad, BLOCK);
                // A sample early enough for the round trip's delay comes out in its block.
                if at + oversampler.latency().get().get() < BLOCK {
                    assert!(passed.iter().any(|s| !s.is_finite()), "{factor:?} {at}");
                }
                let after = pass_through(&mut oversampler, &next, BLOCK);
                assert_eq!(after, fresh, "{factor:?} {poison} at {at}");
            }
        }

        let mut oversampler = new();
        let mut out = [0.0f32; BLOCK];
        oversampler.upsample(&Planes::mono(&finite)).unwrap();
        oversampler.oversampled().1.plane_mut(0).fill(f32::NAN);
        oversampler
            .downsample(&mut PlanesMut::mono(&mut out))
            .unwrap();
        assert!(out.iter().any(|s| s.is_nan()), "{factor:?}");
        let after = pass_through(&mut oversampler, &next, BLOCK);
        assert_eq!(after, fresh, "{factor:?} a NaN from the processor");
    }
    // The case above is not empty: the sample at frame 0 lands inside the block at every factor.
    assert!(
        FACTORS
            .iter()
            .all(|&f| plan(f).latency().get().get() < BLOCK)
    );
}

/// The state runs in `f64` and takes `f32` or `f64` blocks, in and out.
#[test]
fn a_block_round_trips_in_either_format() {
    fn run<F: Float>() {
        let plan = plan(OversamplingFactor::X2);
        let latency = plan.latency().get().get();
        let mut oversampler = plan.oversampler::<F>(ChannelCount::MONO, max_block(256));
        let x: Vec<F> = (0..WARMUP + WINDOW)
            .map(|n| F::from_design(Real::sin(TAU * (60 * n) as f64 / WINDOW as f64)))
            .collect();
        let mut y = vec![F::ZERO; x.len()];
        for (xs, ys) in x.chunks(256).zip(y.chunks_mut(256)) {
            oversampler.upsample(&Planes::mono(xs)).unwrap();
            let (high, mut out) = oversampler.oversampled();
            out.plane_mut(0).copy_from_slice(high.plane(0));
            oversampler.downsample(&mut PlanesMut::mono(ys)).unwrap();
        }
        for n in WARMUP..x.len() {
            let err = (Into::<f64>::into(y[n]) - Into::<f64>::into(x[n - latency])).abs();
            assert!(err < 4.0 * DELTA, "{n}: {err}");
        }
    }
    run::<f32>();
    run::<f64>();
}

#[test]
fn a_rate_that_cannot_be_scaled_is_refused() {
    let huge = SampleRate::new(f64::MAX).unwrap();
    assert_eq!(
        Oversampling::new(OversamplingFactor::X2)
            .plan(huge)
            .unwrap_err(),
        FirError::RateOverflow
    );
}

#[test]
fn the_factor_is_two_four_or_eight() {
    assert_eq!(FACTORS.map(OversamplingFactor::get), [2, 4, 8]);
    for factor in FACTORS {
        let plan = plan(factor);
        assert_eq!(plan.factor(), factor);
        assert_eq!(plan.high_rate().get(), BASE * factor.get() as f64);
        assert_eq!(Oversampling::new(factor).factor(), factor);
    }
}

#[test]
fn a_passband_keeps_the_range_checked_shape() {
    check_range_contract(&RangeContract {
        new: Passband::new,
        get: Passband::get,
        valid: &[1e-6, 0.5, 0.9, 0.999_999],
        invalid: &[
            0.0,
            1.0,
            -0.5,
            2.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ],
    });
}

/// A narrower passband leaves a wider first transition, so a shorter filter: the latency never
/// grows as the edge moves down.
#[test]
fn a_lower_passband_edge_is_a_shorter_filter() {
    let latency = |p: f64| {
        Oversampling::new(OversamplingFactor::X2)
            .with_passband(Passband::new(p).unwrap())
            .plan(RATE)
            .unwrap()
            .latency()
            .get()
            .get()
    };
    assert!(latency(0.5) < latency(0.9));
    assert!(latency(0.9) < latency(0.95));
}
