use super::*;
use crate::testing::{RATES, impulse, log_grid, measured, run_sos};
use tutti_buffers::{Planes, PlanesMut};
use tutti_dsp_fixtures::{noise, sine};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_dsp_section::{DesignError, SeriesFilter};

const RATE: SampleRate = SampleRate::HZ_48000;
const INTERVAL: usize = 16;

/// One block with nothing driving a split.
fn still<F: Float>(
    crossover: &mut Crossover<F>,
    block: &mut Block<'_, F>,
) -> Result<(), BlockMismatch> {
    let zeros = vec![F::ZERO; block.frames().get()];
    let zero = Modulation {
        law: Offset::Linear,
        frames: &zeros[..],
    };
    crossover.process(
        CrossoverSignals {
            splits: [zero; MAX_SPLITS],
        },
        block,
    )
}

fn hertz(values: &[f64]) -> Vec<Hz> {
    values.iter().map(|&f| Hz::new(f)).collect()
}

fn design(values: &[f64]) -> CrossoverDesign {
    CrossoverDesign::new(&hertz(values), RATE).unwrap()
}

fn band_response(design: &CrossoverDesign, band: usize, f: f64) -> Complex64 {
    let mut gain = [Complex64::new(0.0, 0.0)];
    design
        .frequency_response(ChannelIndex::new(band).unwrap(), &[Hz::new(f)], &mut gain)
        .unwrap();
    gain[0]
}

const SPLITS: [&[f64]; 5] = [
    &[1_000.0],
    &[300.0, 3_000.0],
    &[100.0, 800.0, 6_000.0],
    &[60.0, 250.0, 1_200.0, 5_000.0],
    &[50.0, 200.0, 800.0, 3_200.0, 12_800.0],
];

/// Two bands are `-6.02 dB` at their split (Linkwitz and Riley: a lowpass and a highpass of two
/// cascaded Butterworth sections, `|H|^2 = 1 / (1 + x^4)` squared at `x = 1` is 1/2 in amplitude)
/// and in phase, so they sum to unit magnitude: the sum of the bands is the allpass of the split.
#[test]
fn two_bands_are_minus_6_db_at_the_split_and_sum_to_an_allpass() {
    for split in [60.0, 1_000.0, 7_000.0, 20_000.0] {
        let d = design(&[split]);
        let (low, high) = (band_response(&d, 0, split), band_response(&d, 1, split));
        assert!(
            (low.norm_sqr().sqrt() - 0.5).abs() < 1e-12,
            "{split}: {low}"
        );
        assert!(
            (high.norm_sqr().sqrt() - 0.5).abs() < 1e-12,
            "{split}: {high}"
        );
        for f in log_grid(5.0, 23_900.0, 80) {
            let sum = band_response(&d, 0, f) + band_response(&d, 1, f);
            assert!(
                (sum.norm_sqr().sqrt() - 1.0).abs() < 1e-9,
                "{split} at {f}: {}",
                sum.norm_sqr().sqrt()
            );
        }
    }
}

/// Any number of bands, up to six, sum to unit magnitude at every frequency: each band runs through
/// the allpass of the later splits, so the bands are in phase and the tree is an allpass.
#[test]
fn every_tree_of_bands_sums_to_an_allpass() {
    for splits in SPLITS {
        let d = design(splits);
        assert_eq!(d.bands(), splits.len() + 1);
        for f in log_grid(5.0, 23_900.0, 120) {
            let sum: Complex64 = (0..d.bands()).map(|b| band_response(&d, b, f)).sum();
            assert!(
                (sum.norm_sqr().sqrt() - 1.0).abs() < 1e-9,
                "{splits:?} at {f}: {}",
                sum.norm_sqr().sqrt()
            );
        }
    }
}

/// A band is `HP^2` of every earlier split, `LP^2` of its own and the allpass of every later one:
/// its magnitude is the product of the three, from the analog responses at the prewarped frequency
/// (a squared second-order Butterworth section: `|LP^2| = 1 / (1 + x^4)`, `|HP^2| = x^4 / (1 + x^4)`,
/// an allpass 1).
#[test]
fn a_band_is_the_product_of_its_highpasses_lowpass_and_allpasses() {
    let splits = [100.0, 800.0, 6_000.0];
    let d = design(&splits);
    let x = |f: f64, s: f64| (PI * f / RATE.get()).tan() / (PI * s / RATE.get()).tan();
    for f in log_grid(10.0, 23_000.0, 60) {
        for band in 0..4 {
            let mut want = 1.0;
            for (j, &s) in splits.iter().enumerate() {
                let x4 = (x(f, s)).powf(4.0);
                if j < band {
                    want *= x4 / (1.0 + x4);
                } else if j == band {
                    want *= 1.0 / (1.0 + x4);
                }
            }
            let got = band_response(&d, band, f).norm_sqr().sqrt();
            assert!(
                (got - want).abs() < 1e-9 * want.max(1e-9) + 1e-14,
                "band {band} at {f}: {got} against {want}"
            );
        }
    }
}

/// Every pole is inside the unit circle at every rate up to 192 kHz and for splits from 1 Hz to a
/// part in a million under Nyquist, and no response is above 1.
#[test]
fn every_pole_is_inside_the_unit_circle() {
    for rate in RATES {
        let nyquist = rate.get() / 2.0;
        for split in [
            1.0,
            20.0,
            0.1 * nyquist,
            0.9 * nyquist,
            nyquist * (1.0 - 1e-6),
        ] {
            let d = CrossoverDesign::new(&hertz(&[split]), rate).unwrap();
            assert!(d.spectral_radius().unwrap() < 1.0, "{split} Hz at {rate:?}");
            assert!(d.is_stable());
            assert!(d.l1_norm().unwrap() >= 1.0 - 1e-9);
            // Stable poles ring for a finite time the run can follow, even at 1 Hz and 192 kHz.
            assert!(
                matches!(d.tail(Db::new(-60.0)), Tail::Finite(_)),
                "{split} Hz at {rate:?}: {:?}",
                d.tail(Db::new(-60.0))
            );
        }
    }
}

/// A set of splits that is not two to six bands, not above 0 Hz and below Nyquist, or not strictly
/// increasing, is refused by name, with the index.
#[test]
fn a_design_refuses_what_a_crossover_cannot_be() {
    let bad = |values: &[f64]| CrossoverDesign::new(&hertz(values), RATE).unwrap_err();
    assert!(matches!(bad(&[]), CrossoverError::Bands { bands: 1, .. }));
    assert!(matches!(
        bad(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        CrossoverError::Bands { bands: 7, .. }
    ));
    for f in [0.0, -5.0, 24_000.0, 30_000.0, f64::NAN, f64::INFINITY] {
        // The cause is the design's own refusal of that frequency, kept and reachable as the
        // error's source.
        let error = bad(&[100.0, f]);
        let CrossoverError::Frequency {
            index: 1, cause, ..
        } = error
        else {
            panic!("{f}: {error:?}");
        };
        assert!(
            matches!(cause, DesignError::Cutoff { .. }),
            "{f}: {cause:?}"
        );
        assert!(std::error::Error::source(&error).is_some(), "{f}");
    }
    assert_eq!(bad(&[500.0, 500.0]), CrossoverError::Order { index: 1 });
    assert_eq!(bad(&[500.0, 100.0]), CrossoverError::Order { index: 1 });
}

fn run(crossover: &mut Crossover<f64>, input: &[f64], cut: usize) -> Vec<Vec<f64>> {
    let bands = crossover.target().bands();
    let width = crossover.width().count();
    let mut bands_out = vec![Vec::new(); bands * width];
    let length = input.len() / width;
    for chunk in (0..length).step_by(cut) {
        let end = (chunk + cut).min(length);
        let frames = end - chunk;
        // The input is channel-major per chunk.
        let mut x = vec![0.0; frames * width];
        for c in 0..width {
            x[c * frames..(c + 1) * frames].copy_from_slice(&input[c * length + chunk..][..frames]);
        }
        let mut y = vec![0.0; frames * bands * width];
        let mut block = Block::new(
            Planes::new(&x, crossover.width()).unwrap(),
            PlanesMut::new(&mut y, crossover.outputs()).unwrap(),
        )
        .unwrap();
        still(crossover, &mut block).unwrap();
        for p in 0..bands * width {
            bands_out[p].extend_from_slice(&y[p * frames..(p + 1) * frames]);
        }
    }
    bands_out
}

/// The tree runs the bands as the cascades `band` gives: for noise, each band of the runner equals
/// a `Filter` of that band's state-variable sections, two realizations of one transfer function
/// (the tree shares the prefix of each band), in `f64` to 1e-9.
#[test]
fn the_tree_runs_each_band_as_its_cascade() {
    let x = noise(6_000, 5);
    for splits in SPLITS {
        let d = design(splits);
        let mut tree =
            Crossover::<f64>::new(ChannelCount::MONO, d, Samples::new(1), Samples::new(16))
                .unwrap();
        let got = run(&mut tree, &x, 6_000);
        for (band, got_band) in got.iter().enumerate() {
            let sos = d.band(band).unwrap();
            let mut filter =
                SeriesFilter::new(ChannelCount::MONO, &sos.to_svf::<f64>(), Samples::new(1));
            let mut y = vec![0.0; x.len()];
            let mut block = Block::new(Planes::mono(&x), PlanesMut::mono(&mut y)).unwrap();
            filter.process(&mut block).unwrap();
            tutti_dsp_fixtures::assert_close(got_band, &y, 1e-9);
        }
    }
}

/// The bands of a sine sum to a sine of the same amplitude (the sum is an allpass), at a frequency
/// under, between and over the splits.
#[test]
fn the_bands_of_a_sine_sum_to_its_amplitude() {
    let d = design(&[300.0, 3_000.0]);
    for f in [80.0, 960.0, 9_600.0] {
        let mut tree =
            Crossover::<f64>::new(ChannelCount::MONO, d, Samples::new(1), Samples::new(16))
                .unwrap();
        let bands = run(&mut tree, &sine(30_000, Hz::new(f), RATE), 30_000);
        let sum: Vec<f64> = (0..30_000)
            .map(|i| bands.iter().map(|b| b[i]).sum())
            .collect();
        let tail = &sum[18_000..];
        let amplitude = (2.0 * tail.iter().map(|v| v * v).sum::<f64>() / tail.len() as f64).sqrt();
        assert!((amplitude - 1.0).abs() < 1e-3, "{f} Hz: {amplitude}");
    }
}

/// The render does not depend on where the blocks are cut, while the splits move: one block, blocks
/// of 7 and blocks of 1 give the same bits.
#[test]
fn any_cut_of_the_stream_renders_the_same() {
    let x = noise(500, 9);
    let render = |cut: usize| {
        let mut c = Crossover::<f64>::new(
            ChannelCount::MONO,
            design(&[400.0, 4_000.0]),
            Samples::new(64),
            Samples::new(16),
        )
        .unwrap();
        c.retarget(design(&[900.0, 2_000.0])).unwrap();
        run(&mut c, &x, cut)
    };
    let whole = render(500);
    for cut in [7, 1] {
        assert_eq!(render(cut), whole, "cut {cut}");
    }
}

/// A width of channels runs independently: each channel's bands are those of a mono crossover of
/// that channel, in band-major planes.
#[test]
fn channels_are_independent_and_band_major() {
    let d = design(&[700.0]);
    let (a, b) = (noise(300, 1), noise(300, 2));
    let both: Vec<f64> = a.iter().chain(&b).copied().collect();
    let mut stereo =
        Crossover::<f64>::new(ChannelCount::STEREO, d, Samples::new(1), Samples::new(16)).unwrap();
    let got = run(&mut stereo, &both, 300);
    for (c, x) in [&a, &b].into_iter().enumerate() {
        let mut mono =
            Crossover::<f64>::new(ChannelCount::MONO, d, Samples::new(1), Samples::new(16))
                .unwrap();
        let want = run(&mut mono, x, 300);
        for band in 0..2 {
            assert_eq!(got[band * 2 + c], want[band], "band {band} channel {c}");
        }
    }
}

/// A NaN, then silence: the second block equals a fresh crossover's, bit for bit, for NaN and both
/// infinities; the channel that took it is reset after its block and the other keeps its state.
#[test]
fn a_non_finite_input_does_not_latch() {
    let d = design(&[500.0, 5_000.0]);
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut c =
            Crossover::<f64>::new(ChannelCount::STEREO, d, Samples::new(1), Samples::new(16))
                .unwrap();
        let mut x = noise(64, 3);
        x[10] = bad;
        let clean = noise(64, 4);
        let first: Vec<f64> = x.iter().chain(&clean).copied().collect();
        let _ = run(&mut c, &first, 64);
        let zeros = vec![0.0; 128];
        let got = run(&mut c, &zeros, 64);
        // The second channel never saw the bad frame: not reset, still ringing.
        let mut fresh =
            Crossover::<f64>::new(ChannelCount::STEREO, d, Samples::new(1), Samples::new(16))
                .unwrap();
        let want = run(&mut fresh, &zeros, 64);
        for band in 0..3 {
            assert_eq!(
                got[band * 2],
                want[band * 2],
                "{bad}: band {band} of the channel that took it"
            );
        }
        assert!(
            got[1].iter().any(|v| *v != 0.0),
            "{bad}: the clean channel keeps its state"
        );
    }
}

/// The state is bounded under the fastest motion: splits that alternate every few frames over a
/// decade of frequency, over noise, never leave a bound a few times the input (the state's norm
/// cannot grow at a frame whatever the gain does).
#[test]
fn the_bands_stay_bounded_under_a_split_that_moves_every_few_frames() {
    let x = noise(20_000, 11);
    let mut c = Crossover::<f64>::new(
        ChannelCount::MONO,
        design(&[300.0, 3_000.0]),
        Samples::new(2),
        Samples::new(16),
    )
    .unwrap();
    let mut worst = 0.0f64;
    for (round, chunk) in x.chunks(4).enumerate() {
        let to = if round % 2 == 0 {
            design(&[3_000.0, 9_000.0])
        } else {
            design(&[200.0, 600.0])
        };
        c.retarget(to).unwrap();
        let mut y = vec![0.0; chunk.len() * 3];
        let mut block = Block::new(
            Planes::mono(chunk),
            PlanesMut::new(&mut y, ChannelCount::from_count(3)).unwrap(),
        )
        .unwrap();
        still(&mut c, &mut block).unwrap();
        worst = y.iter().fold(worst, |m, v| m.max(v.abs()));
    }
    assert!(worst < 20.0, "worst band sample {worst}");
}

/// A block of another width is refused by name, and so is a design of another band count and a
/// width whose bands do not fit a block.
#[test]
fn a_crossover_refuses_what_does_not_fit() {
    let d = design(&[1_000.0]);
    let mut c =
        Crossover::<f32>::new(ChannelCount::MONO, d, Samples::new(8), Samples::new(16)).unwrap();
    let input = [0.0f32; 8];
    let mut output = [0.0f32; 8];
    let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
    assert!(matches!(
        still(&mut c, &mut block),
        Err(BlockMismatch::Output { .. })
    ));
    assert!(matches!(
        c.retarget(design(&[100.0, 1_000.0])),
        Err(CrossoverError::BandCount {
            built: 2,
            requested: 3
        })
    ));
    assert!(matches!(
        Crossover::<f32>::new(
            ChannelCount::from_count(20_000),
            design(&[1.0, 2.0, 3.0, 4.0, 5.0]),
            Samples::new(8),
            Samples::new(16)
        ),
        Err(CrossoverError::Channels { .. })
    ));
}

/// The bands of a two-band crossover are the LR4 lowpass and highpass of `LinkwitzRiley` at the
/// split: the damping `k = sqrt 2` the crossover hard-codes is the Butterworth section's, so the
/// two designs agree at every frequency, at every rate.
#[test]
fn a_two_band_crossover_is_the_linkwitz_riley_pair() {
    use crate::testing::response;
    use crate::{FilterType, LinkwitzRiley, LinkwitzRileyOrder};
    let lr4 = LinkwitzRileyOrder::new(4).unwrap();
    for rate in RATES {
        for split in [80.0, 1_000.0, 0.3 * rate.get()] {
            let d = CrossoverDesign::new(&hertz(&[split]), rate).unwrap();
            for (band, kind) in [(0, FilterType::LowPass), (1, FilterType::HighPass)] {
                let lr = LinkwitzRiley::new(kind, lr4)
                    .design(Hz::new(split), rate)
                    .unwrap();
                for f in log_grid(20.0, 0.45 * rate.get(), 40) {
                    let (got, want) = (band_response(&d, band, f), response(&lr, f));
                    assert!(
                        (got - want).norm_sqr().sqrt() < 1e-9,
                        "{rate:?} split {split} band {band} at {f} Hz: {got} against {want}"
                    );
                }
            }
        }
    }
}

/// The channels of the planar render of `width` input channels into `bands * width` planes: the
/// band-major planes `band * width + c`.
fn planes(out: &[f32], outputs: usize) -> Vec<&[f32]> {
    out.chunks(out.len() / outputs).collect()
}

/// The declared tail covers the ring-out of every band: after an impulse, a noise burst and a step,
/// every frame past the tail is at most `TAIL_FLOOR` of the input's peak, for a stereo crossover
/// of two and of six bands, also after a retarget that has jumped to its target. Splits at 20 and
/// 21 Hz are the case where the middle band, not the lowest, rings longest.
#[test]
fn the_tail_covers_the_ring_out_of_every_band() {
    use tutti_dsp_fixtures::{assert_tail_covers, render, tail_stimuli};
    let stereo = ChannelCount::STEREO;
    for splits in [SPLITS[0], &[20.0, 21.0][..], SPLITS[4]] {
        let bands = splits.len() + 1;
        let outputs = ChannelCount::clamped(bands * 2);
        for retargeted in [false, true] {
            let mut crossover = Crossover::<f32>::new(
                stereo,
                if retargeted {
                    design(&[300.0, 600.0, 900.0, 1_200.0, 1_500.0][..splits.len()])
                } else {
                    design(splits)
                },
                Samples::new(8),
                Samples::new(16),
            )
            .unwrap();
            if retargeted {
                crossover.retarget(design(splits)).unwrap();
                assert_eq!(crossover.tail(TAIL_FLOOR), Tail::Unknown);
                let sound: Vec<f32> = noise(2 * 8, 5).iter().map(|&x| x as f32).collect();
                render(stereo, outputs, &sound, 512, |_, block| {
                    still(&mut crossover, block).unwrap();
                });
                crossover.reset();
            }
            let Tail::Finite(tail) = crossover.tail(TAIL_FLOOR) else {
                panic!("{:?}", crossover.tail(TAIL_FLOOR))
            };
            for (name, stimulus) in tail_stimuli(256) {
                let frames = stimulus.len() + tail.get() + 4_096;
                let mut mono = stimulus.clone();
                mono.resize(frames, 0.0);
                let input: Vec<f32> = mono.iter().chain(&mono).copied().collect();
                let out = render(stereo, outputs, &input, 512, |_, block| {
                    still(&mut crossover, block).unwrap();
                });
                assert_tail_covers(
                    &format!("{bands} bands, retargeted {retargeted}, {name}"),
                    &stimulus,
                    tail.get(),
                    TAIL_FLOOR,
                    &planes(&out, outputs.count()),
                );
                crossover.reset();
            }
            // The worst input of each band: the same signal in both channels, signed as that band's
            // response reversed.
            let mut strike = |x: &[f32]| -> Vec<Vec<f32>> {
                crossover.reset();
                let input: Vec<f32> = x.iter().chain(x).copied().collect();
                let out = render(stereo, outputs, &input, 512, |_, block| {
                    still(&mut crossover, block).unwrap();
                });
                planes(&out, outputs.count())
                    .into_iter()
                    .map(<[f32]>::to_vec)
                    .collect()
            };
            let h = strike(&tutti_dsp_fixtures::impulse::<f32>(2 * tail.get() + 1));
            let responses: Vec<&[f32]> = h.iter().map(Vec::as_slice).collect();
            tutti_dsp_fixtures::assert_tail_covers_worst_input(
                &format!("{bands} bands, retargeted {retargeted}"),
                &responses,
                tail.get(),
                TAIL_FLOOR,
                tail.get(),
                strike,
            );
        }
    }
}

/// `tail_at` of a design is the tail the crossover reports once it has taken that design, and a
/// slower split rings longer.
#[test]
fn the_tail_at_a_design_is_the_tail_after_taking_it() {
    let (fast, slow) = (design(&[4_000.0]), design(&[200.0]));
    let mut crossover =
        Crossover::<f32>::new(ChannelCount::MONO, fast, Samples::new(8), Samples::new(16)).unwrap();
    let asked = crossover.tail_at(&slow, TAIL_FLOOR);
    assert_eq!(
        crossover.tail_at(&fast, TAIL_FLOOR),
        crossover.tail(TAIL_FLOOR)
    );
    crossover.retarget(slow).unwrap();
    crossover.jump_to_target();
    assert_eq!(crossover.tail(TAIL_FLOOR), asked);
    let (Tail::Finite(fast), Tail::Finite(slow)) = (fast.tail(TAIL_FLOOR), slow.tail(TAIL_FLOOR))
    else {
        panic!()
    };
    assert!(slow > fast);
}

/// A design with a split that is not finite is ignored: the target and the render stay as if it
/// had not been sent, with the ramp in flight.
#[test]
fn a_design_that_is_not_finite_is_ignored() {
    let (from, to) = (design(&[300.0, 3_000.0]), design(&[400.0, 4_000.0]));
    let fresh_crossover = || {
        let mut crossover =
            Crossover::<f64>::new(ChannelCount::MONO, from, Samples::new(32), Samples::new(16))
                .unwrap();
        crossover.retarget(to).unwrap();
        crossover
    };
    let x = noise(64, 3);
    let want = run(&mut fresh_crossover(), &x, 64);
    let mut crossover = fresh_crossover();
    let mut got = run(&mut crossover, &x[..16], 16);
    for bad in [f64::NAN, f64::INFINITY] {
        let mut broken = design(&[500.0, 5_000.0]);
        broken.gains[1] = bad;
        crossover.retarget(broken).unwrap();
        assert_eq!(crossover.target(), to, "{bad}");
    }
    for (band, tail) in got.iter_mut().zip(run(&mut crossover, &x[16..], 48)) {
        band.extend(tail);
    }
    assert_eq!(got, want);
}

/// The distance of two designs is the sum of the changes of the split gains `tan(pi f / fs)` of the
/// target's splits, whatever the sections past them hold, and it is symmetric.
#[test]
fn the_distance_is_the_sum_of_the_split_gain_changes() {
    let gain = |f: f64| (core::f64::consts::PI * f / RATE.get()).tan();
    let (a, b) = (design(&[300.0, 3_000.0]), design(&[450.0, 2_000.0]));
    let want = (gain(450.0) - gain(300.0)).abs() + (gain(2_000.0) - gain(3_000.0)).abs();
    assert!((a.distance(&b) - want).abs() < 1e-12 * want);
    assert!((b.distance(&a) - want).abs() < 1e-12 * want);
    assert_eq!(a.distance(&a), 0.0);
    // Only the target's splits count: two bands against three read one split of the target.
    let two = design(&[300.0]);
    assert_eq!(a.distance(&two), (gain(300.0) - gain(300.0)).abs());
    assert!(two.distance(&a) > 0.0);
    let mut bad = a;
    bad.gains[0] = f64::NAN;
    assert!(!a.distance(&bad).is_finite());
}

/// A frequency response asked of a band with a mismatched number of places is refused by name
/// before anything is written, as is a band that does not exist.
#[test]
fn a_mismatched_response_request_is_refused_and_writes_nothing() {
    let d = design(&[1_000.0]);
    let (first, missing) = (ChannelIndex::new(0).unwrap(), ChannelIndex::new(2).unwrap());
    let mut gain = [Complex64::new(7.0, 7.0); 2];
    let three = [Hz::new(100.0), Hz::new(200.0), Hz::new(300.0)];
    assert_eq!(
        d.frequency_response(first, &three, &mut gain),
        Err(ResponseError::Length {
            frequencies: 3,
            gain: 2
        })
    );
    assert_eq!(gain, [Complex64::new(7.0, 7.0); 2]);
    assert!(matches!(
        d.frequency_response(missing, &three[..2], &mut gain),
        Err(ResponseError::Output(_))
    ));
    d.frequency_response(first, &three[..2], &mut gain).unwrap();
    assert_ne!(gain[0], Complex64::new(7.0, 7.0));
}

/// A crossover rings as long as its longest band, not its lowest: with splits at 20 and 21 Hz the
/// middle band, the high-pass of one and the low-pass of the other, rings longer than the lowest,
/// and the design's tail is at least that band's.
#[test]
fn the_tail_is_the_longest_bands() {
    let d = design(&[20.0, 21.0]);
    let band = |i: usize| d.band(i).unwrap().tail(TAIL_FLOOR);
    let (Tail::Finite(lowest), Tail::Finite(middle)) = (band(0), band(1)) else {
        panic!("{:?} {:?}", band(0), band(1))
    };
    assert!(middle > lowest);
    let Tail::Finite(tail) = d.tail(TAIL_FLOOR) else {
        panic!("{:?}", d.tail(TAIL_FLOOR))
    };
    assert!(tail >= Samples::new(middle.get()));
}

/// The tail covers the worst input of every band, for one to five splits from 20 Hz to the top of
/// the band at every rate, at -60 and -120 dB, and is at most 3.5 times the longest sum of a band's
/// response and a hundred frames; it is the same for every call and unbounded where the floor is
/// not a number.
#[test]
fn the_tail_covers_the_worst_input_of_every_band_and_is_near_the_sum_of_the_response() {
    let splits: [&[f64]; 5] = [
        &[20.0],
        &[20.0, 21.0],
        &[100.0, 1_000.0],
        &[50.0, 500.0, 5_000.0],
        &[200.0, 400.0, 800.0, 1_600.0, 3_200.0],
    ];
    for rate in [RATES[0], RATES[2], RATES[4]] {
        for frequencies in splits {
            let d = CrossoverDesign::new(&hertz(frequencies), rate).unwrap();
            for floor in [TAIL_FLOOR, Db::new(-120.0)] {
                let Tail::Finite(tail) = d.tail(floor) else {
                    panic!("{frequencies:?} at {rate:?}: {:?}", d.tail(floor))
                };
                let tail = tail.get();
                if tail > 400_000 {
                    continue;
                }
                let length = tail.max(64);
                let mut longest = 0;
                for band in 0..d.bands() {
                    let sos = d.band(band).unwrap();
                    let h = impulse(&sos, tail + length + 1);
                    tutti_dsp_fixtures::assert_tail_covers_worst_input(
                        &format!("{frequencies:?} at {rate:?}, band {band}, {floor:?}"),
                        &[&h],
                        tail,
                        floor,
                        length,
                        |x| vec![run_sos(&sos, x)],
                    );
                    longest = longest.max(measured(&h, floor.to_amplitude().get()));
                }
                assert!(
                    tail <= 7 * longest / 2 + 100,
                    "{frequencies:?} at {rate:?}, {floor:?}: {tail} against {longest}"
                );
                assert_eq!(d.tail(floor), d.tail(floor));
            }
        }
    }
    let d = design(&[1_000.0]);
    assert_eq!(d.tail(Db::new(f64::NAN)), Tail::Unbounded);
}

/// The bands of a sine still sum to its amplitude while the splits move: the sum of the bands is the
/// allpass of the split in effect (Linkwitz-Riley, same `g` in every section), so its magnitude is 1
/// at every frame of a ramp whose coefficients are solved once per `INTERVAL`. The windows
/// are whole cycles of the tone; the measured worst deviation over a move of both splits (300 and
/// 3 000 Hz to 900 and 6 000 Hz over 0.5 s) at 100 Hz to 9.6 kHz is 2e-3, the same as with the
/// coefficients solved at every frame (the change of the filter in time, not the interval), and
/// the bound is 5e-3 (0.04 dB).
#[test]
fn the_bands_of_a_sine_sum_to_its_amplitude_while_the_splits_move() {
    let ramp = 24_000;
    for f in [100.0, 500.0, 1_000.0, 2_500.0, 9_600.0] {
        let mut tree = Crossover::<f64>::new(
            ChannelCount::MONO,
            design(&[300.0, 3_000.0]),
            Samples::new(ramp),
            Samples::new(16),
        )
        .unwrap();
        let x = sine(ramp, Hz::new(f), RATE);
        // Run at the start design until its start-up has gone, then move.
        let _ = run(&mut tree, &x[..6_000], 6_000);
        tree.retarget(design(&[900.0, 6_000.0])).unwrap();
        let bands = run(&mut tree, &x, ramp);
        let mut worst = 0.0f64;
        for window in (0..ramp - 480).step_by(480) {
            let rms =
                |v: &mut dyn Iterator<Item = f64>| (v.map(|v| v * v).sum::<f64>() / 480.0).sqrt();
            let got = rms(&mut (window..window + 480).map(|i| bands.iter().map(|b| b[i]).sum()));
            let want = rms(&mut x[window..window + 480].iter().copied());
            worst = worst.max((got / want - 1.0).abs());
        }
        assert!(worst < 5e-3, "{f} Hz: {worst}");
    }
}

/// A moving split runs each interval of `INTERVAL` frames at the coefficients of the ramp at
/// the interval's first frame (step `frame + 1` of `n`, as `Ramp` counts), and the frames at the
/// target at the target's: the same bits as a crossover retargeted and jumped to the blend `lerp`
/// gives at each of those frames, whatever the cut of the stream.
#[test]
fn a_moving_split_runs_each_interval_at_the_ramp_value_of_its_first_frame() {
    use tutti_dsp_interpolation::Lerp;
    const STEPS: usize = 100;
    let (from, to) = (design(&[400.0, 4_000.0]), design(&[900.0, 2_000.0]));
    let x = noise(300, 21);
    let reference = {
        let mut r =
            Crossover::<f64>::new(ChannelCount::MONO, from, Samples::new(1), Samples::new(16))
                .unwrap();
        let mut out = vec![Vec::new(); 3];
        // The ramp's frames 0 to 98 are steps 1 to 99; frame 99 on is the target.
        let mut start = 0;
        while start < x.len() {
            let (end, at) = if start < STEPS - 1 {
                let end = (start + INTERVAL).min(STEPS - 1);
                (end, from.lerp(&to, start as u32 + 1, STEPS as u32))
            } else {
                (x.len(), to)
            };
            r.retarget(at).unwrap();
            r.jump_to_target();
            for (band, got) in out.iter_mut().zip(run(&mut r, &x[start..end], end - start)) {
                band.extend(got);
            }
            start = end;
        }
        out
    };
    for cut in [300, 33, 7] {
        let mut c = Crossover::<f64>::new(
            ChannelCount::MONO,
            from,
            Samples::new(STEPS),
            Samples::new(16),
        )
        .unwrap();
        c.retarget(to).unwrap();
        assert_eq!(run(&mut c, &x, cut), reference, "cut {cut}");
    }
}

/// A new target starts a new interval at once: a retarget after a ramp that ended part-way through
/// an interval (99 moving frames are six intervals and 3 frames) runs its first frame at the new
/// ramp's step 1, not at the coefficients the old interval left.
#[test]
fn a_retarget_starts_a_new_interval() {
    use tutti_dsp_interpolation::Lerp;
    let (from, to, third) = (
        design(&[400.0, 4_000.0]),
        design(&[900.0, 2_000.0]),
        design(&[200.0, 800.0]),
    );
    let x = noise(400, 23);
    let mut c = Crossover::<f64>::new(
        ChannelCount::MONO,
        from,
        Samples::new(100),
        Samples::new(16),
    )
    .unwrap();
    c.retarget(to).unwrap();
    let _ = run(&mut c, &x[..200], 200);
    let mut reference = c.clone();
    c.retarget(third).unwrap();
    let got = run(&mut c, &x[200..], 200);
    let mut want = vec![Vec::new(); 3];
    let mut start = 0;
    while start < 200 {
        let (end, at) = if start < 99 {
            let end = (start + INTERVAL).min(99);
            (end, to.lerp(&third, start as u32 + 1, 100))
        } else {
            (200, third)
        };
        reference.retarget(at).unwrap();
        reference.jump_to_target();
        for (band, part) in
            want.iter_mut()
                .zip(run(&mut reference, &x[200 + start..200 + end], end - start))
        {
            band.extend(part);
        }
        start = end;
    }
    assert_eq!(got, want);
}

/// An interval of 1 solves every frame: the bits of a crossover retargeted and jumped to the ramp's
/// blend at each frame (step `frame + 1` of `n`), as the ramp's own per-frame value gives, whatever
/// the cut. An interval of 0 or over `MAX_INTERVAL` is refused by name.
#[test]
fn an_interval_of_one_solves_every_frame() {
    use tutti_dsp_interpolation::Lerp;
    const STEPS: usize = 100;
    let (from, to) = (design(&[400.0, 4_000.0]), design(&[900.0, 2_000.0]));
    let x = noise(300, 31);
    let mut r =
        Crossover::<f64>::new(ChannelCount::MONO, from, Samples::new(1), Samples::new(1)).unwrap();
    let mut want = vec![Vec::new(); 3];
    for (frame, v) in x.iter().enumerate() {
        let at = if frame < STEPS - 1 {
            from.lerp(&to, frame as u32 + 1, STEPS as u32)
        } else {
            to
        };
        r.retarget(at).unwrap();
        r.jump_to_target();
        for (band, got) in want.iter_mut().zip(run(&mut r, &[*v], 1)) {
            band.extend(got);
        }
    }
    for cut in [300, 33, 1] {
        let mut c = Crossover::<f64>::new(
            ChannelCount::MONO,
            from,
            Samples::new(STEPS),
            Samples::new(1),
        )
        .unwrap();
        c.retarget(to).unwrap();
        assert_eq!(run(&mut c, &x, cut), want, "cut {cut}");
    }
    for bad in [0, MAX_INTERVAL + 1] {
        let refused =
            Crossover::<f64>::new(ChannelCount::MONO, from, Samples::new(8), Samples::new(bad));
        assert_eq!(
            refused.err(),
            Some(CrossoverError::Interval {
                interval: Samples::new(bad)
            })
        );
    }
    assert!(
        Crossover::<f64>::new(
            ChannelCount::MONO,
            from,
            Samples::new(8),
            Samples::new(MAX_INTERVAL)
        )
        .is_ok()
    );
}

/// Splits `new` takes that lie in the clamped band, with room for the splits above, come out as they
/// went in, bit for bit, at every rate; a lone split outside the band is the one at its nearest edge.
#[test]
fn clamped_splits_inside_the_band_are_the_designs_new_makes() {
    for rate in RATES {
        let band = tutti_dsp_section::cutoff_range(rate);
        for frequencies in SPLITS {
            if frequencies[frequencies.len() - 1] > 0.45 * rate.get() {
                continue;
            }
            let hz = hertz(frequencies);
            assert_eq!(
                CrossoverDesign::clamped(hz[0], &hz[1..], rate),
                CrossoverDesign::new(&hz, rate).unwrap()
            );
        }
        for (asked, edge) in [
            (Hz::new(1e12), *band.end()),
            (Hz::new(f64::INFINITY), *band.end()),
            (Hz::new(-4.0), *band.start()),
            (Hz::new(f64::NAN), *band.start()),
        ] {
            assert_eq!(
                CrossoverDesign::clamped(asked, &[], rate),
                CrossoverDesign::new(&[edge], rate).unwrap()
            );
        }
    }
}

/// Whatever splits are asked for (out of order, equal, not finite, past Nyquist, too many), a clamped
/// design has the bands of its splits (at most six), splits strictly increasing and inside the band,
/// every band a stable cascade, and a crossover takes it; at a rate of 3 Hz, where the band is
/// one point, it is still finite.
#[test]
fn a_clamped_crossover_design_is_always_a_valid_one() {
    let wild: [&[f64]; 7] = [
        &[1e9, 1e9, 1e9, 1e9, 1e9],
        &[-5.0, 0.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY],
        &[9_000.0, 300.0, 40.0],
        &[500.0, 500.0, 500.0],
        &[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        &[1e12],
        &[f64::NAN],
    ];
    for rate in [3.0, 4_000.0, 48_000.0, 192_000.0, 768_000.0] {
        let rate = SampleRate::new(rate).unwrap();
        let band = tutti_dsp_section::cutoff_range(rate);
        for asked in wild {
            let hz = hertz(asked);
            let d = CrossoverDesign::clamped(hz[0], &hz[1..], rate);
            assert_eq!(d.bands(), (hz.len() + 1).min(CrossoverDesign::MAX_BANDS));
            let splits = d.bands() - 1;
            let at: Vec<Hz> = (0..splits).map(|i| d.frequency(i).unwrap()).collect();
            assert!(at.iter().all(|f| f.get().is_finite()));
            if rate.get() > 10.0 {
                assert!(at.windows(2).all(|w| w[0] < w[1]), "{asked:?} {at:?}");
                // `frequency` is `atan` of the gain, a rounding from the band's edges.
                assert!(at[0].get() >= band.start().get() * (1.0 - 1e-12));
                assert!(at[splits - 1].get() <= band.end().get() * (1.0 + 1e-12));
                assert!(
                    d.spectral_radius().is_some_and(|r| r < 1.0),
                    "{asked:?} {rate:?}"
                );
                for i in 0..d.bands() {
                    assert!(d.band(i).is_some());
                }
            }
            assert!(
                Crossover::<f32>::new(ChannelCount::STEREO, d, Samples::new(8), Samples::new(16))
                    .is_ok()
            );
        }
    }
}

/// The frames of silence, in steps of 256, a crossover needs to be at rest, or `None` past `limit`.
fn frames_to_rest(crossover: &mut Crossover<f64>, limit: usize) -> Option<usize> {
    let silence = vec![0.0; 256 * crossover.width().count()];
    (0..=limit / 256).find_map(|n| {
        if crossover.is_at_rest() {
            return Some(n * 256);
        }
        run(crossover, &silence, usize::MAX);
        None
    })
}

/// A crossover is at rest once its splits are still and every state is 0: a fresh one is, one that has
/// seen sound is not, and under the renderer's flush-to-zero it comes to rest in both floats. A
/// retarget in progress is not at rest. After it, a stretch of silence leaves every band at exactly 0.
#[test]
fn at_rest_is_the_end_of_the_ring_and_a_still_split() {
    for splits in SPLITS {
        let mut crossover = Crossover::<f64>::new(
            ChannelCount::STEREO,
            design(splits),
            Samples::new(32),
            Samples::new(INTERVAL),
        )
        .unwrap();
        assert!(crossover.is_at_rest(), "{splits:?}");
        let sound: Vec<f64> = noise(960, 3).iter().map(|x| 0.5 * x).collect();
        let stereo: Vec<f64> = sound.iter().chain(&sound).copied().collect();
        run(&mut crossover, &stereo, usize::MAX);
        assert!(!crossover.is_at_rest(), "{splits:?}");
        let rest = flush_denormals::with_no_denormals(|| frames_to_rest(&mut crossover, 3_000_000));
        assert!(rest.is_some(), "{splits:?}: not at rest in 3000000 frames");
        let after = flush_denormals::with_no_denormals(|| {
            run(&mut crossover, &vec![0.0; 2_000], usize::MAX)
        });
        assert!(after.iter().flatten().all(|y| *y == 0.0), "{splits:?}");
        // A split that moves is not at rest, even with silent states.
        let mut moving = Crossover::<f64>::new(
            ChannelCount::MONO,
            design(splits),
            Samples::new(32),
            Samples::new(INTERVAL),
        )
        .unwrap();
        let mut other = splits.to_vec();
        other[0] *= 1.5;
        moving.retarget(design(&other)).unwrap();
        assert!(!moving.is_at_rest(), "{splits:?}");
        moving.jump_to_target();
        assert!(moving.is_at_rest(), "{splits:?}");
    }
}

/// The same in `f32`.
#[test]
fn at_rest_comes_in_f32_too() {
    let mut crossover = Crossover::<f32>::new(
        ChannelCount::MONO,
        design(&[1_000.0]),
        Samples::new(32),
        Samples::new(INTERVAL),
    )
    .unwrap();
    let sound: Vec<f32> = noise(960, 3).iter().map(|&x| 0.5 * x as f32).collect();
    let mut out = vec![0.0f32; sound.len() * 2];
    let mut block = Block::new(
        Planes::new(&sound, ChannelCount::MONO).unwrap(),
        PlanesMut::new(&mut out, crossover.outputs()).unwrap(),
    )
    .unwrap();
    still(&mut crossover, &mut block).unwrap();
    assert!(!crossover.is_at_rest());
    let silence = vec![0.0f32; 256];
    let mut out = vec![0.0f32; 512];
    let rest = flush_denormals::with_no_denormals(|| {
        (0..12_000).find(|_| {
            if crossover.is_at_rest() {
                return true;
            }
            let mut block = Block::new(
                Planes::new(&silence, ChannelCount::MONO).unwrap(),
                PlanesMut::new(&mut out, crossover.outputs()).unwrap(),
            )
            .unwrap();
            still(&mut crossover, &mut block).unwrap();
            false
        })
    });
    assert!(rest.is_some());
}

/// The design's tail is the longest of its bands' tails, each read as the band's own cascade gives
/// it, over the splits, the rates and the floors: every band is read, not the top one alone.
#[test]
fn the_tail_is_the_longest_of_the_bands_tails() {
    let floors = [Db::new(-60.0), Db::new(-120.0), Db::new(-30.0)];
    for rate in RATES {
        for splits in SPLITS {
            for scale in [0.2, 0.5, 1.0, 1.7] {
                let nyquist = rate.get() / 2.0;
                let frequencies: Vec<Hz> = splits
                    .iter()
                    .map(|&f| Hz::new((f * scale).min(nyquist * 0.9)))
                    .collect();
                let Ok(d) = CrossoverDesign::new(&frequencies, rate) else {
                    continue;
                };
                for floor in floors {
                    let longest = (0..d.bands)
                        .filter_map(|band| d.band(band))
                        .fold(Tail::None, |tail, band| tail.max(band.tail(floor)));
                    assert_eq!(
                        d.tail(floor),
                        longest,
                        "{frequencies:?} at {rate:?}, {floor:?}"
                    );
                }
            }
        }
    }
}

/// While the splits move the tail is not known, at any floor; the frame that ends the ramp gives a
/// figure, the target's from silence. The kept answer is the design's own, for each floor in turn, and a new
/// target drops it.
#[test]
fn a_moving_split_has_no_tail_until_it_arrives() {
    let floors = [Db::new(-60.0), Db::new(-120.0)];
    let designs = [design(&[4_000.0, 9_000.0]), design(&[200.0, 2_000.0])];
    let mut crossover = Crossover::<f64>::new(
        ChannelCount::MONO,
        designs[0],
        Samples::new(32),
        Samples::new(16),
    )
    .unwrap();
    for to in [designs[1], designs[0], designs[1]] {
        for floor in floors.iter().chain(&floors) {
            let before = crossover.target().tail(*floor);
            assert_eq!(crossover.tail(*floor), before);
            assert_eq!(crossover.tail(*floor), before, "asked again");
        }
        crossover.retarget(to).unwrap();
        for floor in floors {
            assert_eq!(crossover.tail(floor), Tail::Unknown);
        }
        run(&mut crossover, &noise(31, 4), usize::MAX);
        assert_eq!(crossover.tail(TAIL_FLOOR), Tail::Unknown, "one frame short");
        run(&mut crossover, &noise(1, 4), usize::MAX);
        // What the splits left in the states can only lengthen the figure, until silence.
        for floor in floors {
            let arrived = crossover.tail(floor).samples().expect("a finite tail");
            assert!(arrived >= to.tail(floor).samples().expect("a finite tail"));
        }
        crossover.reset();
        for floor in floors {
            assert_eq!(crossover.tail(floor), to.tail(floor));
        }
        // The same design sent again is not a move.
        crossover.retarget(to).unwrap();
        assert_eq!(crossover.tail(TAIL_FLOOR), to.tail(TAIL_FLOOR));
    }
}

/// A design sent again while the splits still move to it changes nothing: at every block size the
/// render is the one of a single retarget, bit for bit.
#[test]
fn a_design_sent_every_block_renders_as_sent_once() {
    let (from, to) = (design(&[300.0, 3_000.0]), design(&[1_200.0, 6_000.0]));
    let input = noise(1_200, 11);
    for block in [1, 17, 64, 512] {
        let render_with = |again: bool| {
            let mut crossover = Crossover::<f64>::new(
                ChannelCount::MONO,
                from,
                Samples::new(1_000),
                Samples::new(16),
            )
            .unwrap();
            crossover.retarget(to).unwrap();
            let mut bands: Vec<Vec<f64>> = vec![Vec::new(); 3];
            for part in input.chunks(block) {
                if again {
                    crossover.retarget(to).unwrap();
                }
                for (band, y) in bands.iter_mut().zip(run(&mut crossover, part, usize::MAX)) {
                    band.extend(y);
                }
            }
            bands
        };
        assert!(render_with(true) == render_with(false), "blocks of {block}");
    }
}

/// Runs a mono crossover over `input` in calls of `cut` frames, split `j` offset in octaves by
/// `offsets[j]` (a split past the slice is offset by zeros).
fn drive(
    crossover: &mut Crossover<f64>,
    input: &[f64],
    offsets: &[&[f64]],
    cut: usize,
) -> Vec<Vec<f64>> {
    let bands = crossover.target().bands();
    let zeros = vec![0.0; input.len()];
    let mut out = vec![Vec::new(); bands];
    for start in (0..input.len()).step_by(cut) {
        let end = (start + cut).min(input.len());
        let splits = core::array::from_fn(|j| Modulation {
            law: Offset::Octaves,
            frames: &offsets.get(j).copied().unwrap_or(&zeros)[start..end],
        });
        let mut y = vec![0.0; bands * (end - start)];
        let mut block = Block::new(
            Planes::mono(&input[start..end]),
            PlanesMut::new(&mut y, crossover.outputs()).unwrap(),
        )
        .unwrap();
        crossover
            .process(CrossoverSignals { splits }, &mut block)
            .unwrap();
        for (band, got) in out.iter_mut().enumerate() {
            got.extend_from_slice(&y[band * (end - start)..(band + 1) * (end - start)]);
        }
    }
    out
}

fn mono(splits: &[f64], steps: usize) -> Crossover<f64> {
    Crossover::new(
        ChannelCount::MONO,
        design(splits),
        Samples::new(steps),
        Samples::new(INTERVAL),
    )
    .unwrap()
}

/// The bands of noise when frame `f` runs at the design `at(f)`, states carried: a crossover
/// jumped to each frame's design.
fn at_each_frame(
    first: CrossoverDesign,
    input: &[f64],
    at: impl Fn(usize) -> CrossoverDesign,
) -> Vec<Vec<f64>> {
    let mut r = Crossover::<f64>::new(
        ChannelCount::MONO,
        first,
        Samples::new(1),
        Samples::new(INTERVAL),
    )
    .unwrap();
    let mut out = vec![Vec::new(); first.bands()];
    for (frame, &x) in input.iter().enumerate() {
        r.retarget(at(frame)).unwrap();
        r.jump_to_target();
        for (band, got) in out.iter_mut().zip(run(&mut r, &[x], 1)) {
            band.extend(got);
        }
    }
    out
}

#[track_caller]
fn close(got: &[Vec<f64>], want: &[Vec<f64>]) {
    assert_eq!(got.len(), want.len());
    for (band, (g, w)) in got.iter().zip(want).enumerate() {
        assert_eq!(g.len(), w.len());
        for (i, (g, w)) in g.iter().zip(w).enumerate() {
            assert!(
                (g - w).abs() < 1e-9,
                "band {band} frame {i}: {g} against {w}"
            );
        }
    }
}

/// The design of `from`'s splits each moved by its octaves.
fn octaves_up(from: CrossoverDesign, octaves: &[f64]) -> CrossoverDesign {
    let moved: Vec<Hz> = (0..from.bands() - 1)
        .map(|j| Hz::new(from.frequency(j).unwrap().get() * 2f64.powf(octaves[j])))
        .collect();
    CrossoverDesign::clamped(moved[0], &moved[1..], from.sample_rate())
}

/// Offsets that move nothing give the bits of the crossover without offsets, in the loop that reads
/// the signals too: signals that are non-zero only between the frames that are read, or not finite,
/// through a ramp and at any cut.
#[test]
fn offsets_that_move_nothing_change_no_bit() {
    let x = noise(600, 41);
    let render = |offset: &[f64], cut: usize| {
        let mut c = mono(&[400.0, 4_000.0], 300);
        c.retarget(design(&[900.0, 2_000.0])).unwrap();
        drive(&mut c, &x, &[offset, offset], cut)
    };
    let zeros = vec![0.0; 600];
    let want = render(&zeros, 600);
    let between: Vec<f64> = (0..600)
        .map(|i| if i % 8 == 0 { -0.0 } else { 2.0 })
        .collect();
    for offset in [between, vec![f64::NAN; 600], vec![f64::INFINITY; 600]] {
        for cut in [600, 17, 1] {
            assert_eq!(render(&offset, cut), want, "cut {cut}");
        }
    }
}

/// An offset is read at the frames that are a multiple of 8 and applies to the next: one that steps at
/// frame 3 changes no frame before frame 8, and from frame 8 the bands are those of the splits an
/// octave up. Frames between the read ones do not matter.
#[test]
fn an_offset_moves_the_splits_at_the_next_stride() {
    let x = noise(200, 43);
    let step: Vec<f64> = (0..200).map(|i| f64::from(u8::from(i >= 3))).collect();
    let mut c = mono(&[1_000.0], 16);
    let got = drive(&mut c, &x, &[&step], 200);
    let undriven = run(&mut mono(&[1_000.0], 16), &x, 200);
    for (g, u) in got.iter().zip(&undriven) {
        assert_eq!(g[..8], u[..8]);
        assert_ne!(g[8], u[8]);
    }
    let (low, high) = (design(&[1_000.0]), design(&[2_000.0]));
    close(
        &got,
        &at_each_frame(low, &x, |f| if f < 8 { low } else { high }),
    );
    let scrambled: Vec<f64> = (0..200)
        .map(|i| if i % 8 == 0 { step[i] } else { -3.0 })
        .collect();
    assert_eq!(
        drive(&mut mono(&[1_000.0], 16), &x, &[&scrambled], 200),
        got
    );
}

/// The band edge is where the offset puts it: with a 1 kHz split an octave up each band is half the
/// input's amplitude at 2 kHz (the -6.02 dB of a Linkwitz-Riley split) and no longer at 1 kHz.
#[test]
fn a_driven_split_is_minus_6_db_at_its_new_frequency() {
    let octave = vec![1.0; 48_000];
    let amplitude = |frequency: f64| {
        let x = sine(48_000, Hz::new(frequency), RATE);
        drive(&mut mono(&[1_000.0], 16), &x, &[&octave], 512)
            .iter()
            // The amplitude of a sine over a whole number of its cycles: sqrt 2 times the rms.
            .map(|band| (band[24_000..].iter().map(|y| y * y).sum::<f64>() / 12_000.0).sqrt())
            .collect::<Vec<_>>()
    };
    for got in amplitude(2_000.0) {
        assert!((got - 0.5).abs() < 1e-3, "{got}");
    }
    let below = amplitude(1_000.0);
    // 1 / (1 + x^4) and x^4 / (1 + x^4) at x = tan(pi 1000 / fs) / tan(pi 2000 / fs).
    let x4 = ((PI * 1_000.0 / 48_000.0).tan() / (PI * 2_000.0 / 48_000.0).tan()).powi(4);
    assert!((below[0] - 1.0 / (1.0 + x4)).abs() < 1e-3, "{below:?}");
    assert!((below[1] - x4 / (1.0 + x4)).abs() < 1e-3, "{below:?}");
}

/// Offsets that cross the splits or leave the band are ordered and spaced as
/// `CrossoverDesign::clamped` does it: the lower split comes first.
#[test]
fn driven_splits_stay_ordered_and_inside_the_band() {
    let x = noise(400, 47);
    for (splits, octaves) in [
        (&[400.0, 4_000.0][..], &[4.0, -4.0][..]),
        (&[400.0, 4_000.0], &[0.0, -6.0]),
        (&[400.0, 4_000.0], &[100.0, 100.0]),
        (&[400.0, 4_000.0], &[-100.0, -100.0]),
        (SPLITS[4], &[9.0, 7.0, 5.0, 3.0, 1.0]),
    ] {
        let signals: Vec<Vec<f64>> = octaves.iter().map(|&o| vec![o; x.len()]).collect();
        let signals: Vec<&[f64]> = signals.iter().map(Vec::as_slice).collect();
        let from = design(splits);
        let want = octaves_up(from, octaves);
        for j in 1..splits.len() {
            assert!(want.frequency(j - 1) < want.frequency(j), "{want:?}");
        }
        let mut c = mono(splits, 16);
        let got = drive(&mut c, &x, &signals, 64);
        close(&got, &at_each_frame(want, &x, |_| want));
    }
}

/// While the splits ramp, a driven stride runs the ramped splits of its first frame plus the offset,
/// and a stride whose offsets move nothing runs what the crossover runs without offsets, on the
/// ramp's own intervals. A retarget in a stride makes its design again at once.
#[test]
fn a_driven_stride_follows_the_ramp_and_a_retarget() {
    const STEPS: usize = 100;
    let (from, to) = (design(&[400.0, 4_000.0]), design(&[900.0, 2_000.0]));
    let x = noise(160, 53);
    // Driven up to frame 24, inside the ramp's second interval of 16.
    let offset: Vec<f64> = (0..160).map(|i| if i < 24 { 0.5 } else { 0.0 }).collect();
    let ramped = |frame: usize| from.lerp(&to, (frame + 1).min(STEPS) as u32, STEPS as u32);
    let want = at_each_frame(from, &x, |f| {
        if f < 24 {
            octaves_up(ramped(f / 8 * 8), &[0.5, 0.5])
        } else if f < STEPS - 1 {
            ramped(f / INTERVAL * INTERVAL)
        } else {
            to
        }
    });
    for cut in [160, 13, 1] {
        let mut c = mono(&[400.0, 4_000.0], STEPS);
        c.retarget(to).unwrap();
        close(&drive(&mut c, &x, &[&offset, &offset], cut), &want);
    }

    // A retarget with no ramp at frame 100, four frames into a stride.
    let offset = vec![0.5; 160];
    let mut c = mono(&[400.0, 4_000.0], 1);
    let head = drive(&mut c, &x[..100], &[&offset, &offset], 100);
    c.retarget(to).unwrap();
    let rest = drive(&mut c, &x[100..], &[&offset, &offset], 60);
    let got: Vec<Vec<f64>> = head
        .into_iter()
        .zip(rest)
        .map(|(mut a, b)| {
            a.extend(b);
            a
        })
        .collect();
    let want = at_each_frame(from, &x, |f| {
        octaves_up(if f < 100 { from } else { to }, &[0.5, 0.5])
    });
    close(&got, &want);
}

/// Where the stream is cut changes no bit, with offsets that move every frame and through a ramp.
#[test]
fn a_driven_crossover_renders_the_same_at_any_cut() {
    let x = noise(1_536, 59);
    let low: Vec<f64> = sine(1_536, Hz::new(73.0), RATE);
    let high: Vec<f64> = sine(1_536, Hz::new(211.0), RATE);
    let render = |cut: usize| {
        let mut c = mono(&[400.0, 4_000.0], 700);
        c.retarget(design(&[900.0, 2_000.0])).unwrap();
        drive(&mut c, &x, &[&low, &high], cut)
    };
    let whole = render(1_536);
    for cut in [1, 17, 64, 512] {
        assert_eq!(render(cut), whole, "cut {cut}");
    }
}

/// The signal of a split that is shorter than the block is refused and nothing runs; the entries
/// past the splits are not read.
#[test]
fn a_short_signal_is_refused_and_an_unread_one_is_not() {
    let (x, ones, short) = (noise(32, 61), [1.0; 32], [1.0; 31]);
    let mut c = mono(&[400.0, 4_000.0], 16);
    let signal = |frames| Modulation {
        law: Offset::Octaves,
        frames,
    };
    let mut splits: [Modulation<'_, f64>; MAX_SPLITS] = [signal(&[][..]); MAX_SPLITS];
    splits[0] = signal(&ones[..]);
    splits[1] = signal(&short[..]);
    let mut y = [7.0; 96];
    let process = |c: &mut Crossover<f64>, splits, y: &mut [f64; 96]| {
        let mut block =
            Block::new(Planes::mono(&x), PlanesMut::new(y, c.outputs()).unwrap()).unwrap();
        c.process(CrossoverSignals { splits }, &mut block)
    };
    assert_eq!(
        process(&mut c, splits, &mut y),
        Err(BlockMismatch::Frames {
            expected: Samples::new(32),
            found: Samples::new(31)
        })
    );
    assert_eq!(y, [7.0; 96]);
    assert!(c.is_at_rest() && !c.is_modulated());
    splits[1] = signal(&ones[..]);
    assert_eq!(process(&mut c, splits, &mut y), Ok(()));
    assert!(c.is_modulated());
}

/// In every stride each section of each band has one set of splits, so standing still the bands of a
/// driven design sum to an allpass: the sum's impulse response has unit magnitude at every
/// frequency, two to six bands.
#[test]
fn the_bands_of_a_driven_design_sum_to_an_allpass() {
    for splits in SPLITS {
        let mut x = vec![0.0; 1 << 15];
        x[0] = 1.0;
        let offset = vec![0.7; x.len()];
        let offsets = [&offset[..]; MAX_SPLITS];
        let bands = drive(&mut mono(splits, 16), &x, &offsets[..splits.len()], 512);
        for f in log_grid(20.0, 23_000.0, 40) {
            let mut sum = Complex64::new(0.0, 0.0);
            for n in 0..x.len() {
                let y: f64 = bands.iter().map(|band| band[n]).sum();
                sum += Complex64::from_polar(y, -2.0 * PI * f * n as f64 / RATE.get());
            }
            let magnitude = sum.norm_sqr().sqrt();
            assert!(
                (magnitude - 1.0).abs() < 1e-6,
                "{splits:?} {f}: {magnitude}"
            );
        }
    }
}

/// The tail is unknown after a call with an offset, and after the zero call that ends a stride begun
/// with one; a call of zeros past the stride, or a reset, gives the design's figure back.
#[test]
fn a_driven_crossover_has_no_tail_until_a_call_of_zeros() {
    let mut c = mono(&[400.0], 16);
    let target = c.tail(TAIL_FLOOR);
    assert_ne!(target, Tail::Unknown);
    let (ones, zeros) = ([1.0; 12], [0.0; 12]);
    let x = [0.0; 12];
    drive(&mut c, &x, &[&ones], 12);
    assert!(c.is_modulated());
    assert_eq!(c.tail(TAIL_FLOOR), Tail::Unknown);
    assert_eq!(c.tail_at(&design(&[800.0]), TAIL_FLOOR), Tail::Unknown);
    // The stride of frame 8 is still driven.
    drive(&mut c, &x, &[&zeros], 12);
    assert_eq!(c.tail(TAIL_FLOOR), Tail::Unknown);
    drive(&mut c, &x, &[&zeros], 12);
    assert_eq!(c.tail(TAIL_FLOOR), target);
    drive(&mut c, &x, &[&ones], 12);
    c.reset();
    assert_eq!(c.tail(TAIL_FLOOR), target);
}

/// `advance` leaves a crossover at rest as running that much silence with offsets of 0 does: what it
/// renders afterwards is the same, bit for bit, whether the skip ends in the stride it started in or
/// past it, and in the middle of a ramp or with a retarget just before it.
#[test]
fn advance_then_resume_equals_running_silence() {
    let x = noise(200, 67);
    let offset: Vec<f64> = sine(200, Hz::new(1_900.0), RATE);
    for (steps, retarget) in [(16, false), (300, true), (16, true)] {
        for skip in [1, 2, 3, 4, 8, 15, 16, 17, 99, 250, 300, 1_000] {
            // Three frames before the skip leave a stride in progress.
            let start = || {
                let mut c = mono(&[400.0, 4_000.0], steps);
                drive(&mut c, &x[..11], &[&offset[..11], &offset[..11]], 11);
                if retarget {
                    c.retarget(design(&[900.0, 2_000.0])).unwrap();
                }
                c.reset();
                c
            };
            let (mut ran, mut skipped) = (start(), start());
            let silence = vec![0.0; skip];
            drive(&mut ran, &silence, &[], 7);
            skipped.advance(Samples::new(skip));
            // Zeros first: a stride still in progress keeps its offsets.
            let zeros = [0.0; 3];
            for (input, offsets) in [(&x[..3], &zeros[..]), (&x[3..], &offset[3..])] {
                assert_eq!(
                    drive(&mut skipped, input, &[offsets, offsets], 200),
                    drive(&mut ran, input, &[offsets, offsets], 200),
                    "steps {steps}, retarget {retarget}, skip {skip}"
                );
            }
        }
    }
}

/// `is_ramping` is true from a retarget that moves a split until the ramp's last frame, through a
/// `reset`, which keeps the ramp, and false at once after a jump to the target. A ringing crossover
/// with still splits is not ramping.
#[test]
fn is_ramping_while_the_splits_are_on_their_way() {
    let (from, to) = (design(&[1_000.0]), design(&[2_000.0]));
    let steps = 64;
    let mut c = Crossover::<f64>::new(
        ChannelCount::MONO,
        from,
        Samples::new(steps),
        Samples::new(INTERVAL),
    )
    .unwrap();
    assert!(!c.is_ramping());
    run(&mut c, &noise(100, 5), 100);
    assert!(!c.is_at_rest() && !c.is_ramping(), "ringing alone");

    c.retarget(to).unwrap();
    assert!(c.is_ramping());
    run(&mut c, &vec![0.0; steps - 1], steps);
    assert!(c.is_ramping(), "a frame short");
    c.reset();
    assert!(c.is_ramping(), "a reset keeps the ramp");
    run(&mut c, &[0.0], 1);
    assert!(!c.is_ramping(), "arrived");

    c.retarget(from).unwrap();
    c.jump_to_target();
    assert!(!c.is_ramping(), "jumped");
}

/// The figure from the states covers what they give with no input through the whole tree, and is no
/// more than 3 times it.
#[test]
fn the_figure_from_the_states_covers_what_they_ring() {
    let design = |f: &[f64]| {
        let f: Vec<Hz> = f.iter().map(|&f| Hz::new(f)).collect();
        CrossoverDesign::new(&f, SampleRate::HZ_48000).unwrap()
    };
    for (from, to) in [
        (vec![100.0], vec![5_000.0]),
        (vec![200.0, 2_000.0], vec![2_000.0, 8_000.0]),
        (vec![60.0, 600.0, 6_000.0], vec![100.0, 1_000.0, 10_000.0]),
    ] {
        let mut crossover = Crossover::<f64>::new(
            ChannelCount::MONO,
            design(&from),
            Samples::new(16),
            Samples::new(16),
        )
        .unwrap();
        let bands = design(&from).bands();
        let mut state = ChannelState::<f64>::default();
        let splits = Crossover::<f64>::sections(&design(&from), bands - 1);
        for n in 0..20_000 {
            let x = if n % 400 < 200 { 1.0 } else { -1.0 };
            state.tick(&splits[..bands - 1], x);
        }
        crossover.states[0] = state;
        for level in [1e-3, 1e-6] {
            let stated = crossover
                .state_tail(&design(&to), level)
                .samples()
                .expect("a finite tail")
                .get();
            let sections = Crossover::<f64>::sections(&design(&to), bands - 1);
            let mut left = state;
            let rung = (0..100_000).fold(0, |rung, n| {
                let out = left.tick(&sections[..bands - 1], 0.0);
                if out.iter().any(|y| y.abs() > level) {
                    n + 1
                } else {
                    rung
                }
            });
            assert!(rung <= stated, "{from:?} {level}: {rung} against {stated}");
            assert!(stated <= 3 * rung, "{from:?} {level}: {stated} for {rung}");
        }
    }
}
