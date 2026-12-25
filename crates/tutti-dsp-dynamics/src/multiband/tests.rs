use core::f64::consts::{PI, TAU};

use tutti_dsp_fixtures::{assert_tail_covers, noise, tail_stimuli};
use tutti_dsp_lti::{Lti, TAIL_FLOOR};
use tutti_dsp_recursive_design::{Crossover, CrossoverSignals, MAX_SPLITS};
use tutti_units::{Ballistics, CompressionRatio, Hz, SampleRate, Seconds};

use super::*;
use crate::Follower;
use crate::KeyFilter;
use crate::testing::{
    CUTS, Rested, amplitude, assert_resumes_as_rested, decibels, followed, linear, octaves, render,
};

const RATE: SampleRate = SampleRate::HZ_48000;
const RAMP: Samples = Samples::new(240);

/// Runs a block of a multiband with each band's threshold offset by `offsets` over the block's
/// frames (a band without one, and every other control, is not driven).
fn driven<F: Float>(
    multiband: &mut Multiband<F>,
    offsets: &[Option<&[F]>],
    block: &mut Block<'_, F>,
) -> Result<(), BlockMismatch> {
    let zeros = vec![F::ZERO; block.frames().get()];
    let zeros = linear(&zeros);
    let still = DynamicsSignals {
        threshold: zeros,
        makeup: zeros,
        attack: zeros,
        release: zeros,
    };
    let mut bands = [still; CrossoverDesign::MAX_BANDS];
    for (band, offset) in bands.iter_mut().zip(offsets) {
        if let Some(offset) = offset {
            band.threshold = linear(offset);
        }
    }
    let splits = [zeros; MAX_SPLITS];
    multiband.process(MultibandSignals { splits, bands }, block)
}

/// Runs a block with nothing driving a control.
fn still<F: Float>(
    multiband: &mut Multiband<F>,
    block: &mut Block<'_, F>,
) -> Result<(), BlockMismatch> {
    driven(multiband, &[], block)
}

fn design(splits: &[f64]) -> CrossoverDesign {
    let splits: Vec<Hz> = splits.iter().map(|&f| Hz::new(f)).collect();
    CrossoverDesign::new(&splits, RATE).unwrap()
}

fn multiband<F: Float>(width: ChannelCount, splits: &[f64]) -> Multiband<F> {
    let d = design(splits);
    let mut m = Multiband::new(width, d, RAMP, Samples::new(16)).unwrap();
    m.retarget(&MultibandControls::new(d)).unwrap();
    m.jump_to_target();
    m
}

/// The complex gain of a system at `f`, from a second of a unit sine through it: the correlation of
/// the last half second (a whole number of cycles for an even `f`) with the output against the input.
fn gain_at(m: &mut Multiband<f64>, f: f64) -> (f64, f64) {
    let input: Vec<f64> = (0..48_000)
        .map(|n| (TAU * f * n as f64 / 48_000.0).sin())
        .collect();
    let out = render(ChannelCount::MONO, &input, usize::MAX, |_, b| {
        still(m, b).unwrap()
    });
    let probe = |x: &[f64]| {
        let (mut re, mut im) = (0.0, 0.0);
        for (n, &v) in x.iter().enumerate().skip(24_000) {
            let w = TAU * f * n as f64 / 48_000.0;
            re += v * w.cos();
            im -= v * w.sin();
        }
        (re, im)
    };
    let ((yr, yi), (xr, xi)) = (probe(&out), probe(&input));
    let d = xr * xr + xi * xi;
    ((yr * xr + yi * xi) / d, (yi * xr - yr * xi) / d)
}

/// "The multiband sum is the allpass sum at unity gain": with every compressor doing nothing the
/// bands sum to a gain of 1 at every frequency, for two, three and six bands, and for two bands the
/// phase is the all-pass `(1 - W^2 - j sqrt 2 W) / (1 - W^2 + j sqrt 2 W)` of the sum of the
/// Linkwitz-Riley low-pass `1 / (s^2 + sqrt 2 s + 1)^2` and its high-pass, `W` the frequency over
/// the split's, each prewarped.
#[test]
fn the_bands_sum_to_an_allpass_at_unity_gain() {
    for splits in [
        &[1_000.0][..],
        &[200.0, 2_000.0],
        &[100.0, 400.0, 1_600.0, 6_400.0, 12_800.0],
    ] {
        for f in [
            50.0, 100.0, 200.0, 998.0, 1_000.0, 3_000.0, 9_000.0, 16_000.0,
        ] {
            let mut m = multiband::<f64>(ChannelCount::MONO, splits);
            let (re, im) = gain_at(&mut m, f);
            let magnitude = re.hypot(im);
            assert!(
                (magnitude - 1.0).abs() < 1e-5,
                "{splits:?} {f} Hz: {magnitude}"
            );
        }
    }
    let mut m = multiband::<f64>(ChannelCount::MONO, &[1_000.0]);
    for f in [100.0, 500.0, 1_000.0, 2_000.0, 8_000.0] {
        let (re, im) = gain_at(&mut m, f);
        m.reset();
        let w = (PI * f / 48_000.0).tan() / (PI * 1_000.0 / 48_000.0).tan();
        let want = -2.0 * (2f64.sqrt() * w).atan2(1.0 - w * w);
        let got = im.atan2(re);
        let diff = (got - want + PI).rem_euclid(TAU) - PI;
        assert!(diff.abs() < 1e-4, "{f} Hz: phase {got} against {want}");
    }
}

fn band(threshold: f64, ratio: f64) -> BandControls {
    BandControls {
        compressor: DynamicsControls {
            times: Ballistics::new(Seconds::ZERO, Seconds::new(f64::MAX)).unwrap(),
            ..DynamicsControls::new(
                CompressorCurve::new(
                    Db::new(threshold),
                    Some(CompressionRatio::new(ratio).unwrap()),
                    Db::new(0.0),
                )
                .unwrap(),
            )
        },
        ..BandControls::default()
    }
}

/// A band's compressor acts on its own band: a loud tone at 100 Hz, in the low band of a split at 1
/// kHz, is turned down by the curve at the level the low band holds it at (`1 / (1 + W^4)`, the LR4
/// low-pass), where the same tone through a compressor in the high band only is not touched.
#[test]
fn a_band_compresses_its_own_band() {
    let d = design(&[1_000.0]);
    let mut controls = MultibandControls::new(d);
    controls.bands[0] = band(-20.0, 4.0);
    let mut m = Multiband::<f64>::new(ChannelCount::MONO, d, RAMP, Samples::new(16)).unwrap();
    m.retarget(&controls).unwrap();
    m.jump_to_target();
    let a = amplitude(-6.0);
    let input: Vec<f64> = (0..48_000)
        .map(|n| a * (TAU * 100.0 * n as f64 / 48_000.0).sin())
        .collect();
    let out = render(ChannelCount::MONO, &input, usize::MAX, |_, b| {
        still(&mut m, b).unwrap()
    });
    // The reduction is read off the peak: an instant attack with a release that holds.
    let gain = out[24_000..].iter().fold(0.0f64, |p, &y| p.max(y.abs())) / a;
    let w = (PI * 100.0 / 48_000.0).tan() / (PI * 1_000.0 / 48_000.0).tan();
    let band_level = 20.0 * (a / (1.0 + w.powi(4))).log10();
    let reduction = 0.75 * (band_level + 20.0);
    assert!(
        (decibels(gain) + reduction).abs() < 0.1,
        "{} dB against {}",
        decibels(gain),
        -reduction
    );
    let reading = m.take_deepest();
    assert!((reading.band(0).unwrap().get() - reduction).abs() < 0.1);
    assert!(
        reading.band(1).unwrap().get() < 0.01,
        "the high band saw nothing"
    );
    assert_eq!(reading.band(2), None);
    assert_eq!(reading.iter().len(), 2);
    // `for` takes the reduction of each band, lowest first, and from either end.
    let from_the_top: Vec<Db> = reading.iter().rev().collect();
    let mut from_the_bottom = Vec::new();
    for reduction in &reading {
        from_the_bottom.push(reduction);
    }
    assert_eq!(
        from_the_bottom,
        [reading.band(0).unwrap(), reading.band(1).unwrap()]
    );
    assert_eq!(from_the_top, [from_the_bottom[1], from_the_bottom[0]]);

    // A tone in the high band is not reduced by the low band's compressor.
    let mut high = Multiband::<f64>::new(ChannelCount::MONO, d, RAMP, Samples::new(16)).unwrap();
    high.retarget(&controls).unwrap();
    high.jump_to_target();
    let (re, im) = gain_at(&mut high, 8_000.0);
    assert!((re.hypot(im) - 1.0).abs() < 1e-3, "{}", re.hypot(im));
}

/// A band reads its own threshold signal. Two tones, 100 Hz in the low band and 7901 Hz in the high
/// band of a split at 1 kHz, both at -6 dBFS and faded in over 0.25 s (so a filter's start-up
/// overshoot does not reach a detector that holds its deepest reading), through compressors set at 0 dB (nothing to reduce)
/// and 4:1: a threshold signal of -20 dB on band 0 alone reduces band 0 by the curve at the level the
/// LR4 low-pass leaves the tone, `0.75 (level + 20)` (for a hard knee, `(1 - 1/4)` of the dB over
/// the threshold), and band 1 not at all.
#[test]
fn a_band_reads_its_own_threshold_signal() {
    let d = design(&[1_000.0]);
    let mut controls = MultibandControls::new(d);
    controls.bands[0] = band(0.0, 4.0);
    controls.bands[1] = band(0.0, 4.0);
    let a = amplitude(-6.0);
    let input: Vec<f64> = (0..48_000)
        .map(|n| {
            let t = n as f64 / 48_000.0;
            let fade = (t / 0.25).min(1.0);
            fade * a * ((TAU * 100.0 * t).sin() + (TAU * 7_901.0 * t).sin())
        })
        .collect();
    let reading = |signals: [Option<f64>; 2]| {
        let mut m = Multiband::<f64>::new(ChannelCount::MONO, d, RAMP, Samples::new(16)).unwrap();
        m.retarget(&controls).unwrap();
        m.jump_to_target();
        let offsets = signals.map(|s| s.map(|db| vec![db; input.len()]));
        render(ChannelCount::MONO, &input, usize::MAX, |range, b| {
            let offsets = offsets
                .each_ref()
                .map(|d| d.as_ref().map(|d| &d[range.clone()]));
            driven(&mut m, &offsets, b).unwrap()
        });
        m.take_deepest()
    };
    let w = (PI * 100.0 / 48_000.0).tan() / (PI * 1_000.0 / 48_000.0).tan();
    let low_level = 20.0 * (a / (1.0 + w.powi(4))).log10();
    let want = 0.75 * (low_level + 20.0);

    let low = reading([Some(-20.0), None]);
    assert!((low.band(0).unwrap().get() - want).abs() < 0.1, "{low:?}");
    assert!(low.band(1).unwrap().get() < 0.01, "{low:?}");
    // The same signal on band 1 reduces band 1 by the curve at the level the LR4 high-pass
    // `W^4 / (1 + W^4)` leaves the high tone.
    let high = reading([None, Some(-20.0)]);
    let w = (PI * 7_901.0 / 48_000.0).tan() / (PI * 1_000.0 / 48_000.0).tan();
    let high_level = 20.0 * (a * w.powi(4) / (1.0 + w.powi(4))).log10();
    let want_high = 0.75 * (high_level + 20.0);
    assert!(
        (high.band(1).unwrap().get() - want_high).abs() < 0.1,
        "{high:?}"
    );
    assert!(high.band(0).unwrap().get() < 0.01, "{high:?}");
    // No signal is the set threshold: 0 dB, and the tones are under it.
    let none = reading([None, None]);
    assert!(none.iter().all(|r| r.get() < 0.01), "{none:?}");
}

/// A threshold offset is read frame by frame, whatever the cut of the stream into blocks: an offset
/// that alternates between +10 dB and -20 dB every 37 frames renders the same bits at every cut, a
/// frame that is not finite is an offset of 0, and a band the multiband does not have is not read.
#[test]
fn a_threshold_offset_renders_the_same_at_any_cut() {
    let d = design(&[200.0, 2_000.0]);
    let mut controls = MultibandControls::new(d);
    for b in &mut controls.bands {
        *b = band(-10.0, 3.0);
        b.compressor.times = Ballistics::new(Seconds::new(0.001), Seconds::new(0.05)).unwrap();
    }
    let input = noise(5_000, 11);
    let alternating: Vec<f64> = (0..input.len())
        .map(|n| if (n / 37) % 2 == 0 { 10.0 } else { -20.0 })
        .collect();
    let run = |signal: &[f64], cut: usize| {
        let mut m = Multiband::<f64>::new(ChannelCount::MONO, d, RAMP, Samples::new(16)).unwrap();
        m.retarget(&controls).unwrap();
        m.jump_to_target();
        render(ChannelCount::MONO, &input, cut, |range, b| {
            let offsets = [None, Some(&signal[range]), None, None, None, Some(&[][..])];
            driven(&mut m, &offsets, b).unwrap()
        })
    };
    let whole = run(&alternating, usize::MAX);
    for cut in CUTS {
        assert_eq!(run(&alternating, cut), whole, "cut {cut}");
    }
    // The signal changes the sound: band 1 is reduced where it is -30 dB.
    let set = run(&vec![0.0; input.len()], usize::MAX);
    assert_ne!(set, whole);
    assert_eq!(run(&vec![f64::NAN; input.len()], 64), set);
}

/// A bypassed band is the band as the crossover gives it, whatever its compressor does; a soloed
/// band is heard alone: the sum without it is the allpass less its share.
#[test]
fn bypass_returns_the_band_and_solo_hears_it_alone() {
    let d = design(&[1_000.0]);
    let bypassed = {
        let mut controls = MultibandControls::new(d);
        controls.bands[0] = BandControls {
            bypass: true,
            ..band(-60.0, 20.0)
        };
        let mut m = Multiband::<f64>::new(ChannelCount::MONO, d, RAMP, Samples::new(16)).unwrap();
        m.retarget(&controls).unwrap();
        m.jump_to_target();
        gain_at(&mut m, 100.0)
    };
    assert!((bypassed.0.hypot(bypassed.1) - 1.0).abs() < 1e-5);

    let mut controls = MultibandControls::new(d);
    controls.bands[1].solo = true;
    let mut m = Multiband::<f64>::new(ChannelCount::MONO, d, RAMP, Samples::new(16)).unwrap();
    m.retarget(&controls).unwrap();
    m.jump_to_target();
    let w = |f: f64| (PI * f / 48_000.0).tan() / (PI * 1_000.0 / 48_000.0).tan();
    for f in [100.0, 1_000.0, 8_000.0] {
        let (re, im) = gain_at(&mut m, f);
        m.reset();
        // The LR4 high-pass `W^4 / (1 + W^4)`... in magnitude `W^4 / (1 + W^4)`.
        let want = w(f).powi(4) / (1.0 + w(f).powi(4));
        assert!(
            (re.hypot(im) - want).abs() < 1e-5,
            "{f} Hz: {} against {want}",
            re.hypot(im)
        );
    }
}

/// Any cut of the stream into blocks renders the same bits, with the splits moving, a band
/// compressed and another soloed after.
#[test]
fn the_output_does_not_depend_on_how_the_stream_is_cut() {
    let input: Vec<f32> = noise(2 * 1_000, 12)
        .iter()
        .map(|&x| 0.6 * x as f32)
        .collect();
    let fresh_multiband = || {
        let d = design(&[300.0, 3_000.0]);
        let mut m = Multiband::<f32>::new(ChannelCount::STEREO, d, RAMP, Samples::new(16)).unwrap();
        let mut c = MultibandControls::new(d);
        c.bands[1] = BandControls {
            compressor: DynamicsControls {
                makeup: Db::new(3.0),
                times: Ballistics::new(Seconds::new(0.002), Seconds::new(0.05)).unwrap(),
                ..DynamicsControls::new(
                    CompressorCurve::new(
                        Db::new(-30.0),
                        Some(CompressionRatio::new(6.0).unwrap()),
                        Db::new(0.0),
                    )
                    .unwrap(),
                )
            },
            ..BandControls::default()
        };
        m.retarget(&c).unwrap();
        m.jump_to_target();
        let mut moved = MultibandControls::new(design(&[500.0, 4_000.0]));
        moved.bands = c.bands;
        moved.bands[2].solo = true;
        m.retarget(&moved).unwrap();
        m
    };
    let whole = {
        let mut m = fresh_multiband();
        render(ChannelCount::STEREO, &input, usize::MAX, |_, b| {
            still(&mut m, b).unwrap()
        })
    };
    assert!(whole != input);
    for cut in CUTS {
        let mut m = fresh_multiband();
        let got = render(ChannelCount::STEREO, &input, cut, |_, b| {
            still(&mut m, b).unwrap()
        });
        assert_eq!(got, whole, "cut {cut}");
    }
}

/// The tail covers the ring-out of the sum, for an impulse, a noise burst and a step, at three floors.
#[test]
fn the_tail_covers_the_ring_out() {
    for floor in [TAIL_FLOOR, Db::new(-60.0), Db::new(-120.0)] {
        for (name, input) in tail_stimuli(300) {
            let mut m = multiband::<f32>(ChannelCount::MONO, &[100.0, 1_000.0]);
            let Tail::Finite(tail) = m.tail(floor) else {
                panic!("a finite tail");
            };
            let mut padded = input.clone();
            padded.resize(input.len() + tail.get() + 4_000, 0.0);
            let out = render(ChannelCount::MONO, &padded, usize::MAX, |_, b| {
                still(&mut m, b).unwrap()
            });
            assert_tail_covers(name, &input, tail.get(), floor, &[&out]);
        }
    }
}

/// A NaN or an infinity does not latch: the crossover resets its channel after the block and the
/// output after it is finite.
#[test]
fn a_non_finite_sample_does_not_latch() {
    let mut m = multiband::<f32>(ChannelCount::MONO, &[500.0, 5_000.0]);
    let mut input: Vec<f32> = noise(30_000, 1).iter().map(|&x| 0.5 * x as f32).collect();
    input[100] = f32::NAN;
    input[200] = f32::INFINITY;
    let mut out = render(ChannelCount::MONO, &input, 1_000, |_, b| {
        still(&mut m, b).unwrap()
    });
    let tail = out.split_off(10_000);
    assert!(tail.iter().all(|y| y.is_finite()));

    // The block after a block that contained one reads as a fresh multiband does, bit for bit.
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let run = |m: &mut Multiband<f32>, input: &[f32]| {
            render(ChannelCount::MONO, input, usize::MAX, |_, b| {
                still(m, b).unwrap()
            })
        };
        let mut hit = multiband::<f32>(ChannelCount::MONO, &[500.0, 5_000.0]);
        let mut zeros = vec![0.0f32; 64];
        zeros[5] = bad;
        run(&mut hit, &zeros);
        let next: Vec<f32> = noise(64, 9).iter().map(|&x| 0.5 * x as f32).collect();
        let after = run(&mut hit, &next);
        let mut fresh = multiband::<f32>(ChannelCount::MONO, &[500.0, 5_000.0]);
        assert_eq!(after, run(&mut fresh, &next), "{bad}");
        assert!(after.iter().any(|&y| y != 0.0));
    }
}

/// Controls that cannot run are refused by name, the band named, and change nothing (a curve that
/// cannot be built never reaches the band: `CompressorCurve::new` refuses it); splits of
/// another band count are a rebuild; another width is refused.
#[test]
fn what_cannot_run_is_refused() {
    let d = design(&[1_000.0]);
    let mut m = Multiband::<f32>::new(ChannelCount::STEREO, d, RAMP, Samples::new(16)).unwrap();
    let mut c = MultibandControls::new(d);
    c.bands[0] = band(-60.0, 8.0);
    c.bands[1].compressor.makeup = Db::new(401.0);
    assert!(matches!(
        m.retarget(&c),
        Err(MultibandError::Band {
            band: 1,
            error: ControlsError::OutOfRange {
                control: "makeup",
                ..
            }
        })
    ));
    // The band before the refused one was not taken either: the multiband still does nothing.
    let input: Vec<f32> = noise(2 * 600, 2).iter().map(|&x| 0.9 * x as f32).collect();
    let mut untouched =
        Multiband::<f32>::new(ChannelCount::STEREO, d, RAMP, Samples::new(16)).unwrap();
    let run = |m: &mut Multiband<f32>| {
        render(ChannelCount::STEREO, &input, usize::MAX, |_, b| {
            still(m, b).unwrap()
        })
    };
    assert_eq!(run(&mut m), run(&mut untouched));
    let three = MultibandControls::new(design(&[200.0, 2_000.0]));
    assert!(matches!(
        m.retarget(&three),
        Err(MultibandError::Crossover(CrossoverError::BandCount {
            built: 2,
            requested: 3
        }))
    ));
    let mono = [0.0f32; 4];
    let mut out = [7.0f32; 4];
    let mut block = Block::new(Planes::mono(&mono), PlanesMut::mono(&mut out)).unwrap();
    assert!(matches!(
        still(&mut m, &mut block),
        Err(BlockMismatch::Input { .. })
    ));
    assert_eq!(out, [7.0; 4]);
    assert_eq!(
        (m.latency(), m.bands(), m.width()),
        (Latency::ZERO, 2, ChannelCount::STEREO)
    );
    // 20 000 channels in six bands are more output channels than a block counts.
    assert!(matches!(
        Multiband::<f32>::new(
            ChannelCount::from_count(20_000),
            design(&[1.0e2, 2.0e2, 4.0e2, 8.0e2, 1.6e3]),
            RAMP,
            Samples::new(16)
        ),
        Err(CrossoverError::Channels { .. })
    ));
}

/// `tail_at(c)` is the `tail()` of a multiband that took `c`, for splits that give a shorter and a
/// longer ring-out; asking changes nothing.
#[test]
fn tail_at_is_the_tail_after_the_controls_are_taken() {
    let probe = multiband::<f32>(ChannelCount::MONO, &[4_000.0]);
    let before = probe.tail(TAIL_FLOOR);
    let mut previous = 0;
    for split in [2_000.0, 500.0, 100.0, 40.0] {
        let c = MultibandControls::new(design(&[split]));
        let asked = probe.tail_at(&c, TAIL_FLOOR);
        let mut taken = multiband::<f32>(ChannelCount::MONO, &[4_000.0]);
        taken.retarget(&c).unwrap();
        taken.jump_to_target();
        assert_eq!(taken.tail(TAIL_FLOOR), asked, "split {split}");
        let Tail::Finite(frames) = asked else {
            panic!("a finite tail");
        };
        assert!(frames.get() > previous, "split {split}");
        previous = frames.get();
    }
    assert_eq!(probe.tail(TAIL_FLOOR), before);
}

/// The bypass and solo ramps are the ramp's own business: controls sent again every block do not
/// restart them, and a refused set leaves them where they were, so the render is the one of a single
/// retarget.
#[test]
fn repeated_or_refused_controls_leave_the_ramps_alone() {
    let d = design(&[1_000.0]);
    let mut controls = MultibandControls::new(d);
    controls.bands[0] = band(-40.0, 4.0);
    controls.bands[1].solo = true;
    let mut bad = controls;
    bad.bands[0].compressor.makeup = Db::new(f64::NAN);
    let input: Vec<f32> = noise(2_000, 7).iter().map(|&x| 0.5 * x as f32).collect();
    let once = {
        let mut m = Multiband::<f32>::new(ChannelCount::MONO, d, RAMP, Samples::new(16)).unwrap();
        m.retarget(&controls).unwrap();
        render(ChannelCount::MONO, &input, 100, |_, b| {
            still(&mut m, b).unwrap()
        })
    };
    let mut m = Multiband::<f32>::new(ChannelCount::MONO, d, RAMP, Samples::new(16)).unwrap();
    let again = render(ChannelCount::MONO, &input, 100, |_, b| {
        m.retarget(&controls).unwrap();
        assert!(m.retarget(&bad).is_err());
        still(&mut m, b).unwrap()
    });
    assert_eq!(again, once);
}

/// A threshold offset that is constant is the threshold set in the controls: the same bits as a
/// multiband whose bands are set to that threshold, at every cut of the stream, over noise. The
/// driven multiband is set to 0 dB, so the offset is the threshold.
#[test]
fn a_constant_threshold_offset_is_the_set_threshold() {
    let d = design(&[200.0, 2_000.0]);
    let thresholds = [-24.0, -15.0, -9.0];
    let input = noise(5_000, 13);
    let run = |set: [f64; 3], offsets: [Option<f64>; 3], cut: usize| {
        let mut controls = MultibandControls::new(d);
        for (b, t) in controls.bands.iter_mut().zip(set) {
            *b = band(t, 4.0);
        }
        let mut m = Multiband::<f64>::new(ChannelCount::MONO, d, RAMP, Samples::new(16)).unwrap();
        m.retarget(&controls).unwrap();
        m.jump_to_target();
        let signals = offsets.map(|t| t.map(|t| vec![t; input.len()]));
        render(ChannelCount::MONO, &input, cut, |range, b| {
            let offsets = signals
                .each_ref()
                .map(|d| d.as_ref().map(|d| &d[range.clone()]));
            driven(&mut m, &offsets, b).unwrap()
        })
    };
    let fixed = run(thresholds, [None; 3], usize::MAX);
    // The compressors do something here: a deeper threshold changes the sound.
    assert_ne!(fixed, run([0.0; 3], [None; 3], usize::MAX));
    for cut in CUTS {
        assert_eq!(run([0.0; 3], thresholds.map(Some), cut), fixed, "cut {cut}");
    }
    // One band driven, the others at their set thresholds.
    assert_eq!(
        run([0.0; 3], [None, Some(thresholds[1]), None], usize::MAX),
        run([0.0, thresholds[1], 0.0], [None; 3], usize::MAX)
    );
}

/// A short signal of a band the multiband has is refused before any band runs. A band that was
/// driven in any chunk of a call leaves the tail unknown, even where the call's last frames are not
/// driven, and a call of zeros gives the figure again.
#[test]
fn a_bands_signal_is_checked_and_marks_the_tail() {
    let mut m = multiband::<f64>(ChannelCount::MONO, &[200.0, 2_000.0]);
    let figure = m.tail(TAIL_FLOOR);
    let input = vec![0.5f64; 200];
    let mut output = vec![7.0f64; 200];
    let short = vec![0.0f64; 199];
    let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
    assert_eq!(
        driven(&mut m, &[None, None, Some(&short)], &mut block),
        Err(BlockMismatch::Frames {
            expected: Samples::new(200),
            found: Samples::new(199),
        })
    );
    assert_eq!(output, vec![7.0; 200]);

    let mut offsets = vec![0.0f64; 200];
    offsets[0] = 1.0;
    let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
    driven(&mut m, &[Some(&offsets)], &mut block).unwrap();
    assert_eq!(m.tail(TAIL_FLOOR), Tail::Unknown);
    still(&mut m, &mut block).unwrap();
    assert_eq!(m.tail(TAIL_FLOOR), figure);
}

/// The controls of a multiband over `splits` whose band 0 compresses a tone at 100 Hz: threshold -40 dB,
/// 4:1, an instant attack and `release` seconds.
fn slow_band(splits: &[f64], release: f64) -> (Multiband<f64>, MultibandControls) {
    let d = design(splits);
    let mut m = Multiband::new(ChannelCount::MONO, d, RAMP, Samples::new(16)).unwrap();
    let mut controls = MultibandControls::new(d);
    controls.bands[0] = band(-40.0, 4.0);
    controls.bands[0].compressor.times =
        Ballistics::new(Seconds::ZERO, Seconds::new(release)).unwrap();
    m.retarget(&controls).unwrap();
    m.jump_to_target();
    (m, controls)
}

/// The tail is the crossover's, then the compressors': the reduction of band 0 after a loud tone
/// stops is within `floor` of where it was inside the tail, which is over it by no more than the
/// crossover's own ring-out (the band's key is its signal, and the compressor starts to ease when
/// that is under its threshold, before it has rung out to the floor).
#[test]
fn the_tail_covers_the_gain_of_a_band_after_silence() {
    for floor in [Db::new(-60.0), Db::new(-120.0)] {
        let (mut m, _) = slow_band(&[1_000.0], 0.02);
        let tail = m.tail(floor).samples().expect("a finite tail").get();
        let ring = design(&[1_000.0])
            .tail(floor)
            .samples()
            .expect("a finite tail")
            .get();
        let tone: Vec<f64> = (0..20_000)
            .map(|n| (TAU * 100.0 * n as f64 / 48_000.0).sin())
            .collect();
        render(ChannelCount::MONO, &tone, usize::MAX, |_, b| {
            still(&mut m, b).unwrap();
        });
        m.take_deepest();
        let mut reduction = Vec::new();
        let silence = vec![0.0; tail + 2_000];
        render(ChannelCount::MONO, &silence, 1, |_, b| {
            still(&mut m, b).unwrap();
            reduction.push(m.take_deepest().band(0).unwrap().get());
        });
        let widest = reduction.iter().copied().fold(0.0, f64::max);
        assert!(widest > 25.0, "the tone is compressed: {widest}");
        // The band is compressed by at most 30 dB, so it is counted from there.
        let bound = widest * followed(floor, 30.0, 0.0).to_amplitude().get();
        let measured = reduction
            .iter()
            .rposition(|&r| r > bound)
            .map_or(0, |n| n + 1);
        assert!(measured <= tail, "{floor:?}: {measured} > {tail}");
        assert!(tail <= measured + ring, "{floor:?}: {tail} vs {measured}");
    }
}

/// The tail is the crossover's design tail, then the longest compressor's: the sum of the two figures
/// the parts report, a longer release in any band lengthens it, and a bypass that is moving counts the
/// ramp.
#[test]
fn the_tail_is_the_crossover_then_the_compressors_and_counts_a_moving_ramp() {
    let floor = Db::new(-80.0);
    let ring = design(&[1_000.0]).tail(Db::new(floor.get() - 20.0 * 2f64.log10()));
    let release = |seconds: f64| {
        Follower::<f64>::new(
            Ballistics::new(Seconds::ZERO, Seconds::new(seconds)).unwrap(),
            RATE,
        )
        // A -40 dB threshold at 4:1 can cut 30 dB.
        .release_tail(followed(floor, 30.0, 0.0))
    };
    let (slow, controls) = slow_band(&[1_000.0], 0.02);
    assert_eq!(slow.tail(floor), ring.then(release(0.02)));
    assert_eq!(slow.tail_at(&controls, floor), slow.tail(floor));
    let (slower, _) = slow_band(&[1_000.0], 0.04);
    assert_eq!(slower.tail(floor), ring.then(release(0.04)));
    assert_ne!(slower.tail(floor), slow.tail(floor));
    // Band 1's release counts as well.
    let mut both = controls;
    both.bands[1] = band(-40.0, 4.0);
    both.bands[1].compressor.times = Ballistics::new(Seconds::ZERO, Seconds::new(0.05)).unwrap();
    assert_eq!(slow.tail_at(&both, floor), ring.then(release(0.05)));
    // A bypass that is about to move counts the ramp, and a quiet multiband's tail is the ring's.
    let (mut quiet, _) = slow_band(&[1_000.0], 0.0);
    let mut bypassed = MultibandControls::new(design(&[1_000.0]));
    bypassed.bands[0].bypass = true;
    assert_eq!(quiet.tail(floor), ring);
    let asked = quiet.tail_at(&bypassed, floor);
    assert_eq!(asked, ring.then(Tail::Finite(RAMP)));
    quiet.retarget(&bypassed).unwrap();
    assert_eq!(quiet.tail(floor), asked);
}

// The rest: where the bands' gains come to while the input is silent.

/// A two-band multiband at 1 kHz whose bands cut a loud 100 Hz tone, with real times.
fn resting<F: Float>() -> Multiband<F> {
    let d = design(&[1_000.0]);
    let mut m = Multiband::new(ChannelCount::MONO, d, RAMP, Samples::new(16)).unwrap();
    let mut controls = MultibandControls::new(d);
    for (b, threshold) in [-30.0, -30.0].into_iter().enumerate() {
        controls.bands[b] = band(threshold, 2.0);
        controls.bands[b].compressor.times =
            Ballistics::new(Seconds::new(0.005), Seconds::new(0.02)).unwrap();
    }
    m.retarget(&controls).unwrap();
    m.jump_to_target();
    m
}

fn loud<F: Float>(m: &mut Multiband<F>) {
    let tone: Vec<F> = (0..9_600)
        .map(|n| F::from_design(0.8 * (TAU * 100.0 * n as f64 / 48_000.0).sin()))
        .collect();
    render(ChannelCount::MONO, &tone, usize::MAX, |_, b| {
        still(m, b).unwrap();
    });
}

fn silence<F: Float>(m: &mut Multiband<F>, frames: usize) {
    render(
        ChannelCount::MONO,
        &vec![F::ZERO; frames],
        usize::MAX,
        |_, b| {
            still(m, b).unwrap();
        },
    );
}

fn sound_back<F: Float>(m: &mut Multiband<F>) -> Vec<F> {
    let tone: Vec<F> = (0..2_048)
        .map(|n| F::from_design(0.1 * (TAU * 300.0 * n as f64 / 48_000.0).sin()))
        .collect();
    render(ChannelCount::MONO, &tone, usize::MAX, |_, b| {
        still(m, b).unwrap();
    })
}

/// A multiband that has run silence until `is_at_rest`, and is then skipped, gives the bits of one that
/// ran the silence on, once the sound is back, in both floats, under the flush-to-zero the nodes run
/// in. The stride of driven splits is moved on by `advance`
/// ([`Multiband::advance`]), which a skip with no offsets does not show.
#[test]
fn a_multiband_at_rest_skipped_gives_the_bits_of_rendering_silence() {
    fn check<F: Float>() {
        flush_denormals::with_no_denormals(|| {
            let mut ran = resting::<F>();
            loud(&mut ran);
            assert!(!ran.is_at_rest());
            // The crossover's ring is a second or so; the gains fall to the flush in 745 release
            // time constants of 20 ms (715 000 frames).
            let steps = 800_000 / 256;
            let rest = (0..steps).find(|_| {
                if ran.is_at_rest() {
                    return true;
                }
                silence(&mut ran, 256);
                false
            });
            assert!(rest.is_some(), "not at rest in 800000 frames");
            let mut skipped = ran.clone();
            silence(&mut ran, 5_003);
            assert!(ran.is_at_rest());
            assert!(sound_back(&mut ran) == sound_back(&mut skipped));
        });
    }
    check::<f64>();
    check::<f32>();
}

// The ramps of the makeups, bypasses and solos: the query and `advance` over them.

/// The controls of [`resting`], its thresholds at `threshold` and each band's makeup from `makeups`.
fn made_up(threshold: f64, makeups: [f64; 2]) -> MultibandControls {
    let mut controls = MultibandControls::new(design(&[1_000.0]));
    for (b, makeup) in makeups.into_iter().enumerate() {
        controls.bands[b] = band(threshold, 2.0);
        controls.bands[b].compressor.times =
            Ballistics::new(Seconds::new(0.005), Seconds::new(0.02)).unwrap();
        controls.bands[b].compressor.makeup = Db::new(makeup);
    }
    controls
}

/// A makeup, a bypass or a solo written to any one band, or a split, turns `is_ramping` true until
/// the ramp's last frame; a jump to the target and a reset turn it false at once.
#[test]
fn a_ramping_split_makeup_bypass_or_solo_is_reported_until_it_arrives() {
    let back = made_up(-30.0, [0.0; 2]);
    for (which, b) in [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1), (3, 0)] {
        let at = (which, b);
        let controls = ramped(which, b);
        let mut m = resting::<f64>();
        assert!(!m.is_ramping());
        m.retarget(&controls).unwrap();
        assert!(m.is_ramping(), "{at:?}");
        silence(&mut m, RAMP.get() - 1);
        assert!(m.is_ramping(), "{at:?}, a frame short");
        silence(&mut m, 1);
        assert!(!m.is_ramping(), "{at:?}, arrived");

        m.retarget(&back).unwrap();
        m.jump_to_target();
        assert!(!m.is_ramping(), "{at:?}, jumped");
        m.retarget(&controls).unwrap();
        m.reset();
        assert!(!m.is_ramping(), "{at:?}, reset");
    }
}

/// The controls of [`resting`] with one ramped control moved: the makeup, the bypass or the solo of
/// band `b`, or (3) the split.
fn ramped(which: usize, b: usize) -> MultibandControls {
    let mut controls = made_up(-30.0, [0.0; 2]);
    match which {
        0 => controls.bands[b].compressor.makeup = Db::new(-6.0),
        1 => controls.bands[b].bypass = true,
        2 => controls.bands[b].solo = true,
        _ => controls.crossover = design(&[2_000.0]),
    }
    controls
}

/// A makeup, a bypass or a solo written as the silence runs out the tail does not lengthen the tail,
/// so the ramp is still moving when the tail is over and a reset then jumps it under the sound that
/// comes back. `is_ramping` says so: a reset that waits for it gives the sound of running on.
#[test]
fn a_ramp_written_as_the_tail_runs_out_is_not_lost_by_a_reset_that_waits_for_it() {
    // The floor a node that skips silence asks its tail for.
    let floor = Db::new(-120.0);
    // The low band carries the tone of `sound_back`; soloing the high one silences it.
    for (which, band) in [(0, 0), (1, 0), (2, 1)] {
        flush_denormals::with_no_denormals(|| {
            let mut m = resting::<f64>();
            loud(&mut m);
            let Tail::Finite(tail) = m.tail(floor) else {
                panic!("no finite tail");
            };
            silence(&mut m, tail.get() - 10);
            m.retarget(&ramped(which, band)).unwrap();
            assert_eq!(m.tail(floor), Tail::Finite(tail), "{which}");
            silence(&mut m, 10);

            // The tail is over and the ramp is not: resetting now is heard.
            let mut reset = m.clone();
            reset.reset();
            let lost = farthest(&mut reset, &mut m.clone());
            assert!(lost > 1e-3, "{which}: {lost}");
            assert!(m.is_ramping(), "{which}");

            while m.is_ramping() {
                silence(&mut m, 1);
            }
            let mut reset = m.clone();
            reset.reset();
            let lost = farthest(&mut reset, &mut m);
            assert!(lost < 1e-5, "{which}: {lost}");
        });
    }
}

/// The largest difference between the sounds `a` and `b` give back.
fn farthest(a: &mut Multiband<f64>, b: &mut Multiband<f64>) -> f64 {
    sound_back(a)
        .iter()
        .zip(sound_back(b))
        .fold(0.0, |most, (x, y)| most.max((x - y).abs()))
}

/// Compares a clone of `m` that advances over `frames` with `m` running them in blocks of `cut`:
/// the ramps, the tail, the meter and the bits of the sound that follows.
fn assert_advanced<F: Float>(mut ran: Multiband<F>, frames: usize, cut: usize) {
    let mut skip = ran.clone();
    render(ChannelCount::MONO, &vec![F::ZERO; frames], cut, |_, b| {
        still(&mut ran, b).unwrap();
    });
    skip.advance(Samples::new(frames));
    let at = (frames, cut);
    assert_eq!(skip.is_ramping(), ran.is_ramping(), "{at:?}");
    assert_eq!(skip.tail(TAIL_FLOOR), ran.tail(TAIL_FLOOR), "{at:?}");
    assert_eq!(skip.take_deepest(), ran.take_deepest(), "{at:?}");
    assert!(sound_back(&mut skip) == sound_back(&mut ran), "{at:?}");
}

/// The frames skipped: none, a few, the ramp's length and either side of it, and far past it.
const SKIPS: [usize; 8] = [0, 1, 7, 64, 239, 240, 241, 5_003];

/// A multiband that has been reset and is given new makeups, bypasses, solos and splits, then
/// advanced, gives the bits of one that ran the silence, however the silence was cut and wherever in
/// the ramps it ends.
#[test]
fn advance_replays_the_ramps_of_a_reset_multiband() {
    fn check<F: Float>() {
        let makeups = made_up(-30.0, [12.0, -9.0]);
        let mut bypass = makeups;
        bypass.bands[0].bypass = true;
        let mut solo = makeups;
        solo.bands[1].solo = true;
        let mut splits = bypass;
        splits.crossover = design(&[2_000.0]);
        splits.bands[1].solo = true;
        for (which, controls) in [makeups, bypass, solo, splits].iter().enumerate() {
            for skipped in SKIPS {
                for cut in CUTS {
                    flush_denormals::with_no_denormals(|| {
                        let mut m = resting::<F>();
                        loud(&mut m);
                        m.reset();
                        m.retarget(controls).unwrap();
                        assert!(m.is_ramping(), "{which}");
                        assert_advanced(m, skipped, cut);
                    });
                }
            }
        }
    }
    check::<f64>();
    check::<f32>();
}

/// Bands whose curves cut silence, at rest on that cut and given new makeups, bypasses and solos:
/// advancing replays the ramps, from their start or from a frame short of their end, and the meter
/// reads the cut of each band that is not bypassed throughout, as after the run.
#[test]
fn advance_replays_the_ramps_over_a_rest_that_cuts() {
    fn check<F: Float>() {
        let mut from = made_up(-390.0, [0.0; 2]);
        from.bands[1].bypass = true;
        let mut rested = resting::<F>();
        rested.retarget(&from).unwrap();
        rested.jump_to_target();
        flush_denormals::with_no_denormals(|| {
            assert!(
                (0..1_000).any(|_| {
                    silence(&mut rested, 256);
                    rested.is_at_rest()
                }),
                "not at rest"
            );
        });
        rested.take_deepest();
        // The bypassed band stays so, or the two bands swap their bypasses; a solo comes on.
        let mut stays = from;
        stays.bands[0].compressor.makeup = Db::new(-9.0);
        stays.bands[1].compressor.makeup = Db::new(6.0);
        let mut swaps = stays;
        swaps.bands[0].bypass = true;
        swaps.bands[1].bypass = false;
        swaps.bands[0].solo = true;
        for controls in [stays, swaps] {
            // The frames of the ramps already run, their meter read: none, or all but the last.
            for lead in [0, RAMP.get() - 1] {
                for skipped in SKIPS {
                    flush_denormals::with_no_denormals(|| {
                        let mut m = rested.clone();
                        m.retarget(&controls).unwrap();
                        silence(&mut m, lead);
                        m.take_deepest();
                        assert_advanced(m, skipped, 100);
                    });
                }
            }
        }
    }
    check::<f64>();
    check::<f32>();
}

/// A multiband whose crossover is moving, whose ramp is moving, or whose band has not come back is not
/// at rest; `rest` names a band's rest, and a band it does not have has none.
#[test]
fn a_moving_split_or_ramp_or_gain_is_not_at_rest() {
    let mut m = resting::<f64>();
    assert!(m.is_at_rest(), "a fresh multiband is at rest");
    let mut controls = MultibandControls::new(design(&[1_000.0]));
    controls.bands[0] = band(-30.0, 2.0);
    controls.bands[0].bypass = true;
    m.retarget(&controls).unwrap();
    assert!(!m.is_at_rest(), "the bypass ramps");
    m.jump_to_target();
    assert!(m.is_at_rest());
    controls.crossover = design(&[2_000.0]);
    m.retarget(&controls).unwrap();
    assert!(!m.is_at_rest(), "the split moves");
    assert_eq!(m.rest(0), Some(Db::UNITY));
    assert_eq!(m.rest(2), None);
}

/// While a split moves the tail is not known; the frame that ends the ramp gives the arrived
/// figure, which covers the worst input of the summed bands. Two, three and six bands.
#[test]
fn a_moving_split_has_no_tail_and_the_arrived_figure_covers_the_worst_input() {
    for splits in [
        &[200.0][..],
        &[100.0, 1_000.0],
        &[80.0, 250.0, 800.0, 2_500.0, 8_000.0],
    ] {
        for floor in [Db::new(-60.0), Db::new(-120.0)] {
            let from: Vec<f64> = splits.iter().map(|f| 2.0 * f).collect();
            let mut m = multiband::<f64>(ChannelCount::MONO, &from);
            let controls = MultibandControls::new(design(splits));
            let asked = m.tail_at(&controls, floor);
            m.retarget(&controls).unwrap();
            assert_eq!(m.tail(floor), Tail::Unknown);
            let run = |m: &mut Multiband<f64>, input: &[f64]| {
                render(ChannelCount::MONO, input, usize::MAX, |_, b| {
                    still(m, b).unwrap()
                })
            };
            run(&mut m, &noise(RAMP.get() - 1, 3));
            assert_eq!(m.tail(floor), Tail::Unknown, "one frame short");
            run(&mut m, &noise(1, 3));
            assert_eq!(m.tail(floor), asked);
            let Tail::Finite(tail) = asked else {
                panic!("a finite tail: {asked:?}");
            };
            let tail = tail.get();
            let mut strike = |x: &[f64]| -> Vec<Vec<f64>> {
                m.reset();
                vec![run(&mut m, x)]
            };
            let h = strike(&tutti_dsp_fixtures::impulse::<f64>(2 * tail + 1));
            tutti_dsp_fixtures::assert_tail_covers_worst_input(
                &format!("{splits:?} at {floor:?}"),
                &[&h[0]],
                tail,
                floor,
                tail,
                strike,
            );
        }
    }
}

/// The output is the sum of the bands, so each band is followed to the floor less `20 log10` of the
/// count of bands and less the most makeup: past the stated frame the sum of what the bands'
/// responses have left, read band by band by soloing each, is under the floor.
#[test]
fn what_the_bands_have_left_past_the_tail_sums_to_under_the_floor() {
    for splits in [
        &[200.0][..],
        &[1_000.0, 1_001.0],
        &[80.0, 250.0, 800.0, 2_500.0, 8_000.0],
    ] {
        for floor in [Db::new(-60.0), Db::new(-120.0)] {
            let bands = splits.len() + 1;
            let fresh = multiband::<f64>(ChannelCount::MONO, splits);
            let tail = fresh.tail(floor).samples().expect("a finite tail").get();
            assert_eq!(
                fresh.tail(floor),
                design(splits).tail(Db::new(floor.get() - 20.0 * (bands as f64).log10())),
            );
            let left: f64 = (0..bands)
                .map(|band| {
                    let mut controls = MultibandControls::new(design(splits));
                    controls.bands[band].solo = true;
                    let mut m = fresh.clone();
                    m.retarget(&controls).unwrap();
                    m.jump_to_target();
                    let h = tutti_dsp_fixtures::impulse::<f64>(2 * tail + 1);
                    let h = render(ChannelCount::MONO, &h, usize::MAX, |_, b| {
                        still(&mut m, b).unwrap()
                    });
                    h[tail + 1..].iter().map(|y| y.abs()).sum::<f64>()
                })
                .sum();
            assert!(
                left <= floor.to_amplitude().get(),
                "{splits:?} at {floor:?}: {left} past {tail}"
            );
        }
    }
}

/// Makeup raises the output, so the bands are followed that much farther down, and the figure
/// covers the worst input with a band at 80 dB of makeup, soloed so that no other band cancels any
/// of it. The figure for controls about to be taken counts their makeup.
#[test]
fn the_tail_counts_the_makeup_and_covers_the_worst_input() {
    let splits = [100.0, 1_000.0];
    let floor = Db::new(-60.0);
    let mut controls = MultibandControls::new(design(&splits));
    for band in &mut controls.bands {
        band.compressor.makeup = Db::new(80.0);
    }
    controls.bands[0].solo = true;
    let quiet = multiband::<f64>(ChannelCount::MONO, &splits);
    let asked = quiet.tail_at(&controls, floor);
    assert!(asked.samples() > quiet.tail(floor).samples());
    let mut m = quiet.clone();
    m.retarget(&controls).unwrap();
    m.jump_to_target();
    let taken = m.tail(floor);
    assert_eq!(
        taken,
        design(&splits).tail(Db::new(floor.get() - 20.0 * 3f64.log10() - 80.0))
    );
    // Asked before the makeup moved, the figure counts its ramp too.
    assert_eq!(asked, taken.then(Tail::Finite(RAMP)));
    let tail = taken.samples().expect("a finite tail").get();
    let mut strike = |x: &[f64]| -> Vec<Vec<f64>> {
        m.reset();
        vec![render(ChannelCount::MONO, x, usize::MAX, |_, b| {
            still(&mut m, b).unwrap()
        })]
    };
    let h = strike(&tutti_dsp_fixtures::impulse::<f64>(2 * tail + 1));
    tutti_dsp_fixtures::assert_tail_covers_worst_input(
        "80 dB of makeup",
        &[&h[0]],
        tail,
        floor,
        tail,
        strike,
    );
}

/// Runs `input` through `m` in calls of `cut` frames with the splits offset in octaves by `splits`
/// (a split past the slice is offset by zeros) and no band driven.
fn split_driven(m: &mut Multiband<f64>, input: &[f64], splits: &[&[f64]], cut: usize) -> Vec<f64> {
    let zeros = vec![0.0; input.len()];
    let still = DynamicsSignals {
        threshold: linear(&zeros),
        makeup: linear(&zeros),
        attack: linear(&zeros),
        release: linear(&zeros),
    };
    render(ChannelCount::MONO, input, cut, |range, block| {
        let splits = core::array::from_fn(|j| {
            octaves(&splits.get(j).copied().unwrap_or(&zeros)[range.clone()])
        });
        let bands = [still; CrossoverDesign::MAX_BANDS];
        m.process(MultibandSignals { splits, bands }, block)
            .unwrap();
    })
}

/// The splits' offsets reach the crossover: with every compressor doing nothing the output is the
/// sum of the bands of a `Crossover` driven by the same signals, at any cut, over more than the
/// scratch takes at once. A skip by `advance` then renders what running the silence does.
#[test]
fn the_split_offsets_drive_the_crossover() {
    let splits = [200.0, 2_000.0];
    let x = noise(700, 71);
    let low = tutti_dsp_fixtures::sine(700, Hz::new(91.0), RATE);
    let high = tutti_dsp_fixtures::sine(700, Hz::new(233.0), RATE);
    let mut crossover =
        Crossover::<f64>::new(ChannelCount::MONO, design(&splits), RAMP, Samples::new(16)).unwrap();
    let mut bands = vec![0.0; 3 * 700];
    let mut block = Block::new(
        Planes::mono(&x),
        PlanesMut::new(&mut bands, ChannelCount::from_count(3)).unwrap(),
    )
    .unwrap();
    let mut signals = [octaves(&low[..]); MAX_SPLITS];
    signals[1] = octaves(&high[..]);
    crossover
        .process(CrossoverSignals { splits: signals }, &mut block)
        .unwrap();
    let want: Vec<f64> = (0..700)
        .map(|i| bands[i] + bands[700 + i] + bands[1_400 + i])
        .collect();
    for cut in [700, 64, 17, 1] {
        let mut m = multiband::<f64>(ChannelCount::MONO, &splits);
        let got = split_driven(&mut m, &x, &[&low, &high], cut);
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(
                (g - w).abs() < 1e-12,
                "cut {cut} frame {i}: {g} against {w}"
            );
        }
    }

    let mut ran = multiband::<f64>(ChannelCount::MONO, &splits);
    let mut skipped = ran.clone();
    split_driven(&mut ran, &[0.0; 13], &[], 13);
    skipped.advance(Samples::new(13));
    assert_eq!(
        split_driven(&mut skipped, &x, &[&low, &high], 700),
        split_driven(&mut ran, &x, &[&low, &high], 700),
    );
}

/// The signal of a split is checked before anything runs, one past the splits is not read, and a call
/// with a split driven states no tail, though the call ran on past its driven chunk; a call of
/// zeros gives the figure again.
#[test]
fn a_split_signal_is_checked_and_marks_the_tail() {
    let mut m = multiband::<f64>(ChannelCount::MONO, &[200.0, 2_000.0]);
    let figure = m.tail(TAIL_FLOOR);
    let (input, zeros, short) = (vec![0.5f64; 200], vec![0.0f64; 200], vec![0.0f64; 199]);
    let mut output = vec![7.0f64; 200];
    let still = DynamicsSignals {
        threshold: linear(&zeros),
        makeup: linear(&zeros),
        attack: linear(&zeros),
        release: linear(&zeros),
    };
    let bands = [still; CrossoverDesign::MAX_BANDS];
    let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
    let mut splits = [octaves(&zeros[..]); MAX_SPLITS];
    splits[1] = octaves(&short[..]);
    assert_eq!(
        m.process(MultibandSignals { splits, bands }, &mut block),
        Err(BlockMismatch::Frames {
            expected: Samples::new(200),
            found: Samples::new(199),
        })
    );
    splits[1] = octaves(&zeros[..]);
    splits[2] = octaves(&[]);
    m.process(MultibandSignals { splits, bands }, &mut block)
        .unwrap();
    assert_eq!(m.tail(TAIL_FLOOR), figure);

    // Driven in its first frames only: the last chunk of the call reads zeros.
    let mut start = vec![0.0f64; 200];
    start[0] = 1.0;
    splits[0] = octaves(&start[..]);
    m.process(MultibandSignals { splits, bands }, &mut block)
        .unwrap();
    assert_eq!(m.tail(TAIL_FLOOR), Tail::Unknown);
    let asked = MultibandControls::new(design(&[200.0, 2_000.0]));
    assert_eq!(m.tail_at(&asked, TAIL_FLOOR), Tail::Unknown);
    splits[0] = octaves(&zeros[..]);
    m.process(MultibandSignals { splits, bands }, &mut block)
        .unwrap();
    // The crossover still rings what it took on other splits, so the figure is no shorter than
    // the design's, and is the design's from silence.
    let after = m.tail(TAIL_FLOOR).samples().expect("a finite tail");
    assert!(after >= figure.samples().expect("a finite tail"));
    m.reset();
    assert_eq!(m.tail(TAIL_FLOOR), figure);
}

/// One band under a threshold below the floor the sum of the bands needs, over a split at 30 Hz
/// whose ring is long beside a 1 ms release, at -60 dB.
fn low_threshold(key_filter: KeyFilter) -> Multiband<f64> {
    let d = design(&[30.0]);
    let mut m = Multiband::new(ChannelCount::MONO, d, RAMP, Samples::new(16)).unwrap();
    let mut controls = MultibandControls::new(d);
    controls.bands[0] = band(-140.0, 20.0);
    controls.bands[0].compressor.times =
        Ballistics::new(Seconds::ZERO, Seconds::new(0.001)).unwrap();
    controls.bands[0].compressor.key_filter = key_filter;
    m.retarget(&controls).unwrap();
    m.jump_to_target();
    m
}

/// The reduction of band 0 at each frame of `frames` of silence after a burst of a full-scale
/// tone, in dB.
fn reduction_after_a_burst(m: &mut Multiband<f64>, frames: usize) -> Vec<f64> {
    let tone: Vec<f64> = (0..9_600)
        .map(|n| (TAU * 20.0 * n as f64 / 48_000.0).sin())
        .collect();
    render(ChannelCount::MONO, &tone, usize::MAX, |_, b| {
        still(m, b).unwrap();
    });
    m.take_deepest();
    let mut reduction = Vec::new();
    render(ChannelCount::MONO, &vec![0.0; frames], 1, |_, b| {
        still(m, b).unwrap();
        reduction.push(m.take_deepest().band(0).unwrap().get());
    });
    reduction
}

/// A band's gain is at rest past the tail under a threshold the crossover's ring is still over when
/// the sum of the bands is down: the crossover is followed until its ring is under the knee.
#[test]
fn the_tail_covers_a_band_whose_threshold_is_under_the_floor() {
    let floor = Db::new(-60.0);
    let mut m = low_threshold(KeyFilter::Off);
    let tail = m.tail(floor).samples().expect("a finite tail").get();
    let reduction = reduction_after_a_burst(&mut m, tail + 24_000);
    // The curve cuts at most 133 dB of a key at full scale under this threshold.
    let bound = 133.0 * followed(floor, 133.0, 0.0).to_amplitude().get();
    let measured = reduction
        .iter()
        .rposition(|&r| r > bound)
        .map_or(0, |n| n + 1);
    assert!(measured <= tail, "{measured} > {tail}");
}

/// A key filter lifts the ring of the crossover by no more than the L1 norm of its impulse response,
/// which the figure counts: a filtered key has a tail, and the band's gain is at rest past it.
#[test]
fn the_tail_covers_a_band_with_a_filtered_key() {
    for floor in [Db::new(-60.0), Db::new(-120.0)] {
        for filter in [
            KeyFilter::high_pass(Hz::new(10.0)),
            KeyFilter::BandPass {
                cutoff: Hz::new(30.0),
                q: tutti_units::Q::new(20.0).unwrap(),
            },
        ] {
            let mut m = low_threshold(filter);
            let tail = m.tail(floor).samples().expect("a finite tail").get();
            let reduction = reduction_after_a_burst(&mut m, tail + 48_000);
            let bound = 133.0 * followed(floor, 133.0, 0.0).to_amplitude().get();
            let measured = reduction
                .iter()
                .rposition(|&r| r > bound)
                .map_or(0, |n| n + 1);
            assert!(
                measured <= tail,
                "{floor:?} {filter:?}: {measured} > {tail}"
            );
        }
    }
}

#[test]
fn a_signal_resumed_after_the_tail_is_within_the_floor_of_one_that_rested() {
    // Deep cuts in two bands, one with its key filtered, and a makeup on the third.
    let mut c = MultibandControls::new(design(&[200.0, 2_000.0]));
    for b in &mut c.bands[..3] {
        *b = band(-60.0, 20.0);
        b.compressor.times = Ballistics::new(Seconds::new(0.001), Seconds::new(0.01)).unwrap();
    }
    c.bands[1].compressor.key_filter = KeyFilter::high_pass(Hz::new(100.0));
    c.bands[2].compressor.makeup = Db::new(12.0);
    let made = || {
        let mut m = multiband::<f64>(ChannelCount::MONO, &[200.0, 2_000.0]);
        m.retarget(&c).unwrap();
        m.jump_to_target();
        m
    };
    let programme = noise(9_600, 11);
    assert_resumes_as_rested(
        "three bands",
        made(),
        made(),
        [&programme, &programme, &programme],
        (Db::new(-100.0), Rested::Unheard),
        Multiband::tail,
        |m, input, _| {
            render(ChannelCount::MONO, input, usize::MAX, |_, b| {
                still(m, b).unwrap();
            })
        },
    );
}
