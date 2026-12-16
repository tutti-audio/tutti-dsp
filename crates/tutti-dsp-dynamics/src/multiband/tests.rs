use core::f64::consts::{PI, TAU};

use tutti_dsp_fixtures::{assert_tail_covers, noise, tail_stimuli};
use tutti_units::{Ballistics, CompressionRatio, Hz, SampleRate, Seconds};

use super::*;
use crate::testing::{CUTS, amp, db, render};

const RATE: SampleRate = SampleRate::HZ_48000;
const RAMP: Samples = Samples::new(240);

fn design(splits: &[f64]) -> CrossoverDesign {
    let splits: Vec<Hz> = splits.iter().map(|&f| Hz::new(f)).collect();
    CrossoverDesign::new(&splits, RATE).unwrap()
}

fn multiband<F: Float + Lerp>(width: ChannelCount, splits: &[f64]) -> Multiband<F> {
    let d = design(splits);
    let mut m = Multiband::new(width, d, RAMP).unwrap();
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
        m.process(b).unwrap()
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
        compressor: CompressorControls {
            threshold: Db::new(threshold),
            ratio: CompressionRatio::new(ratio),
            times: Ballistics::new(Seconds::ZERO, Seconds::new(f64::MAX)).unwrap(),
            ..CompressorControls::default()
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
    let mut m = Multiband::<f64>::new(ChannelCount::MONO, d, RAMP).unwrap();
    m.retarget(&controls).unwrap();
    m.jump_to_target();
    let a = amp(-6.0);
    let input: Vec<f64> = (0..48_000)
        .map(|n| a * (TAU * 100.0 * n as f64 / 48_000.0).sin())
        .collect();
    let out = render(ChannelCount::MONO, &input, usize::MAX, |_, b| {
        m.process(b).unwrap()
    });
    // The reduction is read off the peak: an instant attack with a release that holds.
    let gain = out[24_000..].iter().fold(0.0f64, |p, &y| p.max(y.abs())) / a;
    let w = (PI * 100.0 / 48_000.0).tan() / (PI * 1_000.0 / 48_000.0).tan();
    let band_level = 20.0 * (a / (1.0 + w.powi(4))).log10();
    let reduction = 0.75 * (band_level + 20.0);
    assert!(
        (db(gain) + reduction).abs() < 0.1,
        "{} dB against {}",
        db(gain),
        -reduction
    );
    let reading = m.take_reading();
    assert!((reading.band(0).unwrap().get() - reduction).abs() < 0.1);
    assert!(
        reading.band(1).unwrap().get() < 0.01,
        "the high band saw nothing"
    );
    assert_eq!(reading.band(2), None);
    assert_eq!(reading.iter().len(), 2);

    // A tone in the high band is not reduced by the low band's compressor.
    let mut high = Multiband::<f64>::new(ChannelCount::MONO, d, RAMP).unwrap();
    high.retarget(&controls).unwrap();
    high.jump_to_target();
    let (re, im) = gain_at(&mut high, 8_000.0);
    assert!((re.hypot(im) - 1.0).abs() < 1e-3, "{}", re.hypot(im));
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
        let mut m = Multiband::<f64>::new(ChannelCount::MONO, d, RAMP).unwrap();
        m.retarget(&controls).unwrap();
        m.jump_to_target();
        gain_at(&mut m, 100.0)
    };
    assert!((bypassed.0.hypot(bypassed.1) - 1.0).abs() < 1e-5);

    let mut controls = MultibandControls::new(d);
    controls.bands[1].solo = true;
    let mut m = Multiband::<f64>::new(ChannelCount::MONO, d, RAMP).unwrap();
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
    let make = || {
        let d = design(&[300.0, 3_000.0]);
        let mut m = Multiband::<f32>::new(ChannelCount::STEREO, d, RAMP).unwrap();
        let mut c = MultibandControls::new(d);
        c.bands[1] = BandControls {
            compressor: CompressorControls {
                threshold: Db::new(-30.0),
                ratio: CompressionRatio::new(6.0),
                makeup: Db::new(3.0),
                times: Ballistics::new(Seconds::new(0.002), Seconds::new(0.05)).unwrap(),
                ..CompressorControls::default()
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
        let mut m = make();
        render(ChannelCount::STEREO, &input, usize::MAX, |_, b| {
            m.process(b).unwrap()
        })
    };
    assert!(whole != input);
    for cut in CUTS {
        let mut m = make();
        let got = render(ChannelCount::STEREO, &input, cut, |_, b| {
            m.process(b).unwrap()
        });
        assert_eq!(got, whole, "cut {cut}");
    }
}

/// The tail the crossover reports covers the ring-out of the sum, for an impulse, a noise burst and a
/// step.
#[test]
fn the_tail_covers_the_ring_out() {
    for (name, input) in tail_stimuli(300) {
        let mut m = multiband::<f32>(ChannelCount::MONO, &[100.0, 1_000.0]);
        let Tail::Finite(tail) = m.tail() else {
            panic!("a finite tail");
        };
        let mut padded = input.clone();
        padded.resize(input.len() + tail.get() + 4_000, 0.0);
        let out = render(ChannelCount::MONO, &padded, usize::MAX, |_, b| {
            m.process(b).unwrap()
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

/// A NaN or an infinity does not latch: the crossover resets its channel after the block and the
/// output after it is finite.
#[test]
fn a_non_finite_sample_does_not_latch() {
    let mut m = multiband::<f32>(ChannelCount::MONO, &[500.0, 5_000.0]);
    let mut input: Vec<f32> = noise(30_000, 1).iter().map(|&x| 0.5 * x as f32).collect();
    input[100] = f32::NAN;
    input[200] = f32::INFINITY;
    let mut out = render(ChannelCount::MONO, &input, 1_000, |_, b| {
        m.process(b).unwrap()
    });
    let tail = out.split_off(10_000);
    assert!(tail.iter().all(|y| y.is_finite()));
}

/// Controls that cannot run are refused by name, the band named, and change nothing; splits of
/// another band count are a rebuild; another width is refused.
#[test]
fn what_cannot_run_is_refused() {
    let d = design(&[1_000.0]);
    let mut m = Multiband::<f32>::new(ChannelCount::STEREO, d, RAMP).unwrap();
    let mut c = MultibandControls::new(d);
    c.bands[0] = band(-60.0, 8.0);
    c.bands[1].compressor.ratio = CompressionRatio::new(0.5);
    assert!(matches!(
        m.retarget(&c),
        Err(MultibandError::Band {
            band: 1,
            error: ControlsError::OutOfRange {
                control: "ratio",
                ..
            }
        })
    ));
    // The band before the refused one was not taken either: the multiband still does nothing.
    let input: Vec<f32> = noise(2 * 600, 2).iter().map(|&x| 0.9 * x as f32).collect();
    let mut untouched = Multiband::<f32>::new(ChannelCount::STEREO, d, RAMP).unwrap();
    let run = |m: &mut Multiband<f32>| {
        render(ChannelCount::STEREO, &input, usize::MAX, |_, b| {
            m.process(b).unwrap()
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
        m.process(&mut block),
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
            RAMP
        ),
        Err(CrossoverError::Channels { .. })
    ));
}
