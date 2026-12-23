use super::*;
use tutti_dsp_fixtures::{noise, sine};
use tutti_units::{Hz, SampleRate};

fn read(left: &[f64], right: &[f64]) -> StereoReading {
    stereo_reading(left, right).unwrap()
}

/// Identical channels read `+1`, inverted ones `-1`, and two sines a quarter cycle apart `0`, which
/// is the definition: `sum(l r) / sqrt(sum(l l) sum(r r))` is the cosine of the angle between the
/// two vectors, and a sine and its cosine over whole cycles are orthogonal.
#[test]
fn identical_inverted_and_quadrature_channels_read_plus_one_minus_one_and_zero() {
    let rate = SampleRate::new(48_000.0).unwrap();
    // 480 frames of 100 Hz: exactly one cycle.
    let sin = sine(480, Hz::new(100.0), rate);
    let cos: Vec<f64> = (0..480)
        .map(|n| <f64 as Real>::cos(core::f64::consts::TAU * 100.0 * n as f64 / 48_000.0))
        .collect();
    assert!((read(&sin, &sin).correlation.get() - 1.0).abs() < 1e-12);
    let inverted: Vec<f64> = sin.iter().map(|v| -v).collect();
    assert!((read(&sin, &inverted).correlation.get() + 1.0).abs() < 1e-12);
    assert!(read(&sin, &cos).correlation.get().abs() < 1e-12);
}

/// A channel that is `0.6` of the left plus `0.8` of an orthogonal signal has equal energy, and a
/// correlation of exactly `0.6`: `sum(l r) = 0.6 E` over `sqrt(E * E)`. A gain on either channel
/// changes nothing, since the coefficient is normalised by both energies.
#[test]
fn the_correlation_is_the_normalised_inner_product() {
    let rate = SampleRate::new(48_000.0).unwrap();
    let sin = sine(480, Hz::new(100.0), rate);
    let cos: Vec<f64> = (0..480)
        .map(|n| <f64 as Real>::cos(core::f64::consts::TAU * 100.0 * n as f64 / 48_000.0))
        .collect();
    let mixed: Vec<f64> = sin
        .iter()
        .zip(&cos)
        .map(|(s, c)| 0.6 * s + 0.8 * c)
        .collect();
    assert!((read(&sin, &mixed).correlation.get() - 0.6).abs() < 1e-12);
    let loud: Vec<f64> = mixed.iter().map(|v| 5.0 * v).collect();
    let quiet: Vec<f64> = sin.iter().map(|v| 0.01 * v).collect();
    assert!((read(&quiet, &loud).correlation.get() - 0.6).abs() < 1e-12);
}

/// A block at -240 dB is no less correlated than a loud one: the coefficient has no floor.
#[test]
fn a_very_quiet_block_reads_its_correlation() {
    let x: Vec<f64> = noise(256, 4).iter().map(|v| v * 1e-12).collect();
    let reading = read(&x, &x);
    assert!((reading.correlation.get() - 1.0).abs() < 1e-12);
    assert!(reading.mid.get() > 0.0);
}

/// A mono signal has no side and a mid equal to the channel's level; an inverted pair has no mid;
/// a lone left channel has mid and side of half its level each.
#[test]
fn mid_and_side_follow_their_definitions() {
    let x = noise(1000, 5);
    let level = (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64).sqrt();
    let mono = read(&x, &x);
    assert_eq!(mono.side.get(), 0.0);
    assert!((mono.mid.get() - level).abs() < 1e-12);
    let inverted: Vec<f64> = x.iter().map(|v| -v).collect();
    let anti = read(&x, &inverted);
    assert_eq!(anti.mid.get(), 0.0);
    assert!((anti.side.get() - level).abs() < 1e-12);
    let silent = vec![0.0; x.len()];
    let lone = read(&x, &silent);
    assert!((lone.mid.get() - level / 2.0).abs() < 1e-12);
    assert!((lone.side.get() - level / 2.0).abs() < 1e-12);
}

/// The balance of one silent channel is `+-1` (right is positive), equal levels read 0, and a
/// channel half as loud as the other reads `(1/2 - 1) / (1/2 + 1) = -1/3`.
#[test]
fn the_balance_follows_the_levels() {
    let x = noise(1000, 7);
    let silent = vec![0.0; x.len()];
    assert_eq!(read(&x, &silent).balance.get(), -1.0);
    assert_eq!(read(&silent, &x).balance.get(), 1.0);
    assert!(read(&x, &x).balance.get().abs() < 1e-12);
    let quieter: Vec<f64> = x.iter().map(|v| v * 0.5).collect();
    assert!((read(&x, &quieter).balance.get() + 1.0 / 3.0).abs() < 1e-12);
    assert!((read(&quieter, &x).balance.get() - 1.0 / 3.0).abs() < 1e-12);
}

/// The reading is the same for the `f32` block, to the float's precision.
#[test]
fn an_f32_block_reads_as_the_f64_one() {
    let (l, r) = (noise(512, 1), noise(512, 2));
    let (l32, r32): (Vec<f32>, Vec<f32>) = (
        l.iter().map(|&v| v as f32).collect(),
        r.iter().map(|&v| v as f32).collect(),
    );
    let want = read(&l, &r);
    let got = stereo_reading(&l32, &r32).unwrap();
    assert!((got.correlation.get() - want.correlation.get()).abs() < 1e-6);
    assert!((got.balance.get() - want.balance.get()).abs() < 1e-6);
    assert!((got.mid.get() - want.mid.get()).abs() < 1e-6);
    assert!((got.side.get() - want.side.get()).abs() < 1e-6);
}

/// Channels of different lengths are a named error, and nothing is read.
#[test]
fn channels_of_different_lengths_are_refused() {
    assert_eq!(
        stereo_reading(&[0.0f64; 3], &[0.0; 4]),
        Err(StereoError { left: 3, right: 4 })
    );
    assert_eq!(
        stereo_reading(&[0.0f64; 4], &[0.0; 3]),
        Err(StereoError { left: 4, right: 3 })
    );
}

/// An empty or silent block reads neutral, and so does one with a NaN or an infinity, whatever
/// else it holds; a clean block read next is the clean block's own reading.
#[test]
fn an_empty_silent_or_non_finite_block_reads_neutral() {
    assert_eq!(read(&[], &[]), StereoReading::NEUTRAL);
    assert_eq!(read(&[0.0; 8], &[0.0; 8]), StereoReading::NEUTRAL);
    let (l, r) = (noise(64, 1), noise(64, 2));
    let clean = read(&l, &r);
    assert_ne!(clean, StereoReading::NEUTRAL);
    for poison in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut bad = l.clone();
        bad[10] = poison;
        assert_eq!(read(&bad, &r), StereoReading::NEUTRAL, "{poison}");
        assert_eq!(read(&l, &bad), StereoReading::NEUTRAL, "{poison}");
    }
    assert_eq!(read(&l, &r), clean);
    // A square that overflows `f64` is no reading either.
    assert_eq!(read(&[1e200], &[1e200]), StereoReading::NEUTRAL);
}

/// The sums are the means of the products, and those of two stretches of one length average to
/// those of the two joined, so a follower over each sum reads the recent signal by its level. A
/// stretch of loud, correlated audio and one of quiet, inverted audio read the loud one, where the
/// mean of their two correlations is 0.
#[test]
fn averaged_sums_are_the_sums_of_the_joined_stretches() {
    let (loud_l, loud_r) = (noise(512, 1), noise(512, 1));
    let quiet_l: Vec<f64> = noise(512, 2).iter().map(|v| v * 0.1).collect();
    let quiet_r: Vec<f64> = quiet_l.iter().map(|v| -v).collect();
    let a = StereoSums::new(&loud_l, &loud_r).unwrap();
    let b = StereoSums::new(&quiet_l, &quiet_r).unwrap();
    let joined = StereoSums::new(
        &[loud_l.clone(), quiet_l.clone()].concat(),
        &[loud_r.clone(), quiet_r.clone()].concat(),
    )
    .unwrap();
    let mean = StereoSums {
        left: (a.left + b.left) / 2.0,
        right: (a.right + b.right) / 2.0,
        cross: (a.cross + b.cross) / 2.0,
        mid: (a.mid + b.mid) / 2.0,
        side: (a.side + b.side) / 2.0,
    };
    for (got, want) in [
        (mean.left, joined.left),
        (mean.right, joined.right),
        (mean.cross, joined.cross),
        (mean.mid, joined.mid),
        (mean.side, joined.side),
    ] {
        assert!((got - want).abs() < 1e-12, "{got} against {want}");
    }
    let squares = |x: &[f64]| x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    assert!((a.left - squares(&loud_l)).abs() < 1e-12);
    assert!((b.cross + squares(&quiet_l)).abs() < 1e-12);
    let correlation = mean.reading().correlation.get();
    assert!(correlation > 0.9, "{correlation}");
}

/// A stretch with one bad sample in one channel is NaN in every sum, so no follower takes part of
/// it, and it reads neutral.
#[test]
fn a_non_finite_stretch_is_nan_in_every_sum() {
    let mut left = noise(64, 1);
    left[3] = f64::INFINITY;
    let sums = StereoSums::new(&left, &noise(64, 2)).unwrap();
    for sum in [sums.left, sums.right, sums.cross, sums.mid, sums.side] {
        assert!(sum.is_nan(), "{sum}");
    }
    assert_eq!(sums.reading(), StereoReading::NEUTRAL);
    assert_eq!(
        StereoSums::new::<f64>(&[], &[]).unwrap(),
        StereoSums::default()
    );
}
