use super::*;
use crate::testing::{assert_moments, sigmas};
use crate::{quantization_step, quantize};
use rand_core::{Rng, SeedableRng};
use rand_xoshiro::SplitMix64;
use tutti_dsp_fixtures::moments;
use tutti_units::BitDepth;

const SEED: u64 = 0x1234_5678;

/// The `k`th word of the seeded stream, as the `f64` fraction `word >> 11` over `2^53`.
fn seeded_fraction(k: usize) -> f64 {
    let mut rng = SplitMix64::seed_from_u64(SEED);
    let word = (0..=k).map(|_| rng.next_u64()).last().unwrap();
    (word >> 11) as f64 / (1u64 << 53) as f64
}

/// The first RPDF draw is the first word of the stream as a uniform on `[0, 1)` less a half, and
/// the first TPDF draw the sum of the first two words' uniforms less one: both exact in `f64`.
#[test]
fn the_draws_are_the_words_of_the_stream() {
    let mut n = DitherNoise::<f64>::new(SEED);
    assert_eq!(n.tick(DitherShape::Rectangular), seeded_fraction(0) - 0.5);
    let mut n = DitherNoise::<f64>::new(SEED);
    let got = n.tick(DitherShape::Triangular);
    let want = seeded_fraction(0) + seeded_fraction(1) - 1.0;
    assert!((got - want).abs() < 2f64.powi(-52), "{got} vs {want}");
    // The next TPDF draw takes the next two words.
    let got = n.tick(DitherShape::Triangular);
    let want = seeded_fraction(2) + seeded_fraction(3) - 1.0;
    assert!((got - want).abs() < 2f64.powi(-52), "{got} vs {want}");
}

/// An RPDF draw is within half a step and a TPDF draw within one, at both widths.
#[test]
fn the_draws_stay_in_their_density() {
    let mut n = DitherNoise::<f32>::new(1);
    let mut m = DitherNoise::<f64>::new(1);
    for _ in 0..100_000 {
        assert!((-0.5..0.5).contains(&n.tick(DitherShape::Rectangular)));
        assert!((-1.0..1.0).contains(&n.tick(DitherShape::Triangular)));
        assert!((-0.5..0.5).contains(&m.tick(DitherShape::Rectangular)));
        assert!((-1.0..1.0).contains(&m.tick(DitherShape::Triangular)));
        assert!((-1.0..1.0).contains(&n.tick(DitherShape::HighPassTriangular)));
        assert!((-1.0..1.0).contains(&m.tick(DitherShape::HighPassTriangular)));
    }
}

/// `peak` is the bound of the density and the draws reach it: half a step and one step, and the
/// largest draw of a long run is within a hundredth of it.
#[test]
fn the_peak_is_the_edge_of_the_density() {
    assert_eq!(DitherShape::Rectangular.peak().get(), 0.5);
    assert_eq!(DitherShape::Triangular.peak().get(), 1.0);
    assert_eq!(DitherShape::HighPassTriangular.peak().get(), 1.0);
    for shape in [
        DitherShape::Rectangular,
        DitherShape::Triangular,
        DitherShape::HighPassTriangular,
    ] {
        let peak = shape.peak().get();
        let mut n = DitherNoise::<f64>::new(SEED);
        let largest = (0..1_000_000)
            .map(|_| n.tick(shape).abs())
            .fold(0.0, f64::max);
        assert!(largest <= peak, "{shape:?}: {largest}");
        assert!(largest > peak * 0.99, "{shape:?}: {largest}");
    }
}

/// The stream continues across calls and `restart` goes back to its start: any cut of a block gives the same
/// bits, and a restarted source repeats the first draws.
#[test]
fn the_stream_continues_across_calls_and_restart_goes_back() {
    let step = Amplitude::new(1.0).unwrap();
    let mut whole = [0.0f32; 40];
    DitherNoise::new(SEED).process(DitherShape::Triangular, step, &mut whole);
    let mut split = [0.0f32; 40];
    let mut n = DitherNoise::new(SEED);
    let (a, b) = split.split_at_mut(7);
    n.process(DitherShape::Triangular, step, a);
    n.process(DitherShape::Triangular, step, b);
    assert_eq!(whole, split);
    n.restart();
    let mut again = [0.0f32; 40];
    n.process(DitherShape::Triangular, step, &mut again);
    assert_eq!(whole, again);
}

/// `process` adds the draw times the step to the signal, at the float's own precision: in `f64` a
/// signal of 0.1 (not an `f32`) keeps the draw to the rounding of 0.1 itself.
#[test]
fn process_adds_the_scaled_draw_at_full_precision() {
    let mut s = [0.1f64; 1];
    DitherNoise::new(SEED).process(
        DitherShape::Rectangular,
        Amplitude::new(0.25).unwrap(),
        &mut s,
    );
    let want = (seeded_fraction(0) - 0.5) * 0.25;
    let added = s[0] - 0.1;
    assert!((added - want).abs() < 2f64.powi(-50), "{added} vs {want}");
    assert!((f64::from(added as f32) - added).abs() > 1e-12);
}

/// RPDF is uniform on a width of one step: mean 0 and variance `Δ²/12` (kurtosis 9/5). TPDF is its
/// sum with an independent one: mean 0 and variance `Δ²/6` (kurtosis 12/5). At `f32`, and at a step
/// of `2^-23` as at 1: the draws are on the same grid whatever the scale.
#[test]
fn the_noise_has_the_moments_of_its_density() {
    const N: usize = 1 << 17;
    for step in [1.0f64, 2f64.powi(-23)] {
        for (shape, var, kurtosis) in [
            (DitherShape::Rectangular, 1.0 / 12.0, 1.8),
            (DitherShape::Triangular, 1.0 / 6.0, 2.4),
            (DitherShape::HighPassTriangular, 1.0 / 6.0, 2.4),
        ] {
            let mut s = vec![0.0f32; N];
            DitherNoise::new(SEED).process(shape, Amplitude::new(step).unwrap(), &mut s);
            let draws: Vec<f64> = s.iter().map(|&x| f64::from(x) / step).collect();
            assert_moments(&draws, 0.0, var, kurtosis);
        }
    }
}

/// The error `Q(x + d) - x` of a quantizer of 8 bits (`Δ = 2^-7`) at the signal value `x`, in steps,
/// over `N` draws of `shape`.
fn error_in_steps(shape: DitherShape, x_steps: f64) -> Vec<f64> {
    const N: usize = 1 << 18;
    let bits = BitDepth::new(8.0).unwrap();
    let step = quantization_step(bits).get();
    let x = x_steps * step;
    let mut noise = DitherNoise::<f64>::new(SEED);
    (0..N)
        .map(|_| (quantize(x + noise.tick(shape) * step, bits) - x) / step)
        .collect()
}

/// RPDF dither makes the mean of the error zero at every signal value (Lipshitz, Wannamaker and
/// Vanderkooy 1992): the first moment is independent of the signal. The variance of the error is
/// not: it is 0 at a quantizer level (the dither never moves a level off its own rounding) and
/// `Δ²/4` halfway between two (the error is `±Δ/2` with equal chances), the noise modulation of a
/// rectangular dither.
#[test]
fn rpdf_error_has_zero_mean_and_a_variance_that_follows_the_signal() {
    for x in [0.0, 0.1, 0.25, 0.5, 0.77, 3.0, 40.5, -12.3] {
        let e = error_in_steps(DitherShape::Rectangular, x);
        let (mean, _) = moments(&e);
        // The variance of the error is at most 1/4 step², so the mean is within sigmas of 0.5/sqrt(N).
        let bound = sigmas(e.len()) * 0.5 / f64::sqrt(e.len() as f64);
        assert!(mean.abs() <= bound, "x = {x} steps: mean {mean} vs {bound}");
    }
    let (_, at_level) = moments(&error_in_steps(DitherShape::Rectangular, 0.0));
    assert_eq!(at_level, 0.0);
    // The error at a half step is `+-1/2` with probability 1/2 each: the sample variance is
    // `1/4 (1 - (2p - 1)^2)`, within `1/4 sigmas^2 / N` of 1/4.
    let (_, between) = moments(&error_in_steps(DitherShape::Rectangular, 0.5));
    let n = (1 << 18) as f64;
    assert!(
        (between - 0.25).abs() <= 0.25 * sigmas(1 << 18).powi(2) / n,
        "variance {between}"
    );
}

/// TPDF dither makes the first two moments of the error independent of the signal: the mean is 0 and
/// the variance `Δ²/4` (the dither's `Δ²/6` and the rounding's `Δ²/12`), at a level, halfway
/// between two, and anywhere else, in the way a quantizer with no dither does not.
#[test]
fn tpdf_error_has_zero_mean_and_variance_a_quarter_step_squared_for_every_signal() {
    for x in [0.0, 0.1, 0.25, 0.5, 0.77, 3.0, 40.5, -12.3] {
        assert_moments(&error_in_steps(DitherShape::Triangular, x), 0.0, 0.25, 3.0);
    }
}

/// The high-pass draw is the difference of two successive RPDF draws: the first takes the first two
/// words, the next the third and the difference with the second. Exact in `f64`. A restart starts the
/// stream over, with no draw carried across it.
#[test]
fn a_high_pass_draw_is_the_difference_of_two_successive_rpdf_draws() {
    let mut n = DitherNoise::<f64>::new(SEED);
    let first = n.tick(DitherShape::HighPassTriangular);
    assert_eq!(
        first,
        (seeded_fraction(1) - 0.5) - (seeded_fraction(0) - 0.5)
    );
    let second = n.tick(DitherShape::HighPassTriangular);
    assert_eq!(
        second,
        (seeded_fraction(2) - 0.5) - (seeded_fraction(1) - 0.5)
    );
    n.restart();
    assert_eq!(n.tick(DitherShape::HighPassTriangular), first);
}

/// The high-pass dither is white noise of variance `1/12` through `1 - z^-1`: its power spectrum is
/// `4 sin^2(w/2) / 12`, which is 0 at DC, and the 16 equal bands of a Welch estimate (2047
/// half-overlapped segments) read the band mean of that to 5 %.
#[test]
fn the_high_pass_dither_spectrum_is_the_first_difference_of_white() {
    const N: usize = 1 << 20;
    let mut n = DitherNoise::<f64>::new(SEED);
    let d: Vec<f64> = (0..N)
        .map(|_| n.tick(DitherShape::HighPassTriangular))
        .collect();
    let measured = tutti_dsp_fixtures::band_means(&tutti_dsp_fixtures::welch(&d, 1024, 512), 16);
    let per = 512 / 16;
    for (b, got) in measured.iter().enumerate() {
        let want = (b * per..(b + 1) * per)
            .map(|k| {
                let s = f64::sin(core::f64::consts::PI * k as f64 / 1024.0);
                4.0 * s * s / 12.0
            })
            .sum::<f64>()
            / per as f64;
        assert!((got / want - 1.0).abs() < 0.05, "band {b}: {got} vs {want}");
    }
}

/// The high-pass triangular dither has the triangular density's moments for the error at every
/// signal value, as TPDF does: the mean 0 and the variance `Δ²/4`.
#[test]
fn high_pass_error_has_zero_mean_and_variance_a_quarter_step_squared_for_every_signal() {
    for x in [0.0, 0.1, 0.25, 0.5, 0.77, 3.0, 40.5, -12.3] {
        assert_moments(
            &error_in_steps(DitherShape::HighPassTriangular, x),
            0.0,
            0.25,
            3.0,
        );
    }
}
