use super::*;
use crate::window::cola_ripple;

pub(crate) const ALL: [CosineWindow; 7] = [
    CosineWindow::HANN,
    CosineWindow::HAMMING,
    CosineWindow::BLACKMAN,
    CosineWindow::BLACKMAN_HARRIS,
    CosineWindow::NUTTALL,
    CosineWindow::BLACKMAN_HARRIS_SQUARED,
    CosineWindow::RECTANGULAR,
];

#[test]
fn periodic_hann_starts_at_zero_and_peaks_at_the_centre() {
    let w = CosineWindow::HANN.coefficients(8);
    assert_eq!(w.len(), 8);
    assert!(w[0].abs() < 1e-15, "first point is zero");
    assert!((w[4] - 1.0).abs() < 1e-15, "centre reaches unity");
    // Periodic: the last point is not zero, which distinguishes it from the symmetric form.
    assert!(w[7] > 0.0);
}

/// The overlaps are the table of `cola_overlap`'s doc, `2K - 1` rounded up to a power of two, and
/// the rule is tight: each window is flat at its own overlap and ripples at half of it. A
/// `cola_overlap` that answered 16 for everything would pass the first half.
#[test]
fn the_cola_rule_is_tight_and_matches_the_table() {
    let table = [
        (CosineWindow::RECTANGULAR, 1),
        (CosineWindow::HANN, 4),
        (CosineWindow::HAMMING, 4),
        (CosineWindow::BLACKMAN, 8),
        (CosineWindow::BLACKMAN_HARRIS, 8),
        (CosineWindow::NUTTALL, 8),
        (CosineWindow::BLACKMAN_HARRIS_SQUARED, 16),
    ];
    for (w, expected) in table {
        let overlap = w.cola_overlap();
        assert_eq!(overlap, expected, "{}-term", w.term_count());
        let flat = cola_ripple(&w, 64, overlap);
        assert!(
            flat < 1e-12,
            "{}-term window is not flat at its own {overlap}x: {flat:.2e}",
            w.term_count()
        );
        if overlap > 1 {
            let looser = cola_ripple(&w, 64, overlap / 2);
            assert!(
                looser > 1e-3,
                "{}-term window claims {overlap}x, but {}x is already flat ({looser:.2e})",
                w.term_count(),
                overlap / 2
            );
        }
    }
}

/// `coherent_gain` is `a0` and the measured mean, at any size.
#[test]
fn coherent_gain_is_the_measured_mean_at_any_size() {
    for w in ALL {
        for size in [64usize, 1024] {
            let measured = w.coefficients(size).iter().sum::<f64>() / size as f64;
            let claimed = w.coherent_gain();
            assert!(
                (measured - claimed).abs() < 1e-14,
                "{}-term at n={size}: claims {claimed}, measures {measured}",
                w.term_count()
            );
        }
    }
    // The figures themselves, from the coefficients: Hann 1/2, Hamming 0.54, Blackman 0.42.
    assert_eq!(CosineWindow::HANN.coherent_gain(), 0.5);
    assert_eq!(CosineWindow::HAMMING.coherent_gain(), 0.54);
    assert_eq!(CosineWindow::BLACKMAN.coherent_gain(), 0.42);
}

/// No window overshoots unity or goes negative: one that did would amplify the frame it tapers.
#[test]
fn no_window_overshoots_or_goes_negative() {
    for w in ALL {
        for &v in &w.coefficients(128) {
            assert!(
                (-1e-15..=1.0 + 1e-15).contains(&v),
                "{}-term produced {v}, outside [0, 1]",
                w.term_count()
            );
        }
    }
}

/// `centred` is `at` shifted half a period, and repeats with period 1 outside `[-0.5, 0.5]`.
#[test]
fn centred_is_the_periodic_window_shifted_half_a_period() {
    for w in ALL {
        for i in 0..=40 {
            let x = f64::from(i) / 40.0 - 0.5;
            assert!(
                (w.centred(x) - w.value_at(x + 0.5)).abs() < 1e-14,
                "{w:?} at {x}"
            );
            assert!(
                (w.centred(x + 1.0) - w.centred(x)).abs() < 1e-13,
                "{w:?} at {x} + 1"
            );
            assert!(
                (w.centred(x - 3.0) - w.centred(x)).abs() < 1e-13,
                "{w:?} at {x} - 3"
            );
        }
    }
    assert!(CosineWindow::BLACKMAN.centred(0.5).abs() < 1e-15);
    assert!(CosineWindow::BLACKMAN.centred(-0.5).abs() < 1e-15);
    assert!((CosineWindow::BLACKMAN.centred(0.0) - 1.0).abs() < 1e-15);
}

/// `RECTANGULAR` is exactly the identity.
#[test]
fn rectangular_is_the_identity() {
    assert_eq!(CosineWindow::RECTANGULAR.coefficients(5), vec![1.0; 5]);
    assert_eq!(CosineWindow::RECTANGULAR.coherent_gain(), 1.0);
}

/// Equality is by coefficients, not by slice address.
#[test]
fn windows_compare_by_their_coefficients() {
    assert_eq!(CosineWindow::new(&[0.5, 0.5]), CosineWindow::HANN);
    assert_ne!(CosineWindow::HANN, CosineWindow::HAMMING);
    assert_eq!(CosineWindow::default(), CosineWindow::HANN);
}

/// A window with no terms, or a NaN or an infinity among them, is refused.
#[test]
#[should_panic(expected = "at least one coefficient")]
fn a_window_with_no_terms_is_refused() {
    let _ = CosineWindow::new(&[]);
}

#[test]
#[should_panic(expected = "terms are finite")]
fn a_nan_term_is_refused() {
    let _ = CosineWindow::new(&[0.5, f64::NAN]);
}

#[test]
#[should_panic(expected = "terms are finite")]
fn an_infinite_term_is_refused() {
    let _ = CosineWindow::new(&[f64::INFINITY]);
}

/// Blackman-Harris squared is the square of the four-term window at every phase, from the
/// published coefficients 0.35875, 0.48829, 0.14128, 0.01168: at `n = 64` the peak is
/// `(a + b + c + d)^2 = 1`, the start is `(a - b + c - d)^2`, about `3.6e-9`, and a quarter in,
/// where the cosines at `pi/2` leave `(a - c)^2`, it is `0.21747^2 = 0.047293`.
#[test]
fn blackman_harris_squared_is_the_square_of_blackman_harris() {
    let n = 64;
    let w = CosineWindow::BLACKMAN_HARRIS_SQUARED.coefficients(n);
    assert_eq!(CosineWindow::BLACKMAN_HARRIS_SQUARED.term_count(), 7);
    assert!((w[n / 2] - 1.0).abs() < 1e-14, "peak {}", w[n / 2]);
    assert!(w[0] < 1e-8, "start {}", w[0]);
    assert!((w[n / 4] - 0.047_293).abs() < 1e-6, "quarter {}", w[n / 4]);
    for (x, &got) in w.iter().enumerate() {
        let t = core::f64::consts::TAU * x as f64 / n as f64;
        let bh =
            0.35875 - 0.48829 * t.cos() + 0.14128 * (2.0 * t).cos() - 0.01168 * (3.0 * t).cos();
        assert!((got - bh * bh).abs() < 1e-14, "tap {x}");
    }
}

/// The squares of the `f32` Hann coefficients overlap-add at 4x to the constant `3/2`.
/// `w^2 = 3/8 - cos(t)/2 + cos(2t)/8`, and four quarter-period shifts cancel both cosines.
/// Each `f32` coefficient is off its design by at most half an ulp, `2^-25` for a value in
/// `[0.5, 1]` and less below, so a square is off by at most `2 * 2^-25` (`w <= 1`) and the
/// four overlapping squares by `4 * 2^-24 = 2^-22`. The sum is taken in `f64` over the
/// widened coefficients, so the accumulation adds nothing.
#[test]
fn f32_hann_squares_overlap_add_to_three_halves_within_the_rounding_of_the_taps() {
    let size = 2048;
    let hop = size / 4;
    let taps: Vec<f32> = CosineWindow::HANN
        .coefficients(size)
        .into_iter()
        .map(f32::from_design)
        .collect();
    let bound = 2f64.powi(-22);
    let mut worst = 0.0f64;
    for i in 0..hop {
        let sum: f64 = (0..4)
            .map(|k| f64::from(taps[i + k * hop]))
            .map(|w| w * w)
            .sum();
        worst = worst.max((sum - 1.5).abs());
    }
    assert!(worst < bound, "worst {worst:e} vs bound {bound:e}");
}

/// The magnitude of the DTFT of the periodic table of `window`, `size` taps, at `bins` bins (a
/// frequency of `bins / size` cycles a sample), summed directly.
fn magnitude(window: &CosineWindow, size: usize, bins: f64) -> f64 {
    let (mut re, mut im) = (0.0, 0.0);
    for (n, w) in window.coefficients(size).into_iter().enumerate() {
        let angle = core::f64::consts::TAU * bins * n as f64 / size as f64;
        re += w * angle.cos();
        im -= w * angle.sin();
    }
    re.hypot(im)
}

/// The level, in dB under the peak, of the highest sidelobe of the window's transform: the largest
/// magnitude from `from` bins (past the main lobe) to `to`, over the magnitude at 0, on a grid of
/// sixteenths of a bin.
fn peak_sidelobe_db(window: &CosineWindow, from: f64, to: f64) -> f64 {
    let size = 512;
    let dc = magnitude(window, size, 0.0);
    let mut top = 0.0f64;
    let mut bins = from;
    while bins <= to {
        top = top.max(magnitude(window, size, bins));
        bins += 1.0 / 16.0;
    }
    20.0 * (top / dc).log10()
}

/// **The published coefficients**: the Nuttall window is `0.3635819, 0.4891775, 0.1365995,
/// 0.0106411` and the flat-top `0.21557895, 0.41663158, 0.277263158, 0.083578947, 0.006947368`
/// (scipy's, from Nuttall 1981 and D'Antona and Ferrero 2006). Each peaks at 1 (their sum) at the
/// middle, and the ends are the alternating sum: `3.628e-4` and `-4.2105e-4`.
#[test]
fn nuttall_and_flat_top_have_the_published_coefficients() {
    let nuttall = CosineWindow::NUTTALL;
    assert_eq!(nuttall.term_count(), 4);
    assert!((nuttall.value_at(0.5) - 1.0).abs() < 1e-7);
    assert!(
        (nuttall.value_at(0.0) - (0.3635819 - 0.4891775 + 0.1365995 - 0.0106411)).abs() < 1e-15
    );
    assert!((nuttall.value_at(0.0) - 3.628e-4).abs() < 1e-9);
    assert_eq!(nuttall.coherent_gain(), 0.3635819);
    let flat = CosineWindow::FLAT_TOP;
    assert_eq!(flat.term_count(), 5);
    assert!((flat.value_at(0.5) - 1.0).abs() < 1e-8);
    let ends = 0.21557895 - 0.41663158 + 0.277263158 - 0.083578947 + 0.006947368;
    assert!((flat.value_at(0.0) - ends).abs() < 1e-15);
    assert!((flat.value_at(0.0) + 4.2105e-4).abs() < 1e-8);
    assert_eq!(flat.coherent_gain(), 0.21557895);
}

/// **The sidelobes are the published ones.** Harris (1978) gives the four-term Blackman-Harris a
/// highest sidelobe 92 dB under the peak; the minimum four-term Nuttall window of the same family has
/// 98 dB (Heinzel et al. 2002 list 98.1), and both main lobes end at 4 bins. Measured on a table of
/// 512, from 4 to 40 bins, to half a dB.
#[test]
fn nuttall_has_a_peak_sidelobe_of_minus_98_db_and_blackman_harris_minus_92() {
    let bh = peak_sidelobe_db(&CosineWindow::BLACKMAN_HARRIS, 4.0, 40.0);
    assert!((bh + 92.0).abs() < 0.5, "{bh}");
    let nuttall = peak_sidelobe_db(&CosineWindow::NUTTALL, 4.0, 40.0);
    assert!((nuttall + 98.0).abs() < 0.5, "{nuttall}");
    assert!(nuttall < bh - 5.0);
}

/// **The flat-top window's scalloping loss is under 0.01 dB**: the transform's magnitude at any
/// frequency from a bin's centre to half a bin off it stays within 0.01 dB of its peak. The
/// loss of Hann at half a bin is 1.42 dB (Harris 1978), and of Blackman-Harris 0.83 dB, measured the
/// same way.
#[test]
fn the_flat_top_window_reads_a_sinusoid_to_a_hundredth_of_a_decibel_between_bins() {
    let size = 512;
    let loss = |w: &CosineWindow, bins: f64| {
        20.0 * (magnitude(w, size, bins) / magnitude(w, size, 0.0)).log10()
    };
    for step in 0..=50 {
        let bins = f64::from(step) / 100.0;
        let l = loss(&CosineWindow::FLAT_TOP, bins);
        assert!(l.abs() < 0.01, "{bins} bins: {l} dB");
    }
    assert!((loss(&CosineWindow::HANN, 0.5) + 1.42).abs() < 0.01);
    assert!((loss(&CosineWindow::BLACKMAN_HARRIS, 0.5) + 0.83).abs() < 0.01);
}

/// The flat-top window's main lobe is ten bins wide from null to null, and its highest sidelobe is 93
/// dB under the peak: what the doc says.
#[test]
fn the_flat_tops_main_lobe_and_sidelobes_are_as_documented() {
    let size = 512;
    let w = CosineWindow::FLAT_TOP;
    let dc = magnitude(&w, size, 0.0);
    assert!(magnitude(&w, size, 5.0) / dc < 1e-9, "no null at 5 bins");
    assert!(magnitude(&w, size, 3.0) / dc > 0.1);
    let sidelobe = peak_sidelobe_db(&w, 5.0, 40.0);
    assert!((sidelobe + 93.0).abs() < 0.5, "{sidelobe}");
    let minus_3 = 20.0 * (magnitude(&w, size, 1.875) / dc).log10();
    assert!((minus_3 + 3.0103).abs() < 0.1, "{minus_3}");
}

/// The flat-top window dips below zero beside its ends, to -0.0706, and is flat under overlap-add of
/// its square at 16, the rule's overlap for five terms (the harmonics of `w^2` run to the eighth).
#[test]
fn the_flat_top_dips_negative_and_is_cola_at_sixteen() {
    let table = CosineWindow::FLAT_TOP.coefficients(4096);
    let min = table.iter().copied().fold(f64::MAX, f64::min);
    assert!((min + 0.0706).abs() < 1e-4, "{min}");
    assert_eq!(CosineWindow::FLAT_TOP.cola_overlap(), 16);
    assert!(cola_ripple(&CosineWindow::FLAT_TOP, 64, 16) < 1e-12);
}
