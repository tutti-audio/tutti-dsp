use realfft::RealFftPlanner;
use tutti_dsp_fixtures::sine;
use tutti_dsp_window::{CosineWindow, Window};
use tutti_spectrum::{ColumnCount, ColumnIndex, FrameCount};
use tutti_test_support::range_contract::{RangeContract, check_range_contract};
use tutti_units::{Hz, SampleRate, Samples};

use super::*;
use crate::StretchFactor;

const RATE: f64 = 48_000.0;

fn geometry(length: usize, hop: usize) -> StftGeometry {
    StftGeometry::new(
        SampleRate::new(RATE).unwrap(),
        WindowLength::new(Samples::new(length)).unwrap(),
        HopSize::new(Samples::new(hop)).unwrap(),
    )
}

const WINDOWS: [CosineWindow; 5] = [
    CosineWindow::RECTANGULAR,
    CosineWindow::HANN,
    CosineWindow::HAMMING,
    CosineWindow::BLACKMAN,
    CosineWindow::BLACKMAN_HARRIS,
];

/// A window length and a hop are at least one sample and never clamp; the stretch is within 0.25
/// and 4 and never clamps.
#[test]
fn the_range_checked_types_keep_the_range_checked_shape() {
    let samples = |n: usize| Samples::new(n);
    check_range_contract(&RangeContract {
        new: WindowLength::new,
        get: WindowLength::get,
        valid: &[samples(1), samples(1_024), samples(1 << 20)],
        invalid: &[samples(0)],
    });
    check_range_contract(&RangeContract {
        new: HopSize::new,
        get: HopSize::get,
        valid: &[samples(1), samples(256)],
        invalid: &[samples(0)],
    });
    check_range_contract(&RangeContract {
        new: StretchFactor::new,
        get: StretchFactor::get,
        valid: &[0.25, 1.0, 2.5, 4.0],
        invalid: &[0.249, 4.001, 0.0, -1.0, f64::NAN, f64::INFINITY],
    });
}

/// Smith's COLA condition, derived: for each window the squared window at hop `length / overlap`
/// sums flat (to `f64` rounding) exactly when the overlap reaches the window's own, and the
/// geometry says so. The sum is computed here from the window, not from the geometry.
#[test]
fn a_geometry_is_cola_exactly_when_the_squared_window_sums_flat() {
    let length = 256;
    for window in WINDOWS {
        let w = window.coefficients(length);
        for overlap in [1, 2, 4, 8, 16] {
            let hop = length / overlap;
            let mut sums = vec![0.0f64; length];
            for m in 0..overlap {
                for (i, &v) in w.iter().enumerate() {
                    sums[(i + m * hop) % length] += v * v;
                }
            }
            let flat = sums.iter().all(|&s| (s - sums[0]).abs() < 1e-12);
            let g = geometry(length, hop).with_window(window);
            assert_eq!(g.is_cola(), flat, "{window:?} at overlap {overlap}");
            assert_eq!(ColaGeometry::try_from(g).is_ok(), flat);
        }
    }
}

#[test]
fn a_geometry_that_is_not_cola_is_refused_by_name() {
    let hop_past_window = ColaGeometry::try_from(geometry(256, 512));
    assert_eq!(
        hop_past_window,
        Err(StftError::HopExceedsWindow {
            length: Samples::new(256),
            hop: Samples::new(512)
        })
    );
    // A hop that does not divide the length.
    let uneven = ColaGeometry::try_from(geometry(256, 100)).unwrap_err();
    assert!(matches!(
        uneven,
        StftError::NotConstantOverlapAdd { overlap: 4, .. }
    ));
    // Blackman at the overlap of Hann.
    let blackman = geometry(256, 64).with_window(CosineWindow::BLACKMAN);
    assert!(matches!(
        ColaGeometry::try_from(blackman),
        Err(StftError::NotConstantOverlapAdd { overlap: 8, .. })
    ));
    assert!(ColaGeometry::try_from(geometry(256, 32).with_window(CosineWindow::BLACKMAN)).is_ok());
    // The message names the overlap the window needs.
    assert!(uneven.to_string().contains("overlap of 4"));
    // The geometry comes back out unchanged.
    let g = geometry(256, 64);
    assert_eq!(StftGeometry::from(ColaGeometry::try_from(g).unwrap()), g);
}

/// A real signal of `n` samples has `floor(n / 2) + 1` bins.
#[test]
fn the_bins_of_a_real_transform_count_to_nyquist() {
    assert_eq!(
        geometry(1_024, 256).bins(),
        ColumnCount::of_real_dft(Samples::new(1_024))
    );
    assert_eq!(geometry(1_024, 256).bins().get(), 513);
    assert_eq!(geometry(7, 1).bins().get(), 4);
    assert_eq!(geometry(1, 1).bins().get(), 1);
}

/// `bin_of` is `f * N / fs`, `frequency_of` its inverse, and the centre of bin `k` is `k * fs / N`.
#[test]
fn a_bin_and_its_frequency_are_related_by_the_window_length_and_the_rate() {
    let g = geometry(1_024, 256);
    assert_eq!(g.bin_frequency(ColumnIndex::new(32)), Hz::new(1_500.0));
    assert_eq!(g.bin_of(Hz::new(1_500.0)), 32.0);
    assert_eq!(g.bin_frequency(ColumnIndex::new(512)), Hz::new(RATE / 2.0));
    for f in [0.0, 1.0, 440.0, 1_234.5, 23_999.0] {
        let back = g.frequency_of(g.bin_of(Hz::new(f))).get();
        assert!(
            (back - f).abs() <= 1e-9 * f.max(1.0),
            "{f} came back as {back}"
        );
    }
    // A frequency half a bin up falls half way between two numbers.
    assert_eq!(g.bin_of(Hz::new(1_500.0 + RATE / 2_048.0)), 32.5);
}

/// A sine of amplitude `A` on bin `k` is, in the windowed transform, `A / 2 * magnitude_gain` at
/// bin `k` and nowhere else above the window's sidelobes (a cosine window of `K` terms is
/// `K - 1` bins wide, so beyond that it is zero to rounding); a sine between bins peaks at the
/// bin `bin_of` rounds to.
#[test]
fn a_sine_lands_on_its_bin_at_the_gain_of_the_window() {
    let length = 1_024;
    let fft = RealFftPlanner::<f64>::new().plan_fft_forward(length);
    let spectrum = |g: StftGeometry, f: Hz| {
        let w = g.window_coefficients::<f64>();
        let mut frame: Vec<f64> = sine(length, f, g.sample_rate())
            .iter()
            .zip(&w)
            .map(|(x, w)| 0.8 * x * w)
            .collect();
        let mut bins = fft.make_output_vec();
        fft.process(&mut frame, &mut bins).unwrap();
        bins.iter().map(|b| b.norm()).collect::<Vec<_>>()
    };
    for window in WINDOWS {
        let g = geometry(length, 256).with_window(window);
        // On a bin: the figure and the silence beyond the main lobe.
        let on = spectrum(g, g.bin_frequency(ColumnIndex::new(100)));
        let peak = 0.8 / 2.0 * g.magnitude_gain();
        assert!(
            (on[100] - peak).abs() < 1e-9 * peak,
            "{window:?}: {} vs {peak}",
            on[100]
        );
        let lobe = window.terms();
        for (k, &m) in on.iter().enumerate() {
            if k.abs_diff(100) >= lobe {
                assert!(m < 1e-9 * peak, "{window:?}: bin {k} holds {m}");
            }
        }
        // Between bins: the largest bin is the nearest one.
        for (f_bin, nearest) in [(100.3, 100), (100.7, 101), (333.49, 333)] {
            let f = g.frequency_of(f_bin);
            assert_eq!(g.bin_of(f).round() as usize, nearest);
            let m = spectrum(g, f);
            let largest = (0..m.len()).max_by(|&a, &b| m[a].total_cmp(&m[b])).unwrap();
            assert_eq!(largest, nearest, "{window:?} at bin {f_bin}");
        }
    }
}

/// `magnitude_gain` is the sum of the window's coefficients: `N * a0` for a cosine window.
#[test]
fn the_magnitude_gain_is_the_sum_of_the_window() {
    for window in WINDOWS {
        let g = geometry(512, 128).with_window(window);
        let sum: f64 = g.window_coefficients::<f64>().iter().sum();
        assert!((g.magnitude_gain() - sum).abs() < 1e-9, "{window:?}");
    }
    // The coefficients cross into `f32` once, from the `f64` design.
    let g = geometry(8, 2);
    let narrow = g.window_coefficients::<f32>();
    let wide = g.window_coefficients::<f64>();
    assert!(narrow.iter().zip(&wide).all(|(&n, &w)| n == w as f32));
    assert_eq!(narrow.len(), 8);
}

/// `frames_for` is `(len - length) / hop + 1` whole frames, none when the signal is shorter than
/// a window; a synthesis of them spans `(frames - 1) * hop + length`, never past the signal.
#[test]
fn the_frames_over_a_signal_and_the_span_of_their_synthesis_are_counted() {
    let g = geometry(1_024, 256);
    assert_eq!(g.frames_for(Samples::new(1_023)), FrameCount::new(0));
    assert_eq!(g.frames_for(Samples::new(1_024)), FrameCount::new(1));
    assert_eq!(g.frames_for(Samples::new(1_279)), FrameCount::new(1));
    assert_eq!(g.frames_for(Samples::new(1_280)), FrameCount::new(2));
    assert_eq!(g.output_len(FrameCount::new(0)), Samples::new(0));
    assert_eq!(g.output_len(FrameCount::new(1)), Samples::new(1_024));
    assert_eq!(
        g.output_len(FrameCount::new(5)),
        Samples::new(4 * 256 + 1_024)
    );
    for len in [1_024, 1_500, 5_000, 9_999] {
        let frames = g.frames_for(Samples::new(len));
        assert!(g.output_len(frames).get() <= len);
        assert!(g.output_len(FrameCount::new(frames.get() + 1)).get() > len);
    }
}

/// An analysis then a synthesis waits for one whole window.
#[test]
fn the_latency_is_one_window() {
    assert_eq!(
        geometry(1_024, 256).latency().samples(),
        Samples::new(1_024)
    );
    assert_eq!(geometry(3, 1).latency().samples(), Samples::new(3));
}
