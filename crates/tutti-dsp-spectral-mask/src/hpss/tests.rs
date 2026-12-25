use tutti_dsp_fixtures::{noise, sine};
use tutti_dsp_stft::{HopSize, StftGeometry, WindowLength, analyze};
use tutti_dsp_window::CosineWindow;
use tutti_spectrum::{Complex, magnitude};
use tutti_test_support::range_contract::{RangeContract, check_range_contract};
use tutti_units::{Hz, SampleRate, Samples};

use super::*;

fn grid<F: Real>(frames: usize, bins: usize, value: impl Fn(usize, usize) -> f64) -> Grid<F, Bin> {
    let data = (0..frames)
        .flat_map(|f| (0..bins).map(move |b| (f, b)))
        .map(|(f, b)| F::from_design(value(f, b)))
        .collect();
    Grid::new(data, ColumnCount::new(bins)).unwrap()
}

fn cell(frame: usize, bin: usize) -> (FrameIndex, ColumnIndex<Bin>) {
    (FrameIndex::new(frame), ColumnIndex::new(bin))
}

fn kernel(length: usize) -> KernelLength {
    KernelLength::new(length).unwrap()
}

fn config(time: usize, frequency: usize, rule: MaskRule) -> HpssConfig {
    HpssConfig::new(kernel(time), kernel(frequency), rule)
}

fn margin(beta: f64) -> Margin {
    Margin::new(beta).unwrap()
}

fn power(p: f64) -> Power {
    Power::new(p).unwrap()
}

/// The magnitudes of the STFT of `signal` at 1024 / 256 under a Hann window.
fn magnitudes_of(signal: &[f64]) -> Grid<f64, Bin> {
    let geometry = StftGeometry::new(
        SampleRate::new(48_000.0).unwrap(),
        WindowLength::new(Samples::new(1_024)).unwrap(),
        HopSize::new(Samples::new(256)).unwrap(),
    )
    .with_window(CosineWindow::HANN);
    analyze(geometry, signal).map(|bin: &Complex<f64>| magnitude(*bin))
}

/// A window length is odd: an even one has no middle value.
#[test]
fn a_kernel_length_is_odd() {
    check_range_contract(&RangeContract {
        new: KernelLength::new,
        get: KernelLength::get,
        valid: &[1, 3, 17, 4_095],
        invalid: &[0, 2, 16, 4_096],
    });
    assert_eq!(kernel(17).half(), 8);
    assert_eq!(KernelLength::ONE.half(), 0);
}

/// A margin is at least 1 and a power is positive; neither clamps.
#[test]
fn a_margin_and_a_power_refuse_what_they_cannot_hold() {
    check_range_contract(&RangeContract {
        new: Margin::new,
        get: Margin::get,
        valid: &[1.0, 1.5, 1_000.0],
        invalid: &[0.999, 0.0, -1.0, 1_000.001, f64::NAN, f64::INFINITY],
    });
    check_range_contract(&RangeContract {
        new: Power::new,
        get: Power::get,
        valid: &[0.1, 1.0, 2.0, 16.0],
        invalid: &[0.0, -2.0, 16.001, f64::NAN, f64::INFINITY],
    });
    assert_eq!(Margin::NONE.get(), 1.0);
    assert_eq!(Power::WIENER.get(), 2.0);
}

/// The median of a row with one outlier removes it (the median's definition): a window of 5
/// frames over a bin of ones with one 100.
#[test]
fn the_median_along_time_removes_an_outlier() {
    let magnitudes = grid::<f64>(9, 2, |f, b| if f == 4 && b == 0 { 100.0 } else { 1.0 });
    let mut out = Grid::filled(0.0, magnitudes.frames(), magnitudes.columns());
    median_along_time(magnitudes.as_view(), kernel(5), out.as_view_mut()).unwrap();
    assert!(out.as_slice().iter().all(|&v| v == 1.0));
}

/// The window of the median along frequency is cut short at the edges: the median of the values
/// that are there, by hand.
#[test]
fn the_median_along_frequency_cuts_its_window_short_at_the_edges() {
    let magnitudes = grid::<f64>(1, 5, |_, b| [10.0, 1.0, 2.0, 3.0, 100.0][b]);
    let mut out = Grid::filled(0.0, magnitudes.frames(), magnitudes.columns());
    median_along_frequency(magnitudes.as_view(), kernel(3), out.as_view_mut()).unwrap();
    // {10, 1} -> 5.5, {10, 1, 2} -> 2, {1, 2, 3} -> 2, {2, 3, 100} -> 3, {3, 100} -> 51.5.
    assert_eq!(out.as_slice(), [5.5, 2.0, 2.0, 3.0, 51.5]);
}

/// The same cut at the first and last frame, along time, and a window of one is the identity.
#[test]
fn the_median_along_time_cuts_its_window_short_at_the_edges() {
    let magnitudes = grid::<f64>(5, 1, |f, _| [10.0, 1.0, 2.0, 3.0, 100.0][f]);
    let mut out = Grid::filled(0.0, magnitudes.frames(), magnitudes.columns());
    median_along_time(magnitudes.as_view(), kernel(3), out.as_view_mut()).unwrap();
    assert_eq!(out.as_slice(), [5.5, 2.0, 2.0, 3.0, 51.5]);
    median_along_time(magnitudes.as_view(), KernelLength::ONE, out.as_view_mut()).unwrap();
    assert_eq!(out.as_slice(), magnitudes.as_slice());
}

/// The soft mask of H = 2 and P = 1: `H^p / (H^p + P^p)` at p = 2 (Wiener) is 4/5, at p = 3 it
/// is 8/9, at p = 1 it is 2/3 (the closed form).
#[test]
fn a_soft_mask_is_the_wiener_ratio_of_powers() {
    for (p, harmonic) in [
        (1.0, 2.0 / 3.0),
        (2.0, 0.8),
        (3.0, 8.0 / 9.0),
        (0.5, 2.0f64.sqrt() / (1.0 + 2.0f64.sqrt())),
    ] {
        let (h, perc) = mask_pair(2.0, 1.0, MaskRule::Soft(power(p)));
        assert!((h - harmonic).abs() < 1e-12, "p = {p}: {h}");
        assert!((perc - (1.0 - harmonic)).abs() < 1e-12, "p = {p}: {perc}");
        let (h, perc) = mask_pair(1.0, 2.0, MaskRule::Soft(power(p)));
        assert!((perc - harmonic).abs() < 1e-12 && (h - (1.0 - harmonic)).abs() < 1e-12);
    }
}

/// A bin with nothing in either part is split in half, and a huge magnitude does not overflow.
#[test]
fn a_soft_mask_of_nothing_is_a_half_and_never_overflows() {
    assert_eq!(mask_pair(0.0, 0.0, MaskRule::default()), (0.5, 0.5));
    let (h, p) = mask_pair(1e300, 1e299, MaskRule::Soft(power(16.0)));
    assert!(h.is_finite() && p.is_finite() && (h + p - 1.0).abs() < 1e-12);
    assert_eq!(mask_pair(1.0, 0.0, MaskRule::default()), (1.0, 0.0));
}

/// The soft masks sum to 1 at every bin of a noisy spectrogram, at every power, in both floats
/// (the invariant of the Wiener form).
#[test]
fn the_soft_masks_sum_to_one() {
    let draws = noise(40 * 64, 3);
    let magnitudes = grid::<f64>(40, 64, |f, b| draws[f * 64 + b].abs());
    for p in [0.5, 1.0, 2.0, 3.0, 8.0] {
        let masks =
            hpss_masks(magnitudes.as_view(), config(7, 9, MaskRule::Soft(power(p)))).unwrap();
        for (&h, &perc) in masks
            .harmonic
            .as_slice()
            .iter()
            .zip(masks.percussive.as_slice())
        {
            assert!((h + perc - 1.0).abs() < 1e-12, "p = {p}: {h} + {perc}");
            assert!((0.0..=1.0).contains(&h) && (0.0..=1.0).contains(&perc));
        }
        assert!(masks.residual().as_slice().iter().all(|&r| r < 1e-12));
    }
    let single = grid::<f32>(40, 64, |f, b| draws[f * 64 + b].abs());
    let masks = hpss_masks(single.as_view(), HpssConfig::default()).unwrap();
    for (&h, &perc) in masks
        .harmonic
        .as_slice()
        .iter()
        .zip(masks.percussive.as_slice())
    {
        assert!((h + perc - 1.0).abs() < 1e-6, "{h} + {perc}");
    }
}

/// A binary mask at no margin is a partition: the larger of the two wins, and a tie is
/// percussive. Above 1 the bins between the two are the residual, and the three sum to 1.
#[test]
fn a_binary_mask_is_a_partition_and_a_margin_leaves_a_residual() {
    let none = MaskRule::Binary(Margin::NONE);
    assert_eq!(mask_pair(3.0, 2.0, none), (1.0, 0.0));
    assert_eq!(mask_pair(2.0, 3.0, none), (0.0, 1.0));
    assert_eq!(mask_pair(2.0, 2.0, none), (0.0, 1.0));
    let two = MaskRule::Binary(margin(2.0));
    assert_eq!(mask_pair(5.0, 2.0, two), (1.0, 0.0));
    assert_eq!(mask_pair(2.0, 5.0, two), (0.0, 1.0));
    // 3 against 2 is under a factor of 2 either way.
    assert_eq!(mask_pair(3.0, 2.0, two), (0.0, 0.0));
    assert_eq!(mask_pair(2.0, 4.0, two), (0.0, 1.0));
    // Exactly a factor of 2 is not above it; the harmonic side is strict, the percussive side not.
    assert_eq!(mask_pair(4.0, 2.0, two), (0.0, 0.0));
    assert_eq!(mask_pair(4.1, 2.0, two), (1.0, 0.0));

    let magnitudes = grid::<f64>(9, 9, |f, b| 1.0 + ((f * 3 + b * 5) % 7) as f64);
    let masks = hpss_masks(magnitudes.as_view(), config(3, 3, two)).unwrap();
    let residual = masks.residual();
    for ((&h, &p), &r) in masks
        .harmonic
        .as_slice()
        .iter()
        .zip(masks.percussive.as_slice())
        .zip(residual.as_slice())
    {
        assert!(h == 0.0 || h == 1.0);
        assert!(p == 0.0 || p == 1.0);
        assert!(h + p <= 1.0, "a bin is not both");
        assert_eq!(h + p + r, 1.0);
    }
    assert!(residual.as_slice().contains(&1.0), "the margin leaves some");
}

/// A spectrogram with a ridge along time (a partial) is harmonic there, and a ridge along
/// frequency (a click) is percussive there: the analytic split of the two median filters.
#[test]
fn a_ridge_along_time_is_harmonic_and_along_frequency_percussive() {
    let magnitudes = grid::<f64>(41, 41, |f, b| {
        f64::from(b == 10) * 2.0 + f64::from(f == 30) * 3.0
    });
    for rule in [MaskRule::default(), MaskRule::Binary(Margin::NONE)] {
        let masks = hpss_masks(magnitudes.as_view(), config(9, 9, rule)).unwrap();
        // Away from the click, the partial is all harmonic.
        assert_eq!(masks.harmonic[cell(10, 10)], 1.0);
        assert_eq!(masks.percussive[cell(10, 10)], 0.0);
        // Away from the partial, the click is all percussive.
        assert_eq!(masks.percussive[cell(30, 25)], 1.0);
        assert_eq!(masks.harmonic[cell(30, 25)], 0.0);
    }
}

/// A stationary sinusoid goes to the harmonic part: a steady sine's STFT has the same
/// magnitudes in every frame (the oracle is the sine).
#[test]
fn a_stationary_sinusoid_is_harmonic() {
    let rate = SampleRate::new(48_000.0).unwrap();
    // Bin 40 of a 1024-point transform at 48 kHz.
    let signal = sine(16_384, Hz::new(40.0 * 48_000.0 / 1_024.0), rate);
    let magnitudes = magnitudes_of(&signal);
    let masks = hpss_masks(magnitudes.as_view(), HpssConfig::default()).unwrap();
    for frame in 8..magnitudes.frames().get() - 8 {
        assert!(
            masks.harmonic[cell(frame, 40)] > 0.999,
            "frame {frame}: {}",
            masks.harmonic[cell(frame, 40)]
        );
        assert!(masks.percussive[cell(frame, 40)] < 0.001);
    }
}

/// An impulse goes to the percussive part: it is a flat magnitude across the bins of the few frames
/// it falls in.
#[test]
fn an_impulse_is_percussive() {
    let mut signal = vec![0.0f64; 16_384];
    signal[8_192 + 512] = 1.0;
    let magnitudes = magnitudes_of(&signal);
    let masks = hpss_masks(magnitudes.as_view(), HpssConfig::default()).unwrap();
    // The frame that holds the impulse at the middle of its window.
    let frame = 8_192 / 256;
    assert!(
        magnitudes[cell(frame, 100)] > 0.9,
        "the window is 1 at its middle"
    );
    for bin in 0..512 {
        assert!(
            masks.percussive[cell(frame, bin)] > 0.999,
            "bin {bin}: {}",
            masks.percussive[cell(frame, bin)]
        );
        assert!(masks.harmonic[cell(frame, bin)] < 0.001);
    }
}

/// The offline functions name a negative or non-finite magnitude, and a wrong shape; nothing is
/// written.
#[test]
fn a_bad_input_is_a_named_error() {
    let mut nan = grid::<f32>(6, 4, |_, _| 1.0);
    *nan.get_mut(FrameIndex::new(3), ColumnIndex::new(2))
        .unwrap() = f32::NAN;
    assert_eq!(
        hpss_masks(nan.as_view(), HpssConfig::default()).unwrap_err(),
        MaskError::NotAMagnitude { frame: 3, bin: 2 }
    );
    let mut negative = grid::<f64>(6, 4, |_, _| 1.0);
    *negative
        .get_mut(FrameIndex::new(5), ColumnIndex::new(0))
        .unwrap() = -0.5;
    let mut out = Grid::filled(7.0, negative.frames(), negative.columns());
    assert_eq!(
        median_along_frequency(negative.as_view(), kernel(3), out.as_view_mut()).unwrap_err(),
        MaskError::NotAMagnitude { frame: 5, bin: 0 }
    );
    assert!(out.as_slice().iter().all(|&v| v == 7.0));

    let clean = grid::<f64>(6, 4, |_, _| 1.0);
    let mut wrong = Grid::filled(0.0, FrameCount::new(6), ColumnCount::<Bin>::new(5));
    assert!(matches!(
        median_along_time(clean.as_view(), kernel(3), wrong.as_view_mut()),
        Err(MaskError::Shape(GridError::Width {
            expected: 4,
            found: 5,
            ..
        }))
    ));
    let mut short = Grid::filled(0.0, FrameCount::new(5), ColumnCount::<Bin>::new(4));
    assert!(matches!(
        median_along_time(clean.as_view(), kernel(3), short.as_view_mut()),
        Err(MaskError::Shape(GridError::Shape { .. }))
    ));
}

/// One frame's masks: the frames of a different width are refused and a non-magnitude is named.
#[test]
fn a_frame_of_masks_checks_its_shape_and_its_values() {
    let (h, p) = ([2.0f32, 1.0, 0.0], [1.0f32, 2.0, 0.0]);
    let (mut mh, mut mp) = ([9.0f32; 3], [9.0f32; 3]);
    mask_frame(
        Spectrum::new(&h),
        Spectrum::new(&p),
        MaskRule::Binary(Margin::NONE),
        SpectrumMut::new(&mut mh),
        SpectrumMut::new(&mut mp),
    )
    .unwrap();
    assert_eq!((mh, mp), ([1.0, 0.0, 0.0], [0.0, 1.0, 1.0]));

    let mut short = [9.0f32; 2];
    assert!(matches!(
        mask_frame(
            Spectrum::new(&h),
            Spectrum::new(&p),
            MaskRule::default(),
            SpectrumMut::new(&mut mh),
            SpectrumMut::new(&mut short),
        ),
        Err(MaskError::Shape(GridError::Width {
            expected: 3,
            found: 2,
            ..
        }))
    ));
    assert_eq!(short, [9.0, 9.0]);
    let bad = [1.0f32, f32::INFINITY, 0.0];
    assert_eq!(
        mask_frame(
            Spectrum::new(&bad),
            Spectrum::new(&p),
            MaskRule::default(),
            SpectrumMut::new(&mut mh),
            SpectrumMut::new(&mut mp),
        ),
        Err(MaskError::NotAMagnitude { frame: 0, bin: 1 })
    );
}

/// A `Param` of each separation setting: a clone reads what was stored, a number's cell is the
/// number and a window's is the values either side of its middle, and a write the type cannot hold
/// is refused.
#[cfg(feature = "param")]
#[test]
fn the_separation_settings_are_param_values() {
    use tutti_param::{Param, ParamValue, Stepped};

    fn carries<P: ParamValue + core::fmt::Debug>(start: P, next: P, cell: f64) {
        let control = Param::new(start);
        let reader = control.clone();
        control.store(next);
        assert_eq!(reader.load(), next);
        assert_eq!(next.to_cell(), cell);
        assert_eq!(P::checked_from_cell(cell), Some(next));
        assert_eq!(P::checked_from_cell(f64::NAN), None);
    }

    carries(Margin::NONE, margin(3.0), 3.0);
    assert_eq!(Margin::checked_from_cell(0.5), None);
    assert_eq!(Margin::from_cell(2000.0), Margin::MAX);
    let power = |p| Power::new(p).unwrap();
    carries(Power::WIENER, power(8.0), 8.0);
    assert_eq!(Power::checked_from_cell(17.0), None);
    assert_eq!(Power::from_cell(17.0), Power::MAX);

    carries(KernelLength::ONE, kernel(17), 8.0);
    assert_eq!(
        KernelLength::checked_from_cell(0.0),
        Some(KernelLength::ONE)
    );
    assert_eq!(KernelLength::checked_from_cell(1.5), None);
    assert_eq!(KernelLength::checked_from_cell(-1.0), None);
    assert_eq!(<KernelLength as Stepped>::COUNT, 1 << 20);
    let longest = kernel((1 << 21) - 1);
    assert_eq!(KernelLength::from_cell(1e12), longest);
    assert_eq!(kernel((1 << 21) + 1).to_step(), longest.to_step());
    assert_eq!(longest.to_step(), (1 << 20) - 1);

    carries(MaskKind::default(), MaskKind::Binary, 1.0);
    assert_eq!(MaskKind::from_cell(0.0), MaskKind::Soft);
    assert_eq!(MaskKind::checked_from_cell(2.0), None);
}

#[test]
fn a_mask_kind_and_its_numbers_make_the_rule_of_that_kind() {
    let (beta, p) = (margin(3.0), Power::new(8.0).unwrap());
    for (kind, rule) in [
        (MaskKind::Soft, MaskRule::Soft(p)),
        (MaskKind::Binary, MaskRule::Binary(beta)),
    ] {
        assert_eq!(kind.rule(beta, p), rule);
        assert_eq!(rule.kind(), kind);
    }
    assert_eq!(MaskKind::default(), MaskRule::default().kind());
}

#[cfg(feature = "stft")]
/// The network sorts: every input of zeros and ones of up to 16 rows comes out in order, which by
/// the 0-1 principle (Knuth, vol. 3, 5.3.4) is every input, and so do longer ones of noise.
#[test]
fn the_network_sorts_each_column() {
    for rows in 1..=16u32 {
        for first in (0..1u32 << rows).step_by(COLUMNS) {
            let mut block: Vec<[f32; COLUMNS]> = (0..rows)
                .map(|row| core::array::from_fn(|at| ((first + at as u32) >> row & 1) as f32))
                .collect();
            sort_columns(&mut block);
            assert!(
                block
                    .windows(2)
                    .all(|w| (0..COLUMNS).all(|i| w[0][i] <= w[1][i])),
                "{rows} rows from {first}"
            );
        }
    }
    let values = tutti_dsp_fixtures::noise(SORTED_ROWS * COLUMNS, 3);
    for rows in 17..=SORTED_ROWS {
        let mut block: Vec<[f64; COLUMNS]> = (0..rows)
            .map(|row| core::array::from_fn(|at| values[row * COLUMNS + at]))
            .collect();
        let mut want = block.clone();
        sort_columns(&mut block);
        for at in 0..COLUMNS {
            let mut column: Vec<f64> = want.iter().map(|r| r[at]).collect();
            column.sort_by(f64::total_cmp);
            want.iter_mut().zip(column).for_each(|(r, v)| r[at] = v);
        }
        assert_eq!(block, want, "{rows} rows");
    }
}

#[cfg(feature = "stft")]
/// The processor's medians are those of the offline filters, bit for bit: along frequency for
/// every window up to past the longest one sorted, over frames shorter and longer than it, and
/// across rows for every sorted length. Ties come from magnitudes in few steps.
#[test]
fn the_medians_taken_together_are_those_taken_one_by_one() {
    let values: Vec<f32> = tutti_dsp_fixtures::noise(SORTED_ROWS * 200, 5)
        .iter()
        .map(|x| (x.abs() * 8.0).floor() as f32 / 8.0)
        .collect();
    let mut scratch = vec![0.0f32; 512];
    for bins in [1, 2, 7, 33, 65, 200] {
        for length in (1..=SORTED_ROWS + 4).step_by(2) {
            let frame = &values[..bins];
            let (mut got, mut want) = (vec![0.0; bins], vec![0.0; bins]);
            median_across_frame(frame, kernel(length), &mut scratch, &mut got);
            median_across_bins(frame, kernel(length), &mut scratch, &mut want);
            assert_eq!(got, want, "{length} across {bins} bins");
        }
    }
    for rows in (1..=SORTED_ROWS).step_by(2) {
        let mut got = vec![0.0; 200];
        median_of_rows(rows, |i| &values[i * 200..][..200], &mut got);
        for (bin, got) in got.iter().enumerate() {
            let mut column: Vec<f32> = (0..rows).map(|i| values[i * 200 + bin]).collect();
            assert_eq!(*got, median_of(&mut column), "{rows} rows, bin {bin}");
        }
    }
}
