use tutti_buffers::Block;

use super::*;

/// The first five zeros of `J_0`, `J_1`, `J_2` and `J_3` as MathWorld ("Bessel Function Zeros")
/// prints them to four decimals.
const PRINTED: [[f64; 5]; 4] = [
    [2.4048, 5.5201, 8.6537, 11.7915, 14.9309],
    [3.8317, 7.0156, 10.1735, 13.3237, 16.4706],
    [5.1356, 8.4172, 11.6198, 14.7960, 17.9598],
    [6.3802, 9.7610, 13.0152, 16.2235, 19.4094],
];

/// Zeros printed to five decimals in the captions of the mode shapes of the Wikipedia article
/// "Vibrations of a circular membrane" (`(m, n, value)`; four of them in six figures).
const FIVE_DECIMALS: [(u32, usize, f64); 9] = [
    (0, 1, 2.40483),
    (0, 2, 5.52008),
    (0, 3, 8.65373),
    (1, 1, 3.83171),
    (1, 2, 7.01559),
    (1, 3, 10.1735),
    (2, 1, 5.13562),
    (2, 2, 8.41724),
    (2, 3, 11.6198),
];

fn zeros_of(m: u32) -> Vec<f64> {
    let mut z: Vec<f64> = zeros_up_to(20.0)
        .into_iter()
        .filter(|&(order, _)| order == m)
        .map(|(_, x)| x)
        .collect();
    z.sort_by(f64::total_cmp);
    z
}

/// `J_m(x)` by its power series, `sum (-1)^k (x/2)^(m + 2k) / (k! (m + k)!)`, which is exact to
/// round-off for the `x` below about 15: a second evaluation that shares nothing with Bessel's
/// integral.
fn series(m: u32, x: f64) -> f64 {
    let half = x / 2.0;
    let mut term = (0..m).fold(1.0, |t, k| t * half / f64::from(k + 1));
    let mut sum = term;
    for k in 1..80 {
        term *= -half * half / (f64::from(k) * f64::from(m + k));
        sum += term;
    }
    sum
}

/// **The zeros are the printed ones.** Every zero in the table of the first five of `J_0` to `J_3`
/// is the computed one to the table's last printed digit (half of `1e-4`).
#[test]
fn the_zeros_match_the_printed_table() {
    for (m, printed) in PRINTED.iter().enumerate() {
        let found = zeros_of(m as u32);
        for (k, &want) in printed.iter().enumerate() {
            assert!(
                (found[k] - want).abs() < 0.5e-4,
                "J_{m} zero {}: {} {want}",
                k + 1,
                found[k]
            );
        }
    }
}

/// The zeros agree with the five-decimal figures to their last digit.
#[test]
fn the_zeros_match_the_five_decimal_figures() {
    for (m, n, want) in FIVE_DECIMALS {
        let got = zeros_of(m)[n - 1];
        assert!(
            (got - want).abs() < 6e-5 * if want > 10.0 { 1.0 } else { 0.1 },
            "{m} {n}"
        );
    }
}

/// **A zero is a zero.** `J_m` evaluated by the power series, a different method from the one the
/// root finder runs, is below 1e-12 at every zero below 14 (the series' own round-off grows past it).
#[test]
fn the_zeros_are_zeros_of_the_series() {
    for m in 0..4 {
        for x in zeros_of(m).into_iter().filter(|&x| x < 14.0) {
            assert!(series(m, x).abs() < 1e-12, "J_{m}({x}) = {}", series(m, x));
        }
    }
    // Both evaluations agree where neither is near a zero.
    for (m, x) in [(0, 1.5), (1, 6.0), (2, 10.0), (5, 12.0), (7, 3.0)] {
        assert!((series(m, x) - bessel_j(m, x)).abs() < 1e-12, "J_{m}({x})");
    }
}

/// A zero is not skipped: the zeros of each order are `pi` apart or more and, counted below 20,
/// are those of the table's order (`J_0` has six: the printed five and 18.0711).
#[test]
fn no_zero_is_missed() {
    assert_eq!(zeros_of(0).len(), 6);
    assert_eq!(zeros_of(3).len(), 5);
    // The zeros of J_0 and J_1 interlace (Bessel: J_0' = -J_1).
    let (z0, z1) = (zeros_of(0), zeros_of(1));
    for k in 0..5 {
        assert!(z0[k] < z1[k] && z1[k] < z0[k + 1]);
    }
}

fn ratios(modes: &Modes) -> Vec<f64> {
    let first = modes.first().frequency.get();
    modes
        .as_slice()
        .iter()
        .map(|m| m.frequency.get() / first)
        .collect()
}

fn circular(count: u8, damping: f64) -> Modes {
    Modes::circular_membrane(
        Hz::new(1.0),
        Seconds::new(1.0),
        ModeCount::new(count).unwrap(),
        Normalized::new(damping).unwrap(),
    )
}

/// **The mode ratios are `j(m, n) / j(0, 1)`.** The first six modes, in ascending frequency, are
/// the zeros of the printed table over the first zero of `J_0`, sorted: 1, 1.5934, 2.1355, 2.2954,
/// 2.6531, 2.9173 (the seventh, 3.155, is the first zero of `J_4`, which the table does not
/// print), to the table's precision: each printed zero is good to 0.5e-4, so a ratio
/// `z / z01` is good to `0.5e-4 (1 + ratio) / z01`.
#[test]
fn the_circular_ratios_are_the_zeros_over_the_first() {
    let mut want: Vec<f64> = PRINTED
        .iter()
        .flatten()
        .map(|z| z / PRINTED[0][0])
        .collect();
    want.sort_by(f64::total_cmp);
    let got = ratios(&circular(12, 0.5));
    for (g, w) in got.iter().zip(&want).take(6) {
        assert!(
            (g - w).abs() < 0.5e-4 * (1.0 + w) / PRINTED[0][0],
            "{g} {w}"
        );
    }
    assert_eq!(got[0], 1.0);
    for (g, w) in got
        .iter()
        .zip([1.0, 1.5934, 2.1355, 2.2954, 2.6531, 2.9173])
    {
        assert!((g - w).abs() < 1e-4, "{g} {w}");
    }
}

/// The count is the table's length, the modes ascend, and 64 modes are found.
#[test]
fn the_count_and_the_order_are_kept() {
    for count in [1u8, 7, 64] {
        let drum = circular(count, 0.0);
        assert_eq!(drum.count().get(), count);
        assert!(ratios(&drum).windows(2).all(|w| w[0] < w[1]));
    }
}

/// **The damping law.** The T60 of a mode at ratio `r` is `decay r^-damping`: with the exponent 0
/// every mode has the fundamental's, with 1 the product of decay and frequency is constant.
#[test]
fn the_decay_falls_with_the_frequency_by_the_exponent() {
    let flat = circular(6, 0.0);
    assert!(flat.as_slice().iter().all(|m| m.decay.get() == 1.0));
    let constant_loss = circular(6, 1.0);
    for m in constant_loss.as_slice() {
        assert!((m.decay.get() * m.frequency.get() - 1.0).abs() < 1e-12);
    }
    assert!(
        circular(6, 0.5)
            .as_slice()
            .iter()
            .all(|m| m.gain == Gain::UNITY)
    );
}

fn rectangle(aspect: f64, count: u8) -> Modes {
    Modes::rectangular_membrane(
        Hz::new(1.0),
        FrequencyRatio::new(aspect).unwrap(),
        Seconds::new(1.0),
        ModeCount::new(count).unwrap(),
        Normalized::new(0.0).unwrap(),
    )
}

/// **A rectangle's ratios are `sqrt(m^2 + (n / aspect)^2)` over the first.** For the aspect 3/2 the
/// first modes ascend as the closed form's sorted values; a square has `(1, 2)` and `(2, 1)` at
/// exactly the same frequency and the ratio `sqrt(5/2)` to the fundamental.
#[test]
fn the_rectangular_ratios_are_the_closed_form() {
    let aspect = 1.5;
    let mut want: Vec<f64> = (1..=8u32)
        .flat_map(|m| (1..=8u32).map(move |n| (m, n)))
        .map(|(m, n)| (f64::from(m).powi(2) + (f64::from(n) / aspect).powi(2)).sqrt())
        .collect();
    want.sort_by(f64::total_cmp);
    let first = want[0];
    let got = ratios(&rectangle(aspect, 10));
    for (g, w) in got.iter().zip(&want) {
        assert!((g - w / first).abs() < 1e-12, "{g} {w}");
    }
    let square = ratios(&rectangle(1.0, 5));
    assert_eq!(square[1], square[2]);
    assert!((square[1] - (2.5f64).sqrt()).abs() < 1e-12);
}

/// A very wide rectangle needs modes with a large `n` before any with `m = 2`: the lowest are still
/// the lowest (aspect 40, 10 modes: all `m = 1`).
#[test]
fn a_long_rectangle_has_its_lowest_modes_along_one_axis() {
    let got = ratios(&rectangle(40.0, 10));
    let want: Vec<f64> = (1..=10u32)
        .map(|n| {
            (1.0 + (f64::from(n) / 40.0).powi(2)).sqrt() / (1.0 + (1.0 / 40.0f64).powi(2)).sqrt()
        })
        .collect();
    for (g, w) in got.iter().zip(&want) {
        assert!((g - w).abs() < 1e-12);
    }
}

/// **A bank rings the membrane at its ratios.** A circular membrane of fundamental 1 kHz, run in a
/// `ModalBank` and struck with an impulse, has a spectrum that peaks at each of its first five modes
/// (1593.4, 2135.5, 2295.4, 2653.1 Hz): the magnitude there is over 5 times what it is 1% off.
#[test]
fn a_bank_rings_the_membrane() {
    use tutti_buffers::{ChannelCount, Planes, PlanesMut};
    use tutti_dsp_fixtures::dtft_magnitude;
    use tutti_units::SampleRate;

    let rate = SampleRate::HZ_48000;
    let drum = Modes::circular_membrane(
        Hz::new(1_000.0),
        Seconds::new(2.0),
        ModeCount::new(5).unwrap(),
        Normalized::new(0.5).unwrap(),
    );
    let mut bank = super::super::ModalBank::<f64>::new(&drum, ChannelCount::MONO, rate);
    let mut input = vec![0.0; 24_000];
    input[0] = 1.0;
    let mut output = vec![0.0; 24_000];
    let mut block = Block::new(
        Planes::new(&input, ChannelCount::MONO).unwrap(),
        PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
    )
    .unwrap();
    bank.process(&mut block).unwrap();
    let magnitude_of = |hz: f64| dtft_magnitude(&output, core::f64::consts::TAU * hz / rate.get());
    for mode in drum.as_slice() {
        let f = mode.frequency.get();
        assert!(
            magnitude_of(f) > 5.0 * magnitude_of(f * 1.01)
                && magnitude_of(f) > 5.0 * magnitude_of(f * 0.99),
            "{f}"
        );
    }
}
