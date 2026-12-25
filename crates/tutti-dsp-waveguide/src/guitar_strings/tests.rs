use core::f64::consts::{LN_10, PI};

use tutti_units::{Hz, SampleRate, Seconds};

use crate::{GuitarStrings, KarplusStrongControls, StringLoss, WaveguideControls};

/// Woodhouse et al. 2012, Table I, typed here a second time: for each open string its pitch in Hz,
/// `B` in 1e-6, `eta_F` in 1e-5, `eta_B` in 1e-2 and `eta_A` in 1/s, the nylon strings (a) and
/// the new bronze ones (b).
const TABLE: [(GuitarStrings, [[f64; 5]; 6]); 2] = [
    (
        GuitarStrings::Nylon,
        [
            [329.6, 43.0, 40.0, 2.4, 1.5],
            [246.9, 70.0, 40.0, 2.0, 1.2],
            [196.0, 124.0, 14.0, 2.0, 1.7],
            [146.8, 17.0, 5.0, 2.0, 1.2],
            [110.0, 13.0, 7.0, 2.5, 0.9],
            [82.4, 19.0, 2.0, 2.0, 1.2],
        ],
    ),
    (
        GuitarStrings::Bronze,
        [
            [329.6, 21.0, 7.0, 0.7, 2.5],
            [246.9, 58.0, 6.0, 1.1, 1.0],
            [196.0, 30.0, 11.0, 1.8, 1.2],
            [146.8, 32.0, 9.0, 1.1, 1.3],
            [110.0, 45.0, 11.0, 0.4, 1.2],
            [82.4, 106.0, 5.0, 0.3, 1.7],
        ],
    ),
];

/// Equation 4 of the same paper for a string of `row`, at `f` Hz: the loss factor
/// `(T (eta_F + eta_A / w) + EI eta_B k^2) / (T + EI k^2)` with `EI k^2 / T = B (f / f_s)^2`, and
/// the rate `w eta / 2` in nepers a second.
fn rate_of(row: [f64; 5], f: f64) -> f64 {
    let [open, b, eta_f, eta_b, eta_a] = row;
    let (b, eta_f, eta_b) = (b * 1e-6, eta_f * 1e-5, eta_b * 1e-2);
    let w = 2.0 * PI * f;
    let stiff = b * (f / open) * (f / open);
    let eta = (eta_f + eta_a / w + eta_b * stiff) / (1.0 + stiff);
    w * eta / 2.0
}

/// The design of `strings` for a note at `f0` with a `decay` of `t` seconds at `rate`: the upper
/// frequency and its T60.
fn design(strings: GuitarStrings, f0: f64, t: f64, rate: f64) -> (f64, f64) {
    let targets = StringLoss::Guitar(strings)
        .targets(
            Some(Seconds::new(t)),
            rate / f0,
            SampleRate::new(rate).unwrap(),
        )
        .unwrap();
    (targets.high.frequency.get(), targets.high.time.get())
}

/// Checks the design of a note at `f0` against the figures of the string `row`: the fundamental's
/// rate is `decay`'s, and the upper point's is that and what the string adds between the two.
#[track_caller]
fn assert_design(strings: GuitarStrings, row: [f64; 5], f0: f64, rate: f64, upper: f64) {
    let t = 4.0;
    let (frequency, time) = design(strings, f0, t, rate);
    assert!(
        (frequency - upper).abs() < 1e-9 * upper,
        "{f0}: {frequency}"
    );
    let want = 3.0 * LN_10 / (3.0 * LN_10 / t + rate_of(row, upper) - rate_of(row, f0));
    assert!(
        (time / want - 1.0).abs() < 1e-9,
        "{strings:?}, {f0} Hz: {time} s against {want}"
    );
}

/// At each open string the design is that string's published loss, at 4 kHz.
#[test]
fn an_open_string_loses_what_its_table_row_says() {
    for (strings, rows) in TABLE {
        for row in rows {
            assert_design(strings, row, row[0], 48_000.0, 4_000.0);
        }
    }
}

/// Under the low E and above the high E a note takes the end string's figures, on that string's own
/// pitch: at the frequency the loss is the string's, stopped or not. The upper point is at twice the
/// fundamental where that passes 4 kHz.
#[test]
fn a_note_outside_the_open_strings_takes_the_end_strings_figures() {
    for (strings, rows) in TABLE {
        let (high_e, low_e) = (rows[0], rows[5]);
        assert_design(strings, low_e, 41.2, 48_000.0, 4_000.0);
        assert_design(strings, high_e, 659.3, 48_000.0, 4_000.0);
        assert_design(strings, high_e, 2_637.0, 48_000.0, 5_274.0);
    }
}

/// The upper point is under Nyquist at any rate: a quarter of it where 4 kHz is more. From 16 kHz
/// up it does not depend on the rate for a note up to an eighth of it.
#[test]
fn the_upper_point_is_at_most_a_quarter_of_the_rate() {
    let strings = GuitarStrings::Nylon;
    let high_e = TABLE[0].1[0];
    assert_design(strings, high_e, 659.3, 8_000.0, 2_000.0);
    for rate in [44_100.0, 48_000.0, 96_000.0, 192_000.0] {
        assert_design(strings, high_e, 659.3, rate, 4_000.0);
        assert_design(strings, high_e, 5_000.0, rate, 10_000.0);
    }
}

/// Between two open strings the figures are on a line in the logarithm of the pitch: at the
/// geometric mean of the two it is their mean, `B / f_s^2` too.
#[test]
fn a_note_between_two_strings_takes_the_mean_of_their_figures() {
    let [_, _, _, _, a, e] = TABLE[0].1;
    let f0 = (a[0] * e[0]).sqrt();
    let mean = |i: usize| 0.5 * (a[i] + e[i]);
    // As a string of open pitch 1 Hz.
    let bend = 0.5 * (a[1] / (a[0] * a[0]) + e[1] / (e[0] * e[0]));
    let row = [1.0, bend, mean(2), mean(3), mean(4)];
    assert_design(GuitarStrings::Nylon, row, f0, 48_000.0, 4_000.0);
}

/// The upper point an app is given is the one the string's figures make: with a `decay` of 4 s, at
/// an open string, at a note above `fs / 8` taken as that, and at one that is no pitch taken as the
/// low E.
#[test]
fn the_upper_point_given_is_the_table_rows() {
    let rate = SampleRate::new(48_000.0).unwrap();
    let t = 4.0;
    for (strings, rows) in TABLE {
        let (high_e, low_e) = (rows[0], rows[5]);
        for (note, row, f0, upper) in [
            (82.4, low_e, 82.4, 4_000.0),
            (329.6, high_e, 329.6, 4_000.0),
            (9_000.0, high_e, 6_000.0, 12_000.0),
            (f64::NAN, low_e, 82.4, 4_000.0),
            (0.0, low_e, 82.4, 4_000.0),
        ] {
            let point = strings.upper_point(Hz::new(note), Seconds::new(t), rate);
            let more = rate_of(row, upper) - rate_of(row, f0);
            let want = 3.0 * LN_10 / (3.0 * LN_10 / t + more);
            let (frequency, time) = (point.frequency.get(), point.time.get());
            assert!((frequency - upper).abs() < 1e-9 * upper, "{note}");
            assert!((time / want - 1.0).abs() < 1e-9, "{note}: {time} s, {want}");
        }
    }
}

/// The `Fitted` loss through the point given is designed to the guitar string's own two times.
#[test]
fn a_fitted_loss_through_the_point_given_is_the_guitar_strings() {
    let rate = SampleRate::new(48_000.0).unwrap();
    let decay = Some(Seconds::new(4.0));
    for (strings, _) in TABLE {
        for note in [41.2, 82.4, 220.0, 1_318.5] {
            let high = strings.upper_point(Hz::new(note), Seconds::new(4.0), rate);
            let got = StringLoss::Fitted { high }.targets(decay, 48_000.0 / note, rate);
            let (got, want) = (got.unwrap(), design(strings, note, 4.0, 48_000.0));
            assert_eq!(got.decay, decay);
            assert!(
                (got.high.frequency.get() / want.0 - 1.0).abs() < 1e-9,
                "{note}"
            );
            assert!((got.high.time.get() / want.1 - 1.0).abs() < 1e-9, "{note}");
        }
    }
}

/// The default loss of both strings is the nylon string's.
#[test]
fn a_string_is_a_nylon_guitar_string_by_default() {
    let nylon = StringLoss::Guitar(GuitarStrings::Nylon);
    assert_eq!(StringLoss::default(), nylon);
    assert_eq!(KarplusStrongControls::DEFAULT.loss, nylon);
    assert_eq!(WaveguideControls::DEFAULT.loss, nylon);
}
