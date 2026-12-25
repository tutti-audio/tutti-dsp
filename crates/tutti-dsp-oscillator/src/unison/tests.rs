use tutti_test_support::range_contract::{RangeContract, check_range_contract};
use tutti_units::{Cents, Normalized};

use super::*;

fn unit(x: f64) -> Normalized {
    Normalized::new(x).unwrap()
}

fn even(n: u8) -> Unison {
    Unison::even(UnisonCopies::new(n).unwrap())
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-9, "{a} against {b}");
}

/// The gains are `raw` over the root of the sum of its squares, and the unused copies silent.
fn gains_are(copies: &[UnisonCopy; 8], raw: &[f64]) {
    let norm = raw.iter().map(|g| g * g).sum::<f64>().sqrt();
    for (i, copy) in copies.iter().enumerate() {
        close(copy.gain.get(), raw.get(i).map_or(0.0, |g| g / norm));
    }
}

#[test]
fn copies_are_one_to_eight() {
    check_range_contract(&RangeContract {
        new: UnisonCopies::new,
        get: UnisonCopies::get,
        valid: &[1, 2, 7, 8],
        invalid: &[0, 9, u8::MAX],
    });
    assert_eq!(Unison::supersaw().copies().get(), 7);
    assert_eq!(even(5).copies().get(), 5);
}

#[test]
fn one_copy_is_the_note_itself() {
    let copy = even(1).at(Cents::new(90.0), unit(1.0), unit(0.3));
    close(copy[0].ratio.get(), 1.0);
    close(copy[0].pan.get(), 0.0);
    gains_are(&copy, &[1.0]);
}

/// Even spacing is its definition: positions evenly over -1..1, `2^(p D / 1200)`, and the pan the
/// position times the spread.
#[test]
fn even_copies_are_spaced_evenly_in_cents() {
    let (detune, spread) = (60.0, 0.5);
    for n in 2..=8u8 {
        let copies = even(n).at(Cents::new(detune), unit(spread), unit(1.0));
        for (i, copy) in copies.iter().enumerate().take(usize::from(n)) {
            let p = -1.0 + 2.0 * i as f64 / f64::from(n - 1);
            close(copy.ratio.get(), 2f64.powf(p * detune / 1200.0));
            close(copy.pan.get(), p * spread);
        }
        for unused in &copies[usize::from(n)..] {
            assert_eq!(*unused, UnisonCopy::UNUSED);
        }
    }
}

#[test]
fn the_blend_is_the_gain_of_every_copy_but_the_middle() {
    let at = |n| even(n).at(Cents::new(10.0), unit(1.0), unit(0.25));
    gains_are(&at(2), &[1.0, 1.0]);
    gains_are(&at(5), &[0.25, 0.25, 1.0, 0.25, 0.25]);
    gains_are(&at(6), &[0.25, 0.25, 1.0, 1.0, 0.25, 0.25]);
    gains_are(&at(8), &[0.25, 0.25, 0.25, 1.0, 1.0, 0.25, 0.25, 0.25]);
}

/// Table 1 of the thesis: the seven frequencies of a C5 saw at full detune, against its own
/// measured hertz.
#[test]
fn the_supersaw_at_full_detune_has_the_measured_frequencies() {
    let measured = [
        465.7758, 490.4462, 513.1394, 523.3572, 533.7784, 555.8919, 579.5932,
    ];
    let copies = Unison::supersaw().at(Unison::MAX_DETUNE, unit(1.0), unit(0.5));
    for (copy, hz) in copies.iter().zip(measured) {
        assert!((copy.ratio.get() - hz / 523.3572).abs() < 2e-7, "{copy:?}");
    }
    assert_eq!(copies[7], UnisonCopy::UNUSED);
}

/// The detune is the distance of the highest copy, and the offsets scale together.
#[test]
fn the_supersaw_detune_is_the_distance_of_its_highest_copy() {
    let at = |cents| Unison::supersaw().at(Cents::new(cents), unit(1.0), unit(0.5));
    let half = at(50.0);
    close(half[6].ratio.get(), 2f64.powf(50.0 / 1200.0));
    let d = (half[6].ratio.get() - 1.0) / 0.107_452_42;
    close(half[0].ratio.get(), 1.0 - d * 0.110_023_13);
    close(half[4].ratio.get(), 1.0 + d * 0.019_912_21);
    for (i, copy) in half.iter().take(7).enumerate() {
        close(copy.pan.get(), -1.0 + i as f64 / 3.0);
    }
    for copy in at(0.0) {
        close(copy.ratio.get(), 1.0);
    }
}

/// The fits of the thesis to the mix control: a line for the centre and a parabola for the sides.
#[test]
fn the_supersaw_gains_are_the_fitted_curves() {
    for b in [0.0, 0.25, 0.5, 1.0] {
        let centre = -0.55366 * b + 0.99785;
        let side = -0.73764 * b * b + 1.2841 * b + 0.044372;
        let copies = Unison::supersaw().at(Cents::new(30.0), unit(0.0), unit(b));
        gains_are(&copies, &[side, side, side, centre, side, side, side]);
    }
}

#[test]
fn the_squares_of_the_gains_sum_to_one() {
    let laws = (1..=8u8).map(even).chain([Unison::supersaw()]);
    for law in laws {
        for b in [0.0, 0.3, 1.0] {
            let power: f64 = law
                .at(Cents::new(20.0), unit(0.7), unit(b))
                .iter()
                .map(|c| c.gain.get() * c.gain.get())
                .sum();
            close(power, 1.0);
        }
    }
}

#[test]
fn a_detune_out_of_range_is_limited() {
    close(Unison::MAX_DETUNE.get(), 1200.0 * 1.107_452_42f64.log2());
    for law in [even(4), Unison::supersaw()] {
        let at = |cents| law.at(Cents::new(cents), unit(1.0), unit(0.5));
        assert_eq!(
            at(1_000.0),
            law.at(Unison::MAX_DETUNE, unit(1.0), unit(0.5))
        );
        assert_eq!(at(-5.0), at(0.0));
        assert_eq!(at(f64::NAN), at(0.0));
        assert_eq!(at(f64::INFINITY), at(0.0));
    }
}
