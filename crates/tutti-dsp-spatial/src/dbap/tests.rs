use tutti_dsp_fixtures::noise;
use tutti_test_support::range_contract::{RangeContract, check_range_contract};

use tutti_buffers::MAX_CHANNELS;

use super::*;

fn position(x: f64, y: f64, z: f64) -> Position {
    Position::new(x, y, z).unwrap()
}

fn no_blur() -> Metres {
    Metres::new(0.0).unwrap()
}

fn decibels(ratio: f64) -> f64 {
    20.0 * ratio.log10()
}

/// A ring of eight speakers on a circle of 3 m, with a mild height spread.
fn ring() -> DbapLayout {
    let positions: Vec<Position> = (0..8)
        .map(|k| {
            let a = std::f64::consts::TAU * f64::from(k) / 8.0;
            position(3.0 * a.cos(), 3.0 * a.sin(), 0.25 * f64::from(k % 3))
        })
        .collect();
    DbapLayout::new(&positions).unwrap()
}

/// **The power is one wherever the source is.** For 400 random source positions (inside and well outside
/// the ring), rolloffs from 0 to 24 dB, blurs from 0 to 2 m and a set of weights, `sum v_i^2 = 1` to
/// 1e-12 (the paper's equation 2).
#[test]
fn the_power_is_one_wherever_the_source_is() {
    let weights: Vec<Amplitude> = [1.0, 0.5, 2.0, 1.0, 0.0, 1.5, 0.25, 1.0]
        .iter()
        .map(|&w| Amplitude::new(w).unwrap())
        .collect();
    let plain = ring();
    let weighted = ring().with_weights(&weights).unwrap();
    let n = noise(400 * 5, 11);
    for chunk in n.chunks(5) {
        let source = position(10.0 * chunk[0], 10.0 * chunk[1], 3.0 * chunk[2]);
        let rolloff = Rolloff::new(12.0 * (chunk[3] + 1.0)).unwrap();
        let blur = Metres::new(1.0 * (chunk[4] + 1.0)).unwrap();
        for layout in [&plain, &weighted] {
            for b in [no_blur(), blur] {
                let g = layout.gains(source, rolloff, b);
                let power: f64 = g.as_slice().iter().map(|v| v * v).sum();
                assert!(
                    (power - 1.0).abs() < 1e-12,
                    "{source:?} {rolloff:?}: {power}"
                );
            }
        }
    }
}

/// **A source on a speaker gives that speaker the largest gain.** With no blur it is the whole gain (the
/// paper's limit, equation 7); with a blur it is still the largest but not all of it, and a larger
/// blur gives it less.
#[test]
fn a_source_on_a_speaker_gives_it_the_largest_gain() {
    let layout = ring();
    for (i, &p) in layout.positions().iter().enumerate() {
        let g = layout.gains(p, Rolloff::FREE_FIELD, no_blur());
        assert_eq!(g.as_slice()[i], 1.0);
        assert!(
            g.as_slice()
                .iter()
                .enumerate()
                .all(|(j, &v)| j == i || v == 0.0)
        );
        let mut last = 1.0;
        for blur in [0.1, 0.5, 2.0] {
            let g = layout.gains(p, Rolloff::FREE_FIELD, Metres::new(blur).unwrap());
            let own = g.as_slice()[i];
            assert!(
                g.as_slice().iter().all(|&v| v <= own),
                "blur {blur}, speaker {i}"
            );
            assert!(own < last, "blur {blur}: {own} after {last}");
            last = own;
        }
    }
}

/// **The rolloff between two distances is the stated decibels.** Two speakers 3 m apart and a source
/// 1 m from the first on the line between them: the distances are 1 m and 2 m, a doubling, so the
/// first speaker is `R` decibels louder than the second, for every `R`. At 4 m and 1 m on the same line
/// (two doublings) it is `2 R`.
#[test]
fn the_rolloff_between_distances_is_the_stated_decibels() {
    let layout = DbapLayout::new(&[position(0.0, 0.0, 0.0), position(3.0, 0.0, 0.0)]).unwrap();
    for r in [0.0, 3.0, 4.5, 6.0, 9.0, 24.0] {
        let rolloff = Rolloff::new(r).unwrap();
        let g = layout.gains(position(1.0, 0.0, 0.0), rolloff, no_blur());
        let got = decibels(g.as_slice()[0] / g.as_slice()[1]);
        assert!((got - r).abs() < 1e-9, "R {r}: {got} dB");
    }
    let layout = DbapLayout::new(&[position(0.0, 0.0, 0.0), position(5.0, 0.0, 0.0)]).unwrap();
    let g = layout.gains(
        position(1.0, 0.0, 0.0),
        Rolloff::new(6.0).unwrap(),
        no_blur(),
    );
    let got = decibels(g.as_slice()[0] / g.as_slice()[1]);
    assert!((got - 12.0).abs() < 1e-9, "{got} dB");
}

/// The blur enters each distance as `d^2 = r^2 + r_s^2`: two speakers and a source on the first, whose
/// distances are `r_s` and `sqrt(D^2 + r_s^2)`, have the ratio `(d_2 / d_1)^a` of the paper's
/// equation 3.
#[test]
fn the_blur_is_added_to_the_distance_in_quadrature() {
    let layout = DbapLayout::new(&[position(0.0, 0.0, 0.0), position(4.0, 0.0, 0.0)]).unwrap();
    for (r, blur) in [(6.0, 0.5), (9.0, 1.0), (3.0, 2.0)] {
        let g = layout.gains(
            position(0.0, 0.0, 0.0),
            Rolloff::new(r).unwrap(),
            Metres::new(blur).unwrap(),
        );
        let a = r / (20.0 * 2f64.log10());
        let want = ((16.0f64 + blur * blur).sqrt() / blur).powf(a);
        let got = g.as_slice()[0] / g.as_slice()[1];
        assert!(
            (got / want - 1.0).abs() < 1e-12,
            "R {r}, blur {blur}: {got} against {want}"
        );
    }
}

/// A weight scales its speaker's share: doubling one of two equidistant speakers' weights makes the
/// gains `2 : 1`, still at unit power.
#[test]
fn a_weight_scales_its_speakers_share() {
    let layout = DbapLayout::new(&[position(-1.0, 0.0, 0.0), position(1.0, 0.0, 0.0)])
        .unwrap()
        .with_weights(&[Amplitude::new(2.0).unwrap(), Amplitude::new(1.0).unwrap()])
        .unwrap();
    let g = layout.gains(position(0.0, 5.0, 0.0), Rolloff::FREE_FIELD, no_blur());
    assert!((g.as_slice()[0] / g.as_slice()[1] - 2.0).abs() < 1e-12);
    let power: f64 = g.as_slice().iter().map(|v| v * v).sum();
    assert!((power - 1.0).abs() < 1e-12);
}

/// A source far from a layout is nearly equidistant from all of it, so the gains tend to `1 / sqrt(N)`
/// (the paper's remark that a source outside the field loses level differences).
#[test]
fn a_far_source_tends_to_equal_gains() {
    let layout = ring();
    let g = layout.gains(position(1.0e6, 2.0e6, 0.0), Rolloff::FREE_FIELD, no_blur());
    for &v in g.as_slice() {
        assert!((v * 8f64.sqrt() - 1.0).abs() < 1e-5, "{v}");
    }
}

/// A rolloff of 0 dB is no rolloff: every speaker has the same gain wherever the source is.
#[test]
fn no_rolloff_is_equal_gains() {
    let g = ring().gains(
        position(0.3, -1.0, 0.0),
        Rolloff::new(0.0).unwrap(),
        no_blur(),
    );
    for &v in g.as_slice() {
        assert!((v * 8f64.sqrt() - 1.0).abs() < 1e-12);
    }
}

/// Speakers at one position share a source on them by their weights.
#[test]
fn speakers_at_one_position_share_the_gain() {
    let p = position(1.0, 1.0, 0.0);
    let layout = DbapLayout::new(&[p, p, position(5.0, 0.0, 0.0)])
        .unwrap()
        .with_weights(&[
            Amplitude::new(3.0).unwrap(),
            Amplitude::new(4.0).unwrap(),
            Amplitude::new(1.0).unwrap(),
        ])
        .unwrap();
    let g = layout.gains(p, Rolloff::FREE_FIELD, no_blur());
    assert_eq!(g.as_slice(), &[0.6, 0.8, 0.0]);
}

#[test]
fn what_cannot_be_built_is_refused_by_name() {
    assert_eq!(DbapLayout::new(&[]).unwrap_err(), DbapError::Speakers(0));
    let many = vec![position(0.0, 0.0, 0.0); MAX_CHANNELS + 1];
    assert_eq!(
        DbapLayout::new(&many).unwrap_err(),
        DbapError::Speakers(MAX_CHANNELS + 1)
    );
    let one = DbapLayout::new(&[position(0.0, 0.0, 0.0)]).unwrap();
    assert_eq!(
        one.clone().with_weights(&[]).unwrap_err(),
        DbapError::Weights {
            speakers: 1,
            weights: 0
        }
    );
    assert_eq!(
        one.with_weights(&[Amplitude::new(0.0).unwrap()])
            .unwrap_err(),
        DbapError::Silent
    );
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(Position::new(bad, 0.0, 0.0), None);
        assert_eq!(Position::new(0.0, bad, 0.0), None);
        assert_eq!(Position::new(0.0, 0.0, bad), None);
    }
}

#[test]
fn a_rolloff_keeps_the_range_checked_shape() {
    check_range_contract(&RangeContract {
        new: Rolloff::new,
        get: Rolloff::get,
        valid: &[0.0, 3.0, 6.0, 24.0],
        invalid: &[-0.1, 24.1, f64::NAN, f64::INFINITY, f64::NEG_INFINITY],
    });
}

/// A source or a blur so far that a squared distance is past `f64::MAX` leaves the speakers equal,
/// at unit power.
#[test]
fn a_distance_past_the_range_of_f64_gives_the_speakers_equal_gains() {
    let pair = DbapLayout::new(&[position(-1.0, 0.0, 0.0), position(1.0, 0.0, 0.0)]).unwrap();
    let rolloff = Rolloff::new(6.0).unwrap();
    for (source, blur) in [
        (position(1e200, 0.0, 0.0), no_blur()),
        (position(0.5, 0.0, 0.0), Metres::new(1e200).unwrap()),
        (position(-f64::MAX, f64::MAX, 0.0), no_blur()),
    ] {
        let gains = pair.gains(source, rolloff, blur);
        for gain in gains.as_slice() {
            assert!(
                (gain - core::f64::consts::FRAC_1_SQRT_2).abs() < 1e-15,
                "{gain}"
            );
        }
    }
}
