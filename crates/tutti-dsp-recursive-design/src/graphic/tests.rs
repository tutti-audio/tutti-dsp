use super::*;
use crate::testing::{check, magnitude, response};
use core::f64::consts::SQRT_2;
use tutti_dsp_lti::Lti;

const RATE: SampleRate = SampleRate::HZ_48000;
const PROBES: [f64; 8] = [
    20.0, 63.0, 250.0, 1_000.0, 2_500.0, 8_000.0, 16_000.0, 22_000.0,
];

/// The gains of `bands`, all 0 dB but band `band` at `db`.
fn gains_with(bands: GraphicBands, band: usize, db: f64) -> Vec<Db> {
    let mut gains = vec![Db::UNITY; bands.count()];
    gains[band] = Db::new(db);
    gains
}

/// The octave bands' `Q` is `sqrt(2)` (`sinh(ln(2) / 2) = 1 / (2 sqrt(2))`) and the third-octave
/// bands' is `1 / (2^(1/6) - 2^(-1/6))`.
#[test]
fn band_q_follows_the_spacing() {
    assert!((GraphicBands::Octave.q().get() - SQRT_2).abs() < 1e-12);
    let third = 1.0 / (2.0_f64.powf(1.0 / 6.0) - 2.0_f64.powf(-1.0 / 6.0));
    assert!((GraphicBands::ThirdOctave.q().get() - third).abs() < 1e-12);
}

/// The centres rise, count 10 and 31, and sit within 2% of the exact base-2 series about 1 kHz that
/// ISO 266 rounds; the octave centres are every third third-octave one.
#[test]
fn the_centres_are_the_iso_266_series() {
    let third = GraphicBands::ThirdOctave.centres();
    let octave = GraphicBands::Octave.centres();
    assert_eq!((octave.len(), third.len()), (10, 31));
    assert_eq!(GraphicBands::Octave.count(), 10);
    for (i, f) in third.iter().enumerate() {
        let exact = 1_000.0 * 2.0_f64.powf((i as f64 - 17.0) / 3.0);
        assert!(
            (f.get() / exact - 1.0).abs() < 0.02,
            "{i}: {f:?} vs {exact}"
        );
    }
    assert!(third.windows(2).all(|w| w[0] < w[1]));
    for (k, f) in octave.iter().enumerate() {
        assert_eq!(*f, third[2 + 3 * k]);
    }
}

/// With every other band at 0 dB (the identity), a band's response at its centre is its gain: a boost
/// of `g` dB is the amplitude `10^(g / 20)` there, at two rates and for both spacings.
#[test]
fn each_band_is_its_gain_at_its_centre_with_the_others_flat() {
    for rate in [RATE, SampleRate::HZ_44100] {
        for bands in [GraphicBands::Octave, GraphicBands::ThirdOctave] {
            for (i, centre) in bands.centres().iter().enumerate() {
                for db in [-12.0, 6.0, 12.0] {
                    let sos = bands.design(&gains_with(bands, i, db), rate).unwrap();
                    assert_eq!(sos.len(), bands.count());
                    let mut h = [num_complex::Complex64::new(0.0, 0.0)];
                    sos.frequency_response(
                        tutti_buffers::ChannelIndex::new(0).unwrap(),
                        &[*centre],
                        &mut h,
                    )
                    .unwrap();
                    let want = 10.0_f64.powf(db / 20.0);
                    assert!(
                        (h[0].norm_sqr().sqrt() - want).abs() < 1e-9 * want,
                        "{bands:?} band {i} {db} dB at {rate:?}: {}",
                        h[0].norm_sqr().sqrt()
                    );
                }
            }
        }
    }
}

/// All gains at 0 dB is a flat response: unit magnitude at every probe.
#[test]
fn zero_gains_are_flat() {
    for bands in [GraphicBands::Octave, GraphicBands::ThirdOctave] {
        let sos = bands.design(&vec![Db::UNITY; bands.count()], RATE).unwrap();
        for f in PROBES
            .into_iter()
            .chain(bands.centres().iter().map(|c| c.get()))
        {
            assert!((magnitude(&sos, f) - 1.0).abs() < 1e-9, "{bands:?} {f}");
        }
    }
}

/// The bank is stable at the extremes a graphic equalizer is set to: every band at the limit of the
/// gain either way, at every rate up to 192 kHz.
#[test]
fn a_bank_at_full_gain_is_stable() {
    for rate in crate::testing::RATES {
        for bands in [GraphicBands::Octave, GraphicBands::ThirdOctave] {
            for db in [-24.0, 24.0, 60.0] {
                let sos = bands
                    .design(&vec![Db::new(db); bands.count()], rate)
                    .unwrap();
                assert!(sos.is_stable(), "{bands:?} {db} dB at {rate:?}");
            }
        }
    }
}

/// A band whose centre is not below Nyquist is the identity whatever its gain, and the section count is
/// still the band count.
#[test]
fn a_band_at_or_above_nyquist_is_the_identity() {
    let rate = SampleRate::new(32_000.0).unwrap();
    let bands = GraphicBands::ThirdOctave;
    let top = bands.count() - 1;
    let sos = bands.design(&gains_with(bands, top, 24.0), rate).unwrap();
    assert_eq!(sos.len(), bands.count());
    for f in PROBES {
        let f = f.min(15_000.0);
        assert!((magnitude(&sos, f) - 1.0).abs() < 1e-9, "{f}");
        let _ = response(&sos, f);
    }
}

/// A gain past the limit fails the design, and a count of gains that is not the band count is
/// refused by name, whatever the values.
#[test]
fn the_design_takes_a_gain_for_every_band_and_no_more() {
    let bad = Db::new(201.0);
    let r = GraphicBands::Octave.design(&gains_with(GraphicBands::Octave, 3, 201.0), RATE);
    assert!(matches!(r, Err(DesignError::Gain(gain)) if gain == bad));
    for (bands, got) in [
        (GraphicBands::Octave, 0),
        (GraphicBands::Octave, 9),
        (GraphicBands::Octave, 31),
        (GraphicBands::ThirdOctave, 10),
        (GraphicBands::ThirdOctave, 32),
    ] {
        let r = bands.design(&vec![Db::UNITY; got], RATE);
        assert_eq!(
            r,
            Err(DesignError::Count {
                expected: bands.count(),
                got
            }),
            "{bands:?} with {got}"
        );
    }
}

/// Inside the ranges the clamped bank is the fallible one, bit for bit, at both spacings and over
/// rates (bands at or above Nyquist are the identity in both); gains past the largest are the
/// largest, a missing gain is 0 dB and an extra gain is not read.
#[test]
fn a_clamped_bank_is_the_bank_inside_the_ranges_and_at_the_bound_outside_them() {
    for rate in [8_000.0, 32_000.0, 44_100.0, 48_000.0, 192_000.0, 768_000.0] {
        let rate = SampleRate::new(rate).unwrap();
        for bands in [GraphicBands::Octave, GraphicBands::ThirdOctave] {
            for g in [-200.0, -24.0, 0.0, 6.0, 200.0] {
                let gains = vec![Db::new(g); bands.count()];
                let exact = bands.design(&gains, rate).unwrap();
                let clamped = bands.design_clamped(&gains, rate);
                assert_eq!(clamped, exact);
                assert_eq!(clamped.len(), bands.count());
                assert!(clamped.is_stable());
                // The bank's gain at a band below Nyquist is not that of the identity.
                if g.abs() > 1.0 && bands.centres()[3].get() < rate.get() / 2.0 {
                    assert!(
                        magnitude(&clamped, bands.centres()[3].get()) != 1.0,
                        "{bands:?} {g} dB at {rate:?}"
                    );
                }
            }
            let mut wild = vec![Db::new(1e9); bands.count()];
            wild[0] = Db::new(f64::NAN);
            wild[1] = Db::new(-1e9);
            let mut edge = vec![Db::new(200.0); bands.count()];
            edge[0] = Db::new(0.0);
            edge[1] = Db::new(-200.0);
            assert_eq!(
                bands.design_clamped(&wild, rate),
                bands.design(&edge, rate).unwrap()
            );
            let short = vec![Db::new(6.0); bands.count() - 1];
            let mut full = short.clone();
            full.push(Db::UNITY);
            assert_eq!(
                bands.design_clamped(&short, rate),
                bands.design(&full, rate).unwrap()
            );
            let mut long = full.clone();
            long.extend([Db::new(9.0); 4]);
            assert_eq!(
                bands.design_clamped(&long, rate),
                bands.design(&full, rate).unwrap()
            );
        }
    }
}

/// The tail of the largest bank, 31 bands (31 sections), covers the worst input: flat, cut by 12
/// dB, boosted by 12 dB, and alternating, at -60 dB, and the cut bank at -120 dB, within 10
/// times the sum of its response (the product of 31 sections' weights is far above the sum of the
/// response: `ln(e n)` time constants of slack for each cluster of poles).
#[test]
fn the_tail_of_the_31_band_bank_covers_the_worst_input() {
    let bands = GraphicBands::ThirdOctave;
    let n = bands.count();
    let banks: [(&str, Vec<Db>); 4] = [
        ("flat", vec![Db::UNITY; n]),
        ("cut", vec![Db::new(-12.0); n]),
        ("boost", vec![Db::new(12.0); n]),
        (
            "alternating",
            (0..n)
                .map(|i| Db::new(if i % 2 == 0 { 12.0 } else { -12.0 }))
                .collect(),
        ),
    ];
    for (name, gains) in &banks {
        let sos = bands.design(gains, RATE).unwrap();
        check(name, &sos, Db::new(-60.0), 10.0);
    }
    let cut = bands.design(&banks[1].1, RATE).unwrap();
    check("cut", &cut, Db::new(-120.0), 10.0);
}
