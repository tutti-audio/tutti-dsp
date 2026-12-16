use super::*;
use crate::testing::{magnitude, response};
use core::f64::consts::SQRT_2;
use tutti_dsp_lti::Lti;

const RATE: SampleRate = SampleRate::HZ_48000;
const PROBES: [f64; 8] = [
    20.0, 63.0, 250.0, 1_000.0, 2_500.0, 8_000.0, 16_000.0, 22_000.0,
];

fn gains_with(band: usize, db: f64) -> [Db; GraphicBands::MAX_COUNT] {
    let mut gains = [Db::UNITY; GraphicBands::MAX_COUNT];
    gains[band] = Db::new(db);
    gains
}

/// The octave bands' `Q` is `sqrt(2)` (`sinh(ln(2) / 2) = 1 / (2 sqrt(2))`) and the third-octave
/// bands' is `1 / (2^(1/6) - 2^(-1/6))`.
#[test]
fn band_q_follows_the_spacing() {
    assert!((GraphicBands::Octave.q().get() - SQRT_2).abs() < 1e-12);
    let third = 1.0 / (libm::pow(2.0, 1.0 / 6.0) - libm::pow(2.0, -1.0 / 6.0));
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
    assert_eq!(GraphicBands::MAX_COUNT, 31);
    for (i, f) in third.iter().enumerate() {
        let exact = 1_000.0 * libm::pow(2.0, (i as f64 - 17.0) / 3.0);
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

/// With every other band at 0 dB (a wire), a band's response at its centre is its gain: a boost
/// of `g` dB is the amplitude `10^(g / 20)` there, at two rates and for both spacings.
#[test]
fn each_band_is_its_gain_at_its_centre_with_the_others_flat() {
    for rate in [RATE, SampleRate::HZ_44100] {
        for bands in [GraphicBands::Octave, GraphicBands::ThirdOctave] {
            for (i, centre) in bands.centres().iter().enumerate() {
                for db in [-12.0, 6.0, 12.0] {
                    let sos = bands.design(&gains_with(i, db), rate).unwrap();
                    assert_eq!(sos.len(), bands.count());
                    let mut h = [num_complex::Complex64::new(0.0, 0.0)];
                    sos.frequency_response(
                        tutti_buffers::ChannelIndex::new(0).unwrap(),
                        &[*centre],
                        &mut h,
                    )
                    .unwrap();
                    let want = libm::pow(10.0, db / 20.0);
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
        let sos = bands
            .design(&[Db::UNITY; GraphicBands::MAX_COUNT], RATE)
            .unwrap();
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
                    .design(&[Db::new(db); GraphicBands::MAX_COUNT], rate)
                    .unwrap();
                assert!(sos.is_stable(), "{bands:?} {db} dB at {rate:?}");
            }
        }
    }
}

/// A band whose centre is not below Nyquist is a wire whatever its gain, and the section count is
/// still the band count.
#[test]
fn a_band_at_or_above_nyquist_is_a_wire() {
    let rate = SampleRate::new(32_000.0).unwrap();
    let bands = GraphicBands::ThirdOctave;
    let top = bands.count() - 1;
    let sos = bands.design(&gains_with(top, 24.0), rate).unwrap();
    assert_eq!(sos.len(), bands.count());
    for f in PROBES {
        let f = f.min(15_000.0);
        assert!((magnitude(&sos, f) - 1.0).abs() < 1e-9, "{f}");
        let _ = response(&sos, f);
    }
}

/// A gain past the limit in a read band fails the design; one in a band the spacing does not have
/// is not read.
#[test]
fn the_design_reads_only_the_bands_it_has() {
    let bad = Db::new(201.0);
    let r = GraphicBands::Octave.design(&gains_with(3, 201.0), RATE);
    assert!(matches!(r, Err(DesignError::Gain(gain)) if gain == bad));
    assert!(
        GraphicBands::Octave
            .design(&gains_with(20, 201.0), RATE)
            .is_ok()
    );
}
