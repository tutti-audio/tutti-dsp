use super::*;
use crate::testing::Polar;

/// The level of the filter at `f`, in decibels.
fn level(filter: &Cascade<FirstOrder<f64>, PINKING_SECTIONS>, f: f64, rate: SampleRate) -> f64 {
    filter
        .as_slice()
        .iter()
        .map(|s| 20.0 * <f64 as Real>::log10(s.response(Hz::new(f), rate).modulus()))
        .sum()
}

/// Pink noise has a power per hertz of `1 / f`, so the filter's level is a straight line of
/// `-10 log10 f`: the response plus `10 log10 f` is constant within 0.3 dB, from two octaves
/// above the corner to 20 kHz or 0.45 of the rate, and the gain at DC is 1.
#[test]
fn the_level_falls_three_decibels_an_octave_above_the_corner() {
    for rate in [
        SampleRate::HZ_44100,
        SampleRate::HZ_48000,
        SampleRate::HZ_192000,
    ] {
        for corner in [20.0, 200.0, 1_000.0] {
            let filter = pinking::<f64>(Hz::new(corner), rate).unwrap();
            assert!(level(&filter, 0.0, rate).abs() < 1e-9);
            let (from, to) = (4.0 * corner, (0.45 * rate.get()).min(20_000.0));
            let line: Vec<f64> = (0..=300)
                .map(|n| from * <f64 as Real>::powf(to / from, f64::from(n) / 300.0))
                .map(|f| level(&filter, f, rate) + 10.0 * <f64 as Real>::log10(f / corner))
                .collect();
            let high = line.iter().copied().fold(f64::MIN, f64::max);
            let low = line.iter().copied().fold(f64::MAX, f64::min);
            assert!(high - low < 0.6, "{corner} Hz at {rate}: {low} to {high}");
            // The line is the one through DC: no more than 1.5 dB under the corner's own.
            assert!((-1.5..0.0).contains(&high), "{corner} Hz at {rate}: {high}");
        }
    }
}

#[test]
fn a_corner_with_no_room_above_it_passes_its_input() {
    let rate = SampleRate::HZ_48000;
    let filter = pinking::<f64>(Hz::new(20_000.0), rate).unwrap();
    assert!(filter.as_slice().iter().all(|s| *s == FirstOrder::IDENTITY));
    assert!(pinking::<f64>(Hz::new(24_000.0), rate).is_err());
    assert!(pinking::<f64>(Hz::ZERO, rate).is_err());
}
