use super::*;

/// Over a sine, the three amounts are the input, `max(x, 0)` and `|x|`, and a quarter halves
/// the negative half.
#[test]
fn the_amounts_are_the_input_the_half_wave_and_the_full_wave() {
    let at = |amount: f64| Normalized::new(amount).unwrap();
    for n in 0..480 {
        let x = (core::f64::consts::TAU * f64::from(n) / 96.0).sin();
        assert_eq!(rectify(x, at(0.0)), x);
        assert_eq!(rectify(x, at(0.5)), x.max(0.0));
        assert_eq!(rectify(x, at(1.0)), x.abs());
        assert_eq!(rectify(x, at(0.25)), if x < 0.0 { 0.5 * x } else { x });
    }
}

/// The means of a rectified sine of unit peak are `1 / pi` for the half wave and `2 / pi` for
/// the full wave.
#[test]
fn a_rectified_sine_has_the_textbook_mean() {
    const FRAMES: u32 = 100_000;
    let mean = |amount: f64| {
        (0..FRAMES)
            .map(|n| {
                let x = (core::f32::consts::TAU * n as f32 / 100.0).sin();
                f64::from(rectify(x, Normalized::new(amount).unwrap()))
            })
            .sum::<f64>()
            / f64::from(FRAMES)
    };
    assert!((mean(0.5) - core::f64::consts::FRAC_1_PI).abs() < 1e-3);
    assert!((mean(1.0) - core::f64::consts::FRAC_2_PI).abs() < 1e-3);
}
