use core::num::NonZeroUsize;

use tutti_units::{Hz, SampleRate};

use super::*;

const OVERSAMPLING: usize = 16;
const CROSSINGS: usize = 8;

fn non_zero(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).unwrap()
}

fn step() -> Vec<f64> {
    min_blep_step(non_zero(OVERSAMPLING), non_zero(CROSSINGS)).unwrap()
}

/// A step is the integral of a unit-area impulse: it starts at 0 and ends at exactly 1, and it
/// spans `2 * crossings` samples and one more for the integration's last entry.
#[test]
fn the_step_goes_from_0_to_1() {
    let step = step();
    assert_eq!(step[0], 0.0);
    assert_eq!(*step.last().unwrap(), 1.0);
    assert_eq!((step.len() - 1).div_ceil(OVERSAMPLING), 2 * CROSSINGS + 1);
    assert!(step.iter().all(|v| v.is_finite()));
}

/// The same windowed sinc, as a linear-phase step: its impulse is centred, so the energy of
/// its first quarter is nearly nothing, where the minimum-phase impulse has nearly all of
/// most of its energy there (0.8 or more).
#[test]
fn the_minimum_phase_impulse_holds_its_energy_early() {
    let step = step();
    let rate = SampleRate::new(OVERSAMPLING as f64).unwrap();
    let transition = 72.05 / (2.285 * core::f64::consts::TAU * 2.0 * CROSSINGS as f64);
    let linear = FirDesign::new(
        FirResponse::LowPass {
            cutoff: Hz::new(0.5),
        },
        Hz::new(transition),
    )
    .with_attenuation(MIN_BLEP_ATTENUATION)
    .design(rate)
    .unwrap();
    let impulse: Vec<f64> = step.windows(2).map(|w| w[1] - w[0]).collect();
    let early = |h: &[f64]| {
        let quarter = h.len() / 4;
        h[..quarter].iter().map(|v| v * v).sum::<f64>() / h.iter().map(|v| v * v).sum::<f64>()
    };
    let minimum = early(&impulse);
    let centred = early(linear.taps());
    assert!(minimum > 0.8, "{minimum}");
    assert!(centred < 0.05, "{centred}");
}

#[test]
fn a_design_that_does_not_fit_is_refused() {
    let refused = min_blep_step(non_zero(16), non_zero(1));
    assert!(
        matches!(refused, Err(FirError::TransitionTooWide { .. })),
        "{refused:?}"
    );
}

/// The named pair is that of Brandt's figure 4, 64 and 16, and its step has two samples' entries to
/// the crossing, and the one more of the integration.
#[test]
fn the_named_pair_is_that_of_brandts_figure_4() {
    assert_eq!(MIN_BLEP_OVERSAMPLING.get(), 64);
    assert_eq!(MIN_BLEP_CROSSINGS.get(), 16);
    let step = min_blep_step(MIN_BLEP_OVERSAMPLING, MIN_BLEP_CROSSINGS).unwrap();
    assert_eq!(step.len(), 2 * 16 * 64 + 2);
}
