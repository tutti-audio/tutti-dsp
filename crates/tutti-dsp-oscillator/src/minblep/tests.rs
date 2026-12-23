use core::num::NonZeroUsize;

use super::*;

fn non_zero(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).unwrap()
}

fn age(a: f64) -> Normalized {
    Normalized::new(a).unwrap()
}

fn runner(step: &[f64], oversampling: usize) -> MinBlep {
    MinBlep::new(Arc::new(
        MinBlepTable::new(step, non_zero(oversampling)).unwrap(),
    ))
}

#[test]
fn a_table_that_is_not_a_step_from_0_to_1_is_refused() {
    assert_eq!(
        MinBlepTable::new(&[], non_zero(1)),
        Err(MinBlepError::TooShort)
    );
    assert_eq!(
        MinBlepTable::new(&[0.0], non_zero(1)),
        Err(MinBlepError::TooShort)
    );
    assert_eq!(
        MinBlepTable::new(&[0.0, f64::NAN, 1.0], non_zero(1)),
        Err(MinBlepError::NotFinite)
    );
    assert_eq!(
        MinBlepTable::new(&[0.1, 1.0], non_zero(1)),
        Err(MinBlepError::DoesNotStartAtZero(0.1))
    );
    assert_eq!(
        MinBlepTable::new(&[0.0, 0.9], non_zero(1)),
        Err(MinBlepError::DoesNotEndAtOne(0.9))
    );
    assert!(MinBlepTable::new(&[0.0, 0.5, 1.0 + 1e-12], non_zero(2)).is_ok());
}

#[test]
fn the_span_is_the_samples_to_the_last_entry_rounded_up() {
    let table = |len: usize, o: usize| {
        let mut step = alloc::vec![0.0; len];
        step[len - 1] = 1.0;
        MinBlepTable::new(&step, non_zero(o)).unwrap().span()
    };
    assert_eq!(table(3, 1), 2);
    assert_eq!(table(9, 4), 2);
    assert_eq!(table(10, 4), 3);
}

/// A linear step over two samples: the correction `h (s - 1)` of a jump `age` after the sample
/// before is `h ((k + age) / 2 - 1)` at the `k`-th sample, a closed form.
#[test]
fn a_jump_adds_its_height_times_the_step_less_one() {
    let mut blep = runner(&[0.0, 0.5, 1.0], 1);
    blep.add_step(age(0.5), 3.0);
    assert!((blep.tick() - 3.0 * (0.25 - 1.0)).abs() < 1e-15);
    assert!((blep.tick() - 3.0 * (0.75 - 1.0)).abs() < 1e-15);
    assert_eq!(blep.tick(), 0.0);
}

/// At age 0 the first corrected sample is the table's first entry less one; at age 1 it is the
/// entry one sample on.
#[test]
fn a_jump_at_position_0_reads_the_first_entry_and_at_1_the_next() {
    let step = [0.0, 0.2, 0.7, 0.9, 1.0];
    for (a, first) in [(0.0, 0.0), (1.0, 0.7)] {
        let mut blep = runner(&step, 2);
        blep.add_step(age(a), 1.0);
        assert!((blep.tick() - (first - 1.0)).abs() < 1e-15, "{a}");
    }
}

#[test]
fn the_correction_is_linear_in_the_height_and_overlapping_jumps_add() {
    let step = [0.0, 0.1, 0.4, 0.8, 0.95, 1.0];
    let (mut a, mut b, mut both) = (runner(&step, 2), runner(&step, 2), runner(&step, 2));
    a.add_step(age(0.3), 2.0);
    b.add_step(age(0.3), 1.0);
    b.add_step(age(0.3), 1.0);
    both.add_step(age(0.3), 1.0);
    let early = [a.tick(), b.tick(), both.tick()];
    assert_eq!(early[0], early[1]);
    // A later jump lands on the sample after the first one's: its age is measured to that sample.
    both.add_step(age(0.6), -0.5);
    let mut c = runner(&step, 2);
    c.add_step(age(0.3), 1.0);
    c.tick();
    let mut d = runner(&step, 2);
    d.add_step(age(0.6), -0.5);
    for _ in 0..3 {
        let (x, y) = (c.tick(), d.tick());
        assert!((both.tick() - (x + y)).abs() < 1e-15);
    }
}

#[test]
fn a_height_that_is_not_finite_is_ignored() {
    let mut blep = runner(&[0.0, 0.5, 1.0], 1);
    blep.add_step(age(0.2), f64::NAN);
    blep.add_step(age(0.2), f64::INFINITY);
    assert_eq!(blep.tick(), 0.0);
    assert_eq!(blep.tick(), 0.0);
}

#[test]
fn reset_drops_what_is_pending() {
    let mut blep = runner(&[0.0, 0.5, 1.0], 1);
    blep.add_step(age(0.0), 1.0);
    blep.reset();
    assert_eq!(blep.tick(), 0.0);
}

#[cfg(feature = "design")]
mod design {
    use tutti_dsp_fir::{FirDesign, FirResponse};
    use tutti_units::{Hz, SampleRate};

    use super::*;

    const OVERSAMPLING: usize = 16;
    const CROSSINGS: usize = 8;

    fn table() -> MinBlepTable {
        MinBlepTable::design(non_zero(OVERSAMPLING), non_zero(CROSSINGS)).unwrap()
    }

    /// A step is the integral of a unit-area impulse: it starts at 0 and ends at exactly 1.
    #[test]
    fn the_table_goes_from_0_to_1() {
        let table = table();
        assert_eq!(table.step()[0], 0.0);
        assert_eq!(*table.step().last().unwrap(), 1.0);
        assert_eq!(table.span(), 2 * CROSSINGS + 1);
        assert!(table.step().iter().all(|v| v.is_finite()));
    }

    /// The same windowed sinc, as a linear-phase step: its impulse is centred, so the energy of
    /// its first quarter is nearly nothing, where the minimum-phase impulse has nearly all of
    /// most of its energy there (0.8 or more).
    #[test]
    fn the_minimum_phase_impulse_holds_its_energy_early() {
        let table = table();
        let rate = SampleRate::new(OVERSAMPLING as f64).unwrap();
        let transition = 72.05 / (2.285 * core::f64::consts::TAU * 2.0 * CROSSINGS as f64);
        let linear = FirDesign::new(
            FirResponse::LowPass {
                cutoff: Hz::new(0.5),
            },
            Hz::new(transition),
        )
        .with_attenuation(MinBlepTable::ATTENUATION)
        .design(rate)
        .unwrap();
        let impulse: Vec<f64> = table.step().windows(2).map(|w| w[1] - w[0]).collect();
        let early = |h: &[f64]| {
            let quarter = h.len() / 4;
            h[..quarter].iter().map(|v| v * v).sum::<f64>() / h.iter().map(|v| v * v).sum::<f64>()
        };
        let minimum = early(&impulse);
        let centred = early(linear.taps());
        assert!(minimum > 0.8, "{minimum}");
        assert!(centred < 0.05, "{centred}");
    }

    /// The step ends at 1: past the span it is 1, and a jump's correction has died by then.
    #[test]
    fn the_correction_has_died_by_the_end_of_the_span() {
        let table = Arc::new(table());
        let mut blep = MinBlep::new(table.clone());
        blep.add_step(age(0.9), 1.0);
        let corrections: Vec<f64> = (0..table.span()).map(|_| blep.tick()).collect();
        assert!(corrections[table.span() - 1].abs() < 1e-3);
        assert_eq!(blep.tick(), 0.0);
        // The first sample is within the step's rise, so the jump is not all there yet.
        assert!(corrections[0] < -0.5);
    }

    #[test]
    fn a_design_that_does_not_fit_is_refused() {
        assert!(matches!(
            MinBlepTable::design(non_zero(16), non_zero(1)),
            Err(MinBlepError::Design(_))
        ));
    }
}
