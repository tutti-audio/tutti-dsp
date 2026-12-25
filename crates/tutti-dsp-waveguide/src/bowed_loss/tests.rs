use super::*;

/// The figures are the ones their sources' `D` gives: `D = 5.0e-8` s for the cello's string and
/// `2.6e-7` s for the violin's, each written as the time at 1 kHz.
#[test]
fn the_named_losses_are_their_sources_figures() {
    for (loss, d) in [(BowedLoss::CELLO, 5.0e-8), (BowedLoss::VIOLIN, 2.6e-7)] {
        assert!((loss.d() / d - 1.0).abs() < 0.02, "{loss:?}: {}", loss.d());
    }
}

#[test]
fn a_loss_out_of_range_is_refused() {
    let at = |frequency, time| {
        BowedLoss::new(DecayPoint {
            frequency: Hz::new(frequency),
            time: Seconds::new(time),
        })
    };
    assert!(at(1_000.0, 1.0).is_some());
    for (f, t) in [
        (0.0, 1.0),
        (-1.0, 1.0),
        (f64::NAN, 1.0),
        (f64::INFINITY, 1.0),
        (1_000.0, 0.0),
        (1_000.0, -1.0),
        (1_000.0, f64::INFINITY),
        (1_000.0, 0.1),
    ] {
        assert_eq!(at(f, t), None, "{f} Hz, {t} s");
    }
}

/// The kernel's weights sum to 1, none negative, and their variance is the one asked for: over
/// fractions of a frame, where its box has one frame, and over boxes of many.
#[test]
fn the_kernel_has_the_variance_asked_of_it() {
    let mut line = DelayLine::<f64>::new(Samples::new(600));
    for variance in [
        0.0, 0.05, 0.3, 0.6666, 0.7, 1.9, 2.0, 5.0, 33.3, 400.0, 2_000.0,
    ] {
        let kernel = Kernel::<f64>::new(variance, 200);
        let centre = 250;
        let (mut sum, mut second) = (0.0, 0.0);
        for offset in -200i64..=200 {
            // A line holding one impulse `centre + offset` frames back.
            line.reset();
            line.push(1.0);
            for _ in 0..(centre as i64 + offset) {
                line.push(0.0);
            }
            let weight = kernel.read(&line, centre);
            assert!(weight >= 0.0, "{variance}: {weight} at {offset}");
            sum += weight;
            second += weight * (offset * offset) as f64;
        }
        assert!((sum - 1.0).abs() < 1e-12, "{variance}: sum {sum}");
        assert!((second - variance).abs() < 1e-9, "{variance}: {second}");
    }
}

/// A kernel reaches no further than the side of the string it smooths lets it.
#[test]
fn the_kernel_stays_inside_its_side() {
    for side in 1..40 {
        for variance in [0.5, 10.0, 1e6] {
            let kernel = Kernel::<f64>::new(variance, side);
            assert!(
                (kernel.half == 0 && kernel.edge == 0.0) || kernel.reach() < side,
                "{side}, {variance}: {}",
                kernel.reach()
            );
        }
    }
}
