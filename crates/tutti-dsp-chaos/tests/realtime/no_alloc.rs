//! Each generator, in both widths, steps, ticks, fills a block and restarts without allocating.

use assert_no_alloc::assert_no_alloc;
use tutti_dsp_chaos::{
    Coefficient, Henon, HenonA, HenonB, Integrated, Iterated, Logistic, LogisticRate, Lorenz,
    Rossler, StepSize,
};
use tutti_units::Real;

fn every_generator_without_allocating<F: Real>() {
    let step = StepSize::new(0.01).unwrap();
    let mut block = [F::ZERO; 256];
    let mut logistic = Iterated::<F, _, 1>::new(
        Logistic::new(LogisticRate::new(3.9).unwrap()),
        [F::lit(0.3)],
    )
    .unwrap();
    let henon = Henon::new(HenonA::new(1.4).unwrap(), HenonB::new(0.3).unwrap());
    let mut henon = Iterated::<F, _, 2>::new(henon, [F::lit(0.1); 2]).unwrap();
    let mut lorenz = Integrated::<F, _, 3>::new(Lorenz::classical(), step, [F::ONE; 3]).unwrap();
    let mut rossler = Integrated::<F, _, 3>::new(Rossler::classical(), step, [F::ONE; 3]).unwrap();
    // A system that escapes resets inside the gate too.
    let wild = Lorenz::new(
        Coefficient::new(1000.0).unwrap(),
        Coefficient::new(28.0).unwrap(),
        Coefficient::new(1000.0).unwrap(),
    );
    let mut escaping =
        Integrated::<F, _, 3>::new(wild, StepSize::new(0.1).unwrap(), [F::ONE; 3]).unwrap();
    assert_no_alloc(|| {
        for _ in 0..50 {
            logistic.process(&mut block);
            henon.process(&mut block);
            lorenz.process(&mut block);
            rossler.process(&mut block);
            escaping.process(&mut block);
        }
        let _ = (
            logistic.step(),
            henon.tick(),
            lorenz.state(),
            rossler.resets(),
        );
        lorenz.restart();
    });
    assert!(escaping.resets() > 0);
}

#[test]
fn every_generator_of_a_single_precision_source_runs_without_allocating() {
    every_generator_without_allocating::<f32>();
}

#[test]
fn every_generator_of_a_double_precision_source_runs_without_allocating() {
    every_generator_without_allocating::<f64>();
}
