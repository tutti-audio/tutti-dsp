//! The helpers the tests of the sections share that name a section; the signals and checks that
//! do not are `tutti-dsp-fixtures`'.

use tutti_units::Real;

/// Runs `section` over `input` on one channel from silence and returns the output.
pub(crate) fn run<S: crate::Section<Sample = f64>>(section: &S, input: &[f64]) -> Vec<f64> {
    let mut state = S::State::default();
    input.iter().map(|&x| section.tick(&mut state, x)).collect()
}

/// `input` through `series` from silence.
pub(crate) fn run_series<S: crate::Section<Sample = f64>>(
    series: &crate::Series<S>,
    input: &[f64],
) -> Vec<f64> {
    let mut states = vec![S::State::default(); series.len()];
    input.iter().map(|&x| series.tick(&mut states, x)).collect()
}

/// The unit impulse response of `section`, `frames` long.
pub(crate) fn impulse<S: crate::Section<Sample = f64>>(section: &S, frames: usize) -> Vec<f64> {
    let mut input = vec![0.0; frames];
    input[0] = 1.0;
    run(section, &input)
}

/// The modulus and argument of a complex number: `num-complex` has them only with its `std` or
/// `libm` feature, which this crate does not turn on.
pub(crate) trait Polar {
    fn modulus(self) -> f64;
    fn argument(self) -> f64;
}

impl Polar for num_complex::Complex64 {
    fn modulus(self) -> f64 {
        <f64 as Real>::sqrt(self.re * self.re + self.im * self.im)
    }

    fn argument(self) -> f64 {
        <f64 as Real>::atan2(self.im, self.re)
    }
}
