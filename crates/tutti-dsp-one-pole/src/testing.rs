//! The signals and checks the tests of the smoother and the follower share.

use tutti_units::{Ballistics, Hz, Real, SampleRate, Seconds};

use crate::Pole;

/// `frames` of an `f64` signal that needs more than 24 significant bits: frame `k` is
/// `(0x2000_0001 + 3k) / 2^31`, an odd 29-bit integer over a power of two, so an `f32` cannot hold
/// it and a processor that narrows to `f32` anywhere returns a different value.
pub(crate) fn wide_signal(frames: usize) -> Vec<f64> {
    const BASE: i64 = 0x2000_0001;
    const SCALE: f64 = 2_147_483_648.0;
    (0..frames as i64)
        .map(|k| (BASE + 3 * k) as f64 / SCALE)
        .collect()
}

/// Asserts `got` and `want` have one length and agree to `tolerance` at every frame; the failure
/// names the first frame that does not (a NaN never agrees), with both values.
#[track_caller]
pub(crate) fn assert_close<F: Real>(got: &[F], want: &[F], tolerance: f64) {
    assert_eq!(got.len(), want.len(), "block lengths differ");
    let diff = |i: usize| (Into::<f64>::into(got[i]) - Into::<f64>::into(want[i])).abs();
    if let Some(i) = (0..got.len()).find(|&i| diff(i).is_nan() || diff(i) > tolerance) {
        panic!(
            "frame {i}: got {} want {} (|diff| {:e} over tolerance {tolerance:e})",
            got[i],
            want[i],
            diff(i)
        );
    }
}

/// The smoothing figures of a time constant, as the numbers a test pins: the coefficient `c` and
/// the decay `r` of the [`Pole`] built from it.
pub(crate) trait TimeConstantFigures {
    fn to_one_pole_coefficient(self, rate: SampleRate) -> f64;
    fn to_one_pole_decay(self, rate: SampleRate) -> f64;
    fn to_one_pole_coefficient_over(self, step: Seconds) -> f64;
}

impl TimeConstantFigures for Seconds {
    fn to_one_pole_coefficient(self, rate: SampleRate) -> f64 {
        Pole::<f64>::from_time_constant(self, rate).coefficient()
    }
    fn to_one_pole_decay(self, rate: SampleRate) -> f64 {
        Pole::<f64>::from_time_constant(self, rate).decay()
    }
    fn to_one_pole_coefficient_over(self, step: Seconds) -> f64 {
        Pole::<f64>::from_time_constant_over(self, step).coefficient()
    }
}

/// The smoothing figures of a cutoff.
pub(crate) trait CutoffFigures {
    fn to_one_pole_coefficient(self, rate: SampleRate) -> f64;
    fn to_one_pole_decay(self, rate: SampleRate) -> f64;
}

impl CutoffFigures for Hz {
    fn to_one_pole_coefficient(self, rate: SampleRate) -> f64 {
        Pole::<f64>::from_cutoff(self, rate).coefficient()
    }
    fn to_one_pole_decay(self, rate: SampleRate) -> f64 {
        Pole::<f64>::from_cutoff(self, rate).decay()
    }
}

/// The figures of an attack and release pair.
pub(crate) trait BallisticsFigures {
    fn to_coefficients(self, rate: SampleRate) -> (f64, f64);
    fn to_coefficient_over(self, rising: bool, dt: Seconds) -> f64;
}

impl BallisticsFigures for Ballistics {
    fn to_coefficients(self, rate: SampleRate) -> (f64, f64) {
        (
            self.attack().to_one_pole_coefficient(rate),
            self.release().to_one_pole_coefficient(rate),
        )
    }
    fn to_coefficient_over(self, rising: bool, dt: Seconds) -> f64 {
        let time = if rising {
            self.attack()
        } else {
            self.release()
        };
        time.to_one_pole_coefficient_over(dt)
    }
}
