use tutti_units::Unit;

/// The rate `r` of the logistic map, in `0..=4`: the range on which the map keeps `[0, 1]` inside
/// itself. The map converges to a fixed point below 3, a cycle from 3, and is chaotic above about
/// 3.57.
///
/// ```
/// use tutti_dsp_chaos::LogisticRate;
///
/// assert_eq!(LogisticRate::new(4.0).map(LogisticRate::get), Some(4.0));
/// assert_eq!(LogisticRate::new(4.1), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[cfg_attr(feature = "serde", unit(Serde))]
#[unit(range(min = 0.0, max = 4.0, neutral = 3.9))]
pub struct LogisticRate(f64);

/// The parameter `a` of the Henon map, in `0..=2`. The classical value is 1.4.
///
/// ```
/// use tutti_dsp_chaos::HenonA;
///
/// assert_eq!(HenonA::new(1.4).map(HenonA::get), Some(1.4));
/// assert_eq!(HenonA::new(-0.1), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[cfg_attr(feature = "serde", unit(Serde))]
#[unit(range(min = 0.0, max = 2.0, neutral = 1.4))]
pub struct HenonA(f64);

/// The parameter `b` of the Henon map, in `0..=1`: the factor by which the map shrinks an area
/// (its Jacobian determinant is `-b`). The classical value is 0.3.
///
/// ```
/// use tutti_dsp_chaos::HenonB;
///
/// assert_eq!(HenonB::new(0.3).map(HenonB::get), Some(0.3));
/// assert_eq!(HenonB::new(1.1), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[cfg_attr(feature = "serde", unit(Serde))]
#[unit(range(min = 0.0, max = 1.0, neutral = 0.3))]
pub struct HenonB(f64);

/// A positive coefficient of a flow (`sigma`, `rho`, `beta` of [`Lorenz`](crate::Lorenz); `a`, `b`, `c` of
/// [`Rossler`](crate::Rossler)): above 0 and at most 1000.
///
/// ```
/// use tutti_dsp_chaos::Coefficient;
///
/// assert_eq!(Coefficient::new(28.0).map(Coefficient::get), Some(28.0));
/// assert_eq!(Coefficient::new(0.0), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[cfg_attr(feature = "serde", unit(Serde))]
#[unit(range(min = f64::MIN_POSITIVE, max = 1000.0, neutral = 1.0))]
pub struct Coefficient(f64);

/// The integration step `h` of a flow, in the flow's own time units, above 0 and at most 0.1
/// (past which the fourth-order method is not accurate on the classical systems).
///
/// ```
/// use tutti_dsp_chaos::StepSize;
///
/// assert_eq!(StepSize::new(0.01).map(StepSize::get), Some(0.01));
/// assert_eq!(StepSize::new(0.5), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[cfg_attr(feature = "serde", unit(Serde))]
#[unit(range(min = f64::MIN_POSITIVE, max = 0.1, neutral = 0.01))]
pub struct StepSize(f64);

/// Each parameter is a param in its own number: a write outside its range, or a NaN, is refused.
#[cfg(feature = "param")]
mod param {
    use tutti_param::{ByUnit, ParamValue};

    use super::{Coefficient, HenonA, HenonB, LogisticRate, StepSize};

    impl ParamValue for LogisticRate {
        type Encoding = ByUnit;
    }

    impl ParamValue for HenonA {
        type Encoding = ByUnit;
    }

    impl ParamValue for HenonB {
        type Encoding = ByUnit;
    }

    impl ParamValue for Coefficient {
        type Encoding = ByUnit;
    }

    impl ParamValue for StepSize {
        type Encoding = ByUnit;
    }
}
