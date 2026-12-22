use super::*;

/// A system of `outputs` outputs that follows the contract of `frequency_response`: it checks its
/// arguments first, then writes a marker the test can find.
struct Wide {
    outputs: ChannelCount,
    radius: Option<f64>,
    l1: Option<f64>,
}

impl Lti for Wide {
    fn outputs(&self) -> ChannelCount {
        self.outputs
    }
    fn latency(&self) -> Latency {
        Latency::ZERO
    }
    fn tail(&self, _floor: Db) -> Tail {
        Tail::None
    }
    fn frequency_response(
        &self,
        output: ChannelIndex,
        frequencies: &[Hz],
        gain: &mut [Complex64],
    ) -> Result<(), ResponseError> {
        self.check_response(output, frequencies, gain)?;
        gain.fill(Complex64::new(1.0, 0.0));
        Ok(())
    }
    fn spectral_radius(&self) -> Option<f64> {
        self.radius
    }
    fn l1_norm(&self) -> Option<f64> {
        self.l1
    }
}

fn system(radius: f64) -> Wide {
    Wide {
        outputs: ChannelCount::MONO,
        radius: Some(radius),
        l1: Some(0.25),
    }
}

/// A system is one input and one output unless it says otherwise, and the H-infinity bound
/// defaults to the l1 norm that never falls under it.
#[test]
fn the_defaults_are_mono_and_the_l1_norm() {
    let s = system(0.0);
    assert_eq!(
        (s.inputs(), s.outputs()),
        (ChannelCount::MONO, ChannelCount::MONO)
    );
    assert_eq!(s.hinf_norm(), s.l1_norm());
    assert_eq!(s.hinf_norm(), Some(0.25));
}

/// A system with no bound known answers `None`, not an infinity: it is not stable, and its
/// H-infinity bound, which defaults to the l1 norm, is `None` too.
#[test]
fn no_bound_known_is_none_and_not_stable() {
    let unbounded = Wide {
        outputs: ChannelCount::MONO,
        radius: None,
        l1: None,
    };
    assert!(!unbounded.is_stable());
    assert_eq!(unbounded.l1_norm(), None);
    assert_eq!(unbounded.hinf_norm(), None);
}

/// Stable means a spectral radius under 1: 0.99 is, 1.0 (a lossless loop) and 1.01 are not, and a
/// radius that is NaN is not.
#[test]
fn a_system_is_stable_below_a_radius_of_one() {
    assert!(system(0.0).is_stable());
    assert!(system(0.99).is_stable());
    assert!(!system(1.0).is_stable());
    assert!(!system(1.01).is_stable());
    assert!(!system(f64::NAN).is_stable());
    assert!(!system(f64::INFINITY).is_stable());
}

/// `check_output` accepts each output below `outputs()` and refuses the next, naming both.
#[test]
fn an_output_is_accepted_below_the_count_and_refused_at_it() {
    let two = Wide {
        outputs: ChannelCount::STEREO,
        radius: Some(0.0),
        l1: Some(1.0),
    };
    for output in 0..2 {
        assert_eq!(two.check_output(ChannelIndex::new(output).unwrap()), Ok(()));
    }
    let output = ChannelIndex::new(2).unwrap();
    assert_eq!(
        two.check_output(output),
        Err(OutputOutOfRange {
            output,
            outputs: ChannelCount::STEREO
        })
    );
}

/// A response asked of an output the system does not have is refused at the call and writes
/// nothing: a one-output system has output 0 only.
#[test]
fn an_output_the_system_does_not_have_is_refused_and_nothing_is_written() {
    let frequencies = [Hz::new(100.0)];
    let mut gain = [Complex64::new(7.0, 7.0)];
    let output = ChannelIndex::new(1).unwrap();
    assert_eq!(
        system(0.0).frequency_response(output, &frequencies, &mut gain),
        Err(ResponseError::Output(OutputOutOfRange {
            output,
            outputs: ChannelCount::MONO
        }))
    );
    assert_eq!(gain, [Complex64::new(7.0, 7.0)]);
}

/// A `gain` of another length than `frequencies` is refused in either direction and writes nothing,
/// where a zip would write the shorter prefix and return `Ok`.
#[test]
fn a_length_mismatch_is_refused_and_nothing_is_written() {
    let first = ChannelIndex::new(0).unwrap();
    let frequencies = [Hz::new(100.0), Hz::new(200.0), Hz::new(300.0)];
    let marker = Complex64::new(7.0, 7.0);

    let mut short = [marker; 2];
    assert_eq!(
        system(0.0).frequency_response(first, &frequencies, &mut short),
        Err(ResponseError::Length {
            frequencies: 3,
            gain: 2
        })
    );
    assert_eq!(short, [marker; 2]);

    let mut long = [marker; 4];
    assert_eq!(
        system(0.0).frequency_response(first, &frequencies, &mut long),
        Err(ResponseError::Length {
            frequencies: 3,
            gain: 4
        })
    );
    assert_eq!(long, [marker; 4]);

    let mut exact = [marker; 3];
    assert_eq!(
        system(0.0).frequency_response(first, &frequencies, &mut exact),
        Ok(())
    );
    assert_eq!(exact, [Complex64::new(1.0, 0.0); 3]);
}

/// The output is checked before the length, so a call that is wrong in both names the output.
#[test]
fn a_call_wrong_in_both_names_the_output() {
    let output = ChannelIndex::new(5).unwrap();
    let mut gain = [Complex64::new(0.0, 0.0); 2];
    assert!(matches!(
        system(0.0).frequency_response(output, &[Hz::new(1.0)], &mut gain),
        Err(ResponseError::Output(_))
    ));
}

/// The messages say what is wrong in numbers.
#[test]
fn the_errors_print_their_figures() {
    let output = ChannelIndex::new(3).unwrap();
    assert_eq!(
        OutputOutOfRange {
            output,
            outputs: ChannelCount::MONO
        }
        .to_string(),
        "output 3 does not exist: the system has 1 outputs"
    );
    assert_eq!(
        ResponseError::Length {
            frequencies: 5,
            gain: 4
        }
        .to_string(),
        "5 frequencies asked for, 4 places to write the gains"
    );
    assert_eq!(
        ResponseError::from(OutputOutOfRange {
            output,
            outputs: ChannelCount::STEREO
        })
        .to_string(),
        "output 3 does not exist: the system has 2 outputs"
    );
}
