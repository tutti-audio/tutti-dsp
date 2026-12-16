use super::*;
use tutti_units::Samples;

/// `H(z) = g`, a gain: radius 0, `l1 = |g|`, and the same response at every frequency.
struct Gain(f64);

impl Lti for Gain {
    fn latency(&self) -> Latency {
        Latency::ZERO
    }
    fn tail(&self, _floor: Db) -> Tail {
        Tail::None
    }
    fn frequency_response(
        &self,
        output: ChannelIndex,
        freqs: &[Hz],
        gain: &mut [Complex64],
    ) -> Result<(), OutputOutOfRange> {
        self.check_output(output)?;
        assert_eq!(freqs.len(), gain.len());
        gain.fill(Complex64::new(self.0, 0.0));
        Ok(())
    }
    fn spectral_radius(&self) -> f64 {
        0.0
    }
    fn l1_norm(&self) -> f64 {
        self.0.abs()
    }
}

/// `H(z) = 1 / (1 - a z^-1)`: a pole at `a`, `l1 = 1 / (1 - |a|)` for `|a| < 1`.
struct Pole(f64);

impl Lti for Pole {
    fn latency(&self) -> Latency {
        Latency::new(Samples::new(3))
    }
    fn tail(&self, _floor: Db) -> Tail {
        Tail::Unbounded
    }
    fn frequency_response(
        &self,
        output: ChannelIndex,
        _: &[Hz],
        _: &mut [Complex64],
    ) -> Result<(), OutputOutOfRange> {
        self.check_output(output)
    }
    fn spectral_radius(&self) -> f64 {
        self.0.abs()
    }
    fn l1_norm(&self) -> f64 {
        1.0 / (1.0 - self.0.abs())
    }
}

/// A system is one input and one output unless it says otherwise, and the H-infinity bound
/// defaults to the l1 norm that never falls under it.
#[test]
fn the_defaults_are_mono_and_the_l1_norm() {
    let gain = Gain(-0.25);
    assert_eq!(
        (gain.inputs(), gain.outputs()),
        (ChannelCount::MONO, ChannelCount::MONO)
    );
    assert_eq!(gain.hinf_norm(), 0.25);
}

/// Stable means a spectral radius under 1: 0.99 is, 1.0 (a lossless loop) and 1.01 are not.
#[test]
fn a_system_is_stable_below_a_radius_of_one() {
    assert!(
        Gain(2.0).is_stable(),
        "a gain has no state, whatever its size"
    );
    assert!(Pole(0.99).is_stable());
    assert!(!Pole(1.0).is_stable());
    assert!(!Pole(1.01).is_stable());
    assert!(!Pole(f64::NAN).is_stable());
}

/// The latency is a count of frames and the tail a figure in frames, `Unbounded` for a loop.
#[test]
fn latency_and_tail_are_in_frames() {
    assert_eq!(Pole(0.5).latency(), Latency::new(Samples::new(3)));
    assert_eq!(Pole(0.5).tail(TAIL_FLOOR), Tail::Unbounded);
    assert_eq!(Gain(1.0).tail(TAIL_FLOOR), Tail::None);
    assert_eq!(TAIL_FLOOR, Db::new(-60.0));
}

/// The response of a gain is the gain at every frequency.
#[test]
fn a_gains_response_is_flat() {
    let freqs = [Hz::new(100.0), Hz::new(1_000.0), Hz::new(10_000.0)];
    let mut gain = [Complex64::new(f64::NAN, f64::NAN); 3];
    Gain(0.5)
        .frequency_response(ChannelIndex::new(0).unwrap(), &freqs, &mut gain)
        .unwrap();
    assert_eq!(gain, [Complex64::new(0.5, 0.0); 3]);
}

/// A response asked of an output the system does not have is an error at the call and writes
/// nothing, where the old answer was a NaN-filled gain: a one-output system has outputs 0 only.
#[test]
fn an_output_the_system_does_not_have_is_refused_and_nothing_is_written() {
    let freqs = [Hz::new(100.0)];
    let mut gain = [Complex64::new(7.0, 7.0)];
    let output = ChannelIndex::new(1).unwrap();
    assert_eq!(
        Gain(0.5).frequency_response(output, &freqs, &mut gain),
        Err(OutputOutOfRange {
            output,
            outputs: ChannelCount::MONO
        })
    );
    assert_eq!(gain, [Complex64::new(7.0, 7.0)]);
    assert_eq!(
        Gain(0.5).check_output(ChannelIndex::new(0).unwrap()),
        Ok(())
    );
}
