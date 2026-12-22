//! Every provided method of `Lti` that its docs do not label `# Real-time` allocates nothing: the
//! counts, the checks and the stability test. `frequency_response` is the labelled one, and is the
//! implementation's to make.

use assert_no_alloc::assert_no_alloc;
use num_complex::Complex64;
use tutti_buffers::ChannelIndex;
use tutti_dsp_lti::{Lti, ResponseError};
use tutti_units::{Db, Hz, Latency, Tail};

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
        frequencies: &[Hz],
        gain: &mut [Complex64],
    ) -> Result<(), ResponseError> {
        self.check_response(output, frequencies, gain)?;
        gain.fill(Complex64::new(self.0, 0.0));
        Ok(())
    }
    fn spectral_radius(&self) -> Option<f64> {
        Some(0.5)
    }
    fn l1_norm(&self) -> Option<f64> {
        Some(self.0.abs())
    }
}

#[test]
fn the_provided_methods_allocate_nothing() {
    let system = Gain(0.5);
    let first = ChannelIndex::new(0).unwrap();
    let second = ChannelIndex::new(1).unwrap();
    let frequencies = [Hz::new(100.0); 4];
    let gain = [Complex64::new(0.0, 0.0); 4];
    let mut refused = 0;
    assert_no_alloc(|| {
        for _ in 0..1000 {
            refused += usize::from(system.check_output(second).is_err());
            refused += usize::from(
                system
                    .check_response(first, &frequencies, &gain[..3])
                    .is_err(),
            );
            refused += usize::from(system.check_response(first, &frequencies, &gain).is_err());
            assert_eq!(system.inputs(), system.outputs());
            assert!(system.is_stable());
            assert_eq!(system.hinf_norm().unwrap(), 0.5);
        }
    });
    assert_eq!(refused, 2000);
}
