use num_complex::Complex64;
use tutti_buffers::ChannelIndex;
use tutti_dsp_fixtures::dtft;
use tutti_dsp_lti::{OutputOutOfRange, ResponseError};

use super::*;
use crate::{FirDesign, FirResponse};

fn low_pass() -> Fir {
    FirDesign::new(
        FirResponse::LowPass {
            cutoff: Hz::new(4_000.0),
        },
        Hz::new(1_000.0),
    )
    .design(SampleRate::HZ_48000)
    .unwrap()
}

/// The response the system reports is the DTFT of the taps, the sum `h[n] e^(-jwn)`.
#[test]
fn the_frequency_response_is_the_dtft_of_the_taps() {
    let fir = low_pass();
    let frequencies = [0.0, 1_000.0, 4_000.0, 9_000.0, 24_000.0].map(Hz::new);
    let mut gain = [Complex64::new(0.0, 0.0); 5];
    fir.frequency_response(ChannelIndex::new(0).unwrap(), &frequencies, &mut gain)
        .unwrap();
    for (g, f) in gain.iter().zip(frequencies) {
        let (re, im) = dtft(fir.taps(), f.get() / 48_000.0 * core::f64::consts::TAU);
        assert!(
            (g.re - re).abs() < 1e-12 && (g.im - im).abs() < 1e-12,
            "{f:?}"
        );
    }
}

#[test]
fn a_fir_is_a_stable_system_with_its_delay_as_latency() {
    let fir = low_pass();
    let d = fir.delay();
    assert_eq!(fir.latency().get(), d);
    assert_eq!(fir.tail(Db::new(-60.0)), Tail::Finite(d));
    assert_eq!(fir.spectral_radius().unwrap(), 0.0);
    assert!(fir.is_stable());
    // The peak of the response never exceeds the l1 norm.
    let peak = (0..=256)
        .map(|i| {
            tutti_dsp_fixtures::dtft_magnitude(
                fir.taps(),
                core::f64::consts::PI * f64::from(i) / 256.0,
            )
        })
        .fold(0.0, f64::max);
    assert!(peak <= fir.hinf_norm().unwrap());
    assert_eq!(fir.sample_rate(), SampleRate::HZ_48000);
}

#[test]
fn an_output_the_filter_does_not_have_is_refused() {
    let fir = low_pass();
    let mut gain = [Complex64::new(7.0, 0.0)];
    let output = ChannelIndex::new(1).unwrap();
    let got = fir.frequency_response(output, &[Hz::new(100.0)], &mut gain);
    assert_eq!(
        got,
        Err(ResponseError::Output(OutputOutOfRange {
            output,
            outputs: fir.outputs()
        }))
    );
    assert_eq!(gain[0], Complex64::new(7.0, 0.0));
}

/// The l1 norm is the sum of the taps' magnitudes and the tail the taps after the centre, of a
/// filter written out by hand: `|.25| + |-.5| + 1 + |-.5| + .25` is 2.5 and two taps follow the
/// centre.
#[test]
fn the_norm_and_tail_of_a_filter_written_by_hand() {
    let fir = Fir::new([0.25, -0.5, 1.0, -0.5, 0.25].into(), SampleRate::HZ_48000);
    assert_eq!(fir.l1_norm().unwrap(), 2.5);
    assert_eq!(fir.tail(Db::new(-60.0)), Tail::Finite(Samples::new(2)));
    assert_eq!(fir.latency().get(), Samples::new(2));
    let one = Fir::new([1.0].into(), SampleRate::HZ_48000);
    assert_eq!(one.tail(Db::new(-60.0)), Tail::None);
    assert_eq!(one.l1_norm().unwrap(), 1.0);
}

/// Frequencies and places for the gains that differ in number are refused by name and write
/// nothing, not truncated to the shorter.
#[test]
fn a_length_mismatch_is_refused_and_writes_nothing() {
    let fir = low_pass();
    let frequencies = [Hz::new(100.0); 3];
    let mut gain = [Complex64::new(7.0, 7.0); 2];
    assert_eq!(
        fir.frequency_response(ChannelIndex::new(0).unwrap(), &frequencies, &mut gain),
        Err(ResponseError::Length {
            frequencies: 3,
            gain: 2
        })
    );
    assert_eq!(gain, [Complex64::new(7.0, 7.0); 2]);
}
