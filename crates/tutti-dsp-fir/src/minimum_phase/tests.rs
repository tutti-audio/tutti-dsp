use core::f64::consts::PI;

use num_complex::Complex64;
use tutti_dsp_analysis::{Cepstrum, CepstrumSize};
use tutti_dsp_fixtures::dtft_magnitude;
use tutti_dsp_lti::Lti;
use tutti_spectrum::{Coefficient, SpectrumMut};
use tutti_units::{Db, Hz, SampleRate, Samples, Tail};

use super::*;
use crate::testing::stopband;
use crate::{FirDesign, FirResponse};

fn rate() -> SampleRate {
    SampleRate::HZ_48000
}

fn low_pass(attenuation: f64, transition: f64) -> Fir {
    FirDesign::new(
        FirResponse::LowPass {
            cutoff: Hz::new(6_000.0),
        },
        Hz::new(transition),
    )
    .with_attenuation(stopband(attenuation))
    .design(rate())
    .unwrap()
}

/// The zeros of the polynomial `h[0] z^(n-1) + .. + h[n-1]`, by Durand-Kerner iteration.
fn zeros(h: &[f64]) -> Vec<Complex64> {
    let n = h.len() - 1;
    let lead = h[0];
    let coefficient: Vec<f64> = h.iter().map(|c| c / lead).collect();
    let eval = |z: Complex64| {
        coefficient
            .iter()
            .fold(Complex64::new(0.0, 0.0), |a, &c| a * z + c)
    };
    let mut roots: Vec<Complex64> = (0..n)
        .map(|k| Complex64::from_polar(1.0, 0.4 + 2.0 * PI * k as f64 / n as f64) * 0.9)
        .collect();
    for _ in 0..2000 {
        for i in 0..n {
            let mut denominator = Complex64::new(1.0, 0.0);
            for j in 0..n {
                if i != j {
                    denominator *= roots[i] - roots[j];
                }
            }
            let step = eval(roots[i]) / denominator;
            roots[i] -= step;
        }
    }
    roots
}

/// `|1 - 2.5 z^-1 + z^-2| = |(1 - 2 z^-1)(1 - .5 z^-1)|` and `|1 - 2 e^(-jw)| = 2 |1 - .5 e^(-jw)|`,
/// so the section's minimum-phase form is `2 (1 - .5 z^-1)^2`, and the square of the section,
/// `[1, -5, 8.25, -5, 1]`, becomes `4 (1 - .5 z^-1)^4`: the taps `4 * [1, -2, 1.5, -.5, .0625]`.
#[test]
fn a_filter_with_known_zeros_gives_the_closed_form_minimum_phase_taps() {
    let fir = Fir::new([1.0, -5.0, 8.25, -5.0, 1.0].into(), rate());
    let min = fir.to_minimum_phase().unwrap();
    let want = [4.0, -8.0, 6.0, -2.0, 0.25];
    assert_eq!(min.taps().len(), 5);
    for (got, want) in min.taps().iter().zip(want) {
        assert!((got - want).abs() < 1e-9, "{:?}", min.taps());
    }
}

#[test]
fn the_magnitude_response_is_unchanged() {
    let fir = low_pass(60.0, 2_000.0);
    let min = fir.to_minimum_phase().unwrap();
    let peak = (0..=2048)
        .map(|i| dtft_magnitude(fir.taps(), PI * f64::from(i) / 2048.0))
        .fold(0.0, f64::max);
    let worst = (0..=2048)
        .map(|i| {
            let w = PI * f64::from(i) / 2048.0;
            (dtft_magnitude(min.taps(), w) - dtft_magnitude(fir.taps(), w)).abs()
        })
        .fold(0.0, f64::max);
    assert!(worst < 1e-3 * peak, "worst error {worst}");
}

#[test]
fn every_zero_is_inside_or_on_the_unit_circle() {
    let fir = low_pass(40.0, 6_000.0);
    assert!(fir.len().get() <= 31, "{}", fir.len().get());
    let outside = |taps: &[f64]| zeros(taps).iter().map(|z| z.norm()).fold(0.0, f64::max);
    // The original has the reciprocal of every zero off the circle, so it has some outside it.
    assert!(outside(fir.taps()) > 1.05);
    let min = fir.to_minimum_phase().unwrap();
    assert!(outside(min.taps()) < 1.0 + 1e-3, "{}", outside(min.taps()));
}

/// The energy of the first `k` taps is at least the linear-phase filter's, for every `k` (of all
/// filters with a magnitude response, the minimum-phase one has the most energy in its first taps),
/// and the totals are equal (Parseval).
#[test]
fn the_energy_is_in_front_of_the_linear_phase_filters() {
    let fir = low_pass(60.0, 2_000.0);
    let min = fir.to_minimum_phase().unwrap();
    let (mut a, mut b) = (0.0, 0.0);
    for (m, l) in min.taps().iter().zip(fir.taps()) {
        a += m * m;
        b += l * l;
        assert!(a >= b * (1.0 - 1e-6), "{a} < {b}");
    }
    assert!((a - b).abs() < 1e-3 * b, "{a} {b}");
    // At the centre, where the linear-phase filter has most of its energy, the gain is large.
    let centre = fir.taps().len() / 2;
    let front: f64 = min.taps()[..=centre].iter().map(|h| h * h).sum();
    assert!(front > 0.99 * a);
}

#[test]
fn the_result_is_a_minimum_phase_filter_with_no_delay() {
    let fir = low_pass(60.0, 2_000.0);
    let min = fir.to_minimum_phase().unwrap();
    assert_eq!(min.len(), fir.len());
    assert_eq!(min.sample_rate(), fir.sample_rate());
    assert!(min.latency().is_zero());
    assert_eq!(
        min.tail(Db::new(-60.0)),
        Tail::Finite(Samples::new(fir.len().get() - 1))
    );
    // Fewer than the linear-phase filter's delay frames pass before the response is there.
    assert!(min.taps().iter().any(|&h| h.abs() > 0.1));
}

/// A frequency response is minimum phase exactly when its complex cepstrum is causal (Julius O.
/// Smith, *Spectral Audio Signal Processing*, "Minimum-Phase and Causal Cepstra"): the result's
/// cepstrum has next to nothing at negative quefrency, which wraps to the end, while the
/// linear-phase original's has terms there and the delay of its centre.
#[test]
fn the_result_has_a_causal_complex_cepstrum() {
    // Zeros on the unit circle, as a designed filter's stopband has, make the phase of the
    // spectrum jump, which a cepstrum cannot unwrap: this filter has zeros at 2 and 1/2 only.
    let fir = Fir::new([1.0, -5.0, 8.25, -5.0, 1.0].into(), rate());
    let min = fir.to_minimum_phase().unwrap();
    let size = 1 << 10;
    let mut cepstrum = Cepstrum::<f64>::new(CepstrumSize::new(size).unwrap());
    let mut out = vec![0.0; size];
    cepstrum
        .complex(min.taps(), SpectrumMut::<f64, Coefficient>::new(&mut out))
        .unwrap();
    let causal: f64 = out[..size / 2].iter().map(|c| c.abs()).sum();
    let anticausal: f64 = out[size / 2..].iter().map(|c| c.abs()).sum();
    assert!(anticausal < 1e-6 * causal, "{anticausal} vs {causal}");
    // The linear-phase original is not minimum phase: its cepstrum has anticausal terms.
    let delay = cepstrum
        .complex(fir.taps(), SpectrumMut::<f64, Coefficient>::new(&mut out))
        .unwrap();
    let anticausal: f64 = out[size / 2..].iter().map(|c| c.abs()).sum();
    assert_eq!(delay, 2);
    assert!(anticausal > 0.1 * causal, "{anticausal} vs {causal}");
}

/// The system the result answers is the original's magnitude at every frequency, read through
/// `Lti`, with a latency of 0.
#[test]
fn the_lti_response_has_the_magnitude_of_the_original() {
    use tutti_buffers::ChannelIndex;
    let fir = low_pass(60.0, 2_000.0);
    let min = fir.to_minimum_phase().unwrap();
    let frequencies: Vec<Hz> = (0..=200).map(|i| Hz::new(120.0 * f64::from(i))).collect();
    let mut a = vec![Complex64::new(0.0, 0.0); frequencies.len()];
    let mut b = a.clone();
    let output = ChannelIndex::new(0).unwrap();
    fir.frequency_response(output, &frequencies, &mut a)
        .unwrap();
    min.frequency_response(output, &frequencies, &mut b)
        .unwrap();
    for (x, y) in a.iter().zip(&b) {
        assert!(
            (x.norm() - y.norm()).abs() < 1e-3,
            "{} {}",
            x.norm(),
            y.norm()
        );
    }
    assert!(
        (min.l1_norm().unwrap() - min.taps().iter().map(|h| h.abs()).sum::<f64>()).abs() < 1e-15
    );
    assert_eq!(min.spectral_radius().unwrap(), 0.0);
    assert!(min.is_stable());
}

#[test]
fn a_filter_with_no_response_is_refused() {
    let silent = Fir::new([0.0, 0.0, 0.0].into(), rate());
    assert_eq!(silent.to_minimum_phase(), Err(FirError::NoResponse));
}

#[test]
fn a_filter_whose_transform_is_too_large_is_refused() {
    let taps = vec![1.0; MAX_MINIMUM_PHASE_LEN + 1].into();
    let long = Fir::new(taps, rate());
    assert_eq!(
        long.to_minimum_phase(),
        Err(FirError::TooLong {
            len: MAX_MINIMUM_PHASE_LEN + 1,
            max: MAX_MINIMUM_PHASE_LEN
        })
    );
}
