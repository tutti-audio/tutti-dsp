use core::f64::consts::PI;

use tutti_buffers::ChannelCount;
use tutti_dsp_fixtures::{dtft, dtft_magnitude};
use tutti_units::{Latency, Real, Tail};

use super::*;
use crate::testing::stopband;

const RATE: SampleRate = SampleRate::HZ_48000;

/// A one-pole `H(z) = 1 / (1 - a z^-1)`: a band with a closed-form response and a radius `a`, the
/// kind of section an equalizer is made of.
struct OnePole {
    a: f64,
}

impl OnePole {
    fn magnitude(&self, w: f64) -> f64 {
        1.0 / Real::sqrt(1.0 - 2.0 * self.a * Real::cos(w) + self.a * self.a)
    }
}

impl Lti for OnePole {
    fn latency(&self) -> Latency {
        Latency::ZERO
    }
    fn tail(&self, _floor: Db) -> Tail {
        Tail::Unknown
    }
    fn frequency_response(
        &self,
        output: tutti_buffers::ChannelIndex,
        frequencies: &[Hz],
        gain: &mut [Complex64],
    ) -> Result<(), tutti_dsp_lti::ResponseError> {
        self.check_output(output)?;
        for (g, f) in gain.iter_mut().zip(frequencies) {
            let w = f.to_radians_per_frame(RATE).get();
            *g = Complex64::new(1.0, 0.0)
                / (Complex64::new(1.0, 0.0) - Complex64::from_polar(self.a, -w));
        }
        Ok(())
    }
    fn spectral_radius(&self) -> Option<f64> {
        Some(self.a.abs())
    }
    fn l1_norm(&self) -> Option<f64> {
        Some(1.0 / (1.0 - self.a.abs()))
    }
}

/// The modified Bessel functions `I0` and `I1` by their power series, which converge for any
/// argument the tests use.
fn bessel(order: i32, x: f64) -> f64 {
    let mut term = if order == 0 { 1.0 } else { x / 2.0 };
    let mut sum = term;
    for k in 1..60 {
        let k = f64::from(k);
        term *= (x / 2.0) * (x / 2.0) / (k * (k + f64::from(order)));
        sum += term;
    }
    sum
}

/// The error a design makes at a frequency (see the module docs): twice the second-order term
/// `1/2 |H''| mu2` plus twice the sidelobe level `10^(-A/20)`, with `mu2 = 4 beta I1(beta) / (I0(beta)
/// (N - 1)^2)`.
fn bound(target: impl Fn(f64) -> f64, w: f64, attenuation: f64, len: usize) -> f64 {
    let beta = kaiser_beta(Db::new(attenuation)).get();
    let mu2 = 4.0 * beta * bessel(1, beta) / (bessel(0, beta) * ((len - 1) as f64).powi(2));
    let h = 1e-3;
    let second = (target(w + h) - 2.0 * target(w) + target(w - h)) / (h * h);
    2.0 * (0.5 * second.abs() * mu2) + 2.0 * 10f64.powf(-attenuation / 20.0)
}

#[test]
fn no_bands_is_a_flat_target_whose_taps_are_an_impulse_at_the_centre() {
    let design = LinearPhaseDesign::new(Hz::new(2_000.0));
    let fir = design.design::<OnePole>(RATE, &[]).unwrap();
    let m = fir.delay().get();
    for (n, &h) in fir.taps().iter().enumerate() {
        let want = if n == m { 1.0 } else { 0.0 };
        assert!((h - want).abs() < 1e-14, "tap {n}: {h}");
    }
}

/// The taps' magnitude is the target's within the stated error of the window, for one band and for
/// the product of two, and the phase is exactly linear.
#[test]
fn the_response_is_the_target_magnitude_within_the_window_error() {
    for bands in [vec![0.5], vec![0.5, 0.7]] {
        let bands: Vec<OnePole> = bands.into_iter().map(|a| OnePole { a }).collect();
        let target = |w: f64| bands.iter().map(|b| b.magnitude(w)).product::<f64>();
        let attenuation = 80.0;
        let fir = LinearPhaseDesign::new(Hz::new(1_500.0))
            .with_attenuation(stopband(attenuation))
            .design(RATE, &bands)
            .unwrap();
        let len = fir.len().get();
        let d = fir.delay().get() as f64;
        let peak = target(0.0);
        for i in 1..200 {
            let w = PI * f64::from(i) / 200.0;
            let (re, im) = dtft(fir.taps(), w);
            let got = Real::sqrt(re * re + im * im);
            let limit = bound(target, w, attenuation, len) * peak;
            assert!(
                (got - target(w)).abs() <= limit,
                "w={w}: {got} vs {} (+-{limit})",
                target(w)
            );
            // Zero phase after the shift by D: the imaginary part of H e^(jwD) vanishes.
            let rotated_im = re * Real::sin(w * d) + im * Real::cos(w * d);
            assert!(rotated_im.abs() < 1e-12 * peak, "w={w}: {rotated_im}");
        }
    }
}

#[test]
fn the_taps_are_symmetric_and_of_odd_length() {
    let bands = [OnePole { a: 0.8 }];
    let fir = LinearPhaseDesign::new(Hz::new(1_000.0))
        .design(RATE, &bands)
        .unwrap();
    let h = fir.taps();
    assert_eq!(h.len() % 2, 1);
    for n in 0..h.len() {
        assert_eq!(h[n].to_bits(), h[h.len() - 1 - n].to_bits(), "tap {n}");
    }
    // The magnitude at DC is the band's, 1 / (1 - a).
    let dc = dtft_magnitude(h, 0.0);
    assert!((dc - 5.0).abs() < 0.05, "{dc}");
}

/// The length follows Kaiser's rule from the resolution and the attenuation, as a window-method
/// design does.
#[test]
fn the_length_follows_the_resolution() {
    let fir = LinearPhaseDesign::new(Hz::new(1_000.0))
        .with_attenuation(stopband(65.0))
        .design::<OnePole>(RATE, &[])
        .unwrap();
    let delta_omega = 2.0 * PI * 1_000.0 / 48_000.0;
    let want = Real::ceil((65.0 - 7.95) / (2.285 * delta_omega) + 1.0) as usize | 1;
    assert_eq!(fir.len().get(), want);
}

#[test]
fn a_design_that_cannot_exist_is_refused_by_name() {
    let one = [OnePole { a: 0.5 }];
    let design = |resolution: f64| LinearPhaseDesign::new(Hz::new(resolution));
    for r in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(
            matches!(
                design(r).design(RATE, &one),
                Err(FirError::NonPositiveResolution(_))
            ),
            "{r}"
        );
    }
    assert!(matches!(
        design(24_000.0).design(RATE, &one),
        Err(FirError::ResolutionTooWide { .. })
    ));
    assert!(matches!(
        design(0.001)
            .with_attenuation(stopband(100.0))
            .design(RATE, &one),
        Err(FirError::TooLong { .. })
    ));
    // A pole on the unit circle has no finite response there; one outside it has, and never
    // decays; one very near the circle needs a grid past the cap.
    assert_eq!(
        design(1_000.0).design(RATE, &[OnePole { a: 1.0 }]),
        Err(FirError::NonFiniteTarget)
    );
    assert_eq!(
        design(1_000.0).design(RATE, &[OnePole { a: 1.5 }]),
        Err(FirError::UnstableBand)
    );
    assert!(matches!(
        design(1_000.0).design(RATE, &[OnePole { a: 0.999_999_9 }]),
        Err(FirError::GridTooLarge { max: MAX_GRID, .. })
    ));
}

#[test]
fn a_band_that_is_not_one_input_and_an_output_is_refused() {
    struct Wide(ChannelCount, ChannelCount);
    impl Lti for Wide {
        fn inputs(&self) -> ChannelCount {
            self.0
        }
        fn outputs(&self) -> ChannelCount {
            self.1
        }
        fn latency(&self) -> Latency {
            Latency::ZERO
        }
        fn tail(&self, _: Db) -> Tail {
            Tail::None
        }
        fn frequency_response(
            &self,
            _: tutti_buffers::ChannelIndex,
            _: &[Hz],
            gain: &mut [Complex64],
        ) -> Result<(), tutti_dsp_lti::ResponseError> {
            gain.fill(Complex64::new(1.0, 0.0));
            Ok(())
        }
        fn spectral_radius(&self) -> Option<f64> {
            Some(0.0)
        }
        fn l1_norm(&self) -> Option<f64> {
            Some(1.0)
        }
    }
    let design = LinearPhaseDesign::new(Hz::new(1_000.0));
    for (inputs, outputs) in [
        (ChannelCount::STEREO, ChannelCount::MONO),
        (ChannelCount::MONO, ChannelCount::EMPTY),
    ] {
        assert_eq!(
            design.design(RATE, &[Wide(inputs, outputs)]),
            Err(FirError::BandShape {
                inputs: inputs.count(),
                outputs: outputs.count()
            })
        );
    }
}

#[test]
fn a_band_with_no_finite_response_is_refused() {
    struct Broken;
    impl Lti for Broken {
        fn latency(&self) -> Latency {
            Latency::ZERO
        }
        fn tail(&self, _: Db) -> Tail {
            Tail::None
        }
        fn frequency_response(
            &self,
            _: tutti_buffers::ChannelIndex,
            _: &[Hz],
            gain: &mut [Complex64],
        ) -> Result<(), tutti_dsp_lti::ResponseError> {
            gain.fill(Complex64::new(f64::INFINITY, 0.0));
            Ok(())
        }
        fn spectral_radius(&self) -> Option<f64> {
            Some(0.0)
        }
        fn l1_norm(&self) -> Option<f64> {
            None
        }
    }
    assert_eq!(
        LinearPhaseDesign::new(Hz::new(1_000.0)).design(RATE, &[Broken]),
        Err(FirError::NonFiniteTarget)
    );
}

/// A brick-wall magnitude, 1 below `edge` and 0 above, with no poles: the target of an ideal
/// low-pass, whose windowed design is the window method's, so the stopband sits at `-A` dB and the
/// passband within the ripple, outside a transition of one resolution centred on the edge (and the grid's bin).
struct BrickWall {
    edge: Hz,
}

impl Lti for BrickWall {
    fn latency(&self) -> Latency {
        Latency::ZERO
    }
    fn tail(&self, _floor: Db) -> Tail {
        Tail::Unknown
    }
    fn frequency_response(
        &self,
        output: tutti_buffers::ChannelIndex,
        frequencies: &[Hz],
        gain: &mut [Complex64],
    ) -> Result<(), tutti_dsp_lti::ResponseError> {
        self.check_output(output)?;
        for (g, f) in gain.iter_mut().zip(frequencies) {
            *g = Complex64::new(if *f < self.edge { 1.0 } else { 0.0 }, 0.0);
        }
        Ok(())
    }
    fn spectral_radius(&self) -> Option<f64> {
        Some(0.0)
    }
    fn l1_norm(&self) -> Option<f64> {
        None
    }
}

#[test]
fn a_brick_wall_target_meets_the_stopband_attenuation_of_its_window() {
    let (edge, resolution, attenuation) = (6_000.0, 1_000.0, 40.0);
    let fir = LinearPhaseDesign::new(Hz::new(resolution))
        .with_attenuation(stopband(attenuation))
        .design(
            RATE,
            &[BrickWall {
                edge: Hz::new(edge),
            }],
        )
        .unwrap();
    let rate = RATE.get();
    let stop = 10f64.powf((-attenuation + 3.0) / 20.0);
    let pass = 1.5 * 10f64.powf(-attenuation / 20.0);
    for i in 0..=2048 {
        let f = 24_000.0 * f64::from(i) / 2048.0;
        // The target is sampled on a grid of a few lengths, so its edge sits within a grid bin
        // (about 100 Hz here) of where it is asked: the transition is skipped a bin either side.
        if (f - edge).abs() < resolution / 2.0 + 150.0 {
            continue;
        }
        let got = dtft_magnitude(fir.taps(), 2.0 * PI * f / rate);
        if f < edge {
            assert!((got - 1.0).abs() <= pass, "f={f}: {got}");
        } else {
            assert!(got <= stop, "f={f}: {got} > {stop}");
        }
    }
    // The half-gain point of the transition is the edge, to within the grid's bin over the
    // transition (150 Hz in 1000 Hz).
    let at_edge = dtft_magnitude(fir.taps(), 2.0 * PI * edge / rate);
    assert!((at_edge - 0.5).abs() < 0.15, "{at_edge}");
}

/// A band that refuses the query of its response is refused with its reason, not as a target that
/// is not finite.
#[test]
fn a_band_that_refuses_its_response_query_keeps_its_reason() {
    struct Refuses;
    impl Lti for Refuses {
        fn latency(&self) -> Latency {
            Latency::ZERO
        }
        fn tail(&self, _: Db) -> Tail {
            Tail::None
        }
        fn frequency_response(
            &self,
            _: tutti_buffers::ChannelIndex,
            _: &[Hz],
            _: &mut [Complex64],
        ) -> Result<(), tutti_dsp_lti::ResponseError> {
            Err(tutti_dsp_lti::ResponseError::Length {
                frequencies: 0,
                gain: 1,
            })
        }
        fn spectral_radius(&self) -> Option<f64> {
            Some(0.0)
        }
        fn l1_norm(&self) -> Option<f64> {
            Some(0.0)
        }
    }
    let error = LinearPhaseDesign::new(Hz::new(1_000.0))
        .design(RATE, &[Refuses])
        .unwrap_err();
    assert!(
        matches!(
            error,
            FirError::Response(tutti_dsp_lti::ResponseError::Length { .. })
        ),
        "{error:?}"
    );
}
