//! A saturating filter after a loud burst and silence comes to exactly 0.

use tutti_dsp_section::{Section, negligible};
use tutti_units::{Drive, Hz, Normalized, Real, Resonance, SampleRate};

use crate::{
    DiodeLadderCoefficients, DiodeLadderControls, DiodeSaturation, LadderCoefficients,
    LadderControls, LadderSaturation, LadderType, SallenKeyCoefficients, SallenKeyControls,
    SallenKeyMode, SallenKeySaturation, SaturatedSvfCoefficients, SaturatedSvfControls,
    SaturatedSvfDamping, SaturatedSvfOutput,
};

const RATE: SampleRate = SampleRate::HZ_48000;

/// The frames of silence, after a loud square wave, until `section` is at rest, against the bound:
/// twice the frames the slowest linear pole, of modulus `radius`, takes from a level of 100, above
/// any the burst leaves, down to [`negligible()`]. A saturator slows only the loud part of the way.
fn assert_rests<S>(name: &str, section: S)
where
    S: Section,
    S::Sample: Real,
{
    let radius = section.radius();
    let level: f64 = negligible::<S::Sample>().into();
    let bound = (2.0 * (100.0 / level).ln() / -radius.ln()).ceil() as usize + 100;
    flush_denormals::with_no_denormals(|| {
        let mut state = S::State::default();
        for n in 0..2_000 {
            let x = if n % 96 < 48 { 4.0 } else { -4.0 };
            section.tick(&mut state, S::Sample::from_design(x));
        }
        let rested = (0..bound).find(|_| {
            section.tick(&mut state, S::Sample::ZERO);
            state == S::State::default()
        });
        assert!(rested.is_some(), "{name}: not at rest in {bound} frames");
    });
}

fn each<F: Real>(cutoff: f64, resonance: f64) {
    let cutoff = Hz::new(cutoff);
    let resonance = Resonance::new(resonance).unwrap();
    let drive = Drive::UNITY;
    let name = |kind: &str| {
        std::format!(
            "{kind} {} {} Hz, resonance {}",
            core::any::type_name::<F>(),
            cutoff.get(),
            resonance.get()
        )
    };
    let svf = SaturatedSvfControls {
        output: SaturatedSvfOutput::BandPass,
        cutoff,
        resonance,
        drive,
        saturation: SaturatedSvfDamping::Sinh,
    };
    assert_rests(
        &name("svf"),
        SaturatedSvfCoefficients::<F>::new(&svf, RATE).unwrap(),
    );
    let diode = DiodeLadderControls {
        cutoff,
        resonance,
        drive,
        saturation: DiodeSaturation::Tanh,
    };
    assert_rests(
        &name("diode"),
        DiodeLadderCoefficients::<F>::new(&diode, RATE).unwrap(),
    );
    for saturation in [LadderSaturation::Input, LadderSaturation::PerStage] {
        let ladder = LadderControls {
            ladder_type: LadderType::LP24,
            cutoff,
            resonance,
            drive,
            saturation,
        };
        assert_rests(
            &name("ladder"),
            LadderCoefficients::<F>::new(&ladder, RATE).unwrap(),
        );
    }
    for linear_part in [0.0, 0.5] {
        let sallen = SallenKeyControls {
            mode: SallenKeyMode::LowPass,
            cutoff,
            resonance,
            drive,
            saturation: SallenKeySaturation::Asinh {
                linear_part: Normalized::new(linear_part).unwrap(),
            },
        };
        assert_rests(
            &name("sallen-key"),
            SallenKeyCoefficients::<F>::new(&sallen, RATE).unwrap(),
        );
    }
}

#[test]
fn a_saturating_filter_comes_to_rest_after_a_loud_burst() {
    for cutoff in [500.0, 3_000.0, 15_000.0] {
        for resonance in [0.0, 0.5, 0.9, 0.99] {
            each::<f32>(cutoff, resonance);
            each::<f64>(cutoff, resonance);
        }
    }
}
