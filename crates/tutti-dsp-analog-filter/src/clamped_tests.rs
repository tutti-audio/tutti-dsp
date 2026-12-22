//! The clamped designs: inside the ranges they are the fallible designs bit for bit, outside they
//! are the designs at the nearest edge, and at every edge the sets are finite and do not grow.

use tutti_buffers::ChannelCount;
use tutti_dsp_fixtures::{noise, render};
use tutti_dsp_section::{Filter, Section, cutoff_range};
use tutti_units::{Db, Drive, Hz, Mix, Normalized, Resonance, SampleRate, Samples};

use crate::DiodeLadderCoefficients;
use crate::{
    DiodeLadderControls, DiodeSaturation, Ladder, LadderCoefficients, LadderControls,
    LadderSaturation, LadderType, MAX_DRIVE, MIN_DRIVE, SallenKeyCoefficients, SallenKeyControls,
    SallenKeyMode, SallenKeySaturation, SaturatedSvfCoefficients, SaturatedSvfControls,
    SaturatedSvfDamping, SaturatedSvfOutput, clamp_drive,
};

const RATES: [f64; 5] = [8_000.0, 44_100.0, 48_000.0, 192_000.0, 768_000.0];

fn rates() -> impl Iterator<Item = SampleRate> {
    RATES.into_iter().map(|r| SampleRate::new(r).unwrap())
}

/// A cutoff: the band's edges and points inside it.
fn cutoffs(rate: SampleRate) -> Vec<Hz> {
    let band = cutoff_range(rate);
    let (low, high) = (band.start().get(), band.end().get());
    let mut out = vec![*band.start(), *band.end()];
    out.extend((1..8).map(|i| Hz::new(low * (high / low).powf(f64::from(i) / 8.0))));
    out
}

const DRIVES: [f64; 4] = [0.0, 0.5, 1.0, 1000.0];
const RESONANCES: [f64; 4] = [0.0, 0.5, 0.9, 0.99];

fn ladders(cutoff: Hz, resonance: f64, drive: f64) -> Vec<LadderControls> {
    [
        LadderType::LP12,
        LadderType::LP24,
        LadderType::HP12,
        LadderType::HP24,
    ]
    .into_iter()
    .flat_map(|ladder_type| {
        [
            LadderSaturation::Linear,
            LadderSaturation::Input,
            LadderSaturation::PerStage,
        ]
        .into_iter()
        .map(move |saturation| LadderControls {
            ladder_type,
            cutoff,
            resonance: Resonance::new(resonance).unwrap(),
            drive: Drive::new(drive),
            saturation,
        })
    })
    .collect()
}

fn diodes(cutoff: Hz, resonance: f64, drive: f64) -> Vec<DiodeLadderControls> {
    [DiodeSaturation::Linear, DiodeSaturation::Tanh]
        .into_iter()
        .map(|saturation| DiodeLadderControls {
            cutoff,
            resonance: Resonance::new(resonance).unwrap(),
            drive: Drive::new(drive),
            saturation,
        })
        .collect()
}

fn sallen_keys(cutoff: Hz, resonance: f64, drive: f64) -> Vec<SallenKeyControls> {
    [
        SallenKeyMode::LowPass,
        SallenKeyMode::BandPass,
        SallenKeyMode::HighPass,
    ]
    .into_iter()
    .flat_map(|mode| {
        [
            SallenKeySaturation::Linear,
            SallenKeySaturation::Asinh {
                linear_part: Normalized::new(0.3).unwrap(),
            },
        ]
        .into_iter()
        .map(move |saturation| SallenKeyControls {
            mode,
            cutoff,
            resonance: Resonance::new(resonance).unwrap(),
            drive: Drive::new(drive),
            saturation,
        })
    })
    .collect()
}

fn saturated_svfs(cutoff: Hz, resonance: f64, drive: f64) -> Vec<SaturatedSvfControls> {
    [
        SaturatedSvfOutput::Morph(Mix::new(0.25).unwrap()),
        SaturatedSvfOutput::BandPass,
    ]
    .into_iter()
    .flat_map(|output| {
        [SaturatedSvfDamping::Linear, SaturatedSvfDamping::Sinh]
            .into_iter()
            .map(move |saturation| SaturatedSvfControls {
                output,
                cutoff,
                resonance: Resonance::new(resonance).unwrap(),
                drive: Drive::new(drive),
                saturation,
            })
    })
    .collect()
}

#[test]
fn a_clamped_design_inside_the_ranges_is_the_fallible_design() {
    for rate in rates() {
        for cutoff in cutoffs(rate) {
            for resonance in RESONANCES {
                for drive in DRIVES {
                    for c in ladders(cutoff, resonance, drive) {
                        assert_eq!(
                            LadderCoefficients::<f64>::new_clamped(&c, rate),
                            LadderCoefficients::new(&c, rate).unwrap()
                        );
                        assert_eq!(
                            LadderCoefficients::<f32>::new_clamped(&c, rate),
                            LadderCoefficients::new(&c, rate).unwrap()
                        );
                    }
                    for c in diodes(cutoff, resonance, drive) {
                        assert_eq!(
                            DiodeLadderCoefficients::<f64>::new_clamped(&c, rate),
                            DiodeLadderCoefficients::new(&c, rate).unwrap()
                        );
                    }
                    for c in sallen_keys(cutoff, resonance, drive) {
                        assert_eq!(
                            SallenKeyCoefficients::<f64>::new_clamped(&c, rate),
                            SallenKeyCoefficients::new(&c, rate).unwrap()
                        );
                    }
                    for c in saturated_svfs(cutoff, resonance, drive) {
                        assert_eq!(
                            SaturatedSvfCoefficients::<f64>::new_clamped(&c, rate),
                            SaturatedSvfCoefficients::new(&c, rate).unwrap()
                        );
                    }
                }
            }
        }
    }
}

/// A cutoff or a drive outside the ranges designs the set at the nearest edge, and the fallible
/// design refuses the cutoff.
#[test]
fn a_clamped_design_outside_the_ranges_is_the_design_at_the_nearest_edge() {
    for rate in rates() {
        let band = cutoff_range(rate);
        let (low, high) = (*band.start(), *band.end());
        for (asked, edge) in [
            (Hz::new(0.0), low),
            (Hz::new(-20.0), low),
            (Hz::new(f64::NAN), low),
            (Hz::new(rate.get() / 2.0), high),
            (Hz::new(1e12), high),
            (Hz::new(f64::INFINITY), high),
        ] {
            let controls_at = |c: Hz| ladders(c, 0.7, 2.0).remove(0);
            assert_eq!(
                LadderCoefficients::<f64>::new_clamped(&controls_at(asked), rate),
                LadderCoefficients::new(&controls_at(edge), rate).unwrap()
            );
            assert!(LadderCoefficients::<f64>::new(&controls_at(asked), rate).is_err());
            let diode = |c: Hz| diodes(c, 0.7, 2.0).remove(0);
            assert_eq!(
                DiodeLadderCoefficients::<f64>::new_clamped(&diode(asked), rate),
                DiodeLadderCoefficients::new(&diode(edge), rate).unwrap()
            );
            let key = |c: Hz| sallen_keys(c, 0.7, 2.0).remove(0);
            assert_eq!(
                SallenKeyCoefficients::<f64>::new_clamped(&key(asked), rate),
                SallenKeyCoefficients::new(&key(edge), rate).unwrap()
            );
            let svf = |c: Hz| saturated_svfs(c, 0.7, 2.0).remove(0);
            assert_eq!(
                SaturatedSvfCoefficients::<f64>::new_clamped(&svf(asked), rate),
                SaturatedSvfCoefficients::new(&svf(edge), rate).unwrap()
            );
        }
        let cutoff = Hz::new(1_000.0);
        for (asked, edge) in [
            (-1.0, MIN_DRIVE.get()),
            (1e9, MAX_DRIVE.get()),
            (f64::INFINITY, MAX_DRIVE.get()),
            (f64::NAN, 1.0),
        ] {
            assert_eq!(
                LadderCoefficients::<f64>::new_clamped(&ladders(cutoff, 0.7, asked)[0], rate),
                LadderCoefficients::new(&ladders(cutoff, 0.7, edge)[0], rate).unwrap()
            );
            assert_eq!(
                SallenKeyCoefficients::<f64>::new_clamped(
                    &sallen_keys(cutoff, 0.7, asked)[0],
                    rate
                ),
                SallenKeyCoefficients::new(&sallen_keys(cutoff, 0.7, edge)[0], rate).unwrap()
            );
        }
    }
    assert_eq!(clamp_drive(Drive::new(f64::NAN)), Drive::UNITY);
}

/// The clamped sets at the corners of the ranges (cutoff and drive at their edges, resonance at
/// 0.99) have finite poles inside the unit circle, and an `f32` filter of each ends a noise run
/// finite.
#[test]
fn the_sets_at_every_corner_are_finite_and_inside_the_unit_circle() {
    for rate in rates() {
        let band = cutoff_range(rate);
        for cutoff in [*band.start(), *band.end()] {
            for drive in [MIN_DRIVE.get(), MAX_DRIVE.get()] {
                for c in ladders(cutoff, 0.99, drive) {
                    let set = LadderCoefficients::<f32>::new_clamped(&c, rate);
                    assert!(set.spectral_radius() < 1.0, "{c:?} {rate:?}");
                    assert!(
                        set.poles()
                            .iter()
                            .all(|p| p.re.is_finite() && p.im.is_finite())
                    );
                    assert_runs_finite(set);
                }
                for c in diodes(cutoff, 0.99, drive) {
                    let set = DiodeLadderCoefficients::<f32>::new_clamped(&c, rate);
                    assert!(set.spectral_radius() < 1.0, "{c:?} {rate:?}");
                    assert_runs_finite(set);
                }
                for c in sallen_keys(cutoff, 0.99, drive) {
                    let set = SallenKeyCoefficients::<f32>::new_clamped(&c, rate);
                    assert!(set.spectral_radius() < 1.0, "{c:?} {rate:?}");
                    assert_runs_finite(set);
                }
                for c in saturated_svfs(cutoff, 0.99, drive) {
                    let set = SaturatedSvfCoefficients::<f32>::new_clamped(&c, rate);
                    assert!(set.spectral_radius() < 1.0, "{c:?} {rate:?}");
                    assert_runs_finite(set);
                }
            }
        }
    }
}

/// Sixteen thousand frames of noise through `set` come out finite.
fn assert_runs_finite<S: Section<Sample = f32>>(set: S) {
    let mut filter = Filter::new(ChannelCount::MONO, set, Samples::new(1));
    filter.jump_to_target();
    let x: Vec<f32> = noise(16_384, 7).into_iter().map(|v| v as f32).collect();
    let y = render(ChannelCount::MONO, ChannelCount::MONO, &x, 1_024, |_, b| {
        filter.process(b).unwrap()
    });
    assert!(y.iter().all(|v| v.is_finite()));
}

/// The ladder's clamped constructor, retarget and tail are the fallible ones at the clamped
/// controls.
#[test]
fn the_ladder_takes_controls_the_fallible_calls_refuse() {
    let rate = SampleRate::HZ_48000;
    let good = ladders(Hz::new(1_000.0), 0.5, 1.0).remove(1);
    let bad = LadderControls {
        cutoff: Hz::new(1e9),
        drive: Drive::new(1e9),
        ..good
    };
    let edge = LadderControls {
        cutoff: *cutoff_range(rate).end(),
        drive: MAX_DRIVE,
        ..good
    };
    assert!(Ladder::<f64>::new(ChannelCount::MONO, rate, &bad, Samples::new(8)).is_err());
    let mut clamped = Ladder::<f64>::new_clamped(ChannelCount::MONO, rate, &bad, Samples::new(8));
    let mut exact = Ladder::<f64>::new(ChannelCount::MONO, rate, &edge, Samples::new(8)).unwrap();
    let x: Vec<f64> = noise(2_048, 3);
    let run = |l: &mut Ladder<f64>| {
        render(ChannelCount::MONO, ChannelCount::MONO, &x, 256, |_, b| {
            l.process(b).unwrap()
        })
    };
    assert_eq!(run(&mut clamped), run(&mut exact));

    let mut ladder = Ladder::<f64>::new(ChannelCount::MONO, rate, &good, Samples::new(8)).unwrap();
    let floor = Db::new(-60.0);
    assert_eq!(
        ladder.tail_at_clamped(&bad, floor),
        ladder.tail_at(&edge, floor).unwrap()
    );
    assert!(ladder.retarget(&bad).is_err());
    ladder.retarget_clamped(&bad);
    ladder.jump_to_target();
    assert_eq!(ladder.tail(floor), exact.tail(floor));
}
