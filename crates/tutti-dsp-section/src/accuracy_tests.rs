//! What the direct-form sections do to `f32` audio at low cutoffs, against the analog prototypes
//! of their designs; every design they accept is stable; and their rings end at the audio's level.

use core::f64::consts::{PI, TAU};

use num_complex::Complex64;
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_units::{Db, Hz, Q, SampleRate, Samples};

use crate::{Cascade, Filter, FirstOrder, SecondOrder, Series, SeriesFilter};

const RATE: SampleRate = SampleRate::HZ_48000;

/// A Cookbook design and the analog prototype it is the bilinear transform of, in `s` over the
/// prewarped corner.
#[derive(Clone, Copy, Debug)]
enum Kind {
    LowPass,
    HighPass,
    BandPass,
    Notch,
    AllPass,
    Peaking(f64),
    LowShelf(f64),
    HighShelf(f64),
}

impl Kind {
    fn design(self, cutoff: f64, q: f64) -> SecondOrder {
        let (f, q) = (Hz::new(cutoff), Q::new(q).unwrap());
        match self {
            Self::LowPass => SecondOrder::lowpass(f, q, RATE),
            Self::HighPass => SecondOrder::highpass(f, q, RATE),
            Self::BandPass => SecondOrder::bandpass(f, q, RATE),
            Self::Notch => SecondOrder::notch(f, q, RATE),
            Self::AllPass => SecondOrder::allpass(f, q, RATE),
            Self::Peaking(g) => SecondOrder::peaking(f, q, Db::new(g), RATE),
            Self::LowShelf(g) => SecondOrder::low_shelf(f, q, Db::new(g), RATE),
            Self::HighShelf(g) => SecondOrder::high_shelf(f, q, Db::new(g), RATE),
        }
        .unwrap()
    }

    /// `|H(s)|` of the prototype (Robert Bristow-Johnson, *Audio EQ Cookbook*).
    fn prototype(self, s: Complex64, q: f64) -> f64 {
        let one = Complex64::new(1.0, 0.0);
        let s2 = s * s;
        let den = s2 + s / q + one;
        let h = match self {
            Self::LowPass => one / den,
            Self::HighPass => s2 / den,
            Self::BandPass => (s / q) / den,
            Self::Notch => (s2 + one) / den,
            Self::AllPass => (s2 - s / q + one) / den,
            Self::Peaking(g) => {
                let a = 10f64.powf(g / 40.0);
                (s2 + s * (a / q) + one) / (s2 + s / (a * q) + one)
            }
            Self::LowShelf(g) => {
                let a = 10f64.powf(g / 40.0);
                let mid = s * (a.sqrt() / q);
                a * (s2 + mid + a) / (a * s2 + mid + one)
            }
            Self::HighShelf(g) => {
                let a = 10f64.powf(g / 40.0);
                let mid = s * (a.sqrt() / q);
                a * (a * s2 + mid + one) / (s2 + mid + a)
            }
        };
        h.norm_sqr().sqrt()
    }
}

const KINDS: [Kind; 11] = [
    Kind::LowPass,
    Kind::HighPass,
    Kind::BandPass,
    Kind::Notch,
    Kind::AllPass,
    Kind::Peaking(24.0),
    Kind::Peaking(-24.0),
    Kind::LowShelf(24.0),
    Kind::LowShelf(-24.0),
    Kind::HighShelf(24.0),
    Kind::HighShelf(-24.0),
];

/// Feeds `filter` `frames` frames of `input` in blocks, and hands each output frame to `read`.
fn feed(
    filter: &mut Filter<SecondOrder>,
    frames: usize,
    input: impl Fn(usize) -> f32,
    mut read: impl FnMut(usize, f64),
) {
    let mut x = [0.0f32; 512];
    let mut y = [0.0f32; 512];
    for start in (0..frames).step_by(512) {
        for (i, x) in x.iter_mut().enumerate() {
            *x = input(start + i);
        }
        let mut block = Block::new(Planes::mono(&x), PlanesMut::mono(&mut y)).unwrap();
        filter.process(&mut block).unwrap();
        for (i, &y) in y.iter().enumerate() {
            read(start + i, f64::from(y));
        }
    }
}

/// **In `f32` audio every kind has its prototype's gain at DC and at its corner, down to 1 Hz.**
/// A second-order direct form narrowed to `f32` is off by a factor of 15 at DC at 1 Hz and by
/// several percent at 20 Hz.
#[test]
fn f32_audio_has_the_prototypes_gain_at_dc_and_at_the_corner() {
    for cutoff in [1.0, 5.0, 20.0] {
        // Whole periods of the corner, one second at least.
        let period = (RATE.get() / cutoff).round() as usize;
        let measured = period * (RATE.get() as usize / period).max(1);
        for q in [0.7, 10.0] {
            for kind in KINDS {
                let design = kind.design(cutoff, q);
                // Until what is left of the start is under 1e-5 of it, at the slowest pole's pace.
                let lead = (11.5 / -design.spectral_radius().ln()) as usize;
                let lead = lead.next_multiple_of(period);
                let mut at_dc = 0.0;
                let mut filter = Filter::new(ChannelCount::MONO, design, Samples::new(1));
                feed(&mut filter, lead, |_| 1.0, |_, y| at_dc = y);
                let want = kind.prototype(Complex64::new(0.0, 0.0), q);
                assert!(
                    (at_dc.abs() - want).abs() < 2e-4 * want.max(0.1),
                    "{kind:?} {cutoff} Hz Q {q} at DC: {at_dc} against {want}"
                );

                let w = TAU * cutoff / RATE.get();
                let (mut re, mut im) = (0.0, 0.0);
                let mut filter = Filter::new(ChannelCount::MONO, design, Samples::new(1));
                feed(
                    &mut filter,
                    lead + measured,
                    |n| (w * n as f64).cos() as f32,
                    |n, y| {
                        if (lead..lead + measured).contains(&n) {
                            re += y * (w * n as f64).cos();
                            im += y * (w * n as f64).sin();
                        }
                    },
                );
                let got = 2.0 * f64::hypot(re, im) / measured as f64;
                // The bilinear transform sends the corner to `s = j`.
                let want = kind.prototype(
                    Complex64::new(
                        0.0,
                        (PI * cutoff / RATE.get()).tan() / (PI * cutoff / RATE.get()).tan(),
                    ),
                    q,
                );
                assert!(
                    (got - want).abs() < 2e-4 * want.max(0.1),
                    "{kind:?} {cutoff} Hz Q {q} at the corner: {got} against {want}"
                );
            }
        }
    }
}

/// **Every design the direct form accepts is stable**, over every kind, gains to 96 dB, cutoffs
/// from 1 Hz to the top of the range and `Q` from 0.01 to 1000: 1122 designs.
#[test]
fn every_accepted_design_is_stable() {
    let mut kinds = vec![
        Kind::LowPass,
        Kind::HighPass,
        Kind::BandPass,
        Kind::Notch,
        Kind::AllPass,
    ];
    for g in [-96.0, -24.0, 24.0, 96.0] {
        kinds.extend([Kind::Peaking(g), Kind::LowShelf(g), Kind::HighShelf(g)]);
    }
    let mut designs = 0;
    for kind in kinds {
        for cutoff in [
            1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 1_000.0, 12_000.0, 23_000.0, 23_952.0,
        ] {
            for q in [0.01, 0.1, 0.7, 10.0, 100.0, 1_000.0] {
                let radius = kind.design(cutoff, q).spectral_radius();
                assert!(radius < 1.0, "{kind:?} {cutoff} Hz Q {q}: radius {radius}");
                designs += 1;
            }
        }
    }
    assert_eq!(designs, 1122);
}

/// The frame after an impulse from which `at_rest` holds.
fn frames_to_rest(mut run: impl FnMut(&mut Block<'_, f32>) -> bool) -> usize {
    let mut x = [1.0f32];
    let mut y = [0.0f32];
    (0..1_000_000)
        .find(|_| {
            let mut block = Block::new(Planes::mono(&x), PlanesMut::mono(&mut y)).unwrap();
            let rest = run(&mut block);
            x = [0.0];
            rest
        })
        .expect("the ring ends")
}

/// **A filter in `f32` audio is at rest when its ring is under what `f32` audio is ended at, 1e-19,
/// not when its `f64` states are under 1e-150**: after `ln(1e19)` time constants of its pole at the
/// most, and no sooner than half of that. Through [`Filter`], [`SeriesFilter`] and a cascade.
#[test]
fn a_ring_in_f32_audio_ends_at_the_level_of_f32() {
    for (cutoff, q) in [(20.0, 0.707), (200.0, 0.707), (1_000.0, 5.0)] {
        let design = SecondOrder::lowpass(Hz::new(cutoff), Q::new(q).unwrap(), RATE).unwrap();
        let most = 19.0 * core::f64::consts::LN_10 / -design.spectral_radius().ln();
        let near = |name: &str, frames: usize| {
            assert!(
                (0.5 * most..most).contains(&(frames as f64)),
                "{name}, {cutoff} Hz Q {q}: at rest after {frames} frames, ln(1e19) time constants are {most:.0}"
            );
        };

        let mut filter = Filter::new(ChannelCount::MONO, design, Samples::new(1));
        near(
            "Filter",
            frames_to_rest(|block| {
                filter.process(block).unwrap();
                filter.is_at_rest()
            }),
        );

        let mut sections = Series::with_capacity(1);
        sections.push(design).unwrap();
        let mut series = SeriesFilter::new(ChannelCount::MONO, &sections, Samples::new(1));
        near(
            "SeriesFilter",
            frames_to_rest(|block| {
                series.process(block).unwrap();
                series.is_at_rest()
            }),
        );

        let cascade = Cascade::new([design]);
        let mut filter = Filter::new(ChannelCount::MONO, cascade, Samples::new(1));
        near(
            "Cascade",
            frames_to_rest(|block| {
                filter.process(block).unwrap();
                filter.is_at_rest()
            }),
        );
    }
}

/// **A first-order section in `f32` keeps the accuracy its documentation states**: the gain at DC
/// within 5e-4 from 5 Hz up at 48 kHz, and within 2.5e-3 at 192 kHz.
#[test]
fn an_f32_first_order_section_keeps_its_stated_accuracy() {
    for (rate, cutoffs, bound) in [
        (48_000.0, &[5.0, 6.0, 8.0, 13.0, 20.0, 100.0][..], 5e-4),
        (192_000.0, &[5.0, 6.0, 8.0, 13.0, 20.0, 100.0][..], 2.5e-3),
    ] {
        let rate = SampleRate::new(rate).unwrap();
        for &cutoff in cutoffs {
            let f = Hz::new(cutoff);
            let designs = [
                FirstOrder::<f32>::lowpass(f, rate),
                FirstOrder::<f32>::allpass(f, rate),
                FirstOrder::<f32>::low_shelf(f, Db::new(24.0), rate),
                FirstOrder::<f32>::low_shelf(f, Db::new(-24.0), rate),
                FirstOrder::<f32>::high_shelf(f, Db::new(24.0), rate),
                FirstOrder::<f32>::high_shelf(f, Db::new(-24.0), rate),
            ];
            let want = [1.0, 1.0, 10f64.powf(1.2), 10f64.powf(-1.2), 1.0, 1.0];
            for (design, want) in designs.into_iter().zip(want) {
                let design = design.unwrap();
                // The fixed point of the recurrence under a constant 1, run in `f32` to it.
                let mut state = Default::default();
                let mut y = 0.0f32;
                for _ in 0..(200.0 * rate.get() / (TAU * cutoff)) as usize {
                    y = design.tick(&mut state, 1.0);
                }
                let error = (f64::from(y).abs() / want - 1.0).abs();
                assert!(error < bound, "{design:?} at {cutoff} Hz: {error:.1e}");
            }
        }
    }
}
