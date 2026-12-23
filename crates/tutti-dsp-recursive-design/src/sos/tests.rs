use super::*;
use crate::testing::{RATES, check, direct_response, impulse, log_grid, response};
use crate::{Butterworth, FilterType, LinkwitzRiley, LinkwitzRileyOrder, Order};
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_fixtures::{noise, sine};
use tutti_dsp_section::{Series, SeriesFilter};
use tutti_units::Samples;

fn butterworth(n: u8, fc: f64, rate: SampleRate, filter_type: FilterType) -> Sos {
    Butterworth::new(filter_type, Order::new(n).unwrap())
        .design(Hz::new(fc), rate)
        .unwrap()
}

/// Runs `x` through `filter` as one mono block.
fn run<S: tutti_dsp_section::Section>(
    filter: &mut SeriesFilter<S>,
    x: &[S::Sample],
) -> Vec<S::Sample>
where
    S::Sample: tutti_buffers::Float,
{
    let mut y = vec![S::Sample::ZERO; x.len()];
    let mut block = Block::new(Planes::mono(x), PlanesMut::mono(&mut y)).unwrap();
    filter.process(&mut block).unwrap();
    y
}

/// A cascade run as a filter in either form gives, for a sine, the amplitude its response states:
/// the steady state of the series of narrowed sections is `|H(f)|`.
#[test]
fn a_filter_of_either_form_has_the_gain_the_cascade_states() {
    let rate = SampleRate::HZ_48000;
    let sos = butterworth(6, 1_000.0, rate, FilterType::LowPass);
    for f in [300.0, 900.0, 1_000.0, 1_500.0, 3_000.0] {
        let want = response(&sos, f).norm_sqr().sqrt();
        let x: Vec<f64> = sine(40_000, Hz::new(f), rate);
        for (name, y) in [
            (
                "direct",
                run(
                    &mut SeriesFilter::new(
                        ChannelCount::MONO,
                        &sos.to_second_order::<f64>(),
                        Samples::new(1),
                    ),
                    &x,
                ),
            ),
            (
                "state variable",
                run(
                    &mut SeriesFilter::new(
                        ChannelCount::MONO,
                        &sos.to_svf::<f64>(),
                        Samples::new(1),
                    ),
                    &x,
                ),
            ),
        ] {
            // The last 4 000 frames hold whole cycles of nothing in particular: the amplitude is read
            // from the power over a window long against the period of the lowest frequency.
            let tail = &y[30_000..];
            let amplitude =
                (2.0 * tail.iter().map(|v| v * v).sum::<f64>() / tail.len() as f64).sqrt();
            assert!(
                (amplitude - want).abs() < 2e-3 * want.max(1e-3),
                "{name} at {f} Hz: {amplitude} against {want}"
            );
        }
    }
}

/// The `f32` series are the `f64` design narrowed once: a section's coefficients are the design's,
/// each rounded to the nearest `f32`.
#[test]
fn the_series_are_the_design_narrowed_once() {
    let sos = butterworth(5, 700.0, SampleRate::HZ_44100, FilterType::HighPass);
    let series = sos.to_second_order::<f32>();
    assert_eq!(series.len(), sos.len());
    for (narrow, wide) in series.as_slice().iter().zip(sos.sections()) {
        assert_eq!(narrow.b0, wide.b0 as f32);
        assert_eq!(narrow.b1, wide.b1 as f32);
        assert_eq!(narrow.b2, wide.b2 as f32);
        assert_eq!(narrow.a1, wide.a1 as f32);
        assert_eq!(narrow.a2, wide.a2 as f32);
    }
    let svf = sos.to_svf::<f32>();
    assert_eq!(svf.len(), sos.len());
    for (narrow, stage) in svf.as_slice().iter().zip(sos.stages()) {
        let c = stage.state_variable;
        assert_eq!(
            [
                narrow.d, narrow.a2, narrow.a3, narrow.m0, narrow.m1, narrow.m2
            ],
            [c.d, c.a2, c.a3, c.m0, c.m1, c.m2].map(|x| x as f32)
        );
    }
}

/// The state-variable form is the stable one at the cascade's range extreme: a 5 Hz Butterworth
/// highpass at 192 kHz in `f32` (an `SvfCoefficients` per section) has a gain of `1 / sqrt 2` at its
/// cutoff and its output on noise stays within the rounding noise of the recursion: the
/// recurrence's `tau = 1 / (g k) = 8 643` frames of state memory carry a deviation of `2^-24 /
/// sqrt 12 * sqrt((k^2 + 1) tau) = 2.8e-6` (standard deviation), and the largest of 192 000
/// frames is `sqrt(2 ln N) = 4.9` of them; the bound is 1.5 times that, 7.4 deviations, for the
/// tails that are not Gaussian and the state's correlated noise.
#[test]
fn a_five_hz_high_pass_at_192_khz_holds_its_gain_and_noise_in_f32() {
    let rate = SampleRate::HZ_192000;
    let sos = butterworth(2, 5.0, rate, FilterType::HighPass);
    let sections = sos.to_svf::<f32>();
    let mut filter = SeriesFilter::new(ChannelCount::MONO, &sections, Samples::new(1));
    // Gain at the cutoff, from a sine in `f32`: the section is at `1 / sqrt 2` there.
    let x: Vec<f32> = sine(192_000, Hz::new(5.0), rate)
        .iter()
        .map(|&v| v as f32)
        .collect();
    let y = run(&mut filter, &x);
    let peak = y[96_000..].iter().fold(0.0f32, |p, v| p.max(v.abs()));
    assert!(
        (f64::from(peak) - core::f64::consts::FRAC_1_SQRT_2).abs() < 1e-3,
        "{peak}"
    );
    // Noise in, the output has no more than the recursion's own rounding in it.
    filter.reset();
    let n: Vec<f32> = noise(192_000, 7).iter().map(|&v| v as f32).collect();
    let y = run(&mut filter, &n);
    let mut reference =
        SeriesFilter::new(ChannelCount::MONO, &sos.to_svf::<f64>(), Samples::new(1));
    let exact = run(&mut reference, &noise(192_000, 7));
    let worst = y
        .iter()
        .zip(&exact)
        .map(|(a, b)| (f64::from(*a) - b).abs())
        .fold(0.0, f64::max);
    assert!(
        worst < 7.4 * 2.8e-6 * 1.5 * 8.0,
        "worst deviation from the f64 run: {worst}"
    );
}

/// LR16 (Butterworth 8 twice, sixteen poles, eight sections) at a low cutoff: the stated tail covers
/// the worst input and is within 3.5 times the sum of the response, and it is the tail the series of
/// the sections gives.
#[test]
fn the_tail_of_a_long_cascade_covers_the_worst_input_and_is_the_series_tail() {
    let rate = SampleRate::HZ_48000;
    let sos = LinkwitzRiley::new(FilterType::LowPass, LinkwitzRileyOrder::new(16).unwrap())
        .design(Hz::new(300.0), rate)
        .unwrap();
    for floor in [Db::new(-60.0), Db::new(-120.0)] {
        check("LR16 at 300 Hz", &sos, floor, 3.5);
        assert_eq!(sos.tail(floor), sos.to_svf::<f64>().tail(floor));
    }
}

/// The tail covers the worst input for high-pass and low-pass designs, odd and even, across rates
/// and cutoffs, at -60 and -120 dB.
#[test]
fn the_tail_covers_the_worst_input() {
    for rate in [RATES[0], RATES[2], RATES[4]] {
        for fc in [60.0, 800.0, 6_000.0] {
            for n in [1u8, 2, 3, 6, 9] {
                for response_kind in [FilterType::LowPass, FilterType::HighPass] {
                    let sos = butterworth(n, fc, rate, response_kind);
                    for floor in [Db::new(-60.0), Db::new(-120.0)] {
                        check(
                            &format!("{response_kind:?} {n} at {fc} Hz, {rate:?}"),
                            &sos,
                            floor,
                            3.5,
                        );
                    }
                }
            }
        }
    }
}

/// The largest cascades a node runs, Linkwitz-Riley 32 (sixteen sections) at 300 Hz and 5 kHz, are
/// covered and within 3.5 times the sum of the response; the slowest, at 10 Hz, has a tail or is
/// unbounded and never a run; a cascade of no section has no tail, and a floor that is not a level (NaN or minus
/// infinity) is unbounded.
#[test]
fn the_tail_of_the_largest_cascades_is_covered_and_the_edges_are_unbounded() {
    let rate = RATES[2];
    for fc in [300.0, 5_000.0] {
        let sos = LinkwitzRiley::new(FilterType::LowPass, LinkwitzRileyOrder::new(32).unwrap())
            .design(Hz::new(fc), rate)
            .unwrap();
        check("LR32", &sos, Db::new(-60.0), 3.5);
    }
    let slow = LinkwitzRiley::new(FilterType::LowPass, LinkwitzRileyOrder::new(32).unwrap())
        .design(Hz::new(10.0), rate)
        .unwrap();
    assert!(matches!(
        slow.tail(Db::new(-60.0)),
        Tail::Finite(_) | Tail::Unbounded
    ));
    assert_eq!(Sos::new(rate).tail(Db::new(-60.0)), Tail::None);
    let sos = butterworth(2, 1_000.0, rate, FilterType::LowPass);
    for floor in [f64::NAN, f64::NEG_INFINITY] {
        assert_eq!(sos.tail(Db::new(floor)), Tail::Unbounded, "{floor}");
    }
}

/// A cascade whose section is not stable has no tail, and one with a pole at 1 is not covered by
/// a finite figure.
#[test]
fn a_section_that_is_not_stable_makes_the_tail_unbounded() {
    let mut sos = butterworth(4, 1_000.0, RATES[2], FilterType::LowPass);
    let mut unstable = sos;
    // The state-variable form of the last section with its damping gone: its poles are on the circle.
    unstable.stages[0].state_variable.d = -0.5;
    unstable.stages[0].state_variable.a2 = 0.1;
    unstable.stages[0].state_variable.a3 = 0.1;
    assert_eq!(unstable.tail(Db::new(-60.0)), Tail::Unbounded);
    sos.len = 0;
    assert_eq!(sos.tail(Db::new(-60.0)), Tail::None);
}

/// The l1 bound is above the measured l1 norm of the impulse response, and above the response's
/// peak magnitude (the H-infinity norm the default reads from it).
#[test]
fn the_norms_bound_the_response() {
    for (n, fc, response_kind) in [
        (2u8, 500.0, FilterType::LowPass),
        (5, 3_000.0, FilterType::HighPass),
        (8, 90.0, FilterType::LowPass),
    ] {
        let sos = butterworth(n, fc, SampleRate::HZ_48000, response_kind);
        let h = impulse(&sos, 200_000);
        let l1: f64 = h.iter().map(|v| v.abs()).sum();
        assert!(
            sos.l1_norm().unwrap() >= l1,
            "order {n}: bound {} under the measured {l1}",
            sos.l1_norm().unwrap()
        );
        let peak = log_grid(5.0, 23_500.0, 400)
            .map(|f| response(&sos, f).norm_sqr().sqrt())
            .fold(0.0, f64::max);
        assert!(sos.hinf_norm().unwrap() >= peak);
    }
}

/// A cascade is an `Lti` of one input and one output: a second output is refused by name.
#[test]
fn a_cascade_has_one_output() {
    let sos = butterworth(3, 1_000.0, SampleRate::HZ_48000, FilterType::LowPass);
    let mut gain = [Complex64::new(0.0, 0.0)];
    let second = ChannelIndex::new(1).unwrap();
    assert!(
        sos.frequency_response(second, &[Hz::new(100.0)], &mut gain)
            .is_err()
    );
    assert_eq!(sos.latency(), Latency::ZERO);
    assert_eq!(sos.rate(), SampleRate::HZ_48000);
    assert!(!sos.is_empty());
    let _ = direct_response(&sos, 100.0);
}

/// A series with room for fewer sections than the cascade has is refused by name, in both forms,
/// and left as it was; one with the room takes every section, in place of those it had.
#[test]
fn a_series_too_small_for_the_cascade_is_refused() {
    let sos = butterworth(6, 1_000.0, SampleRate::HZ_48000, FilterType::LowPass);
    assert_eq!(sos.len(), 3);
    let refused = Err(DesignError::Sections { needed: 3, room: 2 });
    let first = butterworth(4, 200.0, SampleRate::HZ_48000, FilterType::LowPass);
    let mut svf = Series::with_capacity(2);
    let mut direct = Series::with_capacity(2);
    first.to_svf_into::<f32>(&mut svf).unwrap();
    first.to_second_order_into::<f32>(&mut direct).unwrap();
    assert_eq!(sos.to_svf_into(&mut svf), refused);
    assert_eq!(sos.to_second_order_into(&mut direct), refused);
    assert_eq!(svf, first.to_svf::<f32>());
    assert_eq!(direct, first.to_second_order::<f32>());
    let mut wide = Series::with_capacity(MAX_SECTIONS);
    first.to_svf_into::<f32>(&mut wide).unwrap();
    sos.to_svf_into(&mut wide).unwrap();
    assert_eq!(wide, sos.to_svf::<f32>());
    assert_eq!(wide.len(), 3);
}

/// One filter with room for 8 sections in the state-variable form ramps between designs of different order and
/// family, retargeted every 2, 8 or 64 frames over ramps of 1, 16 or 64 frames, on seeded noise,
/// and its output stays finite and bounded: Butterworth 2 at 200 Hz, elliptic 15 at 9 kHz,
/// Butterworth highpass 1 at 30 Hz and Chebyshev I 16 at 100 Hz. (Direct form on the same sequence
/// peaks at 34 and 70.)
#[test]
fn a_state_variable_filter_stays_bounded_across_designs_of_different_order_and_family() {
    use crate::{ChebyshevI, Elliptic, EllipticTolerances, PassbandRipple, StopbandAttenuation};
    use tutti_units::Db;
    let rate = SampleRate::HZ_48000;
    let order = |n| Order::new(n).unwrap();
    let ripple = PassbandRipple::new(Db::new(1.0)).unwrap();
    let tolerances =
        EllipticTolerances::new(ripple, StopbandAttenuation::new(Db::new(60.0)).unwrap()).unwrap();
    let designs = [
        Butterworth::new(FilterType::LowPass, order(2)).design(Hz::new(200.0), rate),
        Elliptic::new(FilterType::LowPass, order(15), tolerances)
            .unwrap()
            .design(Hz::new(9_000.0), rate),
        Butterworth::new(FilterType::HighPass, order(1)).design(Hz::new(30.0), rate),
        ChebyshevI::new(FilterType::LowPass, order(16), ripple).design(Hz::new(100.0), rate),
    ]
    .map(|design| {
        let mut series = Series::with_capacity(8);
        design.unwrap().to_svf_into::<f64>(&mut series).unwrap();
        series
    });
    let x = noise(16_384, 21);
    for steps in [1, 16, 64] {
        for every in [2, 8, 64] {
            let mut filter =
                SeriesFilter::new(ChannelCount::MONO, &designs[0], Samples::new(steps));
            let mut peak = 0.0f64;
            for (i, block) in x.chunks(every).enumerate() {
                filter.retarget(&designs[i % designs.len()]).unwrap();
                for y in run(&mut filter, block) {
                    assert!(y.is_finite(), "steps {steps}, every {every}: {y}");
                    peak = peak.max(y.abs());
                }
            }
            assert!(peak < 4.0, "steps {steps}, every {every}: peak {peak}");
        }
    }
}

/// A frequency response asked with a mismatched number of places is refused by name before
/// anything is written.
#[test]
fn a_mismatched_response_request_is_refused_and_writes_nothing() {
    let sos = butterworth(4, 1_000.0, RATES[2], FilterType::LowPass);
    let first = tutti_buffers::ChannelIndex::new(0).unwrap();
    let frequencies = [Hz::new(100.0), Hz::new(200.0), Hz::new(300.0)];
    let mut gain = [Complex64::new(7.0, 7.0); 2];
    assert_eq!(
        sos.frequency_response(first, &frequencies, &mut gain),
        Err(ResponseError::Length {
            frequencies: 3,
            gain: 2
        })
    );
    assert_eq!(gain, [Complex64::new(7.0, 7.0); 2]);
    sos.frequency_response(first, &frequencies[..2], &mut gain)
        .unwrap();
    assert_ne!(gain[0], Complex64::new(7.0, 7.0));
}

/// A section with a pole on or outside the unit circle has no l1 bound: `None`, not an infinity,
/// and a stable one has the bound `(|b0| + |b1| + |b2|) / (1 - r)^2` for a double pole `r`.
#[test]
fn a_section_with_an_unstable_pole_has_no_l1_bound() {
    use tutti_dsp_section::SecondOrder;
    let section = |a1: f64, a2: f64| SecondOrder {
        b0: 1.0,
        b1: 0.0,
        b2: 0.0,
        a1,
        a2,
    };
    // `1 - 2 r z^-1 + r^2 z^-2` is a double pole at `r`.
    assert_eq!(section_l1(&section(-2.0, 1.0)), None);
    assert_eq!(section_l1(&section(-2.2, 1.21)), None);
    assert_eq!(section_l1(&section(f64::NAN, 0.25)), None);
    let bound = section_l1(&section(-1.0, 0.25)).unwrap();
    assert!((bound - 4.0).abs() < 1e-9, "{bound}");
}

/// Butterworth, a Linkwitz-Riley of order 32 (16 sections) and a 31-band graphic equalizer, run as
/// a `SeriesFilter`, are the cascade of their biquads: in direct form, bit for bit, the chain of
/// [`SecondOrder::tick`] over the design's sections computed here, in both widths; in the
/// state-variable form, the same filter, to the rounding of `f64`.
#[test]
fn a_series_filter_is_the_cascade_of_the_designs_biquads() {
    use tutti_dsp_section::SecondOrder;
    use tutti_units::Db;
    let rate = SampleRate::HZ_48000;
    let gains: [Db; 31] = core::array::from_fn(|i| Db::new((i % 5) as f64 * 3.0 - 6.0));
    let designs = [
        (4, butterworth(8, 1_200.0, rate, FilterType::LowPass)),
        (
            16,
            LinkwitzRiley::new(FilterType::HighPass, LinkwitzRileyOrder::new(32).unwrap())
                .design(Hz::new(900.0), rate)
                .unwrap(),
        ),
        (
            31,
            crate::GraphicBands::ThirdOctave
                .design(&gains, rate)
                .unwrap(),
        ),
    ];
    let x = noise(2_000, 11);
    let narrow: Vec<f32> = x.iter().map(|&v| v as f32).collect();
    for (sections, sos) in designs {
        assert_eq!(sos.len(), sections);
        let mut wide = x.clone();
        let mut single = narrow.clone();
        for b in sos.sections() {
            let (mut state, mut state_32) = Default::default();
            let b_32 = SecondOrder {
                b0: b.b0 as f32,
                b1: b.b1 as f32,
                b2: b.b2 as f32,
                a1: b.a1 as f32,
                a2: b.a2 as f32,
            };
            wide.iter_mut().for_each(|v| *v = b.tick(&mut state, *v));
            single
                .iter_mut()
                .for_each(|v| *v = b_32.tick(&mut state_32, *v));
        }
        let mut filter = SeriesFilter::new(
            ChannelCount::MONO,
            &sos.to_second_order::<f64>(),
            Samples::new(1),
        );
        assert_eq!(run(&mut filter, &x), wide, "{sections} sections");
        let mut filter = SeriesFilter::new(
            ChannelCount::MONO,
            &sos.to_second_order::<f32>(),
            Samples::new(1),
        );
        assert_eq!(run(&mut filter, &narrow), single, "{sections} sections");
        let mut filter =
            SeriesFilter::new(ChannelCount::MONO, &sos.to_svf::<f64>(), Samples::new(1));
        tutti_dsp_fixtures::assert_close(&run(&mut filter, &x), &wide, 1e-8);
    }
}
