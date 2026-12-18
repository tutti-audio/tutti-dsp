use super::*;
use crate::testing::{RATES, direct_response, log_grid, response};
use crate::{Butterworth, FilterType, LinkwitzRiley, LinkwitzRileyOrder, Order};
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_fixtures::{noise, sine};
use tutti_dsp_section::Filter;
use tutti_units::Samples;

fn butterworth(n: u8, fc: f64, rate: SampleRate, filter_type: FilterType) -> Sos {
    Butterworth::new(filter_type, Order::new(n).unwrap())
        .design(Hz::new(fc), rate)
        .unwrap()
}

/// Runs `x` through `filter` as one mono block.
fn run<S: tutti_dsp_section::Section>(filter: &mut Filter<S>, x: &[S::Sample]) -> Vec<S::Sample>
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
                    &mut Filter::new(
                        ChannelCount::MONO,
                        sos.second_order::<f64, 3>().unwrap(),
                        Samples::new(1),
                    ),
                    &x,
                ),
            ),
            (
                "state variable",
                run(
                    &mut Filter::new(
                        ChannelCount::MONO,
                        sos.svf::<f64, 3>().unwrap(),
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
    let series = sos.second_order::<f32, 3>().unwrap();
    assert_eq!(series.len(), sos.len());
    for (narrow, wide) in series.as_slice().iter().zip(sos.sections()) {
        assert_eq!(narrow.b0, wide.b0 as f32);
        assert_eq!(narrow.b1, wide.b1 as f32);
        assert_eq!(narrow.b2, wide.b2 as f32);
        assert_eq!(narrow.a1, wide.a1 as f32);
        assert_eq!(narrow.a2, wide.a2 as f32);
    }
    let svf = sos.svf::<f32, 3>().unwrap();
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
    let sections = sos.svf::<f32, 1>().unwrap();
    let mut filter = Filter::new(ChannelCount::MONO, sections, Samples::new(1));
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
    let mut reference = Filter::new(
        ChannelCount::MONO,
        sos.svf::<f64, 1>().unwrap(),
        Samples::new(1),
    );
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

/// An impulse response through the sections of `sos` in transposed direct form II, in `f64`: a
/// realization the tail's own never uses.
fn impulse(sos: &Sos, frames: usize) -> Vec<f64> {
    let mut states = vec![[0.0f64; 2]; sos.len()];
    (0..frames)
        .map(|n| {
            let mut y = if n == 0 { 1.0 } else { 0.0 };
            for (section, s) in sos.sections().zip(&mut states) {
                let out = section.b0 * y + s[0];
                s[0] = section.b1 * y - section.a1 * out + s[1];
                s[1] = section.b2 * y - section.a2 * out;
                y = out;
            }
            y
        })
        .collect()
}

/// The frames until `h` last carries `floor` of its peak.
fn ring_of(h: &[f64], floor: f64) -> usize {
    let peak = h.iter().fold(0.0f64, |p, v| p.max(v.abs()));
    h.iter()
        .rposition(|v| v.abs() >= floor * peak)
        .map_or(0, |i| i + 1)
}

/// LR16 (Butterworth 8 twice, sixteen poles, eight sections) at a low cutoff: the declared tail
/// covers the last frame of an independent `f64` impulse response above the floor and is at most
/// 25% over it, where the tail a filter of the sections reports (their sum, the bound that needs
/// no run) is several times longer.
#[test]
fn the_tail_of_a_long_cascade_is_that_of_all_its_poles_together() {
    let rate = SampleRate::HZ_48000;
    let floor = Db::new(-60.0);
    let sos = LinkwitzRiley::new(FilterType::LowPass, LinkwitzRileyOrder::new(16).unwrap())
        .design(Hz::new(300.0), rate)
        .unwrap();
    let Tail::Finite(declared) = sos.tail(floor) else {
        panic!("{:?}", sos.tail(floor));
    };
    let h = impulse(&sos, 400_000);
    let truth = ring_of(&h, 1e-3);
    assert!(
        declared.get() >= truth,
        "declared {} under the ring-out {truth}",
        declared.get()
    );
    assert!(
        declared.get() as f64 <= 1.25 * truth as f64,
        "declared {} over the ring-out {truth}",
        declared.get()
    );
    let Tail::Finite(sum) = tutti_dsp_section::Section::tail(&sos.svf::<f64, 8>().unwrap(), floor)
    else {
        panic!("the series has a finite tail");
    };
    assert!(
        sum.get() >= truth,
        "the sections' sum {} under the ring-out {truth}",
        sum.get()
    );
    assert!(
        sum.get() > 4 * declared.get(),
        "{} against {}",
        sum.get(),
        declared.get()
    );
}

/// The tail covers the ring-out of an impulse for high-pass and low-pass designs, odd and even,
/// across rates: the declared frames reach at least the last frame at `-60 dB` of the peak.
#[test]
fn the_tail_covers_the_impulse_response() {
    for rate in [RATES[0], RATES[2], RATES[4]] {
        for fc in [60.0, 800.0, 6_000.0] {
            for n in [1u8, 2, 3, 6, 9] {
                for response_kind in [FilterType::LowPass, FilterType::HighPass] {
                    let sos = butterworth(n, fc, rate, response_kind);
                    let Tail::Finite(declared) = sos.tail(Db::new(-60.0)) else {
                        panic!("{n} {fc} {rate:?}")
                    };
                    let h = impulse(&sos, declared.get() * 2 + 2_000);
                    let truth = ring_of(&h, 1e-3);
                    assert!(
                        declared.get() >= truth,
                        "{response_kind:?} {n} at {fc} Hz, {rate:?}: declared {} under {truth}",
                        declared.get()
                    );
                }
            }
        }
    }
}

/// The slowest design a node runs, LR32 at 10 Hz, rings for fewer frames than the run follows
/// (`2^24`), so its tail is finite and covers its impulse response; a cascade of no section has
/// no tail, and a floor that is not a level is unbounded.
#[test]
fn the_tail_is_finite_where_the_run_can_follow_it_and_otherwise_unbounded() {
    let rate = RATES[2];
    let sos = LinkwitzRiley::new(FilterType::LowPass, LinkwitzRileyOrder::new(32).unwrap())
        .design(Hz::new(10.0), rate)
        .unwrap();
    let Tail::Finite(declared) = sos.tail(Db::new(-60.0)) else {
        panic!("{:?}", sos.tail(Db::new(-60.0)))
    };
    let h = impulse(&sos, declared.get() * 2);
    assert!(declared.get() >= ring_of(&h, 1e-3), "{}", declared.get());
    assert_eq!(Sos::new(rate).tail(Db::new(-60.0)), Tail::None);
    let sos = butterworth(2, 1_000.0, rate, FilterType::LowPass);
    for floor in [f64::NAN, f64::NEG_INFINITY, f64::INFINITY] {
        assert_eq!(sos.tail(Db::new(floor)), Tail::Unbounded, "{floor}");
    }
}

/// The run is clamped to the frames it is given: the same design is `Unbounded` under a limit its
/// ring-out does not fit and the exact figure at one it fits, and a ring-out far past the limit
/// (a cutoff of a ten-thousandth of a hertz, whose window alone is hundreds of millions of frames)
/// is answered at once, as `Unbounded`, instead of after the run.
#[test]
fn the_tail_run_is_bounded_by_its_limit() {
    let floor = Db::new(-60.0);
    let sos = butterworth(4, 100.0, RATES[2], FilterType::LowPass);
    let Tail::Finite(frames) = sos.tail(floor) else {
        panic!("{:?}", sos.tail(floor))
    };
    // The run goes on to a lull past the ring-out, so a limit near the figure is too short.
    assert_eq!(
        sos.tail_within(floor, frames.get() as u64 / 2),
        Tail::Unbounded
    );
    assert_eq!(sos.tail_within(floor, 1 << 24), Tail::Finite(frames));
    // Every length of ring-out the cascade can have, from a design that cannot be followed.
    for rate in [RATES[2], RATES[4]] {
        for response_kind in [FilterType::LowPass, FilterType::HighPass] {
            let slow = LinkwitzRiley::new(response_kind, LinkwitzRileyOrder::new(32).unwrap())
                .design(Hz::new(1e-4), rate)
                .unwrap();
            assert_eq!(
                slow.tail(floor),
                Tail::Unbounded,
                "{rate:?} {response_kind:?}"
            );
        }
    }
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
/// and one with exactly the room holds every section.
#[test]
fn a_series_too_small_for_the_cascade_is_refused() {
    let sos = butterworth(6, 1_000.0, SampleRate::HZ_48000, FilterType::LowPass);
    assert_eq!(sos.len(), 3);
    let refused = DesignError::Sections { needed: 3, room: 2 };
    assert_eq!(sos.svf::<f32, 2>().unwrap_err(), refused);
    assert_eq!(sos.second_order::<f32, 2>().unwrap_err(), refused);
    assert_eq!(sos.svf::<f32, 3>().map(|s| s.len()), Ok(3));
    assert_eq!(
        sos.second_order::<f32, MAX_SECTIONS>().map(|s| s.len()),
        Ok(3)
    );
}

/// One `N = 8` filter in the state-variable form ramps between designs of different order and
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
    .map(|design| design.unwrap().svf::<f64, 8>().unwrap());
    let x = noise(16_384, 21);
    for steps in [1, 16, 64] {
        for every in [2, 8, 64] {
            let mut filter = Filter::new(ChannelCount::MONO, designs[0], Samples::new(steps));
            let mut peak = 0.0f64;
            for (i, block) in x.chunks(every).enumerate() {
                filter.retarget(designs[i % designs.len()]);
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
    let freqs = [Hz::new(100.0), Hz::new(200.0), Hz::new(300.0)];
    let mut gain = [Complex64::new(7.0, 7.0); 2];
    assert_eq!(
        sos.frequency_response(first, &freqs, &mut gain),
        Err(ResponseError::Length { freqs: 3, gain: 2 })
    );
    assert_eq!(gain, [Complex64::new(7.0, 7.0); 2]);
    sos.frequency_response(first, &freqs[..2], &mut gain)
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
