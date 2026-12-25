use super::*;
use crate::{
    Blit, BlitOscillator, BlitWave, MinBlepOscillator, MinBlepSynced, MinBlepTable, MinBlepWave,
    SyncedOscillator,
};
use core::f64::consts::{PI, TAU};
use core::num::NonZeroUsize;
use std::sync::Arc;
use tutti_dsp_fixtures::amplitude_at;
use tutti_units::Normalized;
use tutti_units::SampleRate;
use tutti_units::Samples;
use tutti_units::{Hz, Phase};
use tutti_units::{PhaseIncrement, PhaseStep, RunningPhase};

const RATE: SampleRate = SampleRate::HZ_48000;

// The tests other than the `f64` ones render at `F = f32`: the wave is computed in `f32` from
// the phase truncated to `2^-24` cycles, so their tolerances are `f32`'s.

fn render(wave: OscillatorWave, hz: f64, len: usize) -> Vec<f32> {
    let mut oscillator = Oscillator::new(wave);
    let step = OscillatorStep::new(Hz::new(hz), RATE);
    (0..len).map(|_| oscillator.tick(step)).collect()
}

#[test]
fn the_sine_is_sin_two_pi_f_t() {
    let out = render(OscillatorWave::Sine, 1_234.5, 4_800);
    for (n, &y) in out.iter().enumerate() {
        let exact = libm::sin(TAU * 1_234.5 * n as f64 / 48_000.0);
        assert!((f64::from(y) - exact).abs() < 1e-6, "sample {n}");
    }
}

/// 1 kHz at 48 kHz is 48 samples a cycle, so the naive saw's samples sum
/// to -1 and the edge correction adds the +1 that makes the cycle's mean 0.
#[test]
fn a_saw_and_a_square_have_no_dc_over_whole_periods() {
    for wave in [
        OscillatorWave::Saw,
        OscillatorWave::Square,
        OscillatorWave::Triangle,
    ] {
        let out = render(wave, 1_000.0, 48 * 100);
        let mean = out.iter().map(|&v| f64::from(v)).sum::<f64>() / out.len() as f64;
        assert!(mean.abs() < 1e-6, "{wave:?} mean {mean}");
    }
}

#[test]
fn a_square_holds_plus_and_minus_one_between_its_edges() {
    let out = render(OscillatorWave::Square, 1_000.0, 96);
    // Period 48: +1 over frames 1..24, -1 over 25..48 (the edges at 0 and 24
    // are within a sample of the correction).
    for &y in &out[1..24] {
        assert!((y - 1.0).abs() < 1e-6, "{y}");
    }
    for &y in &out[25..48] {
        assert!((y + 1.0).abs() < 1e-6, "{y}");
    }
    // An edge on a sample is the midpoint of the jump. At `dt = 1/48` (1 kHz at 48 kHz) the
    // `f32` phase is the running phase truncated to `2^-24` cycles, so the offset from the edge
    // `x = d / dt` is off by up to `2^-24 * 48` samples, and the jump's correction (slope at
    // most 1, scaled by 2) moves the sample by twice that.
    let edge = 2.0 * 48.0 * 2f32.powi(-24);
    assert!(out[0].abs() <= edge && out[24].abs() <= edge, "{out:?}");
}

#[test]
fn a_saw_rises_from_minus_one_by_two_a_cycle() {
    let out = render(OscillatorWave::Saw, 1_000.0, 48);
    for (n, &y) in out.iter().enumerate().skip(1) {
        let exact = 2.0 * n as f64 / 48.0 - 1.0;
        assert!((f64::from(y) - exact).abs() < 1e-6, "sample {n}");
    }
}

#[test]
fn a_triangle_is_minus_one_to_one_and_back_away_from_its_corners() {
    let out = render(OscillatorWave::Triangle, 1_000.0, 48);
    for (n, &y) in out.iter().enumerate() {
        let p = n as f64 / 48.0;
        let naive = 1.0 - 4.0 * (p - 0.5).abs();
        // A corner's correction reaches one sample either way, and is at
        // most 8 * dt / 6 there.
        let near_corner = n <= 1 || n >= 47 || (23..=25).contains(&n);
        let bound = if near_corner { 8.0 / 48.0 / 6.0 } else { 1e-6 };
        assert!((f64::from(y) - naive).abs() <= bound + 1e-6, "sample {n}");
    }
}

/// A corner on a sample is smoothed by `8 * dt * (1/6)` of a sample's rise:
/// the peak sits that far under the naive 1, the trough that far over -1.
#[test]
fn a_triangle_corner_on_a_sample_is_rounded_by_the_blamp_figure() {
    let out = render(OscillatorWave::Triangle, 1_000.0, 48);
    let round = 8.0 / 48.0 / 6.0;
    assert!(
        (f64::from(out[24]) - (1.0 - round)).abs() < 1e-6,
        "{}",
        out[24]
    );
    assert!(
        (f64::from(out[0]) - (-1.0 + round)).abs() < 1e-6,
        "{}",
        out[0]
    );
}

/// 5 kHz at 48 kHz is 48 samples a cycle holding 5 cycles, so every
/// spectral line is a multiple of 1 kHz and only 5, 10, 15 and 20 kHz are
/// harmonics of the tone. The naive saw's harmonic `k` has amplitude
/// `2/(pi k)` and folds to `|5k mod 48|` kHz: the 7th, `2/(7 pi)` = 0.091,
/// lands on 13 kHz (`35 - 48`), and 13 kHz is no harmonic of the tone. The
/// band-limited saw holds that line 16 dB under the one harmonic, and every
/// other non-harmonic line under 0.012, except the two within 1 kHz of
/// Nyquist, where the two-sample kernel attenuates least (under 0.05).
#[test]
fn the_band_limited_saw_leaves_the_aliased_lines_quiet() {
    let out = render(OscillatorWave::Saw, 5_000.0, 48 * 100);
    let fundamental = amplitude_at(&out, Hz::new(5_000.0), RATE);
    assert!((fundamental - 2.0 / PI).abs() < 0.05, "{fundamental}");
    let at_13k = amplitude_at(&out, Hz::new(13_000.0), RATE);
    assert!(at_13k < 0.15 * 2.0 / (7.0 * PI), "13 kHz holds {at_13k}");
    let harmonics = [5_000.0, 10_000.0, 15_000.0, 20_000.0];
    for khz in 1..24 {
        let hz = f64::from(khz) * 1_000.0;
        if harmonics.contains(&hz) {
            continue;
        }
        let bound = if hz > 17_000.0 && hz != 19_000.0 {
            0.05
        } else {
            0.012
        };
        let a = amplitude_at(&out, Hz::new(hz), RATE);
        assert!(a < bound, "{hz} Hz holds {a}");
    }
}

#[test]
fn a_frequency_that_is_not_finite_holds_the_phase() {
    let mut oscillator = Oscillator::new(OscillatorWave::Saw);
    oscillator.tick(OscillatorStep::<f32>::new(Hz::new(1_000.0), RATE));
    let copy = oscillator;
    oscillator.tick(OscillatorStep::<f32>::new(Hz::new(f64::NAN), RATE));
    assert_eq!(oscillator, copy);
    oscillator.tick(OscillatorStep::<f32>::new(Hz::new(-5.0), RATE));
    assert_eq!(oscillator, copy);
}

#[test]
fn restart_returns_the_phase_to_zero() {
    let mut oscillator = Oscillator::new(OscillatorWave::Sine);
    oscillator.tick(OscillatorStep::<f32>::new(Hz::new(1_000.0), RATE));
    oscillator.restart();
    assert_eq!(oscillator, Oscillator::new(OscillatorWave::Sine));
}

/// An `f64` step is the closed-form sine to `f64` precision: a quarter-rate sine is
/// `0, 1, 0, -1` and a step at `1234.5 Hz` is `sin(2π f n / fs)`, so no step narrows to `f32`.
#[test]
fn an_f64_sine_is_the_closed_form_to_f64_precision() {
    let mut oscillator = Oscillator::new(OscillatorWave::Sine);
    for n in 0..4_800 {
        let exact = libm::sin(TAU * 1_234.5 * f64::from(n) / RATE.get());
        let y: f64 = oscillator.tick(OscillatorStep::new(Hz::new(1_234.5), RATE));
        // The phase is a 64-bit count of cycles, whose rounding of `1234.5 / 48000` is
        // 2^-64 a step: far under the bound.
        assert!((y - exact).abs() < 1e-12, "sample {n}: {y} vs {exact}");
    }
}

/// The naive wave at a phase in cycles.
type NaiveWave = fn(f64) -> f64;

/// At `f64` the naive part of each wave is its closed form away from the edges: the phase is
/// the running phase to `2^-53` cycles, so a saw (`2p - 1`), a square (`+-1`) and a triangle
/// (`1 - 4|p - 1/2|`) at 1 kHz and 48 kHz hold to 1e-12 at the frames more than a sample from
/// an edge.
#[test]
fn an_f64_saw_square_and_triangle_are_their_closed_forms_away_from_the_edges() {
    let waves: [(OscillatorWave, NaiveWave); 3] = [
        (OscillatorWave::Saw, |p| 2.0 * p - 1.0),
        (OscillatorWave::Square, |p| if p < 0.5 { 1.0 } else { -1.0 }),
        (OscillatorWave::Triangle, |p| 1.0 - 4.0 * (p - 0.5).abs()),
    ];
    for (wave, closed) in waves {
        let mut oscillator = Oscillator::new(wave);
        for n in 0..48 {
            let y: f64 = oscillator.tick(OscillatorStep::new(Hz::new(1_000.0), RATE));
            let near_edge = n <= 1 || n >= 47 || (23..=25).contains(&n);
            if !near_edge {
                let want = closed(f64::from(n) / 48.0);
                assert!(
                    (y - want).abs() < 1e-12,
                    "{wave:?} frame {n}: {y} vs {want}"
                );
            }
        }
    }
}

/// The closed-form saw and square at a phase `count` (of `2^64` cycles) with the step `inc`: the
/// naive wave less (saw) or plus (square) twice the PolyBLEP of the exact distance from the edge
/// in steps, formed from the counts in `f64`.
fn closed_form(wave: OscillatorWave, count: u64, inc: u64) -> f64 {
    let blep = |x: f64| {
        if x < 0.0 {
            0.5 * (x + 1.0) * (x + 1.0)
        } else {
            -0.5 * (1.0 - x) * (1.0 - x)
        }
    };
    let cycles = 2f64.powi(64);
    let near = |edge: u64| {
        let d = i128::from(count.wrapping_sub(edge) as i64);
        (-i128::from(inc) <= d && d < i128::from(inc)).then(|| d as f64 / inc as f64)
    };
    let p = count as f64 / cycles;
    match wave {
        OscillatorWave::Saw => 2.0 * p - 1.0 - near(0).map_or(0.0, |x| 2.0 * blep(x)),
        _ => {
            let naive = if p < 0.5 { 1.0 } else { -1.0 };
            naive + near(0).map_or(0.0, |x| 2.0 * blep(x))
                - near(1 << 63).map_or(0.0, |x| 2.0 * blep(x))
        }
    }
}

/// At 0.01 Hz and 48 kHz (a step of `2.1e-7` cycles, six `f32` ulps of the phase) the edge
/// correction of an `f32` saw and square is the closed form's: the distance from the edge is
/// taken from the exact count, so it is exact whatever the float. The remaining error is the
/// naive wave's, the phase truncated to `2^-24` cycles (`2 * 2^-24` in a saw's `2p - 1`, none in
/// a square's) and the rounding of the product with the correction (`2^-24` each of the two
/// terms, `blep <= 1/2`): `5 * 2^-24`. A distance taken from the `f32` phase would be off by up
/// to `2^-24 / 2.1e-7 = 0.08` steps, a correction error of 0.08.
#[test]
fn an_f32_saw_and_square_at_0_01_hz_hold_the_edge_correction_of_the_closed_form() {
    let step = OscillatorStep::<f32>::new(Hz::new(0.01), RATE);
    let inc = PhaseStep::from(PhaseIncrement::new(0.01 / RATE.get())).get();
    let bound = 5.0 * 2f64.powi(-24);
    for wave in [OscillatorWave::Saw, OscillatorWave::Square] {
        // Start 3.3 steps before the edges at the wrap and at the half.
        for edge in [0u64, 1 << 63] {
            if wave == OscillatorWave::Saw && edge != 0 {
                continue;
            }
            let start = edge.wrapping_sub(inc * 10 / 3);
            let mut oscillator = Oscillator::new(wave);
            oscillator.phase = RunningPhase::ZERO.wrapping_add(PhaseStep::new(start));
            for n in 0..8 {
                let count = start.wrapping_add(inc * n);
                let y: f32 = oscillator.tick(step);
                let want = closed_form(wave, count, inc);
                assert!(
                    (f64::from(y) - want).abs() <= bound,
                    "{wave:?} edge {edge} frame {n}: {y} against {want}"
                );
            }
        }
    }
}

/// A sine started a quarter cycle in is the cosine of the one started at 0, and `wave` gives back
/// the waveform asked for, whatever the starting phase.
#[test]
fn an_oscillator_started_a_quarter_in_is_the_cosine_and_reports_its_wave() {
    let quarter = Phase::wrapped(0.25).unwrap();
    let mut oscillator = Oscillator::with_phase(OscillatorWave::Sine, quarter);
    assert_eq!(oscillator.wave(), OscillatorWave::Sine);
    let step = OscillatorStep::<f64>::new(Hz::new(1_234.5), RATE);
    for n in 0..4_800 {
        let exact = libm::cos(TAU * 1_234.5 * f64::from(n) / RATE.get());
        let y: f64 = oscillator.tick(step);
        assert!((y - exact).abs() < 1e-12, "sample {n}: {y} vs {exact}");
    }
    for wave in [
        OscillatorWave::Saw,
        OscillatorWave::Square,
        OscillatorWave::Triangle,
    ] {
        assert_eq!(Oscillator::new(wave).wave(), wave);
        assert_eq!(Oscillator::with_phase(wave, quarter).wave(), wave);
    }
}

/// A frequency past Nyquist runs at Nyquist, one below zero or not finite holds the phase, and a
/// frequency inside the range is its own step.
#[test]
fn the_step_is_limited_to_zero_and_nyquist() {
    let step = |hz: f64| OscillatorStep::<f64>::new(Hz::new(hz), RATE);
    assert_eq!(step(30_000.0), step(24_000.0));
    assert_eq!(step(1.0e12), step(24_000.0));
    for hz in [-5.0, f64::NEG_INFINITY, f64::INFINITY, f64::NAN] {
        assert_eq!(step(hz), step(0.0), "{hz}");
    }
    assert_ne!(step(23_999.0), step(24_000.0));
    let mut oscillator = Oscillator::new(OscillatorWave::Saw);
    oscillator.tick(step(24_000.0));
    // At Nyquist the phase moves half a cycle a sample.
    assert_eq!(oscillator.phase.get(), 1 << 63);
}

/// The frequency may change on every call: a sine ticked with a different step each sample is the
/// sine of the sum of the steps so far (its phase in cycles is the running sum of `f / fs`), and a
/// triangle corner on a sample takes the correction of that sample's own step.
#[test]
fn the_frequency_may_change_on_every_call() {
    let mut oscillator = Oscillator::new(OscillatorWave::Sine);
    let mut cycles = 0.0f64;
    for n in 0..5_000u32 {
        let hz = 1_000.0 + f64::from(n * 37 % 5_000);
        let y = oscillator.tick(OscillatorStep::<f64>::new(Hz::new(hz), RATE));
        let want = libm::sin(TAU * cycles);
        assert!((y - want).abs() < 1e-9, "sample {n}: {y} against {want}");
        cycles += hz / 48_000.0;
    }
    // A triangle at phase 0 is at its corner: -1 plus the PolyBLAMP of its own step,
    // `8 dt (1/6)` of a cycle's rise, so a faster first step lifts the corner more.
    let corner = |hz: f64| {
        Oscillator::new(OscillatorWave::Triangle)
            .tick(OscillatorStep::<f64>::new(Hz::new(hz), RATE))
    };
    for hz in [100.0, 2_400.0, 12_000.0] {
        let dt = hz / 48_000.0;
        assert!((corner(hz) - (-1.0 + 8.0 * dt / 6.0)).abs() < 1e-12, "{hz}");
    }
}

/// `advance(step, n)` leaves the phase where `n` ticks do, bit for bit: the next samples are equal
/// at every wave, every `n` (a count past a whole number of cycles included) and a step that moves.
#[test]
fn advance_is_the_ticks_it_stands_for() {
    use tutti_units::Samples;
    for wave in [
        OscillatorWave::Sine,
        OscillatorWave::Saw,
        OscillatorWave::Square,
        OscillatorWave::Triangle,
    ] {
        let step = OscillatorStep::<f64>::new(Hz::new(441.3), SampleRate::HZ_48000);
        let next = OscillatorStep::<f64>::new(Hz::new(1_234.5), SampleRate::HZ_48000);
        for n in [0usize, 1, 97, 4_800, 1_000_003] {
            let mut ticked = Oscillator::new(wave);
            for _ in 0..n {
                ticked.tick(step);
            }
            let mut skipped = Oscillator::new(wave);
            skipped.advance(step, Samples::new(n));
            assert_eq!(ticked, skipped, "{wave:?} advance({n})");
            for _ in 0..8 {
                assert_eq!(
                    ticked.tick(next).to_bits(),
                    skipped.tick(next).to_bits(),
                    "{wave:?} advance({n})"
                );
            }
        }
    }
}

const WAVES: [OscillatorWave; 4] = [
    OscillatorWave::Sine,
    OscillatorWave::Saw,
    OscillatorWave::Square,
    OscillatorWave::Triangle,
];

fn signed(hz: f64) -> OscillatorStep<f64> {
    OscillatorStep::signed(Hz::new(hz), RATE)
}

/// **A signed step from 0 Hz up is the plain step, bit for bit**, and beyond the Nyquist either
/// way it is the Nyquist.
#[test]
fn a_signed_step_is_the_plain_step_from_zero_up_and_stops_at_the_nyquist() {
    for hz in [
        0.0,
        1e-9,
        0.1,
        440.0,
        12_345.678,
        24_000.0,
        30_000.0,
        f64::NAN,
        f64::INFINITY,
    ] {
        assert_eq!(signed(hz), OscillatorStep::new(Hz::new(hz), RATE), "{hz}");
        let narrow = OscillatorStep::<f32>::signed(Hz::new(hz), RATE);
        assert_eq!(narrow, OscillatorStep::new(Hz::new(hz), RATE), "{hz}");
    }
    assert_eq!(signed(-30_000.0), signed(-24_000.0));
    assert_eq!(signed(-f64::INFINITY), signed(0.0));
}

/// **Below 0 Hz a wave runs backwards**, which each wave's symmetry reads off the forward one: the
/// sine, saw and square are odd in the phase and the triangle even. The sine is `sin(-2 pi f t)`.
#[test]
fn below_zero_hertz_a_wave_runs_backwards() {
    for hz in [100.0, 1_234.5, 9_000.0] {
        for wave in WAVES {
            let sign = if wave == OscillatorWave::Triangle {
                1.0
            } else {
                -1.0
            };
            let mut ahead = Oscillator::new(wave);
            let mut back = Oscillator::new(wave);
            for n in 0..2_000 {
                let want: f64 = sign * ahead.tick(signed(hz));
                let got: f64 = back.tick(signed(-hz));
                assert!(
                    (got - want).abs() < 1e-12,
                    "{wave:?} {hz} frame {n}: {got} {want}"
                );
                if wave == OscillatorWave::Sine {
                    let exact = libm::sin(-TAU * hz * f64::from(n) / 48_000.0);
                    assert!((got - exact).abs() < 1e-9, "{hz} frame {n}: {got} {exact}");
                }
            }
        }
    }
}

/// **A skip backwards lands where the ticks do.**
#[test]
fn advancing_backwards_is_ticking_backwards() {
    let mut ticked = Oscillator::new(OscillatorWave::Saw);
    let mut skipped = ticked;
    for _ in 0..1_000 {
        let _: f64 = ticked.tick(signed(-777.0));
    }
    skipped.advance(signed(-777.0), Samples::new(1_000));
    assert_eq!(ticked, skipped);
}

/// **A pulse run backwards is the pulse of the other width, negated.**
#[test]
fn a_pulse_runs_backwards() {
    let (quarter, rest) = (
        Normalized::new(0.25).unwrap(),
        Normalized::new(0.75).unwrap(),
    );
    let mut back = crate::PulseOscillator::new();
    let mut ahead = crate::PulseOscillator::new();
    for n in 0..1_000 {
        let got: f64 = back.tick(signed(-1_234.5), quarter);
        let want: f64 = -ahead.tick(signed(1_234.5), rest);
        assert!((got - want).abs() < 1e-12, "frame {n}: {got} {want}");
    }
}

/// **The oscillators that run forwards only stop on a step backwards.**
#[test]
fn a_step_backwards_stops_the_forward_only_oscillators() {
    let table = Arc::new(MinBlepTable::new(&[0.0, 1.0], NonZeroUsize::MIN).unwrap());
    let render = |hz: f64| {
        let mut sync = SyncedOscillator::new(OscillatorWave::Saw);
        let mut train = Blit::new();
        let mut blit = BlitOscillator::new(BlitWave::Saw);
        let mut blep = MinBlepOscillator::new(MinBlepWave::Saw, Arc::clone(&table));
        let mut synced = MinBlepSynced::new(MinBlepWave::Saw, Arc::clone(&table));
        let mut out = Vec::new();
        // Forwards, then the step under test, then forwards again: a phase that moved in between
        // would show.
        for n in 0..300 {
            let step = signed(if (77..200).contains(&n) { hz } else { 1_000.0 });
            out.push([
                sync.tick(step, step),
                train.tick(step),
                blit.tick(step),
                blep.tick(step),
                synced.tick(step, step),
            ]);
        }
        out
    };
    assert_eq!(render(-3_000.0), render(0.0));
}

/// **A phase offset is phase modulation**: `sin(2 pi (fc t + d sin(2 pi fm t)))`, sample by
/// sample (J. Chowning, 1973, with `d` the index over `2 pi`).
#[test]
fn an_offset_sine_is_the_phase_modulated_sine() {
    let (fc, fm, d) = (1_000.0, 300.0, 0.4);
    let mut sine = Oscillator::new(OscillatorWave::Sine);
    for n in 0..2_000 {
        let t = f64::from(n) / 48_000.0;
        let offset = d * libm::sin(TAU * fm * t);
        let got: f64 = sine.tick_modulated(signed(fc), PhaseIncrement::new(offset));
        let exact = libm::sin(TAU * (fc * t + offset));
        assert!((got - exact).abs() < 1e-9, "frame {n}: {got} {exact}");
    }
}

/// **An offset that ramps is a change of frequency**, edges and their corrections with it: at
/// 3 kHz with a ramp of `g` the output is the oscillator at `3000 + g` Hz, through 0 Hz too. The
/// frequencies are binary fractions of the rate, so the two phases agree count for count. The
/// first sample, which has no offset before it, is left out.
#[test]
fn a_ramped_offset_is_a_change_of_frequency_with_its_corrections() {
    for g in [1_500.0, -1_500.0, -4_500.0] {
        for wave in WAVES {
            let mut modulated = Oscillator::new(wave);
            let mut plain = Oscillator::new(wave);
            for n in 0..200 {
                let offset = PhaseIncrement::new(f64::from(n) * g / 48_000.0);
                let got: f64 = modulated.tick_modulated(signed(3_000.0), offset);
                let want: f64 = plain.tick(signed(3_000.0 + g));
                if n > 0 {
                    assert_eq!(got, want, "{wave:?} ramp {g} frame {n}");
                }
            }
        }
    }
}

/// **The first offset after a start is read as standing**: a saw started on an offset is the saw
/// started at that phase, and `restart` forgets the offset.
#[test]
fn a_first_offset_is_a_starting_phase() {
    let offset = PhaseIncrement::new(0.99);
    let mut modulated = Oscillator::new(OscillatorWave::Saw);
    let _: f64 = modulated.tick_modulated(signed(3_000.0), PhaseIncrement::new(0.3));
    modulated.restart();
    let mut placed = Oscillator::with_phase(OscillatorWave::Saw, Phase::wrapped(0.99).unwrap());
    let got: f64 = modulated.tick_modulated(signed(3_000.0), offset);
    let want: f64 = placed.tick(signed(3_000.0));
    assert!((got - want).abs() < 1e-12, "{got} {want}");
}
