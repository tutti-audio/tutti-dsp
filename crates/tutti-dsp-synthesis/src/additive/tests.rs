use realfft::RealFftPlanner;
use tutti_test_support::range_contract::{RangeContract, check_range_contract};
use tutti_units::{Amplitude, FrequencyRatio, Hz, Phase, SampleRate, Samples};

use super::*;
use tutti_dsp_fixtures::lock_in;

const RATE: SampleRate = SampleRate::HZ_48000;
/// Whole periods of every multiple of 10 Hz at 48 kHz.
const WINDOW: usize = 4800;
/// `f64` round-off over a window of sines: a few hundred ulps of 1.
const ROUND_OFF: f64 = 1e-12;

fn partial(ratio: f64, amplitude: f64) -> Partial {
    Partial::new(
        FrequencyRatio::new(ratio).unwrap(),
        Amplitude::new(amplitude).unwrap(),
    )
}

fn controls(frequency: f64, level: f64) -> AdditiveControls {
    AdditiveControls {
        frequency: Hz::new(frequency),
        level: Amplitude::new(level).unwrap(),
    }
}

fn bank(partials: &[Partial]) -> AdditiveBank<f64> {
    AdditiveBank::new(Partials::try_from(partials).unwrap(), RATE, Samples::ZERO)
}

fn render(partials: &[Partial], controls: &AdditiveControls) -> Vec<f64> {
    let mut bank = bank(partials);
    bank.retarget(controls);
    let mut out = vec![0.0; WINDOW];
    bank.process(&mut out);
    out
}

/// **A bank's spectrum has exactly its partials at their amplitudes.** The window is whole
/// periods of every multiple of 10 Hz, so the DFT bin `hz / 10` of a partial holds its amplitude
/// (`2 |X_k| / N`) and every other bin is zero, to the round-off of the sines and the transform.
/// A partial that is not in the bank, or at another amplitude, fails a bin.
#[test]
fn the_spectrum_holds_exactly_the_partials_at_their_amplitudes() {
    let partials = [
        partial(1.0, 0.5),
        partial(2.5, 0.25),
        partial(7.0, 0.125),
        partial(13.0, 0.0625),
        partial(40.0, 0.03125),
    ];
    let out = render(&partials, &controls(480.0, 0.5));
    let fft = RealFftPlanner::<f64>::new().plan_fft_forward(WINDOW);
    let mut input = out.clone();
    let mut bins = fft.make_output_vec();
    fft.process(&mut input, &mut bins).unwrap();
    let expected: Vec<(usize, f64)> = partials
        .iter()
        .map(|p| {
            let hz = 480.0 * p.ratio.get();
            ((hz / 10.0) as usize, p.amplitude.get() * 0.5)
        })
        .collect();
    for (k, bin) in bins.iter().enumerate() {
        let amplitude = 2.0 * bin.norm() / WINDOW as f64;
        let want = expected
            .iter()
            .find(|(bin, _)| *bin == k)
            .map_or(0.0, |&(_, a)| a);
        assert!(
            (amplitude - want).abs() <= ROUND_OFF,
            "bin {k} ({} Hz): {amplitude} against {want}",
            k * 10
        );
    }
}

/// A partial at `ratio * f` and amplitude `a` is the line `a sin(2 pi ratio f t)`, which a window
/// of whole periods reads as `(0, -a)` exactly, in phase as well as amplitude; the output level
/// scales every amplitude.
#[test]
fn each_partial_appears_at_its_frequency_and_amplitude_and_phase() {
    let partials = [partial(1.0, 0.5), partial(2.5, 0.25), partial(7.0, 0.125)];
    let out = render(&partials, &controls(480.0, 0.5));
    for (hz, amplitude) in [(480.0, 0.25), (1_200.0, 0.125), (3_360.0, 0.0625)] {
        let (re, im) = lock_in(&out, Hz::new(hz), RATE);
        assert!(re.abs() <= ROUND_OFF, "{hz} Hz: re {re}");
        assert!((im + amplitude).abs() <= ROUND_OFF, "{hz} Hz: im {im}");
    }
}

/// A partial above the Nyquist is not played: a partial at 25.2 kHz would fold to 22.8 kHz at its
/// full amplitude, and the bank has nothing there; the partial just below (23.52 kHz) is heard at
/// its exact amplitude.
#[test]
fn a_partial_above_the_nyquist_is_absent_and_the_one_below_is_heard() {
    let partials = [partial(1.0, 0.5), partial(49.0, 0.25), partial(52.5, 0.75)];
    let out = render(&partials, &controls(480.0, 1.0));
    let (_, below) = lock_in(&out, Hz::new(23_520.0), RATE);
    assert!((below + 0.25).abs() <= ROUND_OFF);
    for hz in [25_200.0, 22_800.0] {
        let (re, im) = lock_in(&out, Hz::new(hz), RATE);
        assert!(re.hypot(im) <= ROUND_OFF, "{hz} Hz");
    }
    let (_, first) = lock_in(&out, Hz::new(480.0), RATE);
    assert!((first + 0.5).abs() <= ROUND_OFF);
}

/// Raising the frequency drops the partials it pushes past the Nyquist: at 5 kHz the third partial
/// (15 kHz) is heard, at 9 kHz (27 kHz) it is not.
#[test]
fn a_frequency_that_pushes_a_partial_past_the_nyquist_drops_it() {
    let partials = [partial(1.0, 1.0), partial(3.0, 1.0)];
    let low = render(&partials, &controls(5_000.0, 1.0));
    let (_, im) = lock_in(&low, Hz::new(15_000.0), RATE);
    assert!((im + 1.0).abs() <= ROUND_OFF);
    let high = render(&partials, &controls(9_000.0, 1.0));
    for hz in [27_000.0, 21_000.0] {
        let (re, im) = lock_in(&high, Hz::new(hz), RATE);
        assert!(re.hypot(im) <= ROUND_OFF, "{hz} Hz");
    }
}

/// A partial that is not finite plays nothing, and the rest of the bank is unchanged.
#[test]
fn a_frequency_that_is_not_finite_plays_nothing() {
    let partials = [partial(1.0, 1.0)];
    for hz in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let out = render(&partials, &controls(hz, 1.0));
        assert!(out.iter().all(|&y| y == 0.0), "{hz}");
    }
}

/// The phases run on across blocks of any cut: the stream in blocks of 1, 7 and 4800 is one
/// stream, bit for bit.
#[test]
fn any_cut_of_the_stream_into_blocks_renders_the_same_samples() {
    let partials = [partial(1.0, 1.0), partial(2.0, 0.5), partial(5.5, 0.25)];
    let whole = render(&partials, &controls(480.0, 1.0));
    for size in [1, 7, 64, 1000] {
        let mut bank = bank(&partials);
        bank.retarget(&controls(480.0, 1.0));
        let mut out = vec![0.0; WINDOW];
        for chunk in out.chunks_mut(size) {
            bank.process(chunk);
        }
        assert_eq!(out, whole, "blocks of {size}");
    }
}

/// A retarget to another frequency moves the step and not the phase: the sine at 480 Hz for 100
/// frames and then at 960 Hz is continuous at the change (the phase after 100 frames at 480 Hz is
/// `100 * 480 / 48000` cycles, and the next sample at 960 Hz is that phase's sine).
#[test]
fn a_retarget_continues_from_the_phase_it_had() {
    let mut bank = bank(&[partial(1.0, 1.0)]);
    bank.retarget(&controls(480.0, 1.0));
    let mut first = [0.0; 100];
    bank.process(&mut first);
    bank.retarget(&controls(960.0, 1.0));
    let mut second = [0.0; 50];
    bank.process(&mut second);
    let phase = 100.0 * 480.0 / 48_000.0;
    for (n, &y) in second.iter().enumerate() {
        let want = (core::f64::consts::TAU * (phase + n as f64 * 960.0 / 48_000.0)).sin();
        assert!(
            (y - want).abs() <= ROUND_OFF,
            "frame {n}: {y} against {want}"
        );
    }
}

/// `restart` returns every phase to 0: the block after it is the first block again.
#[test]
fn restart_returns_the_phases_to_zero() {
    let partials = [partial(1.0, 1.0), partial(3.0, 0.5)];
    let mut bank = bank(&partials);
    bank.retarget(&controls(480.0, 1.0));
    let mut first = vec![0.0; 300];
    bank.process(&mut first);
    bank.process(&mut [0.0; 17]);
    bank.restart();
    let mut again = vec![0.0; 300];
    bank.process(&mut again);
    assert_eq!(first, again);
}

/// A clone is a bank of its own at the same place: it renders what the original does, and the
/// two do not share phases.
#[test]
fn a_clone_continues_independently_of_the_original() {
    let mut a = bank(&[partial(1.0, 1.0), partial(2.0, 0.5)]);
    a.retarget(&controls(440.0, 1.0));
    a.process(&mut [0.0; 123]);
    let mut b = a.clone();
    let (mut ya, mut yb) = ([0.0; 64], [0.0; 64]);
    a.process(&mut ya);
    b.process(&mut yb);
    assert_eq!(ya, yb);
    // Moving the clone does not move the original.
    b.process(&mut [0.0; 40]);
    let mut next = [0.0; 64];
    a.process(&mut next);
    let mut c = bank(&[partial(1.0, 1.0), partial(2.0, 0.5)]);
    c.retarget(&controls(440.0, 1.0));
    c.process(&mut [0.0; 123 + 64]);
    let mut want = [0.0; 64];
    c.process(&mut want);
    assert_eq!(next, want);
}

/// A partial pushed past the Nyquist by a retarget leaves no tone at the Nyquist: the step it
/// would run at is cut off, which at a phase of a quarter cycle (100 frames at 15 kHz is 31.25
/// periods) would be a full-amplitude alternating tone.
#[test]
fn a_partial_pushed_past_the_nyquist_mid_stream_leaves_no_nyquist_tone() {
    let mut bank = bank(&[partial(1.0, 0.5), partial(3.0, 1.0)]);
    bank.retarget(&controls(5_000.0, 1.0));
    bank.process(&mut [0.0; 100]);
    bank.retarget(&controls(9_000.0, 1.0));
    let mut out = vec![0.0; WINDOW];
    bank.process(&mut out);
    let nyquist: f64 = out
        .iter()
        .enumerate()
        .map(|(n, y)| if n % 2 == 0 { *y } else { -*y })
        .sum::<f64>()
        / WINDOW as f64;
    assert!(nyquist.abs() <= ROUND_OFF, "{nyquist}");
}

#[test]
fn a_bank_has_between_one_and_256_partials() {
    let one = partial(1.0, 1.0);
    assert!(Partials::try_from(&[][..]).is_err());
    assert_eq!(
        Partials::try_from(&[one; 256][..]).unwrap().count().get(),
        256
    );
    assert_eq!(
        Partials::try_from(&[one; 257][..]),
        Err(tutti_units::OutOfRange(257))
    );
    check_range_contract(&RangeContract {
        new: PartialCount::new,
        get: PartialCount::get,
        valid: &[1, 2, 255, 256],
        invalid: &[0, 257, u16::MAX],
    });
}

const SERIES: [HarmonicSeries; 3] = [
    HarmonicSeries::Sawtooth,
    HarmonicSeries::Square,
    HarmonicSeries::Triangle,
];

/// The waveforms of peak 1 over one period `x` in `0..2 pi`, written as the functions they are and
/// not as their series.
fn waveform(series: HarmonicSeries, x: f64) -> f64 {
    use core::f64::consts::PI;
    match series {
        HarmonicSeries::Sawtooth => (PI - x) / PI,
        HarmonicSeries::Square => {
            if x < PI {
                1.0
            } else {
                -1.0
            }
        }
        HarmonicSeries::Triangle => {
            if x < PI / 2.0 {
                2.0 * x / PI
            } else if x < 3.0 * PI / 2.0 {
                2.0 - 2.0 * x / PI
            } else {
                2.0 * x / PI - 4.0
            }
        }
    }
}

/// The Fourier sine coefficient `b_n = (1/pi) integral_0^{2 pi} f(x) sin(n x) dx`, by the midpoint
/// rule over `2^20` cells (each jump of `f` lies on a cell boundary, so the error is `O(h^2)`).
fn sine_coefficient(series: HarmonicSeries, n: usize) -> f64 {
    const CELLS: usize = 1 << 20;
    let h = core::f64::consts::TAU / CELLS as f64;
    let sum: f64 = (0..CELLS)
        .map(|i| {
            let x = (i as f64 + 0.5) * h;
            waveform(series, x) * (n as f64 * x).sin()
        })
        .sum();
    sum * h / core::f64::consts::PI
}

/// **The partials of a series are its Fourier coefficients.** The bank plays the first twelve
/// partials at 10 Hz, so a window of 4800 frames is one period; the lock-in of each harmonic `n`
/// reads `(0, -b_n)` for the sine coefficient `b_n` of the waveform, integrated here from the
/// waveform's own definition. A wrong amplitude, a wrong harmonic number or a lost sign (the
/// triangle's alternation) fails a harmonic.
#[test]
fn the_partials_are_the_fourier_coefficients_of_the_waveform() {
    for series in SERIES {
        let count = PartialCount::new(12).unwrap();
        let out = render(
            Partials::harmonics(series, count).as_slice(),
            &controls(10.0, 1.0),
        );
        for n in 1..=12 {
            let (re, im) = lock_in(&out, Hz::new(10.0 * n as f64), RATE);
            let b = sine_coefficient(series, n);
            assert!(
                (-im - b).abs() <= 1e-9,
                "{series:?} n={n}: {} against {b}",
                -im
            );
            assert!(re.abs() <= ROUND_OFF, "{series:?} n={n}: cosine part {re}");
        }
    }
}

/// The harmonics of each series are the numbers the series has: all of them for the saw, the odd
/// ones for the square and the triangle.
#[test]
fn a_series_holds_its_own_harmonic_numbers() {
    let count = PartialCount::new(5).unwrap();
    let ratios = |series| -> Vec<f64> {
        Partials::harmonics(series, count)
            .as_slice()
            .iter()
            .map(|p| p.ratio.get())
            .collect()
    };
    assert_eq!(ratios(HarmonicSeries::Sawtooth), [1.0, 2.0, 3.0, 4.0, 5.0]);
    assert_eq!(ratios(HarmonicSeries::Square), [1.0, 3.0, 5.0, 7.0, 9.0]);
    assert_eq!(ratios(HarmonicSeries::Triangle), [1.0, 3.0, 5.0, 7.0, 9.0]);
}

/// **A series is band-limited at the rate.** A square at 1 kHz at 48 kHz has its odd harmonics up
/// to 23 kHz and the 25 kHz one is not played: if it were it would fold onto 23 kHz and add to that
/// line, which is exactly `4 / (pi 23)` here. The saw at 1 kHz stops at 23 kHz and not at 24 kHz,
/// which is the Nyquist.
#[test]
fn a_series_stays_below_the_nyquist() {
    use core::f64::consts::PI;
    let all = PartialCount::new(256).unwrap();
    let square = render(
        Partials::harmonics(HarmonicSeries::Square, all).as_slice(),
        &controls(1_000.0, 1.0),
    );
    let (_, at_23k) = lock_in(&square, Hz::new(23_000.0), RATE);
    assert!((-at_23k - 4.0 / (PI * 23.0)).abs() <= ROUND_OFF, "{at_23k}");
    let saw = render(
        Partials::harmonics(HarmonicSeries::Sawtooth, all).as_slice(),
        &controls(1_000.0, 1.0),
    );
    // A partial at the Nyquist of a sine at phase 0 is silent, so the line is read in the
    // alternating sum: it is 0 as the 24 kHz partial is not played, and a played one would add
    // `sin(pi n) = 0` too, so the 23 kHz line is the check.
    let (_, at_23k) = lock_in(&saw, Hz::new(23_000.0), RATE);
    assert!((-at_23k - 2.0 / (PI * 23.0)).abs() <= ROUND_OFF, "{at_23k}");
    let fft = RealFftPlanner::<f64>::new().plan_fft_forward(WINDOW);
    let mut input = square.clone();
    let mut bins = fft.make_output_vec();
    fft.process(&mut input, &mut bins).unwrap();
    // Every bin that is not an odd multiple of 1 kHz below the Nyquist is empty.
    for (k, bin) in bins.iter().enumerate() {
        let hz = k * 10;
        let odd_harmonic = hz % 2_000 == 1_000 && hz < 24_000;
        if !odd_harmonic {
            assert!(2.0 * bin.norm() / WINDOW as f64 <= ROUND_OFF, "{hz} Hz");
        }
    }
}

/// `count_below_nyquist` counts the harmonics strictly below the Nyquist: 23 of the saw's at 1 kHz
/// (24 kHz is the Nyquist), 12 of the square's odd ones (1 to 23), the cap of 256 at 1 Hz, and
/// nothing for a fundamental at or above the Nyquist or one that is not a frequency.
#[test]
fn the_count_below_the_nyquist_is_the_harmonics_strictly_below() {
    let count = |series: HarmonicSeries, hz: f64| {
        series
            .count_below_nyquist(Hz::new(hz), RATE)
            .map(PartialCount::get)
    };
    assert_eq!(count(HarmonicSeries::Sawtooth, 1_000.0), Some(23));
    assert_eq!(count(HarmonicSeries::Square, 1_000.0), Some(12));
    assert_eq!(count(HarmonicSeries::Triangle, 1_000.0), Some(12));
    assert_eq!(count(HarmonicSeries::Sawtooth, 1.0), Some(256));
    assert_eq!(count(HarmonicSeries::Sawtooth, 24_000.0), None);
    for hz in [0.0, -5.0, f64::NAN, f64::INFINITY] {
        assert_eq!(count(HarmonicSeries::Sawtooth, hz), None, "{hz}");
    }
}

/// **The sum converges to the waveform's mean square** (Parseval: `sum b_n^2 / 2`). A window of one
/// period at 10 Hz has the mean square of the output equal to the sum exactly, and for `N`
/// partials it falls short of the waveform's by the tail `sum_{n > N} b_n^2 / 2`, which for the
/// saw is below `2 / (pi^2 N)`: 1/3 for the saw and the triangle, 1 for the square.
#[test]
fn the_mean_square_converges_to_the_waveforms() {
    use core::f64::consts::PI;
    let mean_square = |series, n: u16| {
        let out = render(
            Partials::harmonics(series, PartialCount::new(n).unwrap()).as_slice(),
            &controls(10.0, 1.0),
        );
        out.iter().map(|y| y * y).sum::<f64>() / WINDOW as f64
    };
    for (series, limit) in [
        (HarmonicSeries::Sawtooth, 1.0 / 3.0),
        (HarmonicSeries::Square, 1.0),
        (HarmonicSeries::Triangle, 1.0 / 3.0),
    ] {
        let mut last = 0.0;
        for n in [1, 4, 16, 64, 128] {
            let mean = mean_square(series, n);
            assert!(mean > last && mean < limit, "{series:?} N={n}: {mean}");
            last = mean;
        }
    }
    // The tail bound of the saw: the sum of `2 / (pi^2 n^2)` over `n > N` is below `2 / (pi^2 N)`.
    let n = 128;
    let gap = 1.0 / 3.0 - mean_square(HarmonicSeries::Sawtooth, n);
    assert!(gap <= 2.0 / (PI * PI * f64::from(n)), "{gap}");
    // The triangle's tail past `n = 31` (16 partials) is `sum 32 / (pi^4 n^4)` over the odd `n >= 33`,
    // below `32 / (pi^4 6 31^3)`, 1.9e-6.
    let gap = 1.0 / 3.0 - mean_square(HarmonicSeries::Triangle, 16);
    assert!(gap <= 32.0 / (PI.powi(4) * 6.0 * 31.0_f64.powi(3)), "{gap}");
}

/// A partial that starts at a quarter cycle is a cosine, and `restart` returns it there.
#[test]
fn a_partial_starts_at_its_phase_and_restart_returns_it_there() {
    let quarter = Phase::new(0.25).unwrap();
    let partials = [partial(1.0, 0.5).starting_at(quarter), partial(2.0, 0.25)];
    let out = render(&partials, &controls(480.0, 1.0));
    let (re, im) = lock_in(&out, Hz::new(480.0), RATE);
    assert!(
        (re - 0.5).abs() <= ROUND_OFF && im.abs() <= ROUND_OFF,
        "{re} {im}"
    );
    let mut bank = bank(&partials);
    bank.retarget(&controls(480.0, 1.0));
    let mut first = vec![0.0; 100];
    bank.process(&mut first);
    bank.process(&mut [0.0; 13]);
    bank.restart();
    let mut again = vec![0.0; 100];
    bank.process(&mut again);
    assert_eq!(first, again);
}

fn smoothed(partials: &[Partial], steps: usize) -> AdditiveBank<f64> {
    AdditiveBank::new(
        Partials::try_from(partials).unwrap(),
        RATE,
        Samples::new(steps),
    )
}

/// A cosine partial at 0 Hz is the constant 1, so the bank's output is its level ramp itself.
fn dc_partial(amplitude: f64) -> Partial {
    partial(1.0, amplitude).starting_at(Phase::new(0.25).unwrap())
}

/// **A level step reaches its target on the ramp's last frame, with no jump.** The level goes from 1
/// to 0.5 over 100 frames: the output is `1 - 0.5 (i + 1) / 100`, so the first frame is 0.995 and
/// not 0.5, frame 99 is 0.5 and every frame after it is.
#[test]
fn a_level_step_is_a_line_that_lands_on_its_last_frame() {
    let mut bank = smoothed(&[dc_partial(1.0)], 100);
    bank.retarget(&controls(0.0, 1.0));
    bank.retarget(&controls(0.0, 0.5));
    let mut out = vec![0.0; 300];
    bank.process(&mut out);
    for (i, &y) in out.iter().enumerate() {
        let want = 1.0 - 0.5 * ((i + 1).min(100) as f64 / 100.0);
        assert!(
            (y - want).abs() <= ROUND_OFF,
            "frame {i}: {y} against {want}"
        );
    }
    assert!((out[0] - 0.995).abs() <= ROUND_OFF);
    assert!(out[98] > 0.5 + 1e-3 && (out[99] - 0.5).abs() <= ROUND_OFF);
}

/// A retarget while the level moves continues from where it is: 1 to 0 over 100 frames, then at
/// frame 40 back to 1, goes on from 0.6 in a step of 1/100 of the way to the new target.
#[test]
fn a_retarget_in_flight_continues_from_the_level_it_has() {
    let mut bank = smoothed(&[dc_partial(1.0)], 100);
    bank.retarget(&controls(0.0, 0.0));
    let mut first = vec![0.0; 40];
    bank.process(&mut first);
    assert!((first[39] - 0.6).abs() <= ROUND_OFF);
    bank.retarget(&controls(0.0, 1.0));
    let mut second = vec![0.0; 120];
    bank.process(&mut second);
    for (i, &y) in second.iter().enumerate() {
        let want = 0.6 + 0.4 * ((i + 1).min(100) as f64 / 100.0);
        assert!((y - want).abs() <= ROUND_OFF, "frame {i}");
    }
}

/// The level's ramp does not depend on the cut: a moving level over blocks of 1, 7 and 64 is one
/// stream, bit for bit.
#[test]
fn a_moving_level_renders_the_same_samples_in_any_cut() {
    let partials = [partial(1.0, 1.0), partial(2.5, 0.5)];
    let render = |size: usize| {
        let mut bank = smoothed(&partials, 300);
        bank.retarget(&controls(480.0, 1.0));
        bank.retarget(&controls(480.0, 0.2));
        let mut out = vec![0.0; 1_000];
        for chunk in out.chunks_mut(size) {
            bank.process(chunk);
        }
        out
    };
    let whole = render(1_000);
    for size in [1, 7, 64] {
        assert_eq!(render(size), whole, "blocks of {size}");
    }
}

/// `jump_to_target` lands the level at once: the bank renders what a bank with no steps does.
#[test]
fn jump_to_target_skips_the_level_transition() {
    let partials = [partial(1.0, 1.0), partial(2.5, 0.5)];
    let mut jumped = smoothed(&partials, 300);
    jumped.retarget(&controls(480.0, 0.25));
    jumped.jump_to_target();
    let mut a = vec![0.0; 200];
    jumped.process(&mut a);
    assert_eq!(a, render(&partials, &controls(480.0, 0.25))[..200]);
}
