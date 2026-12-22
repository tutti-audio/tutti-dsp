use super::*;
use crate::testing::ring_frames;
use crate::testing::{cents, peak};
use core::f64::consts::TAU;
use num_complex::Complex64;
use tutti_dsp_fixtures::{dtft, dtft_magnitude, impulse, noise};
use tutti_test_support::range_contract::{RangeContract, check_range_contract};

fn clarinet(frequency: f64, pole: f64, rate: f64) -> Clarinet<f64> {
    let mut c = Clarinet::new(LowestPitch::DEFAULT, SampleRate::new(rate).unwrap());
    c.retarget(&ClarinetControls {
        frequency: Hz::new(frequency),
        reflection: ReflectionPole::new(pole).unwrap(),
        ..ClarinetControls::DEFAULT
    });
    c
}

/// The impulse response of the bore with its reed replaced by a closed end that takes a source:
/// `Pb- = Pb+ + s`.
fn closed_end_response(c: &mut Clarinet<f64>, len: usize) -> Vec<f64> {
    let source = impulse::<f64>(len);
    source
        .iter()
        .map(|&s| {
            let (_, back) = c.arrive();
            let sent = back + s;
            c.line.push(sent);
            sent
        })
        .collect()
}

/// `H(z) = 1 / (1 + Hr A z^-W)` for the source of a closed end: `Hr` the reflection filter's low
/// pass and `A` the tuning all-pass.
fn closed_end_transfer(c: &Clarinet<f64>, pole: f64, w: f64) -> Complex64 {
    let zi = Complex64::new(w.cos(), -w.sin());
    let g = c.tuning().coefficient().get();
    let allpass = (zi - g) / (1.0 - zi * g);
    let low = Complex64::new(1.0 + pole, 0.0) / (1.0 + zi * pole);
    1.0 / (1.0 + low * allpass * zi.powi(c.tuning().whole().get() as i32))
}

/// The steady blow of `pressure` at `frequency`: the last 16 384 frames of a second of it.
fn steady(frequency: f64, pressure: f64) -> Vec<f64> {
    let mut c = Clarinet::<f64>::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
    c.retarget(&ClarinetControls {
        frequency: Hz::new(frequency),
        ..ClarinetControls::DEFAULT
    });
    let mut x = vec![pressure; 48_000];
    c.process(&mut x);
    x[24_000..40_384].to_vec()
}

/// The three range-checked values keep the range-checked shape.
#[test]
fn the_reed_and_reflection_values_keep_the_range_checked_shape() {
    check_range_contract(&RangeContract {
        new: ReedClosure::new,
        get: ReedClosure::get,
        valid: &[-0.99, -0.5, 0.0, 0.5, 1.0],
        invalid: &[
            -1.0,
            -0.991,
            1.001,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ],
    });
    check_range_contract(&RangeContract {
        new: ReedSlope::new,
        get: ReedSlope::get,
        valid: &[0.0, 0.5, 1.0, 1000.0],
        invalid: &[-0.001, 1000.001, f64::NAN, f64::INFINITY, f64::NEG_INFINITY],
    });
    check_range_contract(&RangeContract {
        new: ReflectionPole::new,
        get: ReflectionPole::get,
        valid: &[-0.99, -0.642, -0.1, 0.0],
        invalid: &[
            -0.991,
            -1.0,
            0.001,
            1.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ],
    });
}

/// The reed table is PASP's piecewise-linear table (Computational Methods, Fig. 9.42):
/// `1 - m (hc - h)` below the corner `hc`, 1 from it up, here at `hc = 1/2`, `m = 2/3`. The
/// values are the equation's, worked by hand: `rho(0) = 1 - 1/3`, `rho(-1/2) = 1 - 2/3`,
/// `rho(-1) = 1 - 1`, and a table that would go negative is 0.
#[test]
fn the_reed_table_is_the_piecewise_linear_table_of_the_page() {
    let table = ReedTable::new(
        ReedClosure::new(0.5).unwrap(),
        ReedSlope::new(2.0 / 3.0).unwrap(),
    );
    for (h, want) in [
        (1.0, 1.0),
        (0.75, 1.0),
        (0.5, 1.0),
        (0.0, 2.0 / 3.0),
        (-0.5, 1.0 / 3.0),
        (-1.0, 0.0),
        (-2.0, 0.0),
        (10.0, 1.0),
    ] {
        assert!((table.reflection(h) - want).abs() < 1e-15, "h {h}");
        assert!(
            (table.reflection(h as f32) - want as f32).abs() < 1e-6,
            "h {h} in f32"
        );
    }
}

/// The page draws the table with `m = 1 / (hc + 1)`, which reaches 0 at `h = -1` whatever `hc` is:
/// `from_closure` takes that slope, and the table stays in `[0, 1]` over a sweep of `h`.
#[test]
fn the_table_of_the_figure_falls_to_zero_at_minus_one_and_stays_in_range() {
    for hc in [-0.9, -0.5, 0.0, 0.3, 0.5, 1.0] {
        let table = ReedTable::from_closure(ReedClosure::new(hc).unwrap());
        assert!(table.reflection(-1.0f64).abs() < 1e-12, "hc {hc}");
        assert_eq!(table.reflection(hc), 1.0);
        let mid = (hc - 1.0) / 2.0;
        // The line from (-1, 0) to (hc, 1): its midpoint is one half.
        assert!((table.reflection(mid) - 0.5).abs() < 1e-12, "hc {hc}");
        for i in -300..=300 {
            let r = table.reflection(f64::from(i) / 100.0);
            assert!(
                (0.0..=1.0).contains(&r),
                "hc {hc}, h {}: {r}",
                f64::from(i) / 100.0
            );
        }
    }
}

/// The reflection filter's phase delay and gain are the closed forms: the delay is the phase of
/// `(1 + a) / (1 + a e^-jw)` over `-w`, the gain its magnitude.
#[test]
fn the_reflection_filter_delay_and_gain_are_its_phase_and_magnitude() {
    for a in [-0.99, -0.642, -0.3, -0.01] {
        for w in [0.01, 0.1, 0.5, 1.0, 2.0, 3.0] {
            let h = Complex64::new(1.0 + a, 0.0) / (1.0 + a * Complex64::new(w.cos(), -w.sin()));
            assert!(
                (pole_phase_delay(a, w) - (-h.arg() / w)).abs() < 1e-12,
                "a {a}, w {w}"
            );
            assert!((pole_gain(a, w) - h.norm()).abs() < 1e-12, "a {a}, w {w}");
        }
    }
}

/// The loop is `D = P / 2` frames at the fundamental: the whole delay, the all-pass's delay and the
/// reflection filter's phase delay add up to half a period, which is the bore's length.
#[test]
fn the_bore_is_half_a_period_long_at_the_fundamental() {
    for (f0, rate, a) in [
        (220.0, 48_000.0, -0.642),
        (1_000.0, 48_000.0, -0.3),
        (3_333.0, 44_100.0, -0.9),
        (55.0, 96_000.0, -0.5),
    ] {
        let c = clarinet(f0, a, rate);
        let t = c.tuning();
        let w = TAU * f0 / rate;
        let total = t.whole().get() as f64 + t.allpass_delay().get() + pole_phase_delay(a, w);
        assert!((total - rate / f0 / 2.0).abs() < 1e-9, "{f0} Hz at {rate}");
        assert!((1.0..2.0).contains(&t.allpass_delay().get()));
    }
}

/// With the reed replaced by a closed end that takes a source, the bore's response is
/// `1 / (1 + Hr A z^-W)` at every frequency (the impulse response summed to where it has fallen
/// under 1e-14, its DTFT against the closed form): the structure is the one the rustdoc describes.
#[test]
fn the_closed_end_bore_has_the_transfer_function_of_its_loop() {
    for (f0, a) in [(1_000.0, -0.642), (2_000.0, -0.8), (3_000.0, -0.3)] {
        let rate = 48_000.0;
        let mut c = clarinet(f0, a, rate);
        let w0 = TAU * f0 / rate;
        let len = ring_frames(c.trip_gain(), TAU / w0 / 2.0);
        let h = closed_end_response(&mut c, len);
        for w in [0.0, 0.2, w0, 1.5 * w0, 2.0 * w0, 3.0 * w0, 1.7, 3.0] {
            let (re, im) = dtft(&h, w);
            let want = closed_end_transfer(&c, a, w);
            assert!(
                (Complex64::new(re, im) - want).norm() < 1e-9,
                "{f0} Hz, w {w}"
            );
        }
    }
}

/// A bore closed at the reed and open at the end resonates at the odd multiples of the pitch: at the
/// fundamental the loop's phase is exactly a half turn (the tuning), so the peak is `1 / (1 - g)`
/// for the filter's gain `g`, and at twice the pitch, where the loop is a whole turn, the response
/// is the trough `1 / (1 + g)`. The trough is read to 5%, the dispersion of the filter and the
/// all-pass moving the phase there a little.
#[test]
fn the_bore_peaks_at_the_odd_harmonics_and_troughs_at_the_even_ones() {
    for (f0, a) in [(1_000.0, -0.642), (2_000.0, -0.8), (3_000.0, -0.3)] {
        let rate = 48_000.0;
        let mut c = clarinet(f0, a, rate);
        let w0 = TAU * f0 / rate;
        let len = ring_frames(c.trip_gain(), TAU / w0 / 2.0);
        let h = closed_end_response(&mut c, len);
        let g0 = pole_gain(a, w0);
        let peak_at_f0 = dtft_magnitude(&h, w0);
        assert!((peak_at_f0 * (1.0 - g0) - 1.0).abs() < 1e-9, "{f0} Hz peak");
        let trough = dtft_magnitude(&h, 2.0 * w0);
        let want = 1.0 / (1.0 + pole_gain(a, 2.0 * w0));
        assert!(
            (trough / want - 1.0).abs() < 0.05,
            "{f0} Hz trough {trough} against {want}"
        );
        // The even-to-odd ratio of the response is the closed pipe's `(1 - g0) / (1 + g2)`.
        let ratio = trough / peak_at_f0;
        let closed_pipe = (1.0 - g0) / (1.0 + pole_gain(a, 2.0 * w0));
        assert!(
            (ratio / closed_pipe - 1.0).abs() < 0.05,
            "{f0} Hz: ratio {ratio}"
        );
    }
}

/// Blown at a steady pressure the clarinet sounds the pitch of the bore, to 5 cents (measured by
/// the Hann-windowed spectrum peak over 16 384 steady frames, at the worst 2.6 cents: the filter's
/// and all-pass's dispersion moves the nonlinear loop's frequency off the tuned one).
#[test]
fn a_blown_clarinet_sounds_the_pitch_of_its_bore() {
    for f0 in [55.0, 110.0, 220.0, 440.0, 880.0] {
        for pressure in [0.7, 0.9] {
            let tail = steady(f0, pressure);
            let w0 = TAU * f0 / 48_000.0;
            let rms = (tail.iter().map(|v| v * v).sum::<f64>() / tail.len() as f64).sqrt();
            assert!(rms > 0.005, "{f0} Hz at {pressure}: sounding ({rms})");
            let got = peak(&tail, 0.97 * w0, 1.03 * w0) / TAU * 48_000.0;
            assert!(
                cents(got, f0).abs() < 5.0,
                "{f0} Hz at {pressure}: {got} Hz"
            );
        }
    }
}

/// The pitch is the bore's length: a trip of `D = whole + all-pass + reflection delay` frames
/// sounds `fs / (2 D)`, read here from the tuning and the filter's delay and not from the pitch asked.
#[test]
fn the_pitch_is_the_sample_rate_over_twice_the_bore_length() {
    let rate = 48_000.0;
    let f0 = 330.0;
    let mut c = clarinet(f0, -0.642, rate);
    let t = c.tuning();
    let w = TAU * f0 / rate;
    let bore = t.whole().get() as f64 + t.allpass_delay().get() + pole_phase_delay(-0.642, w);
    let mut x = vec![0.8; 48_000];
    c.process(&mut x);
    let tail = &x[24_000..40_384];
    let w0 = TAU * rate / (2.0 * bore) / rate;
    let got = peak(tail, 0.97 * w0, 1.03 * w0) / TAU * rate;
    assert!(cents(got, rate / (2.0 * bore)).abs() < 5.0, "{got} Hz");
}

/// The spectrum is odd harmonics: the energy at the even multiples of the pitch (2 to 10) is under
/// 0.5% of the energy at the odd ones (1 to 9). The closed pipe's prediction is none (the loop
/// inverts, so its response is anti-periodic over a trip); the reed's table is not odd about the
/// operating point, so a little remains, at most 0.07% over these blows.
#[test]
fn the_spectrum_is_dominated_by_the_odd_harmonics() {
    for f0 in [110.0, 220.0, 440.0, 880.0] {
        for pressure in [0.7, 0.9] {
            let tail = steady(f0, pressure);
            let w0 = TAU * f0 / 48_000.0;
            let e = |k: usize| dtft_magnitude(&tail, w0 * k as f64).powi(2);
            let odd: f64 = (1..10).step_by(2).map(e).sum();
            let even: f64 = (2..11).step_by(2).map(e).sum();
            assert!(
                odd > 0.0 && even / odd < 0.005,
                "{f0} Hz at {pressure}: {}",
                even / odd
            );
        }
    }
}

/// Over seeded sweeps of the pitch, the reed (corner and slope), the pole, and a noisy mouth
/// pressure with an offset, the output stays finite and within twice the largest pressure.
#[test]
fn the_clarinet_stays_finite_and_bounded_over_seeded_sweeps() {
    let draws = noise(60 * 6, 77);
    for i in 0..60 {
        let u = |j: usize| draws[i * 6 + j] * 0.5 + 0.5;
        let mut c = Clarinet::<f64>::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
        c.retarget(&ClarinetControls {
            frequency: Hz::new(40.0 * 200.0f64.powf(u(0))),
            reed: ReedTable::new(
                ReedClosure::new(-0.99 + 1.99 * u(2)).unwrap(),
                ReedSlope::new(50.0 * u(3)).unwrap(),
            ),
            reflection: ReflectionPole::new(-0.99 * u(1)).unwrap(),
        });
        let mut x: Vec<f64> = noise(20_000, i as u64 + 1)
            .iter()
            .map(|v| 2.0 * (u(5) - 0.5) + 3.0 * u(4) * v)
            .collect();
        let big = x.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        c.process(&mut x);
        assert!(x.iter().all(|y| y.is_finite()), "sweep {i}");
        assert!(
            x.iter().all(|y| y.abs() <= 2.0 * big),
            "sweep {i}: bound {big}"
        );
    }
}

/// A block cut anywhere renders the same bits, whole against pieces of each length, in `f32` and
/// with the control retargeted between blocks as it is in a host.
#[test]
fn a_cut_stream_renders_the_same_bits() {
    let pressure: Vec<f32> = noise(5_000, 3)
        .iter()
        .map(|&v| 0.8 + 0.3 * v as f32)
        .collect();
    let fresh_clarinet = || {
        let mut c = Clarinet::<f32>::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
        c.retarget(&ClarinetControls::DEFAULT);
        c
    };
    let mut whole = pressure.clone();
    fresh_clarinet().process(&mut whole);
    assert!(whole.iter().any(|&y| y != 0.0));
    for cut in [1, 7, 64, 333, 4_999] {
        let mut c = fresh_clarinet();
        let mut pieces = pressure.clone();
        for chunk in pieces.chunks_mut(cut) {
            c.process(chunk);
        }
        assert!(
            pieces
                .iter()
                .zip(&whole)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "cut {cut}"
        );
    }
}

/// A NaN or an infinity in the pressure is passed on in the block that carries it, and the
/// clarinet is reset after it: the next block sounds as a fresh clarinet's does, bit for bit.
#[test]
fn a_non_finite_pressure_does_not_latch() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut c = clarinet(220.0, -0.642, 48_000.0);
        let mut first = vec![0.7; 400];
        first[9] = bad;
        c.process(&mut first);
        assert!(first.iter().any(|y| !y.is_finite()), "{bad}: passed on");
        assert!(c.is_finite(), "{bad}: reset after the block");
        let mut again = vec![0.7; 2_000];
        let mut fresh_blow = vec![0.7; 2_000];
        c.process(&mut again);
        clarinet(220.0, -0.642, 48_000.0).process(&mut fresh_blow);
        assert!(
            again
                .iter()
                .zip(&fresh_blow)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "{bad}: the next block is a fresh clarinet's"
        );
    }
}

/// With no mouth pressure the bore is silent: the reed's output at rest is zero.
#[test]
fn no_pressure_gives_silence() {
    let mut c = clarinet(220.0, -0.642, 48_000.0);
    let mut x = vec![0.0; 2_000];
    c.process(&mut x);
    assert!(x.iter().all(|&y| y == 0.0));
}
