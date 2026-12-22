use super::*;
use crate::testing::ring_frames;
use crate::testing::{cents, peak};
use core::f64::consts::TAU;
use num_complex::Complex64;
use tutti_dsp_fixtures::{
    assert_tail_covers, assert_tail_covers_probed_worst_input, dtft, dtft_magnitude, impulse, noise,
};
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

/// The mouth pressure the worst-input tests blow with: small, so that the reed of [`admitting`] is
/// the same at every frame of the blow and the blown bore is linear.
const SOFT: f64 = 1e-3;

/// A reed that reflects 0.9 of a quiet wave and lets a tenth of the pressure in.
fn admitting() -> ReedTable {
    ReedTable::new(ReedClosure::new(1.0).unwrap(), ReedSlope::new(0.1).unwrap())
}

/// The reed that loses nothing, the worst for a ring-out: it reflects the whole of every wave.
fn shut() -> ReedTable {
    ReedTable::new(
        ReedClosure::new(-0.99).unwrap(),
        ReedSlope::new(0.0).unwrap(),
    )
}

/// A clarinet at `f0` with the reflection pole `pole`, blown by `x` (scaled by [`SOFT`]) through the
/// [`admitting`] reed for its first `blown` frames and then left with the [`shut`] reed and no
/// pressure. The output, over [`SOFT`].
fn blow_and_shut<F: Real>(f0: f64, pole: f64, x: &[F], blown: usize) -> Vec<F> {
    let mut controls = ClarinetControls {
        frequency: Hz::new(f0),
        reed: admitting(),
        reflection: ReflectionPole::new(pole).unwrap(),
    };
    let mut c = Clarinet::<F>::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
    c.retarget(&controls);
    let soft = F::from_design(SOFT);
    let blown = blown.min(x.len());
    let mut y: Vec<F> = x[..blown]
        .iter()
        .map(|&p| c.tick(p * soft) / soft)
        .collect();
    controls.reed = shut();
    c.retarget(&controls);
    y.extend(x[blown..].iter().map(|_| c.tick(F::ZERO) / soft));
    y
}

fn finite_tail<F: Real>(f0: f64, pole: f64, floor: Db) -> usize {
    let mut c = Clarinet::<F>::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
    c.retarget(&ClarinetControls {
        frequency: Hz::new(f0),
        reflection: ReflectionPole::new(pole).unwrap(),
        ..ClarinetControls::DEFAULT
    });
    c.tail(floor).samples().expect("a finite tail").get()
}

/// The pressure signed frame by frame as the output past the tail answers it, probed through a shut
/// bore after a blow of 400 frames: the worst input of the linear case. The tail covers it, at a dark
/// pole and at the pole of the page.
fn the_tail_covers_the_probed_worst_blow<F: Real>() {
    for (f0, pole) in [(2_000.0, -0.99), (2_000.0, -0.642), (7_000.0, -0.642)] {
        for floor in [Db::new(-60.0), Db::new(-120.0)] {
            let tail = finite_tail::<F>(f0, pole, floor);
            let blown = 200;
            let checked = assert_tail_covers_probed_worst_input::<F>(
                &format!("{f0} Hz, pole {pole}, {floor:?}"),
                tail,
                floor,
                blown,
                |x| vec![blow_and_shut(f0, pole, x, blown)],
            );
            assert_eq!(checked, 1);
        }
    }
}

#[test]
fn the_tail_covers_the_probed_worst_blow_in_f64() {
    the_tail_covers_the_probed_worst_blow::<f64>();
}

#[test]
fn the_tail_covers_the_probed_worst_blow_in_f32() {
    the_tail_covers_the_probed_worst_blow::<f32>();
}

/// A square wave of pressure at the pitch, the bore's own resonance, builds it up as far as a blow
/// can, over many times its ring; then the reed shuts. The tail covers what follows, at the poles
/// that lose least, and is within 25 times the frames the ring in fact takes.
fn the_tail_covers_the_resonant_blow<F: Real>(cases: &[(f64, f64)]) {
    for &(f0, pole) in cases {
        for floor in [Db::new(-60.0), Db::new(-120.0)] {
            let what = format!("{f0} Hz, pole {pole}, {floor:?}");
            let tail = finite_tail::<F>(f0, pole, floor);
            let blown = 48_000;
            let half = 48_000.0 / f0 / 2.0;
            let mut x = vec![F::ZERO; blown + tail + 4_000];
            for (i, p) in x[..blown].iter_mut().enumerate() {
                // The last frames are in step with the pitch.
                let back = (blown - 1 - i) as f64;
                *p = if ((back / half) as usize).is_multiple_of(2) {
                    F::ONE
                } else {
                    -F::ONE
                };
            }
            let y = blow_and_shut(f0, pole, &x, blown);
            assert_tail_covers(&what, &x[..blown], tail, floor, &[&y]);
            let level = floor.to_amplitude().get();
            let last = y[blown..]
                .iter()
                .rposition(|&v| Into::<f64>::into(v).abs() > level)
                .expect("it rings");
            assert!(tail <= 25 * last, "{what}: tail {tail}, the ring {last}");
        }
    }
}

#[test]
fn the_tail_covers_the_resonant_blow_in_f64() {
    the_tail_covers_the_resonant_blow::<f64>(&[(1_000.0, -0.1), (220.0, -0.642), (3_000.0, -0.3)]);
}

#[test]
fn the_tail_covers_the_resonant_blow_in_f32() {
    the_tail_covers_the_resonant_blow::<f32>(&[(1_000.0, -0.1), (220.0, -0.642), (3_000.0, -0.3)]);
}

/// A blown clarinet has no tail, from the first frame of pressure to the first of none; a reset
/// takes the blow off it; a bore that loses nothing never ends; a deeper floor and a longer bore
/// take longer.
#[test]
fn the_tail_is_unknown_exactly_while_it_is_blown() {
    let floor = Db::new(-60.0);
    let mut c = clarinet(220.0, -0.642, 48_000.0);
    let quiet = c.tail(floor);
    assert!(matches!(quiet, Tail::Finite(_)));
    c.tick(1e-9);
    assert_eq!(c.tail(floor), Tail::Unknown);
    c.tick(0.0);
    assert_eq!(c.tail(floor), quiet);
    c.tick(-0.5);
    assert_eq!(c.tail(floor), Tail::Unknown);
    c.reset();
    assert_eq!(c.tail(floor), quiet);
    assert!(c.tail(Db::new(-120.0)).samples() > quiet.samples());
    assert!(clarinet(110.0, -0.642, 48_000.0).tail(floor).samples() > quiet.samples());
    assert_eq!(clarinet(220.0, 0.0, 48_000.0).tail(floor), Tail::Unbounded);
}

/// A blown bore is not at rest. After the blow it comes to rest under flush-to-zero within the tail
/// to the level its line writes as 0 (-380 dB of a pressure of 1) and the frames of the line, and at
/// rest it gives exactly 0.
#[test]
fn a_clarinet_comes_to_rest_within_its_tail() {
    flush_denormals::with_no_denormals(|| {
        // The dark pole in a short line: the filter's state outlasts the line's silence.
        let short = LowestPitch::new(Hz::new(1_000.0)).unwrap();
        for (lowest, pole, reed) in [
            (LowestPitch::DEFAULT, -0.642, ReedTable::DEFAULT),
            (LowestPitch::DEFAULT, -0.642, shut()),
            (short, -0.99, shut()),
        ] {
            let reflection = ReflectionPole::new(pole).unwrap();
            let mut c = Clarinet::<f32>::new(lowest, SampleRate::HZ_48000);
            c.retarget(&ClarinetControls {
                frequency: Hz::new(1_000.0),
                reed: admitting(),
                reflection,
            });
            assert!(c.is_at_rest(), "a new clarinet");
            c.tick(0.9);
            assert!(!c.is_at_rest(), "a wave on its way down the bore");
            c.process(&mut [0.9; 2_000]);
            assert!(!c.is_at_rest());
            c.retarget(&ClarinetControls {
                frequency: Hz::new(1_000.0),
                reed,
                reflection,
            });
            c.tick(0.0);
            let limit = c.tail(Db::new(-380.0)).samples().unwrap().get() + 100;
            let at_rest = (0..limit).find(|_| {
                c.tick(0.0);
                c.is_at_rest()
            });
            assert!(at_rest.is_some(), "not at rest in {limit} frames");
            let mut y = vec![0.0f32; 4_800];
            c.process(&mut y);
            assert!(y.iter().all(|&v| v == 0.0));
        }
    });
}

/// A clarinet that skipped a silence at rest renders the next blow to the bit as one that ran it,
/// and both have the same tail.
#[test]
fn a_clarinet_that_skipped_its_rest_renders_the_bits_of_one_that_ran_it() {
    flush_denormals::with_no_denormals(|| {
        let mut from = Clarinet::<f32>::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
        from.retarget(&ClarinetControls::DEFAULT);
        from.process(&mut [0.9; 2_000]);
        from.process(&mut vec![0.0; 200_000]);
        assert!(from.is_at_rest());
        // Blown again at no sound yet: the blow is on it, and only silence takes it off.
        from.blowing = true;
        let floor = Db::new(-60.0);
        for n in [0, 1, 1_000, 100_003] {
            let (mut ran, mut skipped) = (from.clone(), from.clone());
            ran.process(&mut vec![0.0; n]);
            skipped.advance(Samples::new(n));
            assert_eq!(skipped.tail(floor), ran.tail(floor), "{n}");
            assert_eq!(skipped.is_at_rest(), ran.is_at_rest(), "{n}");
            let (mut a, mut b) = (vec![0.7; 3_000], vec![0.7; 3_000]);
            ran.process(&mut a);
            skipped.process(&mut b);
            assert!(
                a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()),
                "{n}"
            );
        }
    });
}
