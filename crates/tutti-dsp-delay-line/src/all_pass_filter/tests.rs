use super::*;
use core::f64::consts::{PI, TAU};
use tutti_dsp_fixtures::{
    assert_close, assert_tail_covers, assert_tail_covers_worst_input, dtft, dtft_magnitude,
    impulse, wide_signal,
};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_units::Db;
use tutti_units::Samples;

fn non_zero(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).unwrap()
}

fn coefficient(g: f64) -> AllPassCoefficient {
    AllPassCoefficient::new(g).unwrap()
}

/// The impulse response of `filter`, `len` frames long.
fn response(mut filter: AllPassFilter<f64>, len: usize) -> Vec<f64> {
    let mut h = impulse::<f64>(len);
    filter.process(&mut h);
    h
}

fn lattice(delay: usize, gain: f64, len: usize) -> Vec<f64> {
    response(
        AllPassFilter::new(AllPassForm::Lattice, non_zero(delay), coefficient(gain)),
        len,
    )
}

fn freeverb(delay: usize, gain: f64, len: usize) -> Vec<f64> {
    response(
        AllPassFilter::new(AllPassForm::Freeverb, non_zero(delay), coefficient(gain)),
        len,
    )
}

/// The lattice all-pass has `|H| = 1` at every frequency, for any coefficient inside `-1..1`.
#[test]
fn the_lattice_all_pass_has_unit_magnitude_at_every_frequency() {
    for (d, g) in [(7usize, 0.7), (3, -0.4), (11, 0.95)] {
        let h = lattice(d, g, 4_000 * d);
        for w in [0.0, 0.013, 0.4, TAU / 7.0, 1.0, 2.0, 3.0, PI] {
            let m = dtft_magnitude(&h, w);
            assert!((m - 1.0).abs() < 1e-9, "D {d}, g {g}, w = {w}: {m}");
        }
    }
}

/// The lattice impulse response is `-g` at frame 0 and `(1 - g^2) g^(k-1)` at `k D`, from
/// `H(z) = (z^-D - g) / (1 - g z^-D)`, and zero elsewhere.
#[test]
fn the_lattice_impulse_response_is_minus_g_then_one_minus_g_squared_times_powers() {
    let (d, g) = (6usize, 0.6);
    let h = lattice(d, g, 8 * d + 1);
    assert_eq!(h[0], -g);
    for k in 1..=8usize {
        let want = (1.0 - g * g) * g.powi(k as i32 - 1);
        assert!((h[k * d] - want).abs() < 1e-15, "frame {}", k * d);
    }
    assert!((0..h.len()).filter(|n| n % d != 0).all(|n| h[n] == 0.0));
}

/// At DC the group delay of the lattice is `D (1 + g) / (1 - g)` frames: the response's phase
/// slope `-d arg H / d w`, by a symmetric difference of the DTFT's phase about 0.
#[test]
fn the_lattice_group_delay_at_dc_is_d_times_one_plus_g_over_one_minus_g() {
    let (d, g) = (5usize, 0.5);
    let h = lattice(d, g, 200 * d);
    let phase = |w: f64| {
        let (re, im) = dtft(&h, w);
        im.atan2(re)
    };
    let eps = 1e-4;
    let delay = -(phase(eps) - phase(-eps)) / (2.0 * eps);
    let want = d as f64 * (1.0 + g) / (1.0 - g);
    // The central difference errs by `tau'' eps^2 / 6`, 3e-6 here.
    assert!((delay - want).abs() < 1e-5, "{delay} vs {want}");
}

/// Freeverb's all-pass is `H(z) = ((1 + g) z^-D - 1) / (1 - g z^-D)`: `-1` at frame 0 and
/// `g^(k-1)` at `k D`, with the magnitude `|(1 + g) e^{-jDw} - 1| / |1 - g e^{-jDw}|` that is 1
/// at DC for `g = 1/2` and `(2 + g) / (1 + g)` where `D w = pi`.
#[test]
fn freeverbs_all_pass_is_its_transfer_function() {
    let (d, g) = (8usize, 0.5);
    let h = freeverb(d, g, 80 * d + 1);
    assert_eq!(h[0], -1.0);
    for k in 1..=80usize {
        assert!(
            (h[k * d] - g.powi(k as i32 - 1)).abs() < 1e-15,
            "frame {}",
            k * d
        );
    }
    assert!((0..h.len()).filter(|n| n % d != 0).all(|n| h[n] == 0.0));
    assert!((dtft_magnitude(&h, 0.0) - 1.0).abs() < 1e-12);
    assert!((dtft_magnitude(&h, PI / d as f64) - (2.0 + g) / (1.0 + g)).abs() < 1e-12);
    for w in [0.3, 1.1, 2.9] {
        let a = d as f64 * w;
        let numerator = ((1.0 + g) * a.cos() - 1.0).hypot(-(1.0 + g) * a.sin());
        let den = (1.0 - g * a.cos()).hypot(g * a.sin());
        assert!(
            (dtft_magnitude(&h, w) - numerator / den).abs() < 1e-12,
            "w = {w}"
        );
    }
}

/// An `f64` Freeverb all-pass is its difference equation on the wide signal, `y[n] = b[n - D] -
/// x[n]`, `b[n] = x[n] + a b[n - D]`, with an `a` an `f32` cannot hold, to `2^-45`; and the lattice is
/// `y[n] = b[n - D] - a b[n]`.
#[test]
fn an_f64_all_pass_is_its_difference_equation() {
    let (d, len) = (5usize, 300usize);
    let a = 0.618_033_988_749_894_9_f64;
    let x = wide_signal(len);
    let (mut b, mut free, mut lat) = (vec![0.0f64; len], vec![0.0f64; len], vec![0.0f64; len]);
    for n in 0..len {
        let old = n.checked_sub(d).map_or(0.0, |k| b[k]);
        b[n] = x[n] + a * old;
        free[n] = old - x[n];
        lat[n] = old - a * b[n];
    }
    for (form, want) in [(AllPassForm::Freeverb, &free), (AllPassForm::Lattice, &lat)] {
        let mut ap = AllPassFilter::<f64>::new(form, non_zero(d), coefficient(a));
        let mut got = x.clone();
        ap.process(&mut got);
        assert_close(&got, want, 2.0f64.powi(-45));
    }
}

/// The read tap sees the loop signal `v[n] = x[n] + g v[n - D]` that the all-pass forms read their
/// output from: after frame `n`, `read(k)` is `v[n - k]` for `k` below `D`, and a fractional
/// position is the line between the two frames around it.
#[test]
fn the_read_tap_is_the_loop_signal_k_frames_back() {
    let (d, g) = (7usize, 0.6);
    let x = wide_signal(200);
    let mut v = vec![0.0f64; x.len()];
    for n in 0..x.len() {
        let old = if n >= d { v[n - d] } else { 0.0 };
        v[n] = x[n] + g * old;
    }
    for form in [AllPassForm::Lattice, AllPassForm::Freeverb] {
        let mut filter = AllPassFilter::<f64>::new(form, non_zero(d), coefficient(g));
        for (n, &x) in x.iter().enumerate() {
            filter.tick(x);
            for k in 0..d.min(n + 1) {
                let at = ReadPosition::from_samples(Samples::new(k));
                let got = filter.read(at, InterpolationMode::Nearest);
                // The lattice keeps `c v` and divides by `c` again: two roundings.
                let rounding = match form {
                    AllPassForm::Lattice => 4.0 * f64::EPSILON * v[n - k].abs(),
                    _ => 0.0,
                };
                assert!(
                    (got - v[n - k]).abs() <= rounding,
                    "frame {n}, tap {k}: {got} against {}",
                    v[n - k]
                );
            }
            if n >= d {
                let half = ReadPosition::from_samples(Samples::new(2)).saturating_add_frames(0.25);
                let want = 0.75 * v[n - 2] + 0.25 * v[n - 3];
                let got = filter.read(half, InterpolationMode::Linear);
                assert!(
                    (got - want).abs() < 1e-12,
                    "frame {n}: {got} against {want}"
                );
            }
        }
    }
}

/// The lattice all-pass of one frame at `g = 1/2` is `-1/2, 3/4, 3/8, 3/16`.
#[test]
fn a_one_frame_loop_has_its_closed_form() {
    let g = 0.5;
    let h = lattice(1, g, 4);
    for (n, (got, want)) in h.iter().zip([-0.5, 0.75, 0.375, 0.1875]).enumerate() {
        assert!((got - want).abs() < 1e-15, "h[{n}] = {got}, want {want}");
    }
}

/// The tail covers the ring-out to the floor for every input of peak 1, in both forms and at either
/// sign of the coefficient, up to 0.999 (the end of its range is a figure of 1e16 trips): an input of one sign adds the echoes past the
/// tail, which sum to `(1 + a) a^n` for the lattice's `(1 - g^2) a^(k - 1)` and to `a^n / (1 - a)` for
/// the Freeverb form's `a^(k - 1)`, `a = |g|`. The frame past the tail of the input signed as the
/// response reversed holds that sum, so it is under the floor. The figure is no more than 1.5 of the
/// least trips whose remainder is at the floor for a loop of 7 frames or more, so it is not absurd.
#[test]
fn the_tail_covers_the_ring_out_to_the_floor() {
    for form in [AllPassForm::Lattice, AllPassForm::Freeverb] {
        for (d, g) in [
            (1usize, 0.5),
            (7, -0.9),
            (100, 0.9),
            (100, -0.99),
            (3, 0.0),
            (50, 0.999),
            (20, -0.999),
        ] {
            let ap = AllPassFilter::<f64>::new(form, non_zero(d), coefficient(g));
            let Tail::Finite(tail) = ap.tail(TAIL_FLOOR) else {
                panic!("finite");
            };
            let tail = tail.get();
            let run = |x: &[f64]| {
                let mut ap = ap.clone();
                ap.reset();
                let mut y = x.to_vec();
                ap.process(&mut y);
                vec![y]
            };
            let what = format!("{form:?} D {d} g {g}");
            let h = run(&impulse::<f64>(2 * tail + 1)).remove(0);
            let peak = h.iter().fold(0.0f64, |p, y| p.max(y.abs()));
            assert_tail_covers(&what, &[peak], tail, TAIL_FLOOR, &[&h]);
            if g == 0.0 {
                // The first echo is the whole response: nothing is past the tail.
                assert_eq!(tail, d + 2);
                continue;
            }
            assert_tail_covers_worst_input(&what, &[&h], tail, TAIL_FLOOR, tail, run);
            if d >= 7 {
                let a = g.abs();
                let scale = match form {
                    AllPassForm::Lattice => 1.0 + a,
                    AllPassForm::Freeverb => 1.0 / (1.0 - a),
                };
                let n = (1e-3 / scale).ln() / a.ln();
                assert!(
                    tail as f64 <= 1.5 * n.ceil() * d as f64,
                    "{what}: {tail} vs {n} trips"
                );
            }
        }
    }
    let mut edge = AllPassFilter::<f64>::new(AllPassForm::Lattice, non_zero(3), coefficient(0.5));
    edge.retarget(AllPassCoefficient::MAX);
    assert!(matches!(edge.tail(TAIL_FLOOR), Tail::Finite(_)));
}

/// Each depth of floor has its own figure, the one `n` that brings the remainder under it: at the
/// worst coefficients, either sign, on the shortest loop and a longer one, the frames past it hold
/// less than that floor for every input of peak 1. A deeper floor is a longer figure.
#[test]
fn the_tail_covers_the_ring_out_at_every_floor() {
    for form in [AllPassForm::Lattice, AllPassForm::Freeverb] {
        for (d, g) in [(1usize, 0.99), (1, -0.99), (13, 0.99), (13, -0.7)] {
            let ap = AllPassFilter::<f64>::new(form, non_zero(d), coefficient(g));
            let mut last = 0;
            for floor in [0.0, -20.0, -60.0, -120.0].map(Db::new) {
                let Tail::Finite(tail) = ap.tail(floor) else {
                    panic!("finite");
                };
                let tail = tail.get();
                assert!(tail > last, "{form:?} D {d} g {g}: {floor:?} {tail}");
                last = tail;
                let run = |x: &[f64]| {
                    let mut ap = ap.clone();
                    let mut y = x.to_vec();
                    ap.process(&mut y);
                    vec![y]
                };
                let what = format!("{form:?} D {d} g {g} {floor:?}");
                let h = run(&impulse::<f64>(2 * tail + 1)).remove(0);
                assert_tail_covers_worst_input(&what, &[&h], tail, floor, tail, run);
            }
        }
    }
}

/// Retargeting the coefficient moves the response.
#[test]
fn retargeting_the_coefficient_moves_the_response() {
    let ap = AllPassFilter::<f64>::new(AllPassForm::Lattice, non_zero(3), coefficient(0.5));
    let mut moved = ap.clone();
    moved.retarget(coefficient(0.9));
    assert_ne!(response(moved, 20), response(ap, 20));
}

/// A NaN or an infinity does not latch in a loop: one at frame `k` of a block, then a block of
/// zeros, gives the second block a fresh all-pass's output bit for bit, for the lattice and
/// Freeverb forms. The block that wrote it is passed on.
#[test]
fn a_non_finite_input_does_not_latch_in_a_loop() {
    for form in [AllPassForm::Lattice, AllPassForm::Freeverb] {
        let new = || AllPassFilter::<f32>::new(form, non_zero(5), coefficient(0.6));
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut filter = new();
            let mut first = vec![0.25f32; 24];
            first[7] = bad;
            filter.process(&mut first);
            assert!(
                !first[7..].iter().all(|y| y.is_finite()),
                "{form:?}: the block is passed on as written"
            );
            let mut second = vec![0.0f32; 40];
            filter.process(&mut second);
            let mut fresh = new();
            let mut want = vec![0.0f32; 40];
            fresh.process(&mut want);
            assert_eq!(
                second.iter().map(|y| y.to_bits()).collect::<Vec<_>>(),
                want.iter().map(|y| y.to_bits()).collect::<Vec<_>>(),
                "{form:?}, {bad}"
            );
        }
    }
}

/// An all-pass read at the whole delay it was built with is `tick`, bit for bit, in both forms; one
/// built for more frames and read at fewer is the all-pass of fewer frames.
#[test]
fn tick_at_is_the_filter_of_the_delay_it_reads() {
    let x = wide_signal(300);
    let at =
        |frames: f64| ReadPosition::from_samples(Samples::new(0)).saturating_add_frames(frames);
    for form in [AllPassForm::Lattice, AllPassForm::Freeverb] {
        let filter_with_delay = |d| AllPassFilter::<f64>::new(form, non_zero(d), coefficient(0.6));
        let (mut plain, mut ticked) = (filter_with_delay(11), filter_with_delay(11));
        let (mut roomy, mut exact) = (filter_with_delay(30), filter_with_delay(11));
        for (n, &x) in x.iter().enumerate() {
            let want = plain.tick(x);
            assert_eq!(ticked.tick_at(x, at(11.0)), want, "{form:?} {n}");
            assert_eq!(
                roomy.tick_at(x, at(11.0)),
                exact.tick(x),
                "{form:?} {n}, roomy"
            );
        }
    }
}

/// Runs an all-pass of `frames` frames for `len` frames of its worst trajectory: each frame the
/// delay is the one, whole or half way between two frames, where a read as `by` would answer the
/// most, and the input, until `stops`, adds to it. Scored by a linear read that is a whole delay,
/// since a linear read answers no more than the larger of two stored frames; scored by a cubic read
/// it is the sweep that makes a cubic loop grow. Returns the loop's value and the output of each
/// frame.
fn worst_sweep(
    filter: &mut AllPassFilter<f64>,
    frames: usize,
    gain: f64,
    (len, stops): (usize, usize),
    by: InterpolationMode,
) -> Vec<(f64, f64)> {
    let back = |halves: usize| ReadPosition::new((halves as u64) << 31);
    (0..len)
        .map(|n| {
            let (halves, largest) = (0..2 * frames - 1)
                .map(|h| (h, filter.read(back(h), by)))
                .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
                .unwrap();
            let x = if n >= stops {
                0.0
            } else if gain * largest < 0.0 {
                -1.0
            } else {
                1.0
            };
            let y = filter.tick_at(x, back(halves + 2));
            (
                filter.read(back(0), InterpolationMode::Nearest).abs(),
                y.abs(),
            )
        })
        .collect()
}

/// The all-pass writes `x + g v` and reads `v`: under the worst moving linear read it reaches
/// `1 / (1 - |g|)` and no more, its output keeps to the bounds of `tick_at`, and it is under the
/// floor after `tail`.
#[test]
fn a_swept_all_pass_at_its_worst_stays_within_its_bounds_and_its_tail() {
    let floor = TAIL_FLOOR.to_amplitude().get();
    for by in [InterpolationMode::Linear, InterpolationMode::CubicHermite] {
        for form in [AllPassForm::Lattice, AllPassForm::Freeverb] {
            for g in [0.99, -0.99, 0.5] {
                let frames = 7;
                let mut filter = AllPassFilter::<f64>::new(form, non_zero(frames), coefficient(g));
                let tail = filter.tail(TAIL_FLOOR).samples().unwrap().get();
                let stops = 20_000;
                let run = worst_sweep(&mut filter, frames, g, (stops + 2 * tail, stops), by);
                let a = g.abs();
                let loop_bound = 1.0 / (1.0 - a);
                let output = match form {
                    AllPassForm::Lattice => 1.0 + 2.0 * a,
                    AllPassForm::Freeverb => 1.0 + loop_bound,
                };
                let most = run.iter().fold(0.0, |m: f64, r| m.max(r.0));
                assert!(most <= loop_bound * (1.0 + 1e-12), "{form:?} {g}: {most}");
                if by == InterpolationMode::Linear {
                    assert!(most > 0.999 * loop_bound, "{form:?} {g}: {most}");
                }
                for (n, r) in run.iter().enumerate() {
                    assert!(r.1 <= output * (1.0 + 1e-12), "{form:?} {g} {n}: {}", r.1);
                    if n >= stops + tail {
                        assert!(r.1 <= floor, "{form:?} {g}: {} past the tail", n - stops);
                    }
                }
            }
        }
    }
}

#[test]
fn the_tail_counts_what_an_earlier_higher_coefficient_left_in_the_loop() {
    let floor = TAIL_FLOOR.to_amplitude().get();
    for form in [AllPassForm::Lattice, AllPassForm::Freeverb] {
        for (high, low) in [(0.99, 0.5), (-0.99, 0.0), (0.9, 0.5)] {
            let mut filter = AllPassFilter::<f64>::new(form, non_zero(100), coefficient(high));
            // An input whose echoes add: every trip in step, or in turn for a negative one.
            let at = |n: usize| {
                if high < 0.0 && (n / 100) % 2 == 1 {
                    -1.0
                } else {
                    1.0
                }
            };
            for n in 0..100_000 {
                filter.tick(at(n));
            }
            filter.retarget(coefficient(low));
            let tail = filter.tail(TAIL_FLOOR).samples().unwrap().get();
            let mut last = 0;
            for n in 0..4 * tail + 1_000 {
                if filter.tick(0.0).abs() > floor {
                    last = n + 1;
                }
            }
            assert!(
                last <= tail,
                "{form:?} {high} to {low}: {last} against {tail}"
            );
            filter.process(&mut vec![0.0; 1_000_000]);
            let fresh = AllPassFilter::<f64>::new(form, non_zero(100), coefficient(low));
            assert_eq!(filter.tail(TAIL_FLOOR), fresh.tail(TAIL_FLOOR));
            let mut again = filter.clone();
            again.process(&mut [1.0; 8]);
            assert_eq!(again.tail(TAIL_FLOOR), fresh.tail(TAIL_FLOOR));
            filter.retarget(coefficient(low));
            filter.tick(1.0);
            assert_eq!(filter.tail(TAIL_FLOOR), fresh.tail(TAIL_FLOOR));
        }
    }
}

/// A lattice whose coefficient jumps every `every` frames, anywhere in `-0.99..=0.99`, on noise
/// and then silence: at no frame has it put out more energy than it has taken in.
fn assert_passive_while_the_coefficient_moves<F: Real>(every: usize, rounding: f64) {
    let coefficients = tutti_dsp_fixtures::noise(20_000, 7);
    let mut x = tutti_dsp_fixtures::noise(10_000, 11);
    x.resize(coefficients.len(), 0.0);
    let mut lattice = AllPassFilter::<F>::new(AllPassForm::Lattice, non_zero(13), coefficient(0.0));
    let (mut taken, mut given) = (0.0f64, 0.0f64);
    for (n, (&x, &g)) in x.iter().zip(&coefficients).enumerate() {
        if n % every == 0 {
            lattice.retarget(coefficient(0.99 * g.clamp(-1.0, 1.0)));
        }
        let x = F::from_design(x);
        let y: f64 = lattice.tick(x).into();
        let x: f64 = x.into();
        taken += x * x;
        given += y * y;
        assert!(
            given <= taken * (1.0 + rounding),
            "frame {n}, a jump every {every}: {given} out of {taken} in"
        );
    }
}

#[test]
fn the_lattice_is_passive_while_its_coefficient_moves() {
    for every in [1, 13, 64] {
        assert_passive_while_the_coefficient_moves::<f32>(every, 1e-5);
        assert_passive_while_the_coefficient_moves::<f64>(every, 1e-12);
    }
}

/// [`AllPassFilter::process`] is [`AllPassFilter::tick`] on every frame, whatever the delay and
/// however the signal is cut: the output, what is left in the line at every distance, and whether
/// the filter is at rest. The signal has stretches of silence that empty the loop and values that
/// are flushed as negligible.
fn assert_process_is_tick<F: Real + core::fmt::Debug>() {
    let noise = tutti_dsp_fixtures::noise(4_000, 11);
    let signal: Vec<F> = noise
        .iter()
        .enumerate()
        .map(|(n, &x)| {
            F::from_design(match n % 900 {
                0..200 => x,
                200..210 => x * 1e-30,
                _ => 0.0,
            })
        })
        .collect();
    for form in [AllPassForm::Lattice, AllPassForm::Freeverb] {
        for delay in [1, 3, 4, 5, 9] {
            for gain in [0.0, 0.05, 0.7, -0.6] {
                let mut blocks = AllPassFilter::<F>::new(form, non_zero(delay), coefficient(gain));
                let mut frames = blocks.clone();
                let mut at = 0;
                for (i, size) in (1..=41).cycle().enumerate() {
                    let end = signal.len().min(at + size);
                    let mut block = signal[at..end].to_vec();
                    blocks.process(&mut block);
                    let want: Vec<F> = signal[at..end].iter().map(|&x| frames.tick(x)).collect();
                    let name = format_args!("{form:?} {delay} {gain}, block {i}");
                    assert_eq!(block, want, "{name}");
                    assert_eq!(blocks.is_at_rest(), frames.is_at_rest(), "{name}");
                    for back in 1..=delay + 3 {
                        let back = ReadPosition::from_samples(Samples::new(back));
                        assert_eq!(
                            blocks.read(back, InterpolationMode::Nearest),
                            frames.read(back, InterpolationMode::Nearest),
                            "{name}"
                        );
                    }
                    at = end;
                    if at == signal.len() {
                        break;
                    }
                }
            }
        }
    }
}

#[test]
fn processing_a_block_is_ticking_every_frame() {
    assert_process_is_tick::<f32>();
    assert_process_is_tick::<f64>();
}

/// A block that writes a non-finite value leaves the filter reset, in the loops
/// [`AllPassFilter::process`] computes a trip at a time too.
#[test]
fn a_non_finite_input_resets_a_loop_taken_a_trip_at_a_time() {
    for at in [0, 5, 30, 63] {
        for bad in [f32::NAN, f32::INFINITY] {
            let mut filter =
                AllPassFilter::<f32>::new(AllPassForm::Lattice, non_zero(4), coefficient(0.6));
            let mut block = [0.5f32; 64];
            block[at] = bad;
            filter.process(&mut block);
            assert!(filter.is_at_rest() && filter.is_finite(), "{bad} at {at}");
        }
    }
}
