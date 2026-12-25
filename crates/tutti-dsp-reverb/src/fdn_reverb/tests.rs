use tutti_buffers::{Planes, PlanesMut};
use tutti_dsp_fixtures::{
    assert_tail_covers, dtft, dtft_magnitude, impulse, noise, sine, tail_stimuli,
};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_units::Seconds;

use super::*;
use crate::lowered::{FLOORS, assert_covers};
use crate::matrix::tests::{orthogonal_row, reflection, rotation};
use crate::{Circulant, Dense};

const RATE: SampleRate = SampleRate::HZ_48000;

fn frames(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).unwrap()
}

fn layout(lengths: &[usize], matrix: Matrix, width: usize) -> FdnLayout {
    FdnLayout::new(lengths.iter().map(|&m| frames(m)).collect())
        .with_matrix(matrix)
        .with_width(ChannelCount::clamped(width))
}

/// The decays at DC and at Nyquist, the mid band between them (their geometric mean), and no
/// modulation.
fn controls(low: f64, high: f64) -> FdnControls {
    FdnControls {
        low: Some(Seconds::new(low)),
        mid: Some(Seconds::new(libm::sqrt(low * high))),
        high: Some(Seconds::new(high)),
        ..FdnControls::DEFAULT
    }
}

/// The three bands as asked.
fn bands(low: f64, mid: f64, high: f64) -> FdnControls {
    FdnControls {
        low: Some(Seconds::new(low)),
        mid: Some(Seconds::new(mid)),
        high: Some(Seconds::new(high)),
        ..FdnControls::DEFAULT
    }
}

fn fresh_fdn<F: Float>(layout: &FdnLayout, c: &FdnControls) -> FdnReverb<F> {
    let mut reverb = FdnReverb::new(layout, RATE).unwrap();
    reverb.retarget(c).unwrap();
    reverb.jump_to_target();
    reverb
}

/// `x` through `reverb` in blocks of `block`, one vector per output channel.
fn run<F: Float>(reverb: &mut FdnReverb<F>, x: &[F], block: usize) -> Vec<Vec<F>> {
    let width = reverb.width;
    let mut out = vec![Vec::new(); width.count()];
    for chunk in x.chunks(block) {
        let n = chunk.len();
        let mut planes = vec![F::ZERO; width.count() * n];
        let mut b = Block::new(
            Planes::mono(chunk),
            PlanesMut::new(&mut planes, width).unwrap(),
        )
        .unwrap();
        reverb.process(&mut b).unwrap();
        for (c, o) in out.iter_mut().enumerate() {
            o.extend_from_slice(&planes[c * n..(c + 1) * n]);
        }
    }
    out
}

/// The energy of a lossless loop through an orthogonal matrix is kept: with every line the same
/// length `M` the state is the vector the lines output, which a matrix `A` takes to `A` times itself
/// every `M` frames, so the energy of the lines' outputs over each `M` frames is that of the input
/// (the input gains have norm one) to rounding, for 3000 trips, whichever orthogonal matrix mixes.
/// The width is the number of lines, so every line has its own output channel and the output is the
/// vector itself.
#[test]
fn a_lossless_loop_through_an_orthogonal_matrix_keeps_its_energy() {
    let m = 64;
    for matrix in [
        Matrix::Householder,
        Matrix::Hadamard,
        Matrix::Identity,
        Matrix::Reflection(reflection(8)),
        Matrix::Circulant(Circulant::new(&orthogonal_row(8)).unwrap()),
        Matrix::Dense(Dense::new(8, &rotation(8)).unwrap()),
    ] {
        let mut reverb =
            fresh_fdn::<f64>(&layout(&[m; 8], matrix.clone(), 8), &FdnControls::LOSSLESS);
        let out = run(&mut reverb, &impulse(3_000 * m), 1_000);
        let energy = |k: usize| -> f64 {
            out.iter()
                .flat_map(|c| &c[k * m..(k + 1) * m])
                .map(|y| y * y)
                .sum()
        };
        assert_eq!(energy(0), 0.0, "nothing sounds before the first trip");
        for k in 1..3_000 {
            assert!(
                (energy(k) - 1.0).abs() < 1e-9,
                "{matrix:?}, trip {k}: {}",
                energy(k)
            );
        }
    }
}

/// A decay of `None` is the loop that never decays: three `None` bands are `LOSSLESS` and keep the
/// energy of the impulse every trip, as a loop of gain one does; a time of infinity is no time, and
/// is refused.
#[test]
fn a_decay_of_none_is_the_lossless_loop() {
    let none = FdnControls {
        low: None,
        mid: None,
        high: None,
        ..FdnControls::DEFAULT
    };
    assert_eq!(
        none,
        FdnControls {
            ..FdnControls::LOSSLESS
        }
    );
    let m = 64;
    let mut reverb = fresh_fdn::<f64>(&layout(&[m; 8], Matrix::Householder, 8), &none);
    let out = run(&mut reverb, &impulse(500 * m), 1_000);
    for k in 1..500 {
        let energy: f64 = out
            .iter()
            .flat_map(|c| &c[k * m..(k + 1) * m])
            .map(|y| y * y)
            .sum();
        assert!((energy - 1.0).abs() < 1e-9, "trip {k}: {energy}");
    }
    assert_eq!(reverb.tail(TAIL_FLOOR), Tail::Unbounded);
    // A band that is `None` is longer than any time: `low` of `None` over finite bands is in order,
    // and a finite `low` over a `None` band is not.
    let mut reverb = fresh_fdn::<f64>(
        &layout(&[m; 8], Matrix::Householder, 8),
        &FdnControls::DEFAULT,
    );
    assert!(
        reverb
            .retarget(&FdnControls {
                low: None,
                ..FdnControls::DEFAULT
            })
            .is_ok()
    );
    assert!(matches!(
        reverb.retarget(&FdnControls {
            high: None,
            ..FdnControls::DEFAULT
        }),
        Err(FdnControlError::Decay(AbsorptionError::Bands { .. }))
    ));
    assert!(matches!(
        reverb.retarget(&FdnControls {
            low: Some(Seconds::new(f64::INFINITY)),
            ..FdnControls::DEFAULT
        }),
        Err(FdnControlError::Decay(AbsorptionError::Decay(_)))
    ));
}

/// Lines of different lengths keep the energy too, though not every `M` frames: the energy of the
/// outputs over long windows (16384 frames, past the longest line) stays within 2% of the input's
/// share of a window, over 100 windows.
#[test]
fn a_lossless_loop_of_unequal_lines_keeps_its_energy() {
    for matrix in [
        Matrix::Householder,
        Matrix::Hadamard,
        Matrix::Reflection(reflection(8)),
        Matrix::Circulant(Circulant::new(&orthogonal_row(8)).unwrap()),
        Matrix::Dense(Dense::new(8, &rotation(8)).unwrap()),
    ] {
        let l = FdnLayout::tuned(RATE, 8)
            .with_matrix(matrix.clone())
            .with_width(ChannelCount::clamped(8));
        let mut reverb = fresh_fdn::<f64>(&l, &FdnControls::LOSSLESS);
        let window = 16_384;
        let out = run(&mut reverb, &impulse(100 * window), 4_096);
        let energy = |k: usize| -> f64 {
            out.iter()
                .flat_map(|c| &c[k * window..(k + 1) * window])
                .map(|y| y * y)
                .sum()
        };
        let mean = (1..100).map(energy).sum::<f64>() / 99.0;
        for k in 1..100 {
            assert!(
                (energy(k) / mean - 1.0).abs() < 0.02,
                "{matrix:?}, window {k}"
            );
        }
    }
}

/// The reverberation time of a band is the one asked for. A Hann-windowed segment of the impulse
/// response is read at 24 frequencies in a narrow band; the slope of its mean energy between 0.2 s
/// and 0.9 s gives the time to fall 60 dB. The lines are designed to one set of decay times, so the
/// time at a frequency is `-3 M / (fs log10 |H(w)|)`, which is the asked-for figure at DC and at
/// Nyquist and moves between them through the shelves; the figure at the band's centre, from the
/// lines' [`Absorption::magnitude`], is the expected one, and the render is within 5% of it (the
/// shelves add a few frames to each trip, under 1%). The network states DC and Nyquist exactly.
#[test]
fn each_band_decays_in_its_own_reverberation_time() {
    use core::f64::consts::PI;
    let l = layout(
        &[1_031, 1_327, 1_523, 1_801, 2_053, 2_287, 2_621, 2_999],
        Matrix::Householder,
        1,
    );
    for (c, asked) in [
        (controls(3.0, 0.6), [3.0, 0.6]),
        (bands(4.0, 1.0, 0.3), [4.0, 0.3]),
    ] {
        let mut reverb = fresh_fdn::<f64>(&l, &c);
        let h = run(&mut reverb, &impulse(48_000), 4_800).remove(0);
        let network = reverb.network();
        let Stage::Fdn(fdn) = &network.stages[0] else {
            panic!("one stage")
        };
        let [dc, nyquist] = network.rt60().map(Option::unwrap);
        assert!((dc.get() / asked[0] - 1.0).abs() < 1e-9, "{dc:?}");
        assert!((nyquist.get() / asked[1] - 1.0).abs() < 1e-8, "{nyquist:?}");

        let window = 4_096;
        let band_energy = |from: usize, centre: f64, half: f64| -> f64 {
            let segment: Vec<f64> = (0..window)
                .map(|n| {
                    let hann = 0.5 - 0.5 * (2.0 * PI * n as f64 / window as f64).cos();
                    h[from + n] * hann
                })
                .collect();
            (0..24)
                .map(|k| {
                    let w = centre - half + 2.0 * half * f64::from(k) / 23.0;
                    dtft_magnitude(&segment, w).powi(2)
                })
                .sum::<f64>()
                / 24.0
        };
        let (t1, t2) = (9_600, 43_200);
        for (centre, half) in [
            (0.05 * PI, 0.015 * PI),
            (0.3 * PI, 0.05 * PI),
            (0.55 * PI, 0.05 * PI),
            (0.97 * PI, 0.02 * PI),
        ] {
            let fall =
                10.0 * (band_energy(t1, centre, half) / band_energy(t2, centre, half)).log10();
            let measured = 60.0 / (fall / ((t2 - t1) as f64 / RATE.get()));
            // The lines' mean decay rate at the band's centre.
            let rate: f64 = fdn
                .lines
                .iter()
                .map(|line| {
                    let t = crate::absorption::rt60_from_magnitude(
                        line.absorption.magnitude(centre),
                        line.length,
                        RATE,
                    );
                    1.0 / t.unwrap().get()
                })
                .sum::<f64>()
                / fdn.lines.len() as f64;
            let want = 1.0 / rate;
            assert!(
                (measured / want - 1.0).abs() < 0.05,
                "{c:?}, band at {centre:.3} rad: measured {measured:.3} s, expected {want:.3} s"
            );
        }
    }
}

/// The reverb is the network of its lines: asked for 3 s and 0.6 s it says so, a decay past the layout's
/// longest is clamped to it, a lossless one is lossless with an unbounded tail, and the tail it declares
/// is the network's.
#[test]
fn the_reverb_is_an_instance_of_the_network_model() {
    let l = FdnLayout::tuned(RATE, 8);
    let mut reverb = fresh_fdn::<f32>(&l, &controls(3.0, 0.6));
    let n = reverb.network();
    // The reverb's tail is the network's with the longest group delay the shelves can have for
    // its low band: never shorter, and within a few percent of it.
    let (Tail::Finite(model), Tail::Finite(stated)) = (n.tail(TAIL_FLOOR), reverb.tail(TAIL_FLOOR))
    else {
        panic!("finite")
    };
    assert!(model <= stated, "{model:?} {stated:?}");
    assert!(
        stated.get() as f64 / (model.get() as f64) < 1.15,
        "{model:?} {stated:?}"
    );
    let [dc, nyq] = n.rt60().map(Option::unwrap);
    assert!((dc.get() / 3.0 - 1.0).abs() < 1e-9 && (nyq.get() / 0.6 - 1.0).abs() < 1e-8);
    assert!(!n.is_lossless());
    reverb.retarget(&controls(100.0, 100.0)).unwrap();
    reverb.jump_to_target();
    assert!((reverb.network().rt60()[0].unwrap().get() / 8.0 - 1.0).abs() < 1e-9);
    // Clamped to the longest decay, the low band falls in 8 s and the tail is the longest a decay makes.
    assert_eq!(
        reverb.tail(TAIL_FLOOR),
        reverb.tail_at(&controls(8.0, 8.0), TAIL_FLOOR)
    );
    assert_eq!(reverb.tail_ceiling(), Tail::Unbounded);
    reverb.retarget(&FdnControls::LOSSLESS).unwrap();
    reverb.jump_to_target();
    assert!(reverb.network().is_lossless());
    assert_eq!(reverb.tail(TAIL_FLOOR), Tail::Unbounded);
    // Moving from lossless to 2 s rings as the lossless one until it lands.
    reverb.retarget(&controls(2.0, 2.0)).unwrap();
    assert_eq!(reverb.tail(TAIL_FLOOR), Tail::Unbounded);
    reverb.jump_to_target();
    assert!(matches!(reverb.tail(TAIL_FLOOR), Tail::Finite(_)));
}

/// The decay times a control cannot have are refused by name and the reverb is left as it was; the
/// layouts that cannot be built are named.
#[test]
fn what_cannot_be_asked_or_built_is_refused() {
    let l = FdnLayout::tuned(RATE, 8);
    let mut reverb = fresh_fdn::<f32>(&l, &FdnControls::DEFAULT);
    let before = reverb.network();
    for bad in [0.0, -1.0, f64::NAN] {
        assert!(matches!(
            reverb.retarget(&controls(bad, 0.5)),
            Err(FdnControlError::Decay(AbsorptionError::Decay(_)))
        ));
    }
    // Bands in rising order (the mid longer than the low, the high longer than the mid) are refused.
    for bad in [
        bands(1.0, 2.0, 0.5),
        bands(2.0, 1.0, 1.5),
        bands(1.0, 2.0, 3.0),
    ] {
        assert!(matches!(
            reverb.retarget(&bad),
            Err(FdnControlError::Decay(AbsorptionError::Bands { .. }))
        ));
    }
    assert!(matches!(
        reverb.retarget(&FdnControls {
            rate: Hz::new(f64::NAN),
            ..FdnControls::DEFAULT
        }),
        Err(FdnControlError::Rate(_))
    ));
    assert_eq!(reverb.network(), before);
    let rate = RATE;
    assert_eq!(
        FdnReverb::<f32>::new(&layout(&[], Matrix::Householder, 2), rate).unwrap_err(),
        FdnError::Lines(0)
    );
    assert_eq!(
        FdnReverb::<f32>::new(&layout(&[100; 65], Matrix::Householder, 2), rate).unwrap_err(),
        FdnError::Lines(65)
    );
    assert_eq!(
        FdnReverb::<f32>::new(&layout(&[100; 4], Matrix::Householder, 0), rate).unwrap_err(),
        FdnError::Width
    );
    assert_eq!(
        FdnReverb::<f32>::new(&layout(&[100; 6], Matrix::Hadamard, 2), rate).unwrap_err(),
        FdnError::Matrix(MatrixError::NotPowerOfTwo(6))
    );
    // Crossovers out of order, equal, or at or past Nyquist cannot be built.
    for crossover in [
        [Hz::new(4_000.0), Hz::new(300.0)],
        [Hz::new(300.0), Hz::new(300.0)],
        [Hz::new(300.0), Hz::new(24_000.0)],
        [Hz::new(0.0), Hz::new(300.0)],
    ] {
        let l = layout(&[100; 4], Matrix::Householder, 2).with_crossover(crossover);
        assert_eq!(
            FdnReverb::<f32>::new(&l, rate).unwrap_err(),
            FdnError::Crossover {
                low: crossover[0],
                high: crossover[1]
            },
            "{crossover:?}"
        );
    }
    let mut out = [0.0f32; 30];
    let err = reverb
        .process(
            &mut Block::new(
                Planes::mono(&[0.0; 10]),
                PlanesMut::new(&mut out, ChannelCount::from_count(3)).unwrap(),
            )
            .unwrap(),
        )
        .unwrap_err();
    assert!(matches!(err, BlockMismatch::Output { .. }));
}

/// The declared tail to `floor` covers the ring-out: an impulse, a full-scale noise burst and a
/// full-scale step (over the longest line) at two decays, with both mixing matrices and the diagonal
/// one; past it no frame is above the floor of the input's peak, and the same for the input signed as
/// each channel's response reversed.
fn assert_the_declared_tail_covers_the_ring_out(floor: Db) {
    let rate = RATE;
    for (matrix, lines) in [
        (Matrix::Householder, 8),
        (Matrix::Hadamard, 8),
        (Matrix::Identity, 4),
        (Matrix::Reflection(reflection(8)), 8),
        (
            Matrix::Circulant(Circulant::new(&orthogonal_row(8)).unwrap()),
            8,
        ),
        (Matrix::Dense(Dense::new(8, &rotation(8)).unwrap()), 8),
    ] {
        for c in [controls(0.4, 0.1), controls(1.5, 0.5)] {
            let l = FdnLayout::tuned(rate, lines).with_matrix(matrix.clone());
            let mut reverb = fresh_fdn::<f32>(&l, &c);
            let Tail::Finite(tail) = reverb.tail(floor) else {
                panic!("finite")
            };
            let longest = l.lengths.iter().map(|m| m.get()).max().unwrap();
            for (name, input) in tail_stimuli(4 * longest) {
                reverb.reset();
                let mut x = input.clone();
                x.resize(input.len() + tail.get() + 2 * longest, 0.0);
                let out = run(&mut reverb, &x, 480);
                let what = format!("{matrix:?} {c:?}, {name}");
                assert_tail_covers(&what, &input, tail.get(), floor, &[&out[0], &out[1]]);
            }
            let mut strike = |x: &[f32]| {
                reverb.reset();
                run(&mut reverb, x, 480)
            };
            let h = strike(&tutti_dsp_fixtures::impulse::<f32>(2 * tail.get() + 1));
            tutti_dsp_fixtures::assert_tail_covers_worst_input(
                &format!("{matrix:?} {c:?} {floor:?}"),
                &[&h[0], &h[1]],
                tail.get(),
                floor,
                tail.get(),
                strike,
            );
        }
    }
}

// One test for each floor, so that each runs alone in a few seconds.
#[test]
fn the_declared_tail_covers_the_ring_out() {
    assert_the_declared_tail_covers_the_ring_out(TAIL_FLOOR);
}

#[test]
fn the_declared_tail_covers_the_ring_out_to_minus_120_db() {
    assert_the_declared_tail_covers_the_ring_out(Db::new(-120.0));
}

/// Any cut of the stream renders the same bits, with the decay moving through it.
#[test]
fn any_block_size_gives_the_same_bits() {
    let x: Vec<f32> = noise(4_000, 4).iter().map(|&v| v as f32).collect();
    let render = |block: usize| {
        let mut r = fresh_fdn::<f32>(&FdnLayout::tuned(RATE, 8), &controls(1.0, 0.3));
        r.retarget(&controls(4.0, 1.0)).unwrap();
        run(&mut r, &x, block)
    };
    let whole = render(x.len());
    assert!(whole[0].iter().any(|&s| s != 0.0));
    for block in [1, 7, 32, 33, 100, 511] {
        assert_eq!(render(block), whole, "blocks of {block}");
    }
}

/// A NaN or an infinity does not latch: after one at frame `k`, an impulse is rendered as a fresh
/// network renders it, bit for bit.
#[test]
fn a_non_finite_input_does_not_latch() {
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let l = FdnLayout::tuned(RATE, 8);
        let mut reverb = fresh_fdn::<f32>(&l, &controls(2.0, 1.0));
        let mut x = vec![0.0f32; 900];
        x[400] = bad;
        run(&mut reverb, &x, 900);
        let probe = impulse::<f32>(6_000);
        let mut fresh = fresh_fdn::<f32>(&l, &controls(2.0, 1.0));
        assert_eq!(
            run(&mut reverb, &probe, 700),
            run(&mut fresh, &probe, 700),
            "{bad}"
        );
    }
}

/// The input gains are not along the all-ones eigenvector of the Householder matrix (the last is
/// negated), so a mixing matrix spreads an impulse into every line: the shortest line's first echo is
/// in the output at its length and the Householder output soon has energy in more than the first
/// echo, where the diagonal network's output is only its lines' echoes at their own lengths.
#[test]
fn a_mixing_matrix_spreads_the_input_and_the_diagonal_does_not() {
    let layout_with = |matrix| layout(&[101, 149, 211, 251], matrix, 1);
    let echoes = |matrix| {
        let mut r = fresh_fdn::<f64>(&layout_with(matrix), &FdnControls::LOSSLESS);
        let y = run(&mut r, &impulse(1_000), 1_000).remove(0);
        y.iter().filter(|&&s| s.abs() > 1e-12).count()
    };
    // Four lines' first echoes, then one echo of each line's own loop for a diagonal network.
    assert!(echoes(Matrix::Householder) > 2 * echoes(Matrix::Identity));
}

/// The frames of a finite tail, and the most a count holds for an unbounded one.
fn frames_of(tail: Tail) -> usize {
    tail.samples().map_or(usize::MAX, |s| s.get())
}

/// A layout of the lines of the shortest 8 of the table, with `matrix` and the crossovers.
fn tuned(rate: SampleRate, matrix: Matrix) -> FdnLayout {
    FdnLayout::tuned(rate, 8).with_matrix(matrix)
}

/// One line through the identity has the response `Y = z^-M / (1 - H z^-M)` (`H` the loop filter, `z^-M`
/// the line), so the loop filter is `H = z^M - 1 / Y` at any frequency of the impulse response's
/// transform. It is the three-band design: `H(0)` is the low gain and `H(pi)` the high one, and between
/// them it is the mid gain times each shelf's analog prototype
/// `|S_low| = sqrt((W^2 + A^2) / (W^2 + A^-2))` and `|S_high| = sqrt((1 + A^2 W^2) / (1 + W^2 / A^2))`
/// (`A` the root of the shelf's gain ratio and `W = tan(w / 2) / tan(w_c / 2)`: Zavalishin, "The Art of VA
/// Filter Design", the bilinear transform with the corner prewarped), whose gain at its crossover is `A`.
#[test]
fn the_loop_filter_of_a_line_is_the_three_band_design() {
    use core::f64::consts::PI;
    let m = 1_031usize;
    let l = FdnLayout::new(vec![frames(m)])
        .with_matrix(Matrix::Identity)
        .with_width(ChannelCount::MONO);
    let times = [1.0, 0.5, 0.1];
    let mut reverb = fresh_fdn::<f64>(&l, &bands(times[0], times[1], times[2]));
    let y = run(&mut reverb, &impulse(144_000), 4_800).remove(0);
    let fs = RATE.get();
    let [gl, gm, gh] = times.map(|t| libm::pow(10.0, -3.0 * m as f64 / (t * fs)));
    let tan_half = |w: f64| libm::tan(w / 2.0);
    let wc = FdnLayout::CROSSOVER.map(|f| 2.0 * PI * f.get() / fs);
    let expected = |w: f64| -> f64 {
        let low = if w == PI {
            1.0
        } else {
            let a2 = gl / gm;
            let big = tan_half(w) / tan_half(wc[0]);
            libm::sqrt((big * big + a2) / (big * big + 1.0 / a2))
        };
        let high = if w == PI {
            gh / gm
        } else {
            let a2 = gh / gm;
            let big = tan_half(w) / tan_half(wc[1]);
            libm::sqrt((1.0 + a2 * big * big) / (1.0 + big * big / a2))
        };
        gm * low * high
    };
    for f in [
        0.0, 30.0, 100.0, 300.0, 1_000.0, 4_000.0, 9_000.0, 20_000.0, 24_000.0,
    ] {
        let w = 2.0 * PI * f / fs;
        let (re, im) = dtft(&y, w);
        let den = re * re + im * im;
        // `z^M - 1 / Y`, with `1 / Y = (re - i im) / den`.
        let h = (libm::cos(w * m as f64) - re / den).hypot(libm::sin(w * m as f64) + im / den);
        let want = expected(w);
        assert!(
            (h / want - 1.0).abs() < 1e-5,
            "{f} Hz: |H| = {h}, the design says {want}"
        );
    }
    // The ends are the decays asked for, exactly.
    assert!((expected(0.0) / gl - 1.0).abs() < 1e-15 && (expected(PI) / gh - 1.0).abs() < 1e-15);
    let [dc, nyquist] = reverb.network().rt60().map(Option::unwrap);
    assert!(
        (dc.get() / times[0] - 1.0).abs() < 1e-9 && (nyquist.get() / times[2] - 1.0).abs() < 1e-8
    );
    // At a crossover the shelf is half way (in decibels): its own gain is the root of the step, and
    // the mid band's loss lies between the two it joins.
    let at_low = expected(wc[0]);
    assert!(at_low < gl && at_low > gm, "{at_low}");
}

/// A size `s` scales the lines to `round(M (0.5 + s))` frames: each line's first echo, in its own
/// output channel, comes at exactly that frame and nothing sounds before.
#[test]
fn the_size_scales_the_line_lengths() {
    let lengths = [101usize, 149, 211, 251];
    let l = layout(&lengths, Matrix::Identity, 4);
    for size in [0.0, 0.25, 0.5, 0.8, 1.0] {
        let c = FdnControls {
            size: Mix::new(size).unwrap(),
            ..FdnControls::LOSSLESS
        };
        let mut reverb = fresh_fdn::<f64>(&l, &c);
        let out = run(&mut reverb, &impulse(600), 600);
        for (i, &m) in lengths.iter().enumerate() {
            let want = (m as f64 * (0.5 + size)).round() as usize;
            let first = out[i].iter().position(|&y| y != 0.0).unwrap();
            assert_eq!(first, want, "size {size}, line {i}");
        }
    }
}

/// A line moves half a frame a chunk toward the size's length, and no further: after 100 chunks it is
/// 50 frames on, and it lands on the target exactly.
#[test]
fn a_size_change_moves_a_line_half_a_frame_a_chunk() {
    let l = layout(&[101, 149, 211, 251], Matrix::Identity, 4);
    let mut reverb = fresh_fdn::<f64>(&l, &FdnControls::DEFAULT);
    reverb
        .retarget(&FdnControls {
            size: Mix::WET,
            ..FdnControls::DEFAULT
        })
        .unwrap();
    let silence = [0.0f64; CHUNK];
    let mut last = reverb.base.clone();
    for chunk in 1..=400 {
        run(&mut reverb, &silence, CHUNK);
        for i in 0..4 {
            let step = reverb.base[i] - last[i];
            assert!(
                (0.0..=0.5).contains(&step),
                "chunk {chunk}, line {i}: {step}"
            );
        }
        if chunk == 100 {
            assert_eq!(reverb.base[0], 101.0 + 50.0, "50 frames after 100 chunks");
        }
        last.clone_from(&reverb.base);
    }
    let targets = [152.0, 224.0, 317.0, 377.0];
    assert_eq!(&*reverb.base, &targets);
}

/// The reflection of the diffusion is orthogonal at every setting, so a lossless loop keeps its
/// energy: with every line the same length the energy of each trip's outputs is the input's, to
/// rounding, at diffusion 0, between and 1.
#[test]
fn the_diffusion_keeps_the_loop_lossless() {
    let m = 64;
    for diffusion in [0.0, 0.1, 0.5, 0.9, 1.0] {
        let c = FdnControls {
            diffusion: Mix::new(diffusion).unwrap(),
            ..FdnControls::LOSSLESS
        };
        let mut reverb = fresh_fdn::<f64>(&layout(&[m; 8], Matrix::Householder, 8), &c);
        let out = run(&mut reverb, &impulse(500 * m), 1_000);
        for k in 1..500 {
            let energy: f64 = out
                .iter()
                .flat_map(|c| &c[k * m..(k + 1) * m])
                .map(|y| y * y)
                .sum();
            assert!(
                (energy - 1.0).abs() < 1e-9,
                "diffusion {diffusion}, trip {k}: {energy}"
            );
        }
    }
}

/// The reflection vector is a unit vector from one axis at 0 to the flat `1 / sqrt(N)` at 1:
/// `v = ((1 - d) e_0 + d u)` over its length; at 0 the matrix is the identity (the render is a
/// diagonal network's bit for bit) and echoes thicken as it rises.
#[test]
fn the_diffusion_goes_from_the_identity_to_the_householder_matrix() {
    let l = layout(
        &[101, 149, 211, 251, 307, 353, 401, 457],
        Matrix::Householder,
        1,
    );
    for d in [0.0, 0.2, 0.5, 0.8, 1.0] {
        let mut reverb = fresh_fdn::<f64>(
            &l,
            &FdnControls {
                diffusion: Mix::new(d).unwrap(),
                ..FdnControls::LOSSLESS
            },
        );
        reverb.set_reflection();
        let v = &reverb.reflection;
        let flat = d / 8.0f64.sqrt();
        let norm = (((1.0 - d) + flat).powi(2) + 7.0 * flat * flat).sqrt();
        assert!(
            (v.iter().map(|x| x * x).sum::<f64>() - 1.0).abs() < 1e-14,
            "{d}"
        );
        assert!((v[0] - ((1.0 - d) + flat) / norm).abs() < 1e-14, "{d}");
        assert!((v[1] - flat / norm).abs() < 1e-14, "{d}");
    }
    let x: Vec<f64> = noise(3_000, 3);
    let render = |layout: &FdnLayout, d: f64| {
        let c = FdnControls {
            diffusion: Mix::new(d).unwrap(),
            ..FdnControls::LOSSLESS
        };
        run(&mut fresh_fdn::<f64>(layout, &c), &x, 1_000)
    };
    let diagonal = l.clone().with_matrix(Matrix::Identity);
    assert_eq!(render(&l, 0.0), render(&diagonal, 1.0));
    // With no diffusion the lines are independent combs: an impulse sounds only at multiples of a
    // line's length. With some it sounds between them, since a line feeds the others.
    let lengths = [101usize, 149, 211, 251, 307, 353, 401, 457];
    let off_comb = |d: f64| {
        let c = FdnControls {
            diffusion: Mix::new(d).unwrap(),
            ..FdnControls::LOSSLESS
        };
        let y = run(&mut fresh_fdn::<f64>(&l, &c), &impulse(4_000), 1_000).remove(0);
        (0..y.len())
            .filter(|&n| y[n].abs() > 1e-12 && n > 0 && lengths.iter().all(|m| n % m != 0))
            .count()
    };
    assert_eq!(off_comb(0.0), 0);
    assert!(off_comb(0.25) > 100 && off_comb(1.0) > 100);
}

/// A depth of zero is the unmodulated network whatever the rate, bit for bit; any depth keeps each line's
/// read inside its length plus or minus the excursion (8 frames at 44.1 kHz, 8.7 at 48 kHz) and
/// the lines do read between frames.
#[test]
fn the_modulation_stays_inside_its_excursion() {
    let lengths = [101usize, 149, 211, 251];
    let l = layout(&lengths, Matrix::Identity, 4);
    let x: Vec<f64> = noise(2_000, 8);
    let render = |c: &FdnControls| run(&mut fresh_fdn::<f64>(&l, c), &x, 700);
    let still = FdnControls {
        low: Some(Seconds::new(2.0)),
        mid: Some(Seconds::new(1.0)),
        high: Some(Seconds::new(0.5)),
        ..FdnControls::DEFAULT
    };
    assert_eq!(
        render(&still),
        render(&FdnControls {
            rate: Hz::new(5.0),
            ..still
        })
    );
    let moving = FdnControls {
        depth: Mix::WET,
        rate: Hz::new(5.0),
        ..FdnControls::LOSSLESS
    };
    let mut reverb = fresh_fdn::<f64>(&l, &moving);
    let out = run(&mut reverb, &impulse(600), 600);
    let excursion = (8.0f64 * 48_000.0 / 44_100.0).ceil() as usize;
    let mut moved = 0;
    for (i, &m) in lengths.iter().enumerate() {
        let first = out[i].iter().position(|&y| y != 0.0).unwrap();
        assert!(
            first + excursion + 1 >= m && first <= m + excursion + 1,
            "line {i}: first echo at {first}, length {m}"
        );
        moved += usize::from(first != m);
    }
    assert!(moved >= 3, "the lines do move: {moved}");
    // The network says the excursion.
    let network = reverb.network();
    let Stage::Fdn(fdn) = &network.stages[0] else {
        panic!("one stage")
    };
    assert!(
        fdn.lines
            .iter()
            .all(|l| l.excursion == Samples::new(excursion))
    );
}

/// A tone through a lossless modulated loop is bounded and stays: the interpolation of a read at a
/// fraction `d` of a frame loses `2 d (1 - d) (1 - cos w)` of a tone's power, under `w^2 / 4` for a
/// tone of `w` radians a frame (the 100 Hz tone here is at `w = 0.013`: under 4.3e-5 a trip), and
/// the moving read warps time by `1 - dtau/dt`, under 0.6% either way at full depth and rate, which
/// takes energy from one trip to another and keeps none. Over 24 s the energy of each second is
/// bounded by `0.6` to `1.25` of the mean second of the unmodulated loop. The bounds are engineering
/// ones, the render stays between 0.86 and 1.14 of that mean.
#[test]
fn a_modulated_lossless_loop_keeps_a_tone() {
    let c = FdnControls {
        depth: Mix::WET,
        rate: Hz::new(5.0),
        ..FdnControls::LOSSLESS
    };
    let l = tuned(RATE, Matrix::Householder).with_width(ChannelCount::STEREO);
    let burst = 4_800;
    let mut x: Vec<f64> = sine(burst, Hz::new(100.0), RATE);
    x.resize(24 * 48_000, 0.0);
    let modulated = run(&mut fresh_fdn::<f64>(&l, &c), &x, 4_096);
    let plain = run(&mut fresh_fdn::<f64>(&l, &FdnControls::LOSSLESS), &x, 4_096);
    let window = 48_000;
    let energy = |out: &[Vec<f64>], k: usize| -> f64 {
        out.iter()
            .flat_map(|c| &c[k * window..(k + 1) * window])
            .map(|y| y * y)
            .sum()
    };
    // The unmodulated loop's mean second is the level the energy keeps.
    let level = (1..24).map(|k| energy(&plain, k)).sum::<f64>() / 23.0;
    for k in 1..24 {
        let r = energy(&modulated, k) / level;
        assert!((0.6..1.25).contains(&r), "second {k}: {r}");
    }
}

/// `tail_at(c)` is the `tail()` of a reverb that took `c` and reached steady state, in both floats, at four rates, over a
/// grid of the decays, the size, the depth and the diffusion.
#[test]
fn tail_at_is_the_tail_after_the_controls_converge() {
    for rate in [44_100.0, 48_000.0, 96_000.0, 192_000.0] {
        let rate = SampleRate::new(rate).unwrap();
        let l = tuned(rate, Matrix::Householder);
        let reference32 = FdnReverb::<f32>::new(&l, rate).unwrap();
        let reference64 = FdnReverb::<f64>::new(&l, rate).unwrap();
        for (low, mid, high) in [
            (0.05, 0.05, 0.05),
            (2.0, 0.3, 0.05),
            (2.0, 2.0, 1.0),
            (8.0, 8.0, 8.0),
            (100.0, 6.0, 0.5),
        ] {
            for (size, depth, diffusion) in [
                (0.0, 0.0, 1.0),
                (0.37, 1.0, 0.0),
                (0.5, 0.5, 0.5),
                (1.0, 1.0, 1.0),
            ] {
                let c = FdnControls {
                    size: Mix::new(size).unwrap(),
                    depth: Mix::new(depth).unwrap(),
                    diffusion: Mix::new(diffusion).unwrap(),
                    ..bands(low, mid, high)
                };
                let mut jumped32 = FdnReverb::<f32>::new(&l, rate).unwrap();
                jumped32.retarget(&c).unwrap();
                jumped32.jump_to_target();
                assert_eq!(
                    reference32.tail_at(&c, TAIL_FLOOR),
                    jumped32.tail(TAIL_FLOOR),
                    "{rate:?} f32 {c:?}"
                );
                let mut jumped64 = FdnReverb::<f64>::new(&l, rate).unwrap();
                jumped64.retarget(&c).unwrap();
                jumped64.jump_to_target();
                assert_eq!(
                    reference64.tail_at(&c, TAIL_FLOOR),
                    jumped64.tail(TAIL_FLOOR),
                    "{rate:?} f64 {c:?}"
                );
            }
        }
    }
}

/// The tail does not fall as a decay moves toward its longest: with the other controls fixed and valid,
/// raising `low`, `mid` or `high` never shortens it. The mid and the high decays change nothing of
/// it (the low band is the slowest), and a lossless loop is the longest of all.
#[test]
fn tail_at_does_not_fall_as_a_decay_rises() {
    let times = [0.05, 0.1, 0.3, 1.0, 2.5, 8.0];
    for rate in [SampleRate::HZ_44100, SampleRate::HZ_192000] {
        let reverb = FdnReverb::<f32>::new(&tuned(rate, Matrix::Householder), rate).unwrap();
        let tail_frames = |low: f64, mid: f64, high: f64| {
            frames_of(reverb.tail_at(&bands(low, mid, high), TAIL_FLOOR))
        };
        for (a, &low) in times.iter().enumerate() {
            for (b, &mid) in times.iter().enumerate().take(a + 1) {
                for &high in times.iter().take(b + 1) {
                    let here = tail_frames(low, mid, high);
                    if let Some(&longer) = times.get(a + 1) {
                        assert!(
                            here <= tail_frames(longer, mid, high),
                            "low {low} -> {longer}"
                        );
                    }
                    if let Some(&longer) = times.get(b + 1).filter(|&&t| t <= low) {
                        assert!(
                            here <= tail_frames(low, longer, high),
                            "mid {mid} -> {longer}"
                        );
                    }
                    if let Some(&longer) = times.iter().find(|&&t| t > high && t <= mid) {
                        assert!(
                            here <= tail_frames(low, mid, longer),
                            "high {high} -> {longer}"
                        );
                    }
                }
            }
        }
        assert!(
            tail_frames(8.0, 8.0, 8.0)
                < frames_of(reverb.tail_at(&FdnControls::LOSSLESS, TAIL_FLOOR))
        );
    }
}

/// A control `retarget` refuses answers the ceiling, and asking `tail_at` changes nothing that is
/// rendered, with the controls moving through the stream.
#[test]
fn tail_at_answers_the_ceiling_for_what_is_refused_and_touches_nothing() {
    let reverb = FdnReverb::<f32>::new(&FdnLayout::tuned(RATE, 8), RATE).unwrap();
    for bad in [
        bands(0.0, 0.0, 0.0),
        bands(1.0, 2.0, 0.5),
        bands(f64::NAN, 1.0, 1.0),
    ] {
        assert_eq!(
            reverb.tail_at(&bad, TAIL_FLOOR),
            reverb.tail_ceiling(),
            "{bad:?}"
        );
    }
    let x: Vec<f32> = noise(4_000, 5).iter().map(|&v| v as f32).collect();
    let render = |ask: bool| {
        let mut r = fresh_fdn::<f32>(&FdnLayout::tuned(RATE, 8), &bands(1.0, 0.5, 0.2));
        let mut out = vec![Vec::new(); 2];
        for (i, chunk) in x.chunks(100).enumerate() {
            if i == 5 {
                r.retarget(&FdnControls {
                    size: Mix::WET,
                    depth: Mix::WET,
                    ..bands(4.0, 3.0, 1.0)
                })
                .unwrap();
            }
            if ask {
                let _ = r.tail_at(&FdnControls::LOSSLESS, TAIL_FLOOR);
                let _ = r.tail_at(&bands(8.0, 8.0, 8.0), TAIL_FLOOR);
            }
            for (o, y) in out.iter_mut().zip(run(&mut r, chunk, 100)) {
                o.extend(y);
            }
        }
        out
    };
    assert_eq!(render(true), render(false));
}

/// No finite controls make a tail past the finite ceiling, over the decays, sizes, modulation and
/// diffusion, at four rates and for the three matrices; the ceiling is itself reached (the longest
/// decay in the low band, the shorter ones in the others); and a lossless loop is past it, the
/// unbounded `tail_ceiling`.
#[test]
fn no_finite_tail_passes_the_ceiling() {
    for rate in [44_100.0, 48_000.0, 96_000.0, 192_000.0] {
        let rate = SampleRate::new(rate).unwrap();
        for matrix in [Matrix::Householder, Matrix::Hadamard, Matrix::Identity] {
            for max_decay in [MaxDecay::DEFAULT, MaxDecay::new(MaxDecay::CAP).unwrap()] {
                let l = tuned(rate, matrix.clone()).with_max_decay(max_decay);
                let reverb = FdnReverb::<f32>::new(&l, rate).unwrap();
                let ceiling = frames_of(reverb.finite_tail_ceiling(TAIL_FLOOR));
                let top = max_decay.get().get();
                let mut longest = 0;
                for low in [0.05, 0.4, 2.0, top, 2.0 * top] {
                    for mid in [0.05, 0.4, 2.0, top].into_iter().filter(|&t| t <= low) {
                        for high in [0.05, 0.4, 2.0, top].into_iter().filter(|&t| t <= mid) {
                            for size in [0.0, 0.037, 0.5, 0.61, 1.0] {
                                for (depth, sweep) in [(0.0, 0.5), (1.0, 0.5), (1.0, 5.0)] {
                                    for diffusion in [0.0, 0.4, 1.0] {
                                        let c = FdnControls {
                                            size: Mix::new(size).unwrap(),
                                            depth: Mix::new(depth).unwrap(),
                                            diffusion: Mix::new(diffusion).unwrap(),
                                            rate: Hz::new(sweep),
                                            ..bands(low, mid, high)
                                        };
                                        let t = frames_of(reverb.tail_at(&c, TAIL_FLOOR));
                                        assert!(
                                            t <= ceiling,
                                            "{rate:?} {matrix:?} {c:?}: {t} past {ceiling}"
                                        );
                                        longest = longest.max(t);
                                    }
                                }
                            }
                        }
                    }
                }
                // The ceiling is the figure of controls in the grid's reach, not a looser bound.
                assert!(
                    longest as f64 > 0.97 * ceiling as f64,
                    "{longest} of {ceiling}"
                );
            }
        }
    }
    let reverb = FdnReverb::<f32>::new(&FdnLayout::tuned(RATE, 8), RATE).unwrap();
    assert_eq!(reverb.tail_ceiling(), Tail::Unbounded);
    assert_eq!(
        reverb.tail_at(&FdnControls::LOSSLESS, TAIL_FLOOR),
        Tail::Unbounded
    );
}

/// A value sent every block does not stretch the ramps: the render with the same controls retargeted
/// at every block is the render of one retarget, bit for bit, whatever the block, and the tail has
/// reached the taken figure after the 20 ms ramp, not after as many as the blocks are.
#[test]
fn a_value_sent_every_block_converges_as_one_sent_once() {
    let x: Vec<f32> = noise(9_600, 12).iter().map(|&v| v as f32).collect();
    let from = bands(6.0, 4.0, 2.0);
    let to = FdnControls {
        size: Mix::WET,
        depth: Mix::new(0.5).unwrap(),
        diffusion: Mix::new(0.4).unwrap(),
        ..bands(1.0, 0.5, 0.3)
    };
    for block in [32, 96, 480] {
        let render = |every: bool| {
            let mut r = fresh_fdn::<f32>(&FdnLayout::tuned(RATE, 8), &from);
            r.retarget(&to).unwrap();
            let mut out = vec![Vec::new(); 2];
            let mut tails = Vec::new();
            for chunk in x.chunks(block) {
                if every {
                    r.retarget(&to).unwrap();
                }
                for (o, y) in out.iter_mut().zip(run(&mut r, chunk, block)) {
                    o.extend(y);
                }
                tails.push(r.tail(TAIL_FLOOR));
            }
            (out, tails)
        };
        assert_eq!(render(true), render(false), "blocks of {block}");
    }
    // The tail reaches the taken figure within the 20 ms ramp (960 frames at 48 kHz, 30 chunks)
    // and the length slew, here the decay only: 2 blocks of 480.
    let mut r = fresh_fdn::<f32>(&FdnLayout::tuned(RATE, 8), &bands(6.0, 4.0, 2.0));
    let taken = bands(1.0, 0.5, 0.3);
    let want = r.tail_at(&taken, TAIL_FLOOR);
    for _ in 0..3 {
        r.retarget(&taken).unwrap();
        run(&mut r, &x[..480], 480);
    }
    // Silenced, so that nothing the decay left fed is counted.
    r.reset();
    assert_eq!(r.tail(TAIL_FLOOR), want);
}

/// A closure that does nothing is `process`, bit for bit, with the controls moving; one that scales the
/// feedback by `k` multiplies the loop's gain by `k`: with every line the same length and a lossless
/// loop the energy of trip `j` is the input's times `k^(2 (j - 1))`. The closure is given the
/// frame's place in its chunk, 0 to 31 and round again from the last reset, and a word a line.
#[test]
fn the_feedback_hook_is_the_loop_it_wraps() {
    let x: Vec<f32> = noise(5_000, 21).iter().map(|&v| v as f32).collect();
    let l = FdnLayout::tuned(RATE, 8);
    let both = |hook: bool| {
        let mut r = fresh_fdn::<f32>(&l, &bands(2.0, 1.0, 0.4));
        r.retarget(&bands(5.0, 3.0, 1.0)).unwrap();
        let mut out = Vec::new();
        for chunk in x.chunks(700) {
            let mut planes = vec![0.0f32; 2 * chunk.len()];
            let mut b = Block::new(
                Planes::mono(chunk),
                PlanesMut::new(&mut planes, ChannelCount::STEREO).unwrap(),
            )
            .unwrap();
            if hook {
                r.process_with(&mut b, |_, _| {}).unwrap();
            } else {
                r.process(&mut b).unwrap();
            }
            out.extend(planes);
        }
        out
    };
    assert_eq!(both(true), both(false));

    let m = 64;
    let k = 0.5f64;
    let mut reverb = fresh_fdn::<f64>(
        &layout(&[m; 8], Matrix::Householder, 8),
        &FdnControls::LOSSLESS,
    );
    let input = impulse::<f64>(12 * m);
    let mut planes = vec![0.0; 8 * input.len()];
    let mut places = Vec::new();
    reverb
        .process_with(
            &mut Block::new(
                Planes::mono(&input),
                PlanesMut::new(&mut planes, ChannelCount::from_count(8)).unwrap(),
            )
            .unwrap(),
            |into, f| {
                assert_eq!(f.len(), 8);
                places.push(into);
                for word in f {
                    *word *= k;
                }
            },
        )
        .unwrap();
    for j in 1..12 {
        let energy: f64 = (0..8)
            .flat_map(|c| &planes[c * input.len() + j * m..c * input.len() + (j + 1) * m])
            .map(|y| y * y)
            .sum();
        let want = k.powi(2 * (j as i32 - 1));
        assert!(
            (energy / want - 1.0).abs() < 1e-9,
            "trip {j}: {energy} against {want}"
        );
    }
    assert_eq!(places.len(), input.len());
    assert!(places.iter().enumerate().all(|(n, &p)| p == n % CHUNK));
}

/// The frames a processor in the feedback adds to a trip are in the network the reverb says and
/// in its tail: the loop delay is the network's, a decay time is that of the longer trip, and the
/// declared tail is not shorter by the delay.
#[test]
fn the_loop_delay_is_stated_in_the_network_and_the_tail() {
    let mut reverb = fresh_fdn::<f32>(&FdnLayout::tuned(RATE, 8), &bands(3.0, 2.0, 1.0));
    let before = (
        reverb.tail(TAIL_FLOOR),
        reverb.finite_tail_ceiling(TAIL_FLOOR),
        reverb.network(),
    );
    assert_eq!(reverb.loop_delay(), Samples::ZERO);
    let delay = Samples::new(2_048);
    reverb.set_loop_delay(delay);
    let network = reverb.network();
    let Stage::Fdn(fdn) = &network.stages[0] else {
        panic!("one stage")
    };
    assert_eq!(fdn.loop_delay, delay);
    // The network's decay at DC is the slowest line's trip, `M + 2048` frames for the shortest, scaled.
    let [dc_before, _] = before.2.rt60().map(Option::unwrap);
    let [dc, _] = network.rt60().map(Option::unwrap);
    assert!(dc > dc_before);
    let slowest = fdn
        .lines
        .iter()
        .map(|l| {
            let trip = NonZeroUsize::new(l.length.get() + delay.get()).unwrap();
            l.absorption.rt60(trip, RATE)[0].unwrap()
        })
        .fold(0.0, |m, t| f64::max(m, t.get()));
    assert_eq!(dc.get(), slowest);
    let (Tail::Finite(now), Tail::Finite(was)) = (reverb.tail(TAIL_FLOOR), before.0) else {
        panic!("finite")
    };
    assert!(now.get() >= was.get() + delay.get(), "{now:?} {was:?}");
    let (Tail::Finite(now), Tail::Finite(was)) = (reverb.finite_tail_ceiling(TAIL_FLOOR), before.1)
    else {
        panic!("finite")
    };
    assert!(now.get() >= was.get() + delay.get());
    assert!(
        frames_of(reverb.tail(TAIL_FLOOR)) <= frames_of(reverb.finite_tail_ceiling(TAIL_FLOOR))
    );
}

/// The modulation adds its excursion to every trip of the tail: at depth 1 the tail is longer than at
/// depth 0 by at least the excursion, 9 frames at 48 kHz (8 frames at 44.1 kHz, rounded up), whatever the
/// size.
#[test]
fn the_modulation_lengthens_the_tail_by_its_excursion() {
    let l = FdnLayout::tuned(RATE, 8);
    for size in [0.0, 0.5, 1.0] {
        let flat = FdnControls {
            size: Mix::new(size).unwrap(),
            depth: Mix::DRY,
            ..controls(1.5, 0.5)
        };
        let deep = FdnControls {
            depth: Mix::WET,
            ..flat
        };
        let reverb = fresh_fdn::<f32>(&l, &flat);
        let (flat, deep) = (
            frames_of(reverb.tail_at(&flat, TAIL_FLOOR)),
            frames_of(reverb.tail_at(&deep, TAIL_FLOOR)),
        );
        assert!(deep >= flat + 9, "size {size}: {deep} against {flat}");
    }
}

/// A frozen reverb keeps the energy of what was in its lines: a burst of noise goes in, the reverb is
/// frozen with the input muted at once, and the energy of each of 100 windows of 16384 frames is within 2%
/// of the mean window's (the same bound as the lossless loop of unequal lines, whose loop it is), whatever
/// the decays asked for before: a 0.3 s decay would have lost 60 dB in the first window.
#[test]
fn a_frozen_loop_keeps_its_energy_whatever_the_decays_were() {
    let l = tuned(RATE, Matrix::Householder).with_width(ChannelCount::clamped(8));
    let mut reverb = fresh_fdn::<f64>(&l, &bands(0.5, 0.4, 0.3));
    let burst = noise(2_000, 5);
    run(&mut reverb, &burst, 500);
    reverb.set_frozen(true);
    reverb.jump_to_target();
    assert!(reverb.is_frozen());
    let window = 16_384;
    let out = run(&mut reverb, &vec![0.0; 100 * window], 4_096);
    let energy = |k: usize| -> f64 {
        out.iter()
            .flat_map(|c| &c[k * window..(k + 1) * window])
            .map(|y| y * y)
            .sum()
    };
    let mean = (0..100).map(energy).sum::<f64>() / 100.0;
    assert!(mean > 0.1, "the frozen loop sounds: {mean}");
    for k in 0..100 {
        assert!(
            (energy(k) / mean - 1.0).abs() < 0.02,
            "window {k}: {}",
            energy(k) / mean
        );
    }
}

/// While frozen the input is muted: noise fed in after the freeze leaves the output as it was without it,
/// bit for bit; and a thaw restores the controls kept (the decays taken while
/// frozen apply, and the input is heard again).
#[test]
fn a_frozen_reverb_mutes_its_input_and_a_thaw_restores_it() {
    let l = tuned(RATE, Matrix::Householder).with_width(ChannelCount::clamped(2));
    let burst = noise(1_000, 2);
    let more = noise(8_000, 3);
    let prepare = || {
        let mut r = fresh_fdn::<f64>(&l, &bands(2.0, 1.5, 1.0));
        run(&mut r, &burst, 500);
        r.set_frozen(true);
        r.jump_to_target();
        r
    };
    let with = run(&mut prepare(), &more, 500);
    let without = run(&mut prepare(), &vec![0.0; more.len()], 500);
    assert_eq!(with, without);
    // Thawing: the decays given while frozen are the ones in force afterwards, and the input is heard.
    let mut r = prepare();
    r.retarget(&bands(0.4, 0.3, 0.2)).unwrap();
    assert_eq!(r.tail(TAIL_FLOOR), Tail::Unbounded, "still frozen");
    r.set_frozen(false);
    assert!(!r.is_frozen());
    r.jump_to_target();
    let thawed = fresh_fdn::<f64>(&l, &bands(0.4, 0.3, 0.2));
    // The lines still carry what was fed at the longer decay and frozen; silenced, the figure is
    // that of the controls.
    assert!(r.tail(TAIL_FLOOR).samples() > thawed.tail(TAIL_FLOOR).samples());
    let mut silenced = r.clone();
    silenced.reset();
    assert_eq!(silenced.tail(TAIL_FLOOR), thawed.tail(TAIL_FLOOR));
    // The decays taken while frozen are in force: the loop's energy falls 60 dB in the 0.4 s asked.
    let silent = run(&mut r, &vec![0.0; 2 * 48_000], 4_800);
    let energy = |from: usize, to: usize| -> f64 {
        silent
            .iter()
            .flat_map(|c| &c[from..to])
            .map(|y| y * y)
            .sum()
    };
    assert!(energy(84_000, 96_000) < 1e-3 * energy(0, 12_000));
    // The input is heard again: an impulse into the emptied reverb sounds.
    r.reset();
    let heard = run(&mut r, &impulse(2_000), 500);
    assert!(heard[0].iter().any(|&y| y != 0.0));
}

/// A frozen reverb's tail is unbounded in `tail`, `tail_at` and the network it states, and an unfrozen
/// one answers its decays again.
#[test]
fn a_frozen_reverb_has_an_unbounded_tail() {
    let l = tuned(RATE, Matrix::Householder);
    let mut r = fresh_fdn::<f32>(&l, &bands(1.0, 0.8, 0.5));
    let finite = r.tail(TAIL_FLOOR);
    assert!(matches!(finite, Tail::Finite(_)));
    r.set_frozen(true);
    assert_eq!(r.tail(TAIL_FLOOR), Tail::Unbounded, "while the ramps move");
    r.jump_to_target();
    assert_eq!(r.tail(TAIL_FLOOR), Tail::Unbounded);
    assert_eq!(
        r.tail_at(&bands(1.0, 0.8, 0.5), TAIL_FLOOR),
        Tail::Unbounded
    );
    assert!(r.network().is_lossless());
    r.set_frozen(false);
    r.jump_to_target();
    assert_eq!(r.tail(TAIL_FLOOR), finite);
}

/// The echo density of a diagonal network scales with the size as the lengths do: its lines return every
/// `round(M (0.5 + size))` frames, so the output has `sum floor((W - 1) / M')` echoes in the first `W` frames,
/// exactly, and the shortest size has three times the density of the longest.
#[test]
fn the_size_scales_the_echo_density() {
    let lengths = [101usize, 149, 211, 251];
    let l = layout(&lengths, Matrix::Identity, 4);
    let window = 3_000;
    let mut counts = Vec::new();
    for size in [0.0, 0.5, 1.0] {
        let c = FdnControls {
            size: Mix::new(size).unwrap(),
            ..FdnControls::LOSSLESS
        };
        let out = run(&mut fresh_fdn::<f64>(&l, &c), &impulse(window), 1_000);
        let count: usize = out
            .iter()
            .map(|ch| ch.iter().filter(|&&y| y != 0.0).count())
            .sum();
        let want: usize = lengths
            .iter()
            .map(|&m| (window - 1) / (m as f64 * (0.5 + size)).round() as usize)
            .sum();
        assert_eq!(count, want, "size {size}");
        counts.push(count as f64);
    }
    let ratio = counts[0] / counts[2];
    assert!((ratio - 3.0).abs() < 0.2, "{ratio}");
}

/// The size leaves the reverberation time where the decays put it: every line's absorption is designed for
/// its own length, so the energy decay curve's T30 is the asked-for 1.5 s (within 5%) at the shortest and
/// the longest size alike.
#[test]
fn the_size_leaves_the_reverberation_time() {
    let l = tuned(RATE, Matrix::Householder).with_width(ChannelCount::clamped(1));
    for size in [0.0, 1.0] {
        let c = FdnControls {
            size: Mix::new(size).unwrap(),
            ..bands(1.5, 1.5, 1.5)
        };
        let h = run(&mut fresh_fdn::<f64>(&l, &c), &impulse(3 * 48_000), 4_800).remove(0);
        let curve = tutti_dsp_fixtures::schroeder_curve(&h);
        let t = tutti_dsp_fixtures::decay_time(
            &curve,
            RATE,
            tutti_units::Db::new(-5.0),
            tutti_units::Db::new(-35.0),
        )
        .unwrap();
        assert!((t / 1.5 - 1.0).abs() < 0.05, "size {size}: {t} s");
    }
}

/// `x` of `frames` frames of silence.
fn silence(frames: usize) -> Vec<f32> {
    vec![0.0; frames]
}

/// A render as bits, so that a NaN or a signed zero differs from another.
fn bits(out: &[Vec<f32>]) -> Vec<Vec<u32>> {
    out.iter()
        .map(|c| c.iter().map(|y| y.to_bits()).collect())
        .collect()
}

/// `advance(n)` leaves the reverb where `n` frames of silent input leave it, bit for bit: the next
/// block is the same as after the silence, from every place in a chunk, with the controls moving
/// (the ramps, a size that is still slewing and a modulation that is on), and two advances are one.
/// A reverb that is not advanced past 4,000 frames renders differently.
#[test]
fn advance_is_running_silence_bit_for_bit() {
    let l = FdnLayout::tuned(RATE, 8);
    let aim = FdnControls {
        size: Mix::new(0.95).unwrap(),
        depth: Mix::new(0.9).unwrap(),
        diffusion: Mix::new(0.6).unwrap(),
        rate: Hz::new(2.5),
        ..controls(0.6, 0.15)
    };
    let x: Vec<f32> = noise(6_000, 5).iter().map(|&v| v as f32).collect();
    for lead in [0, 17, 32, 45] {
        for n in [0, 1, 31, 32, 33, 95, 96, 97, 640, 1_000, 4_000, 20_001] {
            let mut ran = fresh_fdn::<f32>(&l, &controls(1.5, 0.3));
            ran.retarget(&aim).unwrap();
            run(&mut ran, &silence(lead), 480);
            let (mut jumped, mut split, mut idle) = (ran.clone(), ran.clone(), ran.clone());
            run(&mut ran, &silence(n), 480);
            jumped.advance(Samples::new(n));
            let part = n / 3;
            split.advance(Samples::new(part));
            split.advance(Samples::new(n - part));
            let want = bits(&run(&mut ran, &x, 480));
            let what = format!("lead {lead}, {n} frames");
            assert_eq!(bits(&run(&mut jumped, &x, 480)), want, "{what}");
            assert_eq!(bits(&run(&mut split, &x, 480)), want, "{what}, in two");
            if n >= 4_000 {
                assert_ne!(bits(&run(&mut idle, &x, 480)), want, "{what}: not advanced");
            }
        }
    }
}

/// `retarget_clamped` takes what `retarget` refuses as the controls the rules name: a decay at or under
/// zero, `-inf` or NaN is 50 ms, one past the layout's `MaxDecay` or `+inf` is that; a band longer than
/// the one below is that band's time; a rate that is NaN is 0.05 Hz and one at infinity is clamped
/// as any other. What `retarget` takes is taken as it does.
#[test]
fn retarget_clamped_moves_what_retarget_refuses_into_range() {
    let l = FdnLayout::tuned(RATE, 8);
    let top = MaxDecay::DEFAULT.get().get();
    let say = |c: &FdnControls| {
        let mut r = fresh_fdn::<f32>(&l, &FdnControls::DEFAULT);
        r.retarget_clamped(c);
        format!("{:?} {:?}", r.taken, r.decay)
    };
    let valid = |c: &FdnControls| {
        let mut r = fresh_fdn::<f32>(&l, &FdnControls::DEFAULT);
        r.retarget(c).unwrap();
        format!("{:?} {:?}", r.taken, r.decay)
    };
    let all = |t: f64| bands(t, t, t);
    for (asked, taken) in [
        (all(0.0), all(0.05)),
        (all(-3.0), all(0.05)),
        (all(f64::NEG_INFINITY), all(0.05)),
        (all(f64::NAN), all(0.05)),
        (all(f64::INFINITY), all(top)),
        (bands(1.0, 2.0, 0.5), bands(1.0, 1.0, 0.5)),
        (bands(2.0, 1.0, 3.0), bands(2.0, 1.0, 1.0)),
        (bands(0.4, 5.0, 7.0), bands(0.4, 0.4, 0.4)),
        (
            FdnControls {
                mid: None,
                ..bands(1.0, 1.0, 0.5)
            },
            bands(1.0, 1.0, 0.5),
        ),
        (
            FdnControls {
                rate: Hz::new(f64::NAN),
                ..FdnControls::DEFAULT
            },
            FdnControls {
                rate: Hz::new(0.05),
                ..FdnControls::DEFAULT
            },
        ),
        (
            FdnControls {
                rate: Hz::new(f64::INFINITY),
                ..FdnControls::DEFAULT
            },
            FdnControls {
                rate: Hz::new(5.0),
                ..FdnControls::DEFAULT
            },
        ),
        (
            FdnControls {
                rate: Hz::new(f64::NEG_INFINITY),
                ..FdnControls::DEFAULT
            },
            FdnControls {
                rate: Hz::new(0.05),
                ..FdnControls::DEFAULT
            },
        ),
    ] {
        let mut checked = fresh_fdn::<f32>(&l, &FdnControls::DEFAULT);
        assert!(checked.retarget(&asked).is_err(), "{asked:?} is refused");
        assert_eq!(say(&asked), valid(&taken), "{asked:?}");
    }
    assert_eq!(say(&all(1e9)), valid(&all(top)));
    for c in [
        FdnControls::DEFAULT,
        FdnControls::LOSSLESS,
        bands(3.0, 2.0, 0.1),
        FdnControls {
            low: None,
            ..bands(9.0, 2.0, 0.1)
        },
    ] {
        assert_eq!(say(&c), valid(&c), "{c:?}");
    }
}

/// A floor twice as deep takes more trips, under twice the frames (the first echo and the two frames
/// of a read are not doubled), and `tail_at` and the finite ceiling keep to it: the ceiling is past
/// every tail at the same floor.
#[test]
fn the_tail_follows_the_floor() {
    let deep = Db::new(-120.0);
    for matrix in [Matrix::Householder, Matrix::Identity] {
        let l = tuned(RATE, matrix);
        let reverb = fresh_fdn::<f32>(&l, &controls(1.5, 0.4));
        let (shallow, long) = (
            frames_of(reverb.tail(TAIL_FLOOR)),
            frames_of(reverb.tail(deep)),
        );
        assert!(shallow < long && long < 2 * shallow, "{shallow} {long}");
        assert_eq!(reverb.tail_at(&controls(1.5, 0.4), deep), reverb.tail(deep));
        let ceiling = reverb.finite_tail_ceiling(deep);
        assert!(frames_of(ceiling) >= long);
        assert!(frames_of(ceiling) > frames_of(reverb.finite_tail_ceiling(TAIL_FLOOR)));
    }
}

/// The figures worked out so far on this thread.
fn figures() -> usize {
    FIGURES.with(Cell::get)
}

/// What `tail` answers with nothing remembered; the count of figures does not see it.
fn fresh_tail<F: Float>(reverb: &FdnReverb<F>, floor: Db) -> Tail {
    let fresh = reverb.clone();
    fresh.memo.set(None);
    let before = figures();
    let tail = fresh.tail(floor);
    FIGURES.with(|n| n.set(before));
    tail
}

/// A `tail` asked again over the same controls, ramps and floor works the figure out once; a new
/// floor, a decay moving, a size moving or a loop delay works it out again; and every answer is the
/// one a reverb that remembers nothing gives, bit for bit.
#[test]
fn a_tail_asked_again_works_the_figure_out_once() {
    let l = tuned(RATE, Matrix::Householder);
    let mut reverb = fresh_fdn::<f32>(&l, &bands(2.0, 1.0, 0.5));
    let before = figures();
    let first = reverb.tail(TAIL_FLOOR);
    for _ in 0..1_000 {
        assert_eq!(reverb.tail(TAIL_FLOOR), first);
    }
    assert_eq!(figures() - before, 1);
    assert_eq!(first, fresh_tail(&reverb, TAIL_FLOOR));

    let before = figures();
    assert_eq!(
        reverb.tail(Db::new(-90.0)),
        fresh_tail(&reverb, Db::new(-90.0))
    );
    assert_eq!(figures() - before, 1);

    // A decay that moves is a new question every chunk, and each answer is the plain one.
    reverb.retarget(&bands(4.0, 3.0, 2.0)).unwrap();
    let silence = vec![0.0f32; 64];
    let mut asked = 0;
    while reverb.decay.iter().any(|d| d.is_moving()) {
        let before = figures();
        assert_eq!(reverb.tail(TAIL_FLOOR), fresh_tail(&reverb, TAIL_FLOOR));
        assert!(figures() - before <= 1);
        run(&mut reverb, &silence, 64);
        asked += 1;
        assert!(asked < 10_000);
    }
    assert!(asked > 1);
    let arrived = reverb.tail(TAIL_FLOOR);
    let before = figures();
    assert_eq!(reverb.tail(TAIL_FLOOR), arrived);
    assert_eq!(figures(), before);
    assert_eq!(
        arrived,
        fresh_fdn::<f32>(&l, &bands(4.0, 3.0, 2.0)).tail(TAIL_FLOOR)
    );

    // A loop delay is part of the trip.
    reverb.set_loop_delay(Samples::new(500));
    let delayed = reverb.tail(TAIL_FLOOR);
    assert_eq!(delayed, fresh_tail(&reverb, TAIL_FLOOR));
    assert_ne!(delayed, arrived);
}

/// With the lines' reads moving (depth 1 at 5 Hz and at a slow rate) the tail covers noise and a step at
/// -60 and -120 dB, for each mixing matrix and for the diffusion that mixes and the one that does not,
/// and it is longer than the tail at rest: a trip of a moving line is longer by its excursion, and
/// its read weighs more than one at a frame (the proof's factor `sqrt(1 + 2 slope)` a trip).
#[test]
fn the_tail_covers_the_ring_out_with_the_reads_moving() {
    for floor in [TAIL_FLOOR, Db::new(-120.0)] {
        for matrix in [Matrix::Householder, Matrix::Hadamard, Matrix::Identity] {
            for sweep in [0.5, 5.0] {
                let l = FdnLayout::tuned(RATE, 4).with_matrix(matrix.clone());
                let c = FdnControls {
                    depth: Mix::new(1.0).unwrap(),
                    rate: Hz::new(sweep),
                    ..controls(0.3, 0.1)
                };
                let mut reverb = fresh_fdn::<f32>(&l, &c);
                let Tail::Finite(tail) = reverb.tail(floor) else {
                    panic!("finite")
                };
                let rest = fresh_fdn::<f32>(&l, &controls(0.3, 0.1)).tail(floor);
                assert!(rest.samples() < Some(tail), "{matrix:?} {sweep}");
                let longest = l.lengths.iter().map(|m| m.get()).max().unwrap();
                for (name, input) in tail_stimuli(4 * longest) {
                    reverb.reset();
                    let mut x = input.clone();
                    x.resize(input.len() + tail.get() + 2 * longest, 0.0);
                    let out = run(&mut reverb, &x, 480);
                    assert_tail_covers(
                        &format!("{matrix:?} {sweep} Hz {floor:?}, {name}"),
                        &input,
                        tail.get(),
                        floor,
                        &[&out[0], &out[1]],
                    );
                }
            }
        }
    }
}

/// A loop whose modulation costs more per trip than the decay takes away has no proven tail: a decay
/// of 20 s through short lines whose reads moving at 5 Hz with a depth of 1 is `Unknown` (it falls, and the bound cannot say when), and the same decay at rest,
/// or at a depth of 0, is a finite tail.
#[test]
fn a_decay_the_modulation_out_runs_has_no_proven_tail() {
    let l = layout(&[131, 151, 173, 197], Matrix::Hadamard, 2);
    let long = bands(20.0, 20.0, 20.0);
    let moving = FdnControls {
        depth: Mix::new(1.0).unwrap(),
        rate: Hz::new(5.0),
        ..long
    };
    assert_eq!(
        fresh_fdn::<f32>(&l, &moving).tail(TAIL_FLOOR),
        Tail::Unknown
    );
    assert!(matches!(
        fresh_fdn::<f32>(&l, &long).tail(TAIL_FLOOR),
        Tail::Finite(_)
    ));
    assert_eq!(
        fresh_fdn::<f32>(&l, &long).tail_at(&moving, TAIL_FLOOR),
        Tail::Unknown
    );
}

/// The tail covers the worst input of each channel (the signs of the impulse response reversed) at -60
/// and -120 dB for short lines, with every line on one length (the trips of all lines coincide, which
/// the matrix adds up the most) and with a mix of lengths, the first cases with one output channel
/// that is not silent.
#[test]
fn the_tail_covers_the_worst_input_of_short_lines() {
    for floor in [TAIL_FLOOR, Db::new(-120.0)] {
        for (matrix, lengths, channels) in [
            (Matrix::Hadamard, [131usize; 4], 1),
            (Matrix::Householder, [131; 4], 1),
            (Matrix::Hadamard, [101, 131, 151, 173], 2),
            (Matrix::Reflection(reflection(4)), [101, 131, 151, 173], 2),
        ] {
            let l = layout(&lengths, matrix.clone(), 2);
            let c = controls(0.12, 0.04);
            let mut reverb = fresh_fdn::<f64>(&l, &c);
            let Tail::Finite(tail) = reverb.tail(floor) else {
                panic!("finite")
            };
            let mut strike = |x: &[f64]| {
                reverb.reset();
                run(&mut reverb, x, 480)
            };
            let h = strike(&tutti_dsp_fixtures::impulse::<f64>(2 * tail.get() + 1));
            tutti_dsp_fixtures::assert_tail_covers_worst_input(
                &format!("{matrix:?} {lengths:?} {floor:?}"),
                &[&h[0][..], &h[1][..]][..channels],
                tail.get(),
                floor,
                tail.get(),
                strike,
            );
        }
    }
}

/// `reverb` fed `burst` frames of noise and then silence in blocks of 480 frames: the frames of silence
/// until [`FdnReverb::is_at_rest`], which it is not at the burst's end. `None` if it is not within `limit`.
fn frames_to_rest(reverb: &mut FdnReverb<f32>, burst: usize, limit: usize) -> Option<usize> {
    let x: Vec<f32> = noise(burst, 21).iter().map(|&v| v as f32).collect();
    run(reverb, &x, 480);
    assert!(!reverb.is_at_rest());
    let silence = vec![0.0f32; 480];
    for blocks in 0..=limit / 480 {
        if reverb.is_at_rest() {
            return Some(blocks * 480);
        }
        let out = run(reverb, &silence, 480);
        assert!(out.iter().all(|c| c.iter().all(|y| y.is_finite())));
    }
    None
}

/// At its longest decay with the reads moving at 5 Hz and a depth of 1, an FDN comes to rest after
/// the sound stops: the loop falls 60 dB in a decay time, so from a full-scale burst to the level of
/// `negligible()` (1e-19, 380 dB under full scale) takes 380 / 60 decay times, a quarter more for the
/// loop's own gain over the input's and the burst's, and the longest line to empty. At 16 kHz with the
/// layout's longest decay of 2 s that is 6.33 * 2 * 1.25 * 16000 + 2 * longest frames; the figure is
/// the same at 48 kHz in decay times (about 15.8 s of silence at 2 s, 16.6 with the lines).
#[test]
fn an_fdn_at_its_longest_decay_with_modulation_comes_to_rest() {
    flush_denormals::with_no_denormals(|| {
        let rate = SampleRate::new(16_000.0).unwrap();
        let top = Seconds::new(2.0);
        for matrix in [Matrix::Householder, Matrix::Hadamard, Matrix::Identity] {
            let l = FdnLayout::tuned(rate, 4)
                .with_matrix(matrix.clone())
                .with_max_decay(MaxDecay::new(top).unwrap());
            let c = FdnControls {
                depth: Mix::new(1.0).unwrap(),
                rate: Hz::new(5.0),
                ..bands(top.get(), top.get(), top.get())
            };
            let mut reverb = FdnReverb::<f32>::new(&l, rate).unwrap();
            reverb.retarget(&c).unwrap();
            reverb.jump_to_target();
            let longest = l.lengths.iter().map(|m| m.get()).max().unwrap();
            let limit = (380.0 / 60.0 * top.get() * 1.25 * rate.get()) as usize + 2 * longest;
            let landed = frames_to_rest(&mut reverb, 2_000, limit);
            assert!(
                landed.is_some(),
                "{matrix:?}: not at rest in {limit} frames"
            );
            // At rest silence stays silence, to the bit, and the state stays 0.
            let out = run(&mut reverb, &vec![0.0f32; 4_800], 480);
            assert!(out.iter().all(|c| c.iter().all(|&y| y.to_bits() == 0)));
            assert!(reverb.is_at_rest());
            // Sound makes it not at rest and reset makes it at rest again.
            run(&mut reverb, &[1.0f32; 64], 64);
            assert!(!reverb.is_at_rest());
            reverb.reset();
            assert!(reverb.is_at_rest());
        }
    });
}

/// A reverb that skipped the silence after it came to rest (`advance` by the frames, the lines and
/// shelves untouched) renders a sound that returns to the bit what one that ran the silence renders,
/// with the reads moving and the decay ramping.
#[test]
fn an_fdn_that_skipped_its_rest_renders_the_bits_of_one_that_ran_it() {
    flush_denormals::with_no_denormals(|| {
        let rate = SampleRate::new(16_000.0).unwrap();
        let l = FdnLayout::tuned(rate, 4).with_max_decay(MaxDecay::new(Seconds::new(1.0)).unwrap());
        let c = FdnControls {
            depth: Mix::new(1.0).unwrap(),
            rate: Hz::new(3.0),
            ..bands(1.0, 1.0, 0.5)
        };
        let fresh_fdn = || {
            let mut r = FdnReverb::<f32>::new(&l, rate).unwrap();
            r.retarget(&c).unwrap();
            r.jump_to_target();
            r
        };
        let burst: Vec<f32> = noise(700, 5).iter().map(|&v| v as f32).collect();
        let again: Vec<f32> = noise(3_000, 6).iter().map(|&v| v as f32).collect();
        // A new control reaches the skipped one as it reaches the other.
        let c2 = bands(0.7, 0.7, 0.3);
        let (mut ran, mut skipped) = (fresh_fdn(), fresh_fdn());
        for r in [&mut ran, &mut skipped] {
            run(r, &burst, 480);
        }
        let silence = 200_000;
        let mut at_rest = None;
        for done in (0..silence).step_by(32) {
            if skipped.is_at_rest() {
                at_rest = Some(done);
                break;
            }
            run(&mut skipped, &[0.0f32; 32], 32);
        }
        let at_rest = at_rest.expect("it comes to rest");
        assert!(at_rest < silence);
        run(&mut ran, &vec![0.0f32; silence], 480);
        assert!(ran.is_at_rest());
        skipped.advance(Samples::new(silence - at_rest));
        for r in [&mut ran, &mut skipped] {
            r.retarget(&c2).unwrap();
        }
        assert_eq!(run(&mut ran, &again, 480), run(&mut skipped, &again, 480));
    });
}

/// The fraction of a cycle a modulation of `ten_thousandths / 10_000` Hz at `rate` frames a second
/// is at after `chunks` chunks of 32 frames, in integers, so with no rounding but the last division.
fn exact_phase(chunks: u64, ten_thousandths: u64, rate: u64) -> f64 {
    let cycle = u128::from(rate) * 10_000;
    let into = u128::from(chunks) * u128::from(ten_thousandths) * 32 % cycle;
    into as f64 / cycle as f64
}

/// How far apart two places in a cycle are, in cycles.
fn apart(a: f64, b: f64) -> f64 {
    let d = (a - b).abs();
    d.min(1.0 - d)
}

/// A reverb of 4 lines at `rate`, modulated at `sweep` Hz to the full depth.
fn swept(rate: u64, sweep: f64) -> FdnReverb<f64> {
    let rate = SampleRate::new(rate as f64).unwrap();
    let layout = FdnLayout::tuned(rate, 4).with_crossover([Hz::new(300.0), Hz::new(3_000.0)]);
    let mut reverb = FdnReverb::new(&layout, rate).unwrap();
    let c = FdnControls {
        depth: Mix::new(1.0).unwrap(),
        rate: Hz::new(sweep),
        ..controls(1.5, 0.3)
    };
    reverb.retarget(&c).unwrap();
    reverb.jump_to_target();
    reverb
}

/// The words of a reverb that the frames move by themselves, as bits.
fn places(r: &FdnReverb<f64>) -> (u64, Vec<u64>) {
    let words = r.base.iter().chain(&r.start[..]).chain(&r.end[..]);
    (r.phase.get(), words.map(|w| w.to_bits()).collect())
}

/// Over 2^20 + 7 frames, with the controls' ramps, a size's slew and the modulation in flight, one
/// `advance` leaves the phase, the lengths, the read spans and the next block with the bits that running
/// the silence leaves.
#[test]
fn advance_is_running_a_long_silence_bit_for_bit() {
    let aim = FdnControls {
        size: Mix::new(0.95).unwrap(),
        depth: Mix::new(0.7).unwrap(),
        diffusion: Mix::new(0.6).unwrap(),
        rate: Hz::new(1.2345),
        ..controls(0.6, 0.15)
    };
    let mut ran = swept(48_000, 0.7);
    ran.retarget(&aim).unwrap();
    let mut jumped = ran.clone();
    let n = (1 << 20) + 7;
    run(&mut ran, &vec![0.0; n], 4_096);
    jumped.advance(Samples::new(n));
    assert_eq!(places(&jumped), places(&ran));
    let x = noise(6_000, 5);
    let word =
        |out: Vec<Vec<f64>>| -> Vec<u64> { out.concat().iter().map(|y| y.to_bits()).collect() };
    assert_eq!(
        word(run(&mut jumped, &x, 480)),
        word(run(&mut ran, &x, 480))
    );
}

/// An hour and 2^40 chunks on, `advance` leaves the phase and the lengths where the chunks taken one at
/// a time leave them, bit for bit, and the phase within the stated `1e-5` cycles of the exact one.
#[test]
fn advance_places_the_modulation_by_the_count_of_chunks() {
    for (rate, sweep) in [(48_000, 12_345_u64), (8_000, 47_000)] {
        let hz = sweep as f64 / 10_000.0;
        let n = 172_800_000;
        let mut jumped = swept(rate, hz);
        let mut stepped = jumped.clone();
        jumped.advance(Samples::new(n));
        for _ in 0..n / CHUNK {
            stepped.drift(1);
        }
        assert_eq!(jumped.phase, stepped.phase, "{rate}");
        assert_eq!(jumped.base, stepped.base, "{rate}");
        for chunks in [(n / CHUNK) as u64, 1 << 40] {
            let mut r = swept(rate, hz);
            r.advance(Samples::new(chunks as usize * CHUNK));
            let at = <f64 as Real>::from_phase(r.phase);
            let far = apart(at, exact_phase(chunks, sweep, rate));
            assert!(far < 1e-5, "{rate}, {chunks} chunks: {far} cycles");
        }
    }
}

/// A new modulation rate goes on from the phase the old one reached: the chunks after it add its
/// step, run or skipped.
#[test]
fn a_new_modulation_rate_keeps_the_phase() {
    let mut r = swept(48_000, 0.7);
    r.advance(Samples::new(1_000 * CHUNK));
    let turns = |from: RunningPhase, to: RunningPhase| {
        to.get().wrapping_sub(from.get()) as f64 / 18_446_744_073_709_551_616.0
    };
    let before = r.phase;
    r.retarget(&FdnControls {
        rate: Hz::new(4.0),
        ..FdnControls::DEFAULT
    })
    .unwrap();
    assert_eq!(r.phase, before);
    run(&mut r, &[0.0; CHUNK], CHUNK);
    assert!((turns(before, r.phase) - 4.0 * 32.0 / 48_000.0).abs() < 1e-15);
    let before = r.phase;
    r.advance(Samples::new(100 * CHUNK));
    assert!((turns(before, r.phase) - 100.0 * 4.0 * 32.0 / 48_000.0).abs() < 1e-13);
}

/// `advance` takes constant time: half of every frame count there is comes back, which a walk of the
/// chunks would not.
#[test]
fn advance_of_any_count_returns() {
    let mut r = swept(48_000, 1.0);
    r.retarget(&controls(0.4, 0.2)).unwrap();
    r.advance(Samples::new(usize::MAX / 2));
    r.advance(Samples::new(usize::MAX / 2));
}

/// `reset` clears the signal alone: a reverb that ran sound, was reset and skipped is one that ran
/// as many frames of silence, bit for bit, wherever in a chunk the reset falls and with its
/// controls moving.
#[test]
fn reset_keeps_the_frames_the_chunks_fall_on() {
    let x: Vec<f64> = noise(3_000, 6).to_vec();
    for (sound, skipped) in [(17, 0), (61, 5), (17, 43), (61, 3_001)] {
        let modulated = |low, high| FdnControls {
            depth: Mix::new(0.5).unwrap(),
            rate: Hz::new(2.0),
            ..controls(low, high)
        };
        let moving = || {
            let mut r = fresh_fdn::<f64>(
                &layout(&[1_031, 1_327, 1_523, 1_871], Matrix::default(), 2),
                &modulated(2.0, 1.0),
            );
            r.retarget(&modulated(0.5, 0.3))
                .unwrap_or_else(|_| panic!("the controls"));
            r
        };
        let mut ran = moving();
        run(&mut ran, &vec![0.0; sound + skipped], 480);
        let mut reset = moving();
        run(&mut reset, &x[..sound], 480);
        reset.reset();
        reset.advance(Samples::new(skipped));
        assert_eq!(
            run(&mut reset, &x, 480),
            run(&mut ran, &x, 480),
            "{sound} {skipped}"
        );
    }
}

/// The lines filled at a long decay are still full when the decay is made short, so the figure
/// after the ramp still counts from the long one, until they are silent. One line of 401 frames
/// after 60 s rings past the figure of 0.2 s alone.
#[test]
fn the_tail_counts_what_an_earlier_longer_decay_left_in_the_lines() {
    for (lengths, matrix, from, to) in [
        (vec![401], Matrix::Identity, 60.0, 0.2),
        (vec![1031, 1327, 1523, 1801], Matrix::Householder, 8.0, 0.1),
    ] {
        let l =
            layout(&lengths, matrix, 1).with_max_decay(MaxDecay::new(Seconds::new(60.0)).unwrap());
        let mut reverb = fresh_fdn::<f64>(&l, &controls(from, from));
        run(&mut reverb, &vec![1.0; 2_800_000], 512);
        let before = FLOORS.map(|floor| reverb.tail(floor));
        reverb.retarget(&controls(to, to)).unwrap();
        assert_eq!(
            FLOORS.map(|floor| reverb.tail_at(&controls(to, to), floor)),
            before
        );
        run(&mut reverb, &[1.0; 2_000], 512);
        let stated = FLOORS.map(|floor| reverb.tail(floor));
        assert_covers("decay", stated, |x| run(&mut reverb, x, 512));
        assert_eq!(stated, before);
        let fresh = fresh_fdn::<f64>(&l, &controls(to, to)).tail(TAIL_FLOOR);
        // Fed at the long decay again, then one block of silence at whose end the lines are at
        // rest; then input again.
        reverb.retarget(&controls(from, from)).unwrap();
        run(&mut reverb, &[1.0; 4_000], 512);
        reverb.retarget(&controls(to, to)).unwrap();
        flush_denormals::with_no_denormals(|| {
            run(&mut reverb, &vec![0.0; 2_000_000], 2_000_000);
        });
        assert!(reverb.is_at_rest());
        assert_eq!(reverb.tail(TAIL_FLOOR), fresh);
        run(&mut reverb, &[1.0; 8], 8);
        assert_eq!(reverb.tail(TAIL_FLOOR), fresh);
    }
}

/// The size, the diffusion and the depth that ran are counted too: other lines, lines mixed or not
/// and a stopped modulation do not shorten the figure while the lines ring. Short lines under a
/// deep modulation ring longer by the figure than long ones.
#[test]
fn the_tail_counts_what_earlier_lines_mixing_and_modulation_did() {
    let tuned = tuned(RATE, Matrix::Householder);
    let short = layout(&[31, 37, 41, 43], Matrix::Householder, 1);
    let base = bands(1.0, 1.0, 1.0);
    let with = |size: Mix, diffusion: Mix, depth: Mix| FdnControls {
        size,
        diffusion,
        depth,
        ..base
    };
    let half = base.size;
    let (dry, wet) = (Mix::DRY, Mix::WET);
    for (l, earlier, later) in [
        (&tuned, with(wet, wet, dry), base),
        (&tuned, with(half, dry, dry), base),
        (&tuned, base, with(half, dry, dry)),
        (&tuned, with(half, wet, wet), base),
        (&short, with(dry, wet, wet), with(wet, wet, wet)),
    ] {
        let mut reverb = fresh_fdn::<f64>(l, &earlier);
        run(&mut reverb, &vec![1.0; 20_000], 512);
        let before = reverb.tail(TAIL_FLOOR).samples();
        reverb.retarget(&later).unwrap();
        reverb.jump_to_target();
        run(&mut reverb, &[1.0; 512], 512);
        let fresh = fresh_fdn::<f64>(l, &later).tail(TAIL_FLOOR).samples();
        let stated = reverb.tail(TAIL_FLOOR).samples();
        assert!(
            stated >= before && stated >= fresh,
            "{earlier:?} then {later:?}: {stated:?}"
        );
    }
}

/// One line of 401 frames filled at 60 s and frozen holds hundreds of times its input's peak, which
/// the figure after the thaw counts: that of 0.2 s alone is short of its ring-out.
#[test]
fn the_tail_after_a_thaw_covers_the_peak_the_line_holds() {
    let l = layout(&[401], Matrix::Identity, 1)
        .with_max_decay(MaxDecay::new(Seconds::new(60.0)).unwrap());
    let mut reverb = fresh_fdn::<f64>(&l, &controls(60.0, 60.0));
    run(&mut reverb, &vec![1.0; 2_800_000], 512);
    reverb.set_frozen(true);
    run(&mut reverb, &vec![1.0; 2_000], 512);
    reverb.retarget(&controls(0.2, 0.2)).unwrap();
    reverb.set_frozen(false);
    reverb.jump_to_target();
    let stated = FLOORS.map(|floor| reverb.tail(floor));
    assert_covers("thaw", stated, |x| run(&mut reverb, x, 512));
}

/// What a frozen loop mixed, or one that loses nothing piled up, is counted from the peak written to
/// the lines: with the lines' outputs far over the input's peak, the figure still covers them.
#[test]
fn the_tail_after_a_lossless_loop_covers_what_it_left_in_the_lines() {
    for freeze in [true, false] {
        let l = tuned(RATE, Matrix::Householder);
        let mut reverb = fresh_fdn::<f64>(&l, &bands(2.0, 2.0, 2.0));
        run(&mut reverb, &vec![1.0; 100_000], 512);
        if freeze {
            reverb.set_frozen(true);
        } else {
            reverb.retarget(&FdnControls::LOSSLESS).unwrap();
        }
        run(&mut reverb, &vec![1.0; 500_000], 512);
        reverb.set_frozen(false);
        reverb.retarget(&bands(0.2, 0.2, 0.2)).unwrap();
        run(&mut reverb, &[1.0; 2_000], 512);
        let stated = FLOORS.map(|floor| reverb.tail(floor));
        let fresh = fresh_fdn::<f64>(&l, &bands(0.2, 0.2, 0.2));
        assert!(
            stated[0].samples() > fresh.tail(TAIL_FLOOR).samples(),
            "{freeze}"
        );
        assert_covers("lossless", stated, |x| run(&mut reverb, x, 512));
    }
}
