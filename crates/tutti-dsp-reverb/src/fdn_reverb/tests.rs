use tutti_buffers::{Planes, PlanesMut};
use tutti_dsp_fixtures::{assert_tail_covers, dtft_magnitude, impulse, noise, tail_stimuli};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_units::Seconds;

use super::*;

const RATE: SampleRate = SampleRate::HZ_48000;

fn frames(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).unwrap()
}

fn layout(lengths: &[usize], matrix: Matrix, width: usize) -> FdnLayout {
    FdnLayout {
        lengths: lengths.iter().map(|&m| frames(m)).collect(),
        matrix,
        width: ChannelCount::clamped(width),
        max_decay: MaxDecay::DEFAULT,
    }
}

fn controls(low: f64, high: f64) -> FdnControls {
    FdnControls {
        low: Seconds::new(low),
        high: Seconds::new(high),
    }
}

fn build<F: Float + Lerp>(layout: &FdnLayout, c: &FdnControls) -> FdnReverb<F> {
    let mut reverb = FdnReverb::new(layout, RATE).unwrap();
    reverb.retarget(c).unwrap();
    reverb.jump_to_target();
    reverb
}

/// `x` through `reverb` in blocks of `block`, one vector per output channel.
fn run<F: Float + Lerp>(reverb: &mut FdnReverb<F>, x: &[F], block: usize) -> Vec<Vec<F>> {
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
    for matrix in [Matrix::Householder, Matrix::Hadamard, Matrix::Diagonal] {
        let mut reverb = build::<f64>(&layout(&[m; 8], matrix, 8), &FdnControls::LOSSLESS);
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

/// Lines of different lengths keep the energy too, though not every `M` frames: the energy of the
/// outputs over long windows (16384 frames, past the longest line) stays within 2% of the input's
/// share of a window, over 100 windows.
#[test]
fn a_lossless_loop_of_unequal_lines_keeps_its_energy() {
    for matrix in [Matrix::Householder, Matrix::Hadamard] {
        let l = FdnLayout {
            matrix,
            width: ChannelCount::clamped(8),
            ..FdnLayout::tuned(RATE, 8)
        };
        let mut reverb = build::<f64>(&l, &FdnControls::LOSSLESS);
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
/// response is read at 24 frequencies in the band; the slope of its mean energy between 0.2 s and
/// 0.9 s gives the time to fall 60 dB. The lines are designed to one pair of decay times, so the
/// time at a frequency is `-3 M / (fs log10 |H(w)|)`, which is the asked-for figure at DC and at
/// Nyquist and moves between them with the one-pole; the figure at the band's centre, from the
/// lines' [`Absorption::magnitude`], is the expected one, and the render is within 5% of it (the
/// damping adds `p / (1 - p)` frames to each trip, under 1%).
#[test]
fn each_band_decays_in_its_own_reverberation_time() {
    use core::f64::consts::PI;
    let l = layout(
        &[1_031, 1_327, 1_523, 1_801, 2_053, 2_287, 2_621, 2_999],
        Matrix::Householder,
        1,
    );
    let c = controls(3.0, 0.6);
    let mut reverb = build::<f64>(&l, &c);
    let h = run(&mut reverb, &impulse(48_000), 4_800).remove(0);
    let network = reverb.network();
    let Stage::Fdn(fdn) = &network.stages[0] else {
        panic!("one stage")
    };
    let [dc, nyquist] = network.rt60();
    assert!((dc.get() / 3.0 - 1.0).abs() < 1e-9 && (nyquist.get() / 0.6 - 1.0).abs() < 1e-8);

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
        (0.04 * PI, 0.03 * PI),
        (0.5 * PI, 0.02 * PI),
        (0.96 * PI, 0.03 * PI),
    ] {
        let fall = 10.0 * (band_energy(t1, centre, half) / band_energy(t2, centre, half)).log10();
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
                1.0 / t.get()
            })
            .sum::<f64>()
            / fdn.lines.len() as f64;
        let want = 1.0 / rate;
        assert!(
            (measured / want - 1.0).abs() < 0.05,
            "band at {centre:.3} rad: measured {measured:.3} s, expected {want:.3} s"
        );
    }
}

/// The reverb is the network of its lines: asked for 3 s and 0.6 s it says so, a decay past the layout's
/// longest is held to it, a lossless one is lossless with an unbounded tail, and the tail it declares
/// is the network's.
#[test]
fn the_reverb_is_an_instance_of_the_network_model() {
    let l = FdnLayout::tuned(RATE, 8);
    let mut reverb = build::<f32>(&l, &controls(3.0, 0.6));
    let n = reverb.network();
    assert_eq!(n.tail(), reverb.tail());
    let [dc, nyq] = n.rt60();
    assert!((dc.get() / 3.0 - 1.0).abs() < 1e-9 && (nyq.get() / 0.6 - 1.0).abs() < 1e-8);
    assert!(!n.is_lossless());
    reverb.retarget(&controls(100.0, 100.0)).unwrap();
    reverb.jump_to_target();
    assert!((reverb.network().rt60()[0].get() / 8.0 - 1.0).abs() < 1e-9);
    assert_eq!(reverb.tail(), reverb.tail_ceiling());
    reverb.retarget(&FdnControls::LOSSLESS).unwrap();
    reverb.jump_to_target();
    assert!(reverb.network().is_lossless());
    assert_eq!(reverb.tail(), Tail::Unbounded);
    // Moving from lossless to 2 s rings as the lossless one until it lands.
    reverb.retarget(&controls(2.0, 2.0)).unwrap();
    assert_eq!(reverb.tail(), Tail::Unbounded);
    reverb.jump_to_target();
    assert!(matches!(reverb.tail(), Tail::Finite(_)));
}

/// The decay times a control cannot have are refused by name and the reverb is left as it was; the
/// layouts that cannot be built are named.
#[test]
fn what_cannot_be_asked_or_built_is_refused() {
    let l = FdnLayout::tuned(RATE, 8);
    let mut reverb = build::<f32>(&l, &FdnControls::DEFAULT);
    let before = reverb.network();
    for bad in [0.0, -1.0, f64::NAN] {
        assert!(matches!(
            reverb.retarget(&controls(bad, 0.5)),
            Err(AbsorptionError::Decay(_))
        ));
    }
    assert!(matches!(
        reverb.retarget(&controls(1.0, 2.0)),
        Err(AbsorptionError::HighLongerThanLow { .. })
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

/// The declared tail covers the ring-out: an impulse, a full-scale noise burst and a full-scale
/// step (over the longest line) at two decays, with both mixing matrices and the diagonal one; past
/// it no frame is above the floor of the render's own peak.
#[test]
fn the_declared_tail_covers_the_ring_out() {
    let rate = RATE;
    for (matrix, lines) in [
        (Matrix::Householder, 8),
        (Matrix::Hadamard, 8),
        (Matrix::Diagonal, 4),
    ] {
        for c in [controls(0.4, 0.1), controls(1.5, 0.5)] {
            let l = FdnLayout {
                matrix,
                ..FdnLayout::tuned(rate, lines)
            };
            let mut reverb = build::<f32>(&l, &c);
            let Tail::Finite(tail) = reverb.tail() else {
                panic!("finite")
            };
            let longest = l.lengths.iter().map(|m| m.get()).max().unwrap();
            for (name, input) in tail_stimuli(4 * longest) {
                reverb.reset();
                let mut x = input.clone();
                x.resize(input.len() + tail.get() + 2 * longest, 0.0);
                let out = run(&mut reverb, &x, 480);
                let what = format!("{matrix:?} {c:?}, {name}");
                assert_tail_covers(
                    &what,
                    input.len(),
                    tail.get(),
                    TAIL_FLOOR,
                    &[&out[0], &out[1]],
                );
            }
        }
    }
}

/// Any cut of the stream renders the same bits, with the decay moving through it.
#[test]
fn any_block_size_gives_the_same_bits() {
    let x: Vec<f32> = noise(4_000, 4).iter().map(|&v| v as f32).collect();
    let render = |block: usize| {
        let mut r = build::<f32>(&FdnLayout::tuned(RATE, 8), &controls(1.0, 0.3));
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
        let mut reverb = build::<f32>(&l, &controls(2.0, 1.0));
        let mut x = vec![0.0f32; 900];
        x[400] = bad;
        run(&mut reverb, &x, 900);
        let probe = impulse::<f32>(6_000);
        let mut fresh = build::<f32>(&l, &controls(2.0, 1.0));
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
    let l = |matrix| layout(&[101, 149, 211, 251], matrix, 1);
    let echoes = |matrix| {
        let mut r = build::<f64>(&l(matrix), &FdnControls::LOSSLESS);
        let y = run(&mut r, &impulse(1_000), 1_000).remove(0);
        y.iter().filter(|&&s| s.abs() > 1e-12).count()
    };
    // Four lines' first echoes, then one echo of each line's own loop for a diagonal network.
    assert!(echoes(Matrix::Householder) > 2 * echoes(Matrix::Diagonal));
}
