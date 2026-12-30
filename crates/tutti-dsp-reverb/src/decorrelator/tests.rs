use tutti_buffers::{Planes, PlanesMut};
use tutti_dsp_fixtures::{dtft_magnitude, impulse, noise};

use super::*;

const RATE: SampleRate = SampleRate::HZ_48000;

fn fresh_decorrelator(width: usize, seed: u64) -> Decorrelator<f64> {
    Decorrelator::new(
        ChannelCount::clamped(width),
        RATE,
        VelvetDensity::DEFAULT,
        VelvetLength::new(tutti_units::Seconds::new(0.05)).unwrap(),
        seed,
    )
    .unwrap()
}

/// `x` (planar, one signal per channel) through the decorrelator in blocks of `block`.
fn run(d: &mut Decorrelator<f64>, x: &[f64], width: usize, block: usize) -> Vec<Vec<f64>> {
    let frames = x.len() / width;
    let w = ChannelCount::clamped(width);
    let mut out = vec![Vec::new(); width];
    for start in (0..frames).step_by(block) {
        let end = (start + block).min(frames);
        let n = end - start;
        let mut input = Vec::new();
        for c in 0..width {
            input.extend_from_slice(&x[c * frames + start..c * frames + end]);
        }
        let mut y = vec![0.0; width * n];
        d.process(
            &mut Block::new(
                Planes::new(&input, w).unwrap(),
                PlanesMut::new(&mut y, w).unwrap(),
            )
            .unwrap(),
        )
        .unwrap();
        for (c, o) in out.iter_mut().enumerate() {
            o.extend_from_slice(&y[c * n..(c + 1) * n]);
        }
    }
    out
}

/// The impulse response of every channel: the same input impulse on every channel.
fn responses(width: usize, seed: u64) -> Vec<Vec<f64>> {
    let mut d = fresh_decorrelator(width, seed);
    let frames = 2_600;
    let x: Vec<f64> = (0..width).flat_map(|_| impulse::<f64>(frames)).collect();
    run(&mut d, &x, width, 500)
}

/// Each channel keeps the power of white noise: the energy gain `sum h^2` of its filter is exactly one,
/// and by Parseval the mean of `|H|^2` over the whole spectrum with it.
#[test]
fn each_channels_filter_has_unit_energy_gain() {
    for (c, h) in responses(4, 9).iter().enumerate() {
        let energy: f64 = h.iter().map(|x| x * x).sum();
        assert!((energy - 1.0).abs() < 1e-12, "channel {c}: {energy}");
        // 1024 equally spaced frequencies: the mean of |H|^2 is the energy of a response shorter than 1024.
        let long = &h[..h.len().min(2_400)];
        let mean = (0..2_400)
            .map(|k| dtft_magnitude(long, core::f64::consts::TAU * f64::from(k) / 2_400.0).powi(2))
            .sum::<f64>()
            / 2_400.0;
        assert!(
            (mean - 1.0).abs() < 1e-9,
            "channel {c}: mean |H|^2 = {mean}"
        );
    }
}

/// The magnitude is flat where it is heard: in each of eight equal bands of the spectrum the mean of
/// `|H|^2` is within 1.5 dB of one, for four channels (a decaying sparse sequence has no coloured
/// band; a sparse comb of few pulses would).
#[test]
fn the_magnitude_is_flat_in_every_band() {
    for (c, h) in responses(4, 21).iter().enumerate() {
        for band in 0..8 {
            let mean = (0..300)
                .map(|k| {
                    let w = core::f64::consts::PI
                        * (f64::from(band) + (f64::from(k) + 0.5) / 300.0)
                        / 8.0;
                    dtft_magnitude(h, w).powi(2)
                })
                .sum::<f64>()
                / 300.0;
            let db = 10.0 * mean.log10();
            assert!(db.abs() < 1.5, "channel {c}, band {band}: {db} dB");
        }
    }
}

/// Two channels are decorrelated. The zero-lag inner product of two filters is the correlation of
/// their outputs to one white input, and the energy of each is one, so it is a correlation
/// coefficient. For independent sequences with one pulse placed uniformly in each period of `Td` frames
/// its mean square is `sum_k w_k^2 / Td` for the energy weights `w_k` of the envelope, `(1 - r) / (1 +
/// r) / Td` with `r = 10^(-6 / N)` for `N` pulses: 0.0029 here (`N = 100`, `Td = 24`), a coefficient
/// of 0.054. Over the 28 pairs of eight channels the root mean square is within 1.5 times that and no
/// pair is past 0.25; and the sample correlation of the rendered outputs to 200000 frames of white
/// noise is the filters' to within 0.02.
#[test]
fn the_channels_are_decorrelated() {
    let h = responses(8, 33);
    let (n, td) = (100.0f64, 24.0);
    let r = 10.0f64.powf(-6.0 / n);
    let expected = ((1.0 - r) / (1.0 + r) / td).sqrt();
    let mut squares = 0.0;
    for a in 0..8 {
        for b in a + 1..8 {
            let inner: f64 = h[a].iter().zip(&h[b]).map(|(x, y)| x * y).sum();
            assert!(inner.abs() < 0.25, "channels {a} and {b}: {inner}");
            squares += inner * inner;
        }
    }
    let rms = (squares / 28.0).sqrt();
    assert!(rms < 1.5 * expected, "rms {rms}, expected {expected}");
    let frames = 200_000;
    let mono = noise(frames, 77);
    let x: Vec<f64> = (0..3).flat_map(|_| mono.clone()).collect();
    let mut d = fresh_decorrelator(3, 33);
    let y = run(&mut d, &x, 3, 4_096);
    // Channel `c` of this decorrelator is the same sequence as channel `c` of the 8-wide one.
    for (a, b) in [(0usize, 1usize), (0, 2), (1, 2)] {
        let dot = |p: &[f64], q: &[f64]| p.iter().zip(q).map(|(x, y)| x * y).sum::<f64>();
        let skip = 3_000;
        let (pa, pb) = (&y[a][skip..], &y[b][skip..]);
        let rho = dot(pa, pb) / (dot(pa, pa) * dot(pb, pb)).sqrt();
        let inner: f64 = h[a].iter().zip(&h[b]).map(|(x, y)| x * y).sum();
        assert!(
            (rho - inner).abs() < 0.02,
            "channels {a}, {b}: measured {rho}, filters {inner}"
        );
    }
}

/// Block size does not matter, and a block of another width is refused.
#[test]
fn any_cut_gives_the_same_bits_and_a_wrong_width_is_refused() {
    let x: Vec<f64> = (0..2).flat_map(|c| noise(5_000, 40 + c)).collect();
    let whole = run(&mut fresh_decorrelator(2, 5), &x, 2, 5_000);
    for block in [1, 64, 999] {
        assert_eq!(
            run(&mut fresh_decorrelator(2, 5), &x, 2, block),
            whole,
            "block {block}"
        );
    }
    let mut d = fresh_decorrelator(2, 5);
    let mut out = [0.0; 3];
    let err = d
        .process(&mut Block::new(Planes::mono(&[0.0; 3]), PlanesMut::mono(&mut out)).unwrap())
        .unwrap_err();
    assert!(matches!(err, BlockMismatch::Input { .. }));
}

/// The tail is the latest tap and a NaN leaves after it.
#[test]
fn the_tail_is_the_latest_tap_and_a_non_finite_input_leaves() {
    let mut d = fresh_decorrelator(2, 5);
    let Tail::Finite(tail) = d.tail(tutti_units::Db::new(-60.0)) else {
        panic!("finite")
    };
    let latest = (0..2)
        .map(|c| {
            d.sequence(c)
                .unwrap()
                .pulses()
                .last()
                .unwrap()
                .position
                .get()
        })
        .max()
        .unwrap();
    assert_eq!(tail.get(), latest + 1);
    let frames = 3_000;
    let mut x = vec![0.0; 2 * frames];
    x[10] = f64::NAN;
    let y = run(&mut d, &x, 2, frames);
    assert!(y[0][10..10 + tail.get()].iter().any(|v| v.is_nan()));
    assert!(
        y.iter()
            .all(|c| c[10 + tail.get()..].iter().all(|&v| v == 0.0))
    );
}

/// The density is at most the rate: past it the constructor names the error, and at it every frame of
/// the length holds an impulse, so the response has as many nonzero frames as the length has frames.
#[test]
fn a_density_past_the_rate_is_refused_and_one_at_the_rate_fills_every_frame() {
    let rate = SampleRate::new(8_000.0).unwrap();
    let length = VelvetLength::new(tutti_units::Seconds::new(0.05)).unwrap();
    let density = |hz: f64| VelvetDensity::new(tutti_units::Hz::new(hz)).unwrap();
    let with_density =
        |hz: f64| Decorrelator::<f64>::new(ChannelCount::MONO, rate, density(hz), length, 3);
    assert_eq!(
        with_density(10_000.0).unwrap_err(),
        VelvetNoiseError::DensityPastRate {
            density: density(10_000.0),
            rate
        }
    );
    let mut full = with_density(8_000.0).unwrap();
    let x = impulse::<f64>(1_000);
    let h = &run(&mut full, &x, 1, 1_000)[0];
    // 0.05 s at 8 kHz: 400 frames, an impulse on each.
    assert_eq!(h.iter().filter(|y| **y != 0.0).count(), 400);
}

/// Every density with a length under one of its periods makes a filter of one impulse inside the
/// length: unit gain, and no sample that is not finite.
#[test]
fn a_filter_shorter_than_one_pulse_period_passes_its_input_at_unit_gain() {
    for (density, length) in [(1.0, 0.001), (1.0, 1e-6), (2_000.0, 1e-6)] {
        for seed in 0..8 {
            let mut d = Decorrelator::<f32>::new(
                ChannelCount::MONO,
                SampleRate::HZ_48000,
                VelvetDensity::new(tutti_units::Hz::new(density)).unwrap(),
                VelvetLength::new(tutti_units::Seconds::new(length)).unwrap(),
                seed,
            )
            .unwrap();
            let input = [0.5f32; 128];
            let mut output = [0.0f32; 128];
            let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
            d.process(&mut block).unwrap();
            assert!(
                output[48..].iter().all(|y| y.abs() == 0.5),
                "{density} for {length} s, seed {seed}: {:?}",
                &output[48..52]
            );
        }
    }
}
