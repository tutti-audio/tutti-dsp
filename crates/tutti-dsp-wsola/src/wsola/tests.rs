use tutti_dsp_fixtures::{impulse, noise, sine};
use tutti_test_support::range_contract::{RangeContract, check_range_contract};
use tutti_units::{Hz, SampleRate};

use super::*;

const RATE: SampleRate = SampleRate::HZ_48000;

fn layout(grain: usize, tolerance: usize) -> WsolaLayout {
    WsolaLayout::new(GrainLength::new(grain).unwrap(), Samples::new(tolerance)).unwrap()
}

fn stretch(r: f64) -> StretchFactor {
    StretchFactor::new(r).unwrap()
}

/// All of `x` through `stretcher`, asking `block` output frames a call and giving the rest of the input
/// each time; stops when the input has run out. Returns the output produced.
fn run<F: Float>(stretcher: &mut Wsola<F>, x: &[F], block: usize) -> Vec<F> {
    let mut out = Vec::new();
    let mut at = 0;
    loop {
        let mut chunk = vec![F::ZERO; block];
        let counts = stretcher
            .process(Planes::mono(&x[at..]), PlanesMut::mono(&mut chunk))
            .unwrap();
        at += counts.consumed.get();
        out.extend_from_slice(&chunk[..counts.produced.get()]);
        if counts.produced.get() < block {
            return out;
        }
    }
}

fn stretched(r: f64, grain: usize, tolerance: usize, x: &[f64]) -> Vec<f64> {
    let mut s = Wsola::<f64>::new(ChannelCount::MONO, &layout(grain, tolerance));
    s.retarget(stretch(r));
    run(&mut s, x, 4_800)
}

/// **A stretch of one reproduces the input after the latency.** White noise (no two cuts alike, so the
/// search stays at offset 0), a sine (every period an equal match) and a mix, in both floats: the
/// output at frame `latency + n` is the input at `n` to the rounding of the window's two halves
/// (1e-12 in `f64`, 1e-5 in `f32`), and the frames before are silence, for any cut of the output.
#[test]
fn a_stretch_of_one_is_the_input_after_the_latency() {
    let signals: [Vec<f64>; 3] = [
        noise(20_000, 3),
        sine(20_000, Hz::new(1_000.0), RATE),
        sine(20_000, Hz::new(440.0), RATE)
            .iter()
            .zip(noise(20_000, 9))
            .map(|(a, b)| a + 0.3 * b)
            .collect(),
    ];
    for x in &signals {
        for block in [4_800, 1_000, 77] {
            let mut s = Wsola::<f64>::new(ChannelCount::MONO, &layout(512, 100));
            let latency = s.latency().get().get();
            assert_eq!(latency, 612);
            let y = run(&mut s, x, block);
            assert!(y.len() > x.len() - 2_000, "{}", y.len());
            assert!(y[..latency].iter().all(|&v| v == 0.0));
            for n in 0..y.len() - latency {
                assert!(
                    (y[latency + n] - x[n]).abs() < 1e-12,
                    "block {block}, frame {n}"
                );
            }
        }
        let x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        let mut s = Wsola::<f32>::new(ChannelCount::MONO, &layout(512, 100));
        let latency = s.latency().get().get();
        let y = run(&mut s, &x32, 999);
        for n in 0..y.len() - latency {
            assert!((y[latency + n] - x32[n]).abs() < 1e-5);
        }
    }
}

/// The frequency of `y` over `from..to` from its upward zero crossings, each placed by linear
/// interpolation: `(crossings - 1) / (last - first)` a frame, in hertz.
fn crossing_frequency(y: &[f64], from: usize, to: usize) -> f64 {
    let mut times = Vec::new();
    for n in from..to - 1 {
        if y[n] <= 0.0 && y[n + 1] > 0.0 {
            times.push(n as f64 + (-y[n]) / (y[n + 1] - y[n]));
        }
    }
    (times.len() - 1) as f64 / (times[times.len() - 1] - times[0]) * RATE.get()
}

/// **A sine stretched by `r` keeps its frequency and its length scales by `r`.** A 1 kHz sine of one
/// second at stretches from a third to four: the frequency measured from the zero crossings of the
/// steady part is 1 kHz to 0.2% (the joins are in phase), and the output is `r` times as long to within
/// a grain: the grains that the input reaches are `K = floor((N_in - T - N... ) / Ha) + 1`, so
/// `|length - r N_in| <= N / 2` (the output advances half a grain a grain).
#[test]
fn a_sine_stretched_keeps_its_frequency_and_its_length_scales() {
    let x = sine(48_000, Hz::new(1_000.0), RATE);
    for r in [0.25, 0.5, 0.8, 1.25, 2.0, 3.0, 4.0] {
        let y = stretched(r, 1_024, 256, &x);
        let length = y.len() as f64;
        assert!(
            (length - r * x.len() as f64).abs() <= 512.0 + 2.0,
            "stretch {r}: {length} frames from {}",
            x.len()
        );
        let f = crossing_frequency(&y, 4_000, y.len() - 4_000);
        assert!((f / 1_000.0 - 1.0).abs() < 0.002, "stretch {r}: {f} Hz");
    }
}

/// The search is what keeps the joins in phase: a sine of 1000 Hz (a period of 48 frames) stretched by
/// 512 / 488, so that the input advances 488 frames a grain while the output advances 512, which is 24
/// frames, half a period, out of phase at every join. With a tolerance the grains are moved onto the
/// phase and the level is steady (the rms of every 96 frames within 3% of the mean); with none (plain
/// overlap-add) the grains cancel at their joins and the level moves by more than 30%.
#[test]
fn the_search_keeps_the_joins_in_phase() {
    let x = sine(48_000, Hz::new(1_000.0), RATE);
    let spread = |tolerance: usize| {
        let y = stretched(512.0 / 488.0, 1_024, tolerance, &x);
        let levels: Vec<f64> = y[4_000..y.len() - 4_000]
            .chunks(96)
            .filter(|c| c.len() == 96)
            .map(|c| (c.iter().map(|v| v * v).sum::<f64>() / 96.0).sqrt())
            .collect();
        let mean = levels.iter().sum::<f64>() / levels.len() as f64;
        levels
            .iter()
            .map(|l| (l / mean - 1.0).abs())
            .fold(0.0, f64::max)
    };
    assert!(spread(256) < 0.03, "with the search: {}", spread(256));
    assert!(spread(0) > 0.3, "without: {}", spread(0));
}

/// **A transient is reproduced sharp, in place and without a pre-echo.** A single click (one frame) in
/// silence, stretched by `r`. A phase vocoder spreads a click over its window; this stretcher copies
/// the input's samples, so each copy of the click is one frame wide (all its energy in that frame). The
/// test pins what the algorithm guarantees and states what it does not:
///
/// - at a stretch of one the click is heard exactly once, at frame `latency + click`, and nothing else
///   sounds;
/// - at any stretch nothing sounds before the earliest place a grain that holds the click can put it,
///   `r (click - N - T)` (no pre-echo), and every copy is one frame of the click's own value times
///   the grain window, never a smear;
/// - the copies are as many as the grains that cover the click, at most `ceil(2 r) + 1` (a grain
///   advances `N / (2 r)` frames of input and is `N` long): a click that sits in the overlap of several
///   grains is repeated, which is overlap-add's own artifact, and one that falls in the gap a
///   stretch under one leaves between two grains' windows is attenuated to the window's value there.
#[test]
fn a_transient_is_one_sharp_click_in_place_at_unity_and_never_smeared() {
    let (grain, tolerance, click) = (512, 64, 6_000);
    let mut x = vec![0.0; 16_000];
    x[click] = 1.0;
    let latency = grain + tolerance;

    // Unity: once, in place.
    let y = stretched(1.0, grain, tolerance, &x);
    let at: Vec<usize> = (0..y.len()).filter(|&n| y[n].abs() > 1e-9).collect();
    assert_eq!(at, [latency + click]);
    assert!((y[latency + click] - 1.0).abs() < 1e-12);

    for r in [0.5, 0.8, 1.3, 2.0, 3.0] {
        let y = stretched(r, grain, tolerance, &x);
        let at: Vec<usize> = (0..y.len()).filter(|&n| y[n].abs() > 1e-9).collect();
        // Every sounding frame is the click alone: the neighbours of a copy are silent, so there is no
        // spread; each copy is a window value, at most 1.
        for &n in &at {
            assert!(
                y[n] > 0.0 && y[n] <= 1.0 + 1e-12,
                "stretch {r}: {} at {n}",
                y[n]
            );
            assert!(
                at.iter().filter(|&&m| m + 1 == n || n + 1 == m).count() == 0,
                "stretch {r}: the copy at {n} has a neighbour"
            );
        }
        let first = at[0] as f64;
        let earliest = r * (click as f64 - (grain + tolerance) as f64);
        assert!(
            first >= earliest - 1.0,
            "stretch {r}: pre-echo at {first}, earliest {earliest}"
        );
        assert!(
            at.len() <= (2.0 * r).ceil() as usize + 1,
            "stretch {r}: {} copies",
            at.len()
        );
        assert!(!at.is_empty(), "stretch {r}: the click was lost");
    }
}

/// The same bits however the stream is cut into calls, at a stretch that holds: the whole input in one
/// call, in blocks of 977 output frames and in blocks of 1.
#[test]
fn any_cut_of_the_stream_gives_the_same_bits() {
    let x = noise(12_000, 5);
    for r in [0.7, 1.0, 1.6] {
        let whole = stretched_with(r, &x, 40_000);
        for block in [977, 1, 512] {
            assert_eq!(
                stretched_with(r, &x, block),
                whole,
                "stretch {r}, block {block}"
            );
        }
    }
}

fn stretched_with(r: f64, x: &[f64], block: usize) -> Vec<f64> {
    let mut s = Wsola::<f64>::new(ChannelCount::MONO, &layout(256, 40));
    s.retarget(stretch(r));
    run(&mut s, x, block)
}

/// Channels are cut together: a stereo stream whose right channel is the left inverted stays so, bit for bit.
#[test]
fn the_channels_are_cut_at_one_place() {
    let left = noise(6_000, 8);
    let mut planar = left.clone();
    planar.extend(left.iter().map(|v| -v));
    let mut s = Wsola::<f64>::new(ChannelCount::STEREO, &layout(256, 40));
    s.retarget(stretch(1.4));
    let mut out = vec![0.0; 2 * 3_000];
    let counts = s
        .process(
            Planes::new(&planar, ChannelCount::STEREO).unwrap(),
            PlanesMut::new(&mut out, ChannelCount::STEREO).unwrap(),
        )
        .unwrap();
    assert_eq!(counts.produced.get(), 3_000);
    let (l, r) = out.split_at(3_000);
    assert!(l.iter().any(|&v| v != 0.0));
    assert!(l.iter().zip(r).all(|(a, b)| *a == -*b));
}

/// A NaN in the input is passed on in the grains that hold it and leaves nothing behind: past the ring's
/// worth of frames, every output frame is finite again and bounded by the input's peak, with no reset.
#[test]
fn a_non_finite_input_does_not_latch() {
    for bad in [f64::NAN, f64::INFINITY] {
        let mut x = sine(30_000, Hz::new(300.0), RATE);
        x[1_000] = bad;
        let mut s = Wsola::<f64>::new(ChannelCount::MONO, &layout(512, 100));
        s.retarget(stretch(1.5));
        let y = run(&mut s, &x, 4_800);
        assert!(
            y.iter().any(|v| !v.is_finite()),
            "the bad frame is passed on"
        );
        let from = (1_000.0 * 1.5) as usize + 4 * 512 + 2_000;
        assert!(
            y[from..].iter().all(|v| v.is_finite() && v.abs() < 1.5),
            "{bad}"
        );
    }
}

/// When the input runs out the output is written as far as it reaches and the rest is silence.
#[test]
fn a_short_input_leaves_the_rest_silent() {
    let x = sine(3_000, Hz::new(500.0), RATE);
    let mut s = Wsola::<f64>::new(ChannelCount::MONO, &layout(256, 32));
    let mut out = vec![9.0; 10_000];
    let counts = s
        .process(Planes::mono(&x), PlanesMut::mono(&mut out))
        .unwrap();
    assert_eq!(counts.consumed.get(), 3_000);
    let produced = counts.produced.get();
    assert!(produced > 2_000 && produced < 10_000, "{produced}");
    assert!(out[produced..].iter().all(|&v| v == 0.0));
}

/// A `reset` starts the stream again: the same input gives the same output.
#[test]
fn a_reset_starts_the_stream_again() {
    let x = noise(8_000, 2);
    let mut s = Wsola::<f64>::new(ChannelCount::MONO, &layout(256, 40));
    s.retarget(stretch(1.2));
    let first = run(&mut s, &x, 1_000);
    s.reset();
    assert_eq!(run(&mut s, &x, 1_000), first);
}

#[test]
fn what_is_refused_is_refused_by_name() {
    let grain = GrainLength::new(64).unwrap();
    assert_eq!(
        WsolaLayout::new(grain, Samples::new(65)).unwrap_err(),
        WsolaError::Tolerance {
            tolerance: Samples::new(65),
            grain: 64
        }
    );
    assert!(WsolaLayout::new(grain, Samples::new(64)).is_ok());
    let mut s = Wsola::<f32>::new(ChannelCount::STEREO, &layout(64, 8));
    let mono = [0.0f32; 64];
    let mut out = [0.0f32; 128];
    assert_eq!(
        s.process(
            Planes::mono(&mono),
            PlanesMut::new(&mut out, ChannelCount::STEREO).unwrap()
        )
        .unwrap_err(),
        BlockMismatch::Input {
            expected: ChannelCount::STEREO,
            found: ChannelCount::MONO
        }
    );
    let stereo = [0.0f32; 128];
    assert_eq!(
        s.process(
            Planes::new(&stereo, ChannelCount::STEREO).unwrap(),
            PlanesMut::mono(&mut out)
        )
        .unwrap_err(),
        BlockMismatch::Output {
            expected: ChannelCount::STEREO,
            found: ChannelCount::MONO
        }
    );
}

#[test]
fn a_grain_length_keeps_the_range_checked_shape() {
    check_range_contract(&RangeContract {
        new: GrainLength::new,
        get: GrainLength::get,
        valid: &[16, 64, 1_024, 16_384],
        invalid: &[0, 8, 15, 17, 1_025, 16_386, 20_000],
    });
}

/// The click of an impulse input comes out at the latency (a helper's own check of `impulse`).
#[test]
fn an_impulse_comes_out_at_the_latency() {
    let mut s = Wsola::<f64>::new(ChannelCount::MONO, &layout(128, 16));
    let latency = s.latency().get().get();
    let y = run(&mut s, &impulse::<f64>(2_000), 500);
    assert_eq!(y.iter().position(|&v| v.abs() > 1e-9), Some(latency));
}

/// A stretch that jumps between the two ends of its range every call never stalls the ring: the
/// stream always finds room for the frames the next grain reads, and everything it writes is finite,
/// over 200 calls of noise.
#[test]
fn a_stretch_that_jumps_across_its_range_never_stalls() {
    let x = noise(1_500_000, 12);
    let mut s = Wsola::<f64>::new(ChannelCount::MONO, &layout(256, 64));
    let (mut at, mut total) = (0, 0);
    for call in 0..200 {
        s.retarget(stretch(if call % 2 == 0 { 0.25 } else { 4.0 }));
        let mut out = vec![0.0; 300 + 7 * call];
        let counts = s
            .process(Planes::mono(&x[at..]), PlanesMut::mono(&mut out))
            .unwrap();
        assert_eq!(counts.produced.get(), out.len(), "call {call}");
        assert!(out.iter().all(|v| v.is_finite()));
        at += counts.consumed.get();
        total += counts.produced.get();
    }
    assert!(total > 60_000 && at > 20_000, "{total} {at}");
}

/// A template cut from the region is found where it was cut, with the score of an exact match, the
/// root of the template's energy, for candidate counts under, at and past a group of `LANES`.
#[test]
fn a_planted_template_scores_the_root_of_its_energy_where_it_was_cut() {
    let template = noise(48, 11);
    let energy: f64 = template.iter().map(|v| v * v).sum();
    for candidates in [1, LANES - 1, LANES, 2 * LANES + 5] {
        let mut scores = vec![0.0; candidates];
        for at in 0..candidates {
            let mut region = vec![0.0; template.len() + candidates - 1];
            region[at..at + template.len()].copy_from_slice(&template);
            correlate(&template, &region, &mut scores);
            let found = scores[at];
            assert!((found - energy.sqrt()).abs() <= 1e-12, "{at}: {found}");
            assert!(scores.iter().all(|&v| v <= found), "{at}: {scores:?}");
        }
    }
}

/// A silent candidate scores 0, one that holds a NaN scores as silence does, and one that holds an
/// infinity scores negative infinity.
#[test]
fn a_candidate_that_is_silent_or_not_finite_has_its_score() {
    let template = [1.0, -1.0];
    for candidates in [3, LANES + 3] {
        for (poison, score) in [(f64::NAN, 0.0), (f64::INFINITY, f64::NEG_INFINITY)] {
            let at = candidates - 2;
            let mut region = vec![0.0; template.len() + candidates - 1];
            region[at] = poison;
            let mut scores = vec![1.0; candidates];
            correlate(&template, &region, &mut scores);
            for (j, &v) in scores.iter().enumerate() {
                let want = if j == at || j + 1 == at { score } else { 0.0 };
                assert_eq!(v, want, "{poison} of {candidates}: candidate {j}");
            }
        }
    }
}
