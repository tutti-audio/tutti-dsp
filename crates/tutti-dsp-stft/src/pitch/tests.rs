use std::collections::VecDeque;

use tutti_buffers::{ChannelCount, Planes, PlanesMut};
use tutti_dsp_fixtures::{impulse, noise, sine};
use tutti_dsp_window::CosineWindow;
use tutti_test_support::range_contract::{RangeContract, check_range_contract};
use tutti_units::{Db, Hz, SampleRate, Samples, StretchFactor, Tail};

use super::*;
use crate::testing::{RATE, measured_frequency};
use crate::{HopSize, StftGeometry, WindowLength};

fn geometry(length: usize, hop: usize) -> ColaGeometry {
    ColaGeometry::try_from(
        StftGeometry::new(
            SampleRate::new(RATE).unwrap(),
            WindowLength::new(Samples::new(length)).unwrap(),
            HopSize::new(Samples::new(hop)).unwrap(),
        )
        .with_window(CosineWindow::HANN),
    )
    .unwrap()
}

/// What a push-driven loop met: the calls whose input ran short, and the worst shortfall.
#[derive(Debug, Default)]
struct Starvation {
    short: usize,
    worst: usize,
}

/// The review's loop: `blocks` blocks of 256 input frames arrive, the caller asks for
/// `256 * stretch` output frames of each (the fraction carried to the next block) and `input_needed`
/// says what that takes. `schedule` gives the controls of each block.
fn push(
    shifter: &mut PitchShifter<f32>,
    blocks: usize,
    mut schedule: impl FnMut(usize) -> (f64, f64),
) -> Starvation {
    let mut fifo: VecDeque<f32> = VecDeque::new();
    let (mut carry, mut at) = (0.0f64, 0usize);
    let mut result = Starvation::default();
    for block in 0..blocks {
        let (stretch, cents) = schedule(block);
        shifter.retarget(
            StretchFactor::new(stretch).unwrap(),
            PitchShift::new(cents).unwrap(),
        );
        fifo.extend((at..at + 256).map(|n| (n as f32 * 0.01).sin()));
        at += 256;
        carry += 256.0 * stretch;
        let wanted = carry as usize;
        carry -= wanted as f64;
        let needed = shifter.input_needed(Samples::new(wanted)).get();
        if needed > fifo.len() {
            result.short += 1;
            result.worst = result.worst.max(needed - fifo.len());
        }
        let given = needed.min(fifo.len());
        let mut out = vec![0.0f32; wanted];
        let counts = shifter
            .process(
                Planes::mono(&fifo.make_contiguous()[..given]),
                PlanesMut::mono(&mut out),
            )
            .unwrap();
        fifo.drain(..counts.consumed.get());
        if needed <= fifo.len() + counts.consumed.get() {
            assert_eq!(counts.produced.get(), wanted, "block {block}");
        }
    }
    result
}

fn lcg(seed: &mut u64) -> f64 {
    *seed = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*seed >> 33) as f64 / (1u64 << 31) as f64
}

fn stretch(factor: f64) -> StretchFactor {
    StretchFactor::new(factor).unwrap()
}

fn shift(cents: f64) -> PitchShift {
    PitchShift::new(cents).unwrap()
}

/// The controls the review measured, per block, over 1000 blocks: the stretch constant, redrawn
/// every block across its range, redrawn every 8 blocks, moved by up to 25% a block, and swept slowly
/// from 0.5 to 2; the shift fixed at no shift, two octaves either way, and redrawn every block.
/// The draws are an inline generator at a fixed seed.
/// The blocks of a schedule.
const BLOCKS: usize = 1_000;

fn schedules() -> Vec<(String, Vec<(f64, f64)>)> {
    let log = |seed: &mut u64, lo: f64, hi: f64| lo * (hi / lo).powf(lcg(seed));
    let mut out = Vec::new();
    for (name, every, kind) in [
        ("constant", 1_000_000, 0),
        ("every block across the range", 1, 0),
        ("every 8 blocks", 8, 0),
        ("25% a block", 1, 1),
        ("slow sweep", 1, 2),
    ] {
        for (shift_name, shift_kind) in [
            ("unison", 0),
            ("two octaves up", 1),
            ("two octaves down", 2),
            ("any", 3),
        ] {
            let (mut seed, mut pseed) = (12_345u64, 777u64);
            let mut current = if name == "constant" { 0.3 } else { 1.0 };
            let mut controls = Vec::new();
            for block in 0..BLOCKS {
                if block % every == 0 && name != "constant" {
                    current = match kind {
                        0 => log(&mut seed, 0.25, 4.0),
                        1 => {
                            (current * (1.0 + 0.25 * (2.0 * lcg(&mut seed) - 1.0))).clamp(0.25, 4.0)
                        }
                        _ => 2f64.powf((block as f64 * 0.01).sin()),
                    };
                }
                let cents = match shift_kind {
                    0 => 0.0,
                    1 => 2_400.0,
                    2 => -2_400.0,
                    _ => (2.0 * lcg(&mut pseed) - 1.0) * 2_400.0,
                };
                controls.push((current, cents));
            }
            out.push((format!("{name}, {shift_name}"), controls));
        }
    }
    out
}

/// The review's push-driven loop never starves a shifter, under every schedule it measured and at
/// every shift: each call that asks `input_needed` of what has arrived is given what it asked for
/// and fills its output. (The old loop starved a vocoder that was not led: 254 of 2000 calls at a
/// stretch redrawn every block, a deficit of up to 1584 frames.) The shifter's input follows the
/// integral of `1 / stretch` over the output, so only the caller's rounding to whole output frames
/// is left, and the lead covers it.
#[test]
fn a_push_driven_loop_never_starves() {
    for (name, controls) in schedules() {
        let mut shifter = PitchShifter::<f32>::new(ChannelCount::MONO, geometry(2048, 512));
        let r = push(&mut shifter, controls.len(), |block| controls[block]);
        assert_eq!((r.short, r.worst), (0, 0), "{name}");
    }
}

/// The output pitch of a sine is the input's times the ratio, within a cent: at every stretch and
/// shift, the two combined (a stretch of 4 with two octaves up, which a vocoder at a stretch of 16
/// makes), and the amplitude holds to 2%. The frequency is read off the output by the
/// phase-difference estimator, `measured_frequency`; at a stretch of 0.5 a shift of two octaves
/// down is clamped to one (the stretch's floor, `shift()`), and the figure is that one's. The worst of
/// the grid is under 0.4 cent, at stretch 4 and two octaves down.
#[test]
fn the_output_pitch_of_a_sine_is_the_ratio_within_a_cent() {
    let frequency = 1_900.0;
    let input = sine(200_000, Hz::new(frequency), SampleRate::new(RATE).unwrap());
    for factor in [0.5, 1.0, 2.0, 4.0] {
        for cents in [-2_400.0, -1_200.0, -700.0, 100.0, 700.0, 1_200.0, 2_400.0] {
            let mut shifter = PitchShifter::<f64>::new(ChannelCount::MONO, geometry(2_048, 512));
            shifter.retarget(stretch(factor), shift(cents));
            let in_force = if factor == 0.5 {
                cents.max(-1_200.0)
            } else {
                cents
            };
            assert_eq!(
                shifter.shift().get().round(),
                in_force,
                "stretch {factor}, {cents} cents"
            );
            let frames = 40_000;
            let (mut out, mut taken) = (vec![0.0; frames], 0);
            for chunk in out.chunks_mut(512) {
                let needed = shifter.input_needed(Samples::new(chunk.len())).get();
                let counts = shifter
                    .process(
                        Planes::mono(&input[taken..taken + needed]),
                        PlanesMut::mono(chunk),
                    )
                    .unwrap();
                assert_eq!(counts.produced.get(), chunk.len());
                taken += counts.consumed.get();
            }
            let steady = &out[8_192..frames - 4_096];
            let found = measured_frequency(steady, 2_048, 64);
            let want = frequency * 2f64.powf(in_force / 1_200.0);
            let error = 1_200.0 * (found / want).log2();
            assert!(
                error.abs() < 1.0,
                "stretch {factor}, {cents} cents: {found} Hz for {want} Hz, {error} cents"
            );
            let rms = (steady.iter().map(|y| y * y).sum::<f64>() / steady.len() as f64).sqrt();
            assert!(
                (rms - 0.5f64.sqrt()).abs() < 0.02 * 0.5f64.sqrt(),
                "stretch {factor}, {cents} cents: rms {rms}"
            );
        }
    }
}

/// The reported latency is the delay of an impulse at no shift and unity stretch: the impulse is
/// out at frame `latency()` with its amplitude and nowhere else, whatever the geometry, and the
/// latency is the window and the lead.
#[test]
fn the_reported_latency_is_the_delay_of_an_impulse() {
    for (length, hop) in [(2_048, 512), (512, 128), (1_024, 256)] {
        let mut shifter = PitchShifter::<f64>::new(ChannelCount::MONO, geometry(length, hop));
        let latency = shifter.latency().get().get();
        assert_eq!(latency, length + shifter.lead().get());
        let mut input = impulse::<f64>(8_192);
        input[300] = 0.5;
        let mut output = vec![0.0; 8_192];
        let needed = shifter.input_needed(Samples::new(8_192)).get();
        let counts = shifter
            .process(Planes::mono(&input[..needed]), PlanesMut::mono(&mut output))
            .unwrap();
        assert_eq!(counts.produced.get(), 8_192);
        assert!((output[latency] - 1.0).abs() < 1e-10, "{length}/{hop}");
        assert!(
            (output[latency + 300] - 0.5).abs() < 1e-10,
            "{length}/{hop}"
        );
        let strays = output
            .iter()
            .enumerate()
            .filter(|&(n, _)| n != latency && n != latency + 300)
            .map(|(_, y)| y.abs())
            .fold(0.0, f64::max);
        assert!(strays < 1e-10, "{length}/{hop}: largest stray {strays}");
    }
}

/// `input_needed` exceeds `output / stretch` by at most the documented `window + 2 window / hop + 3`
/// frames, at any stretch and shift and across changes of both between calls; the walk reaches more
/// than half the bound.
#[test]
fn input_needed_exceeds_the_output_over_the_stretch_by_the_documented_bound() {
    let (length, hop) = (1_024, 256);
    let bound = (length + 2 * length / hop + 3) as f64;
    let input = noise(3_000_000, 12);
    let mut seed = 5u64;
    let mut shifter = PitchShifter::<f64>::new(ChannelCount::MONO, geometry(length, hop));
    let (mut taken, mut worst) = (0usize, f64::MIN);
    for call in 0..1_000 {
        let factor = 0.25 * 16f64.powf(lcg(&mut seed));
        let cents = (2.0 * lcg(&mut seed) - 1.0) * 2_400.0;
        shifter.retarget(stretch(factor), shift(cents));
        let block = 1 + (lcg(&mut seed) * 700.0) as usize;
        let needed = shifter.input_needed(Samples::new(block)).get();
        let excess = needed as f64 - block as f64 / factor;
        worst = worst.max(excess);
        assert!(
            excess <= bound,
            "call {call}: stretch {factor}, {cents} cents, {block} frames take {needed}"
        );
        let mut out = vec![0.0; block];
        let counts = shifter
            .process(
                Planes::mono(&input[taken..taken + needed]),
                PlanesMut::mono(&mut out),
            )
            .unwrap();
        assert_eq!(counts.produced.get(), block);
        taken += counts.consumed.get();
    }
    assert!(
        worst > 0.5 * bound,
        "the worst excess {worst} is far below the bound {bound}"
    );
}

/// A shift the stretch cannot take is clamped to the lowest it allows, and `shift()` says so: at a
/// stretch of 0.25 a Hann window at a quarter hop reads every shift under none as none; at a stretch
/// of 1 two octaves down is allowed.
#[test]
fn a_shift_below_what_the_stretch_allows_is_refused() {
    let mut shifter = PitchShifter::<f32>::new(ChannelCount::MONO, geometry(1_024, 256));
    shifter.retarget(stretch(0.25), shift(-2_400.0));
    assert_eq!(shifter.shift(), PitchShift::UNISON);
    shifter.retarget(stretch(0.25), shift(700.0));
    assert!((shifter.shift().get() - 700.0).abs() < 1e-9);
    shifter.retarget(stretch(1.0), shift(-2_400.0));
    assert!((shifter.shift().get() + 2_400.0).abs() < 1e-9);
    assert_eq!(shifter.stretch(), StretchFactor::UNITY);
}

/// A shift is within two octaves either way and never clamps; the ratio is `2^(cents / 1200)`.
#[test]
fn a_shift_is_within_two_octaves() {
    check_range_contract(&RangeContract {
        new: PitchShift::new,
        get: PitchShift::get,
        valid: &[-2_400.0, -100.0, 0.0, 1_200.0, 2_400.0],
        invalid: &[
            -2_400.001,
            2_400.001,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ],
    });
    assert_eq!(shift(1_200.0).ratio(), 2.0);
    assert_eq!(shift(-2_400.0).ratio(), 0.25);
    assert_eq!(shift(0.0).ratio(), 1.0);
    assert_eq!(
        PitchShift::from_cents(Cents::new(100.0)),
        Some(shift(100.0))
    );
    assert_eq!(PitchShift::from_cents(Cents::new(3_000.0)), None);
    assert_eq!(shift(700.0).cents(), Cents::new(700.0));
}

/// The output does not depend on how the stream is cut: any block size gives the bits of one
/// call, at a constant stretch and shift.
#[test]
fn any_cut_of_the_stream_renders_the_same_bits() {
    let input = noise(40_000, 7);
    for (factor, cents) in [(1.0, 0.0), (1.3, 700.0), (0.6, -500.0), (2.5, 1_200.0)] {
        let render = |block: usize| {
            let mut shifter = PitchShifter::<f64>::new(ChannelCount::MONO, geometry(512, 128));
            shifter.retarget(stretch(factor), shift(cents));
            let mut out = vec![0.0; 3_000];
            let mut taken = 0;
            for chunk in out.chunks_mut(block) {
                let needed = shifter.input_needed(Samples::new(chunk.len())).get();
                let counts = shifter
                    .process(
                        Planes::mono(&input[taken..taken + needed]),
                        PlanesMut::mono(chunk),
                    )
                    .unwrap();
                assert_eq!(counts.produced.get(), chunk.len());
                taken += counts.consumed.get();
            }
            out
        };
        let whole = render(3_000);
        for block in [1, 7, 100, 333, 1_024] {
            assert_eq!(
                render(block),
                whole,
                "stretch {factor}, {cents} cents, block {block}"
            );
        }
    }
}

/// A clone taken mid-stream carries the stream on: fed the same input as the shifter it came from, it
/// renders the same bits, and the two do not share state (each takes its own input from where the
/// clone was made).
#[test]
fn a_clone_continues_the_stream_it_was_taken_from() {
    let input = noise(20_000, 5);
    let mut shifter = PitchShifter::<f64>::new(ChannelCount::MONO, geometry(512, 128));
    shifter.retarget(stretch(1.3), shift(700.0));
    let advance = |shifter: &mut PitchShifter<f64>, taken: &mut usize, frames: usize| {
        let mut out = vec![0.0; frames];
        let needed = shifter.input_needed(Samples::new(frames)).get();
        let counts = shifter
            .process(
                Planes::mono(&input[*taken..*taken + needed]),
                PlanesMut::mono(&mut out),
            )
            .unwrap();
        *taken += counts.consumed.get();
        out
    };
    let mut taken = 0;
    for _ in 0..6 {
        advance(&mut shifter, &mut taken, 300);
    }
    let mut copy = shifter.clone();
    let mut copy_taken = taken;
    for round in 0..8 {
        let original = advance(&mut shifter, &mut taken, 300);
        let cloned = advance(&mut copy, &mut copy_taken, 300);
        assert!(original.iter().any(|&y| y != 0.0), "round {round}");
        assert_eq!(original, cloned, "round {round}");
    }
}

/// The cubic read of an output frame at position `p` takes the finished frames `floor(p) - 1` to
/// `floor(p) + 2`, so the overlap-add has finished `floor(p) + 3` frames when the frame is written:
/// after every one-frame call, at every stretch and shift, the finished count is at least that.
#[test]
fn the_read_only_takes_frames_the_overlap_add_has_finished() {
    let input = noise(20_000, 11);
    for (factor, cents) in [(1.0, 702.0), (1.0, -500.0), (0.7, 300.0), (1.8, 1_200.0)] {
        for (length, hop) in [(512, 128), (1_024, 256)] {
            let mut shifter = PitchShifter::<f64>::new(ChannelCount::MONO, geometry(length, hop));
            shifter.retarget(stretch(factor), shift(cents));
            let mut taken = 0;
            for n in 0..2_000 {
                let base = shifter.read.floor() as usize;
                let mut out = [0.0];
                let needed = shifter.input_needed(Samples::new(1)).get();
                let counts = shifter
                    .process(
                        Planes::mono(&input[taken..taken + needed]),
                        PlanesMut::mono(&mut out),
                    )
                    .unwrap();
                taken += counts.consumed.get();
                assert_eq!(counts.produced.get(), 1);
                let finished = shifter.vocoder.stft.finished_frames();
                assert!(
                    finished >= base + 3,
                    "stretch {factor}, {cents} cents, {length}/{hop}, frame {n}: {finished} finished, read at {base}"
                );
            }
        }
    }
}

/// `restart` starts a new stream: the same input gives the bits of a new shifter.
#[test]
fn restart_starts_a_new_stream() {
    let input = noise(10_000, 3);
    let run = |shifter: &mut PitchShifter<f64>| {
        let mut out = vec![0.0; 2_000];
        let needed = shifter.input_needed(Samples::new(2_000)).get();
        shifter
            .process(Planes::mono(&input[..needed]), PlanesMut::mono(&mut out))
            .unwrap();
        out
    };
    let mut used = PitchShifter::<f64>::new(ChannelCount::MONO, geometry(512, 128));
    used.retarget(stretch(1.4), shift(-300.0));
    let first = run(&mut used);
    used.restart();
    assert_eq!(run(&mut used), first);
}

/// `reset` leaves what a long silence leaves: what follows has the bits of a shifter that ran the
/// silence, and the windows stay on the input samples they were on.
#[test]
fn reset_forgets_the_sound_and_keeps_the_place() {
    let input = noise(10_000, 3);
    let run = |shifter: &mut PitchShifter<f64>, input: &[f64]| {
        let mut out = vec![0.0; input.len()];
        shifter
            .process(Planes::mono(input), PlanesMut::mono(&mut out))
            .unwrap();
        out
    };
    let shifter = || {
        let mut shifter = PitchShifter::<f64>::new(ChannelCount::MONO, geometry(512, 128));
        shifter.retarget(stretch(1.0), shift(-300.0));
        shifter
    };
    let (mut ran, mut reset) = (shifter(), shifter());
    // Not a whole number of hops.
    run(&mut ran, &input[..2_001]);
    run(&mut reset, &input[..2_001]);
    reset.reset();
    run(&mut ran, &[0.0; 4_000]);
    run(&mut reset, &[0.0; 4_000]);
    assert_eq!(run(&mut reset, &input), run(&mut ran, &input));
    reset.reset();
    run(&mut ran, &[0.0; 4_000]);
    run(&mut reset, &[0.0; 4_000]);
    assert_eq!(run(&mut reset, &input), run(&mut ran, &input));
}

/// A finish is the stream fed a window of silence: its frames are those of a stream given the
/// input and then zeros, bit for bit, and a finish gives the frames its silence completes.
#[test]
fn a_flush_is_the_stream_fed_silence() {
    for (factor, cents) in [(1.0, 0.0), (1.5, 700.0), (0.7, -400.0)] {
        let input = sine(3_000, Hz::new(1_900.0), SampleRate::new(RATE).unwrap());
        let fresh_shifter = || {
            let mut shifter = PitchShifter::<f64>::new(ChannelCount::MONO, geometry(512, 128));
            shifter.retarget(stretch(factor), shift(cents));
            shifter
        };
        let mut ended = fresh_shifter();
        let (mut head, mut taken) = (Vec::new(), 0);
        while taken < input.len() {
            let needed = ended
                .input_needed(Samples::new(100))
                .get()
                .min(input.len() - taken);
            let mut out = vec![0.0; 100];
            let counts = ended
                .process(
                    Planes::mono(&input[taken..taken + needed]),
                    PlanesMut::mono(&mut out),
                )
                .unwrap();
            taken += counts.consumed.get();
            head.extend_from_slice(&out[..counts.produced.get()]);
        }
        let finish_len = ended.finish_len().get();
        assert!(finish_len > 0);
        let mut tail = vec![0.0; finish_len];
        assert_eq!(
            ended.finish(PlanesMut::mono(&mut tail)).unwrap().get(),
            finish_len
        );

        let mut padded = fresh_shifter();
        let mut with_zeros = input.clone();
        with_zeros.extend(std::iter::repeat_n(0.0, 512));
        let mut whole = vec![0.0; head.len() + finish_len];
        let counts = padded
            .process(Planes::mono(&with_zeros), PlanesMut::mono(&mut whole))
            .unwrap();
        assert_eq!(
            counts.produced.get(),
            whole.len(),
            "stretch {factor}, {cents} cents"
        );
        assert_eq!(&whole[..head.len()], &head[..]);
        assert_eq!(&whole[head.len()..], &tail[..]);
    }
}

/// A NaN in the input reaches the output for the frames that read it and does not latch: a window
/// and the read's reach on, the output is finite again.
#[test]
fn a_non_finite_input_does_not_latch() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut input = noise(20_000, 4);
        input[3_000] = bad;
        let mut shifter = PitchShifter::<f64>::new(ChannelCount::MONO, geometry(512, 128));
        shifter.retarget(stretch(1.2), shift(300.0));
        let mut out = vec![0.0; 12_000];
        let mut taken = 0;
        for chunk in out.chunks_mut(256) {
            let needed = shifter.input_needed(Samples::new(chunk.len())).get();
            let counts = shifter
                .process(
                    Planes::mono(&input[taken..taken + needed]),
                    PlanesMut::mono(chunk),
                )
                .unwrap();
            taken += counts.consumed.get();
        }
        assert!(out[..1_000].iter().all(|y| y.is_finite()));
        assert!(out[8_000..].iter().all(|y| y.is_finite()), "{bad}");
        assert!(
            out.iter().any(|y| !y.is_finite()),
            "{bad} did not reach the output"
        );
    }
}

/// A shifter started at its history has no silence ahead, and `discard` leaves the stream as `process` would: the
/// same counts, and, a window on, the same bits, at a stretch and a shift. As for the vocoder, equal
/// bits are the proof that the phase history advanced as if the frames had been synthesised.
#[test]
fn discard_leaves_the_stream_as_process_would_a_window_on() {
    let (length, hop, discarded) = (512, 128, 1_024);
    let input = noise(60_000, 16);
    for (factor, cents) in [(1.0, 0.0), (1.4, 500.0), (0.8, -700.0)] {
        let run = |discard: bool| {
            let mut shifter = PitchShifter::<f64>::new(ChannelCount::MONO, geometry(length, hop));
            shifter.start_at_history();
            shifter.retarget(stretch(factor), shift(cents));
            let total = 6_000;
            let mut out = vec![0.0; total];
            let needed = shifter.input_needed(Samples::new(discarded)).get();
            let first = if discard {
                shifter
                    .discard(Planes::mono(&input[..needed]), Samples::new(discarded))
                    .unwrap()
            } else {
                shifter
                    .process(
                        Planes::mono(&input[..needed]),
                        PlanesMut::mono(&mut out[..discarded]),
                    )
                    .unwrap()
            };
            assert_eq!(first.produced.get(), discarded);
            let rest = total - discarded;
            let more = shifter.input_needed(Samples::new(rest)).get();
            let at = first.consumed.get();
            let second = shifter
                .process(
                    Planes::mono(&input[at..at + more]),
                    PlanesMut::mono(&mut out[discarded..]),
                )
                .unwrap();
            assert_eq!(second.produced.get(), rest);
            (first, second, out)
        };
        let (kept_first, kept_second, kept) = run(false);
        let (dropped_first, dropped_second, dropped) = run(true);
        assert_eq!(dropped_first, kept_first, "stretch {factor}, {cents} cents");
        assert_eq!(
            dropped_second, kept_second,
            "stretch {factor}, {cents} cents"
        );
        // The window of voc frames after the discard is short; at the lowest ratio it spans the
        // window over the ratio of output frames.
        let steady_from = discarded + 4 * length;
        assert_eq!(
            &dropped[steady_from..],
            &kept[steady_from..],
            "stretch {factor}, {cents} cents"
        );
        let short = (discarded..discarded + length / 2)
            .map(|n| (dropped[n] - kept[n]).abs())
            .fold(0.0, f64::max);
        assert!(
            short > 1e-3,
            "stretch {factor}, {cents} cents: the overlap-add stayed whole"
        );
    }
}

/// The response of a unit impulse at input frame `at` through a shifter at `factor` and `cents`:
/// the output, the output frame the clock reaches the impulse on (`factor * (latency + at)`
/// rounded up) and the shifter.
fn shifter_response(
    geometry: ColaGeometry,
    factor: f64,
    cents: f64,
    at: usize,
) -> (Vec<f64>, usize, PitchShifter<f64>) {
    let mut shifter = PitchShifter::<f64>::new(ChannelCount::MONO, geometry);
    shifter.retarget(stretch(factor), shift(cents));
    let length = geometry.length().get();
    let landing = (factor * (shifter.latency().get().get() + at) as f64).ceil() as usize;
    let frames = landing + 8 * length;
    let mut input = vec![0.0; (frames as f64 / factor) as usize + 8 * length];
    input[at] = 1.0;
    let mut output = vec![0.0; frames];
    let mut taken = 0;
    for chunk in output.chunks_mut(29) {
        let needed = shifter.input_needed(Samples::new(chunk.len())).get();
        let end = (taken + needed).min(input.len());
        let counts = shifter
            .process(Planes::mono(&input[taken..end]), PlanesMut::mono(chunk))
            .unwrap();
        taken += counts.consumed.get();
    }
    (output, landing, shifter)
}

/// The ring-out is a ceiling that holds: an impulse's response is exactly zero past `tail` frames
/// beyond the output frame the clock reaches it on, at every stretch, every shift (down lengthens
/// the response, up shortens it) and every position against the hop grid; the figure is
/// `ceil(stretch / 2 + (window + 1) / ratio) - 1`, and it is not slack: the response comes within
/// eight frames of it at each, but at no shift and unity stretch, where the read is on whole frames
/// and the impulse comes out alone.
#[test]
fn a_shifters_impulse_response_is_exactly_zero_past_the_tail() {
    let (length, hop) = (64, 16);
    for (window, factor, cents) in [CosineWindow::HANN, CosineWindow::RECTANGULAR]
        .into_iter()
        .flat_map(|window| {
            [
                (1.0, 0.0),
                (1.0, 1_200.0),
                (1.0, -1_200.0),
                (1.0, 700.0),
                (2.0, 0.0),
                (0.5, 700.0),
                (4.0, -1_200.0),
                (0.25, 1_200.0),
                (1.5, 700.0),
                (3.0, 700.0),
                (4.0, 700.0),
                (3.0, -700.0),
                (4.0, 300.0),
                (2.0, 500.0),
                (3.0, 100.0),
                (4.0, 100.0),
            ]
            .map(|(factor, cents)| (window, factor, cents))
        })
    {
        let geometry = ColaGeometry::try_from(
            StftGeometry::new(
                SampleRate::new(RATE).unwrap(),
                WindowLength::new(Samples::new(length)).unwrap(),
                HopSize::new(Samples::new(hop)).unwrap(),
            )
            .with_window(window),
        )
        .unwrap();
        let mut furthest = 0;
        let mut tail_seen = Tail::Unknown;
        for at in 0..3 * hop {
            let (out, landing, shifter) = shifter_response(geometry, factor, cents, at);
            tail_seen = shifter.tail(Db::new(-90.0));
            let Tail::Finite(tail) = shifter.tail(Db::new(-90.0)) else {
                panic!("a finite tail");
            };
            let tail = tail.get();
            assert!(
                out[landing + tail + 1..].iter().all(|&y| y == 0.0),
                "{window:?}, stretch {factor}, {cents} cents, impulse at {at}: output past the tail"
            );
            // A Hann window gives an impulse on a frame's first sample no weight: no response.
            if let Some(last) = out.iter().rposition(|&y| y.abs() > 1e-12) {
                furthest = furthest.max(last.saturating_sub(landing));
            }
        }
        // At no shift and unity stretch the read is on whole frames and the impulse comes out
        // alone; elsewhere the response comes within a few frames of the ceiling.
        let Tail::Finite(ceiling) = tail_seen else {
            unreachable!()
        };
        if (factor, cents) == (1.0, 0.0) {
            assert_eq!(furthest, 0);
        } else {
            assert!(
                furthest + 8 >= ceiling.get(),
                "stretch {factor}, {cents} cents: the response ends {furthest} frames past the landing"
            );
        }
    }
}

/// `advance` leaves a silent shifter where `process` over the silence does: what comes after is
/// the same, bit for bit, from a reset and after a signal has come out, at whole and other ratios
/// and over stretches that end anywhere in a hop.
#[test]
fn advancing_a_silent_shifter_is_processing_the_silence() {
    let run = |shifter: &mut PitchShifter<f64>, input: &[f64]| {
        let mut out = vec![0.0; input.len()];
        for (x, y) in input.chunks(32).zip(out.chunks_mut(32)) {
            shifter
                .process(Planes::mono(x), PlanesMut::mono(y))
                .unwrap();
        }
        out
    };
    let after = noise(2_048, 5);
    for cents in [1_200.0, 700.0, -500.0] {
        for (before, skipped) in [(0, 640), (0, 32), (1_000, 32), (1_000, 4_096), (333, 7_776)] {
            let mut ran = PitchShifter::<f64>::new(ChannelCount::MONO, geometry(512, 128));
            ran.retarget(StretchFactor::UNITY, shift(cents));
            ran.reset();
            if before > 0 {
                run(&mut ran, &noise(before, 2));
                run(&mut ran, &[0.0; 4_096]);
            }
            let mut advanced = ran.clone();
            run(&mut ran, &vec![0.0; skipped]);
            advanced.advance(Samples::new(skipped));
            let want = run(&mut ran, &after);
            assert!(want.iter().any(|&y| y != 0.0));
            assert_eq!(
                run(&mut advanced, &after),
                want,
                "{cents} cents, {before} then {skipped}"
            );
        }
    }
}
