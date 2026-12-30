use tutti_buffers::{BlockMismatch, ChannelCount, Planes, PlanesMut};
use tutti_dsp_fixtures::{noise, sine};
use tutti_dsp_stft::{HopSize, StftGeometry, WindowLength};
use tutti_dsp_window::CosineWindow;
use tutti_units::{Hz, SampleRate, Samples};

use super::*;
use crate::hpss::{KernelLength, Margin, MaskRule, Power};

const WINDOW: usize = 512;
const HOP: usize = 128;

fn geometry() -> ColaGeometry {
    ColaGeometry::try_from(
        StftGeometry::new(
            SampleRate::new(48_000.0).unwrap(),
            WindowLength::new(Samples::new(WINDOW)).unwrap(),
            HopSize::new(Samples::new(HOP)).unwrap(),
        )
        .with_window(CosineWindow::HANN),
    )
    .unwrap()
}

fn kernel(length: usize) -> KernelLength {
    KernelLength::new(length).unwrap()
}

fn config(time: usize, rule: MaskRule) -> HpssConfig {
    HpssConfig::new(kernel(time), kernel(9), rule)
}

fn runner(config: HpssConfig, part: Part) -> Hpss<f64> {
    Hpss::new(ChannelCount::MONO, geometry(), config, part)
}

/// Runs `input` through `hpss` in blocks of `block` frames, every block giving as many frames as
/// it took.
fn run(hpss: &mut Hpss<f64>, input: &[f64], block: usize) -> Vec<f64> {
    let mut output = vec![0.0; input.len()];
    let mut at = 0;
    while at < input.len() {
        let n = block.min(input.len() - at);
        let counts = hpss
            .process(
                Planes::mono(&input[at..at + n]),
                PlanesMut::mono(&mut output[at..at + n]),
            )
            .unwrap();
        assert_eq!((counts.consumed.get(), counts.produced.get()), (n, n));
        at += n;
    }
    output
}

fn delayed(input: &[f64], by: usize) -> Vec<f64> {
    let mut out = vec![0.0; by];
    out.extend_from_slice(input);
    out.truncate(input.len());
    out
}

fn assert_all_within(got: &[f64], want: &[f64], from: usize, tolerance: f64) {
    for (n, (g, w)) in got.iter().zip(want).enumerate().skip(from) {
        assert!((g - w).abs() <= tolerance, "frame {n}: {g} against {w}");
    }
}

/// The latency is the window and the median's lookahead of `time.half()` hops, and it is where an
/// impulse lands: a click is all percussive, so under the soft mask the percussive part is the
/// input delayed by exactly the latency (every mask is 1 where the click has magnitude), and the
/// harmonic part and the residual are silent.
#[test]
fn a_click_lands_one_latency_late_in_the_percussive_part() {
    let mut input = vec![0.0; 8_192];
    input[3_000] = 1.0;
    let rule = MaskRule::default();
    for time in [9, 13, 17] {
        let mut percussive = runner(config(time, rule), Part::Percussive);
        let latency = percussive.latency().get().get();
        assert_eq!(latency, WINDOW + time / 2 * HOP);
        let out = run(&mut percussive, &input, 700);
        let peak = (0..out.len())
            .max_by(|&a, &b| out[a].abs().total_cmp(&out[b].abs()))
            .unwrap();
        assert_eq!(peak, 3_000 + latency, "time kernel {time}");
        assert_all_within(&out, &delayed(&input, latency), 0, 1e-9);
        for part in [Part::Harmonic, Part::Residual] {
            let mut other = runner(config(time, rule), part);
            let out = run(&mut other, &input, 700);
            assert!(
                out.iter().all(|&x| x.abs() < 1e-9),
                "{part:?}, time kernel {time}"
            );
        }
    }
}

/// A stationary sinusoid goes to the harmonic part: after the ring has filled, the harmonic part is
/// the sine delayed by the latency and the percussive part is silent. The sine sits on a bin, so
/// a Hann window leaves it three bins wide, narrower than the median along frequency.
#[test]
fn a_stationary_sinusoid_is_the_harmonic_part() {
    let rate = SampleRate::new(48_000.0).unwrap();
    let input = sine(16_384, Hz::new(20.0 * 48_000.0 / WINDOW as f64), rate);
    let rule = MaskRule::default();
    let mut harmonic = runner(config(9, rule), Part::Harmonic);
    let latency = harmonic.latency().get().get();
    let filled = latency + 9 * HOP;
    let out = run(&mut harmonic, &input, 1_000);
    assert_all_within(&out, &delayed(&input, latency), filled, 1e-6);
    let mut percussive = runner(config(9, rule), Part::Percussive);
    let out = run(&mut percussive, &input, 1_000);
    assert!(out[filled..].iter().all(|&x| x.abs() < 1e-6));
}

/// The parts sum to the input, `latency` late: the soft masks sum to 1 and the transform returns
/// what it is given (the constant-overlap-add invariant). A binary mask with a margin adds the
/// residual to make the sum.
#[test]
fn the_parts_sum_to_the_delayed_input() {
    let input = noise(8_192, 11);
    for rule in [
        MaskRule::default(),
        MaskRule::Soft(Power::new(1.0).unwrap()),
        MaskRule::Binary(Margin::NONE),
        MaskRule::Binary(Margin::new(2.0).unwrap()),
    ] {
        let mut sum = vec![0.0; input.len()];
        let mut latency = 0;
        for part in [Part::Harmonic, Part::Percussive, Part::Residual] {
            let mut hpss = runner(config(7, rule), part);
            latency = hpss.latency().get().get();
            for (s, x) in sum.iter_mut().zip(run(&mut hpss, &input, 512)) {
                *s += x;
            }
        }
        assert_all_within(&sum, &delayed(&input, latency), 0, 1e-9);
    }
}

/// A margin leaves a residual: under it the harmonic and percussive parts together are short of
/// the input, which the residual part makes up.
#[test]
fn a_margin_leaves_a_residual_part() {
    let input = noise(8_192, 5);
    let rule = MaskRule::Binary(Margin::new(3.0).unwrap());
    let mut residual = runner(config(7, rule), Part::Residual);
    let energy: f64 = run(&mut residual, &input, 512).iter().map(|x| x * x).sum();
    assert!(energy > 1.0, "{energy}");
    let mut soft = runner(config(7, MaskRule::default()), Part::Residual);
    let energy: f64 = run(&mut soft, &input, 512).iter().map(|x| x * x).sum();
    assert!(energy < 1e-12, "{energy}");
}

/// The cut of the stream does not matter: any block size gives the bits of one call.
#[test]
fn any_cut_of_the_stream_renders_the_same_bits() {
    let input = noise(6_000, 21);
    let render = |block: usize| {
        let mut hpss = runner(config(9, MaskRule::default()), Part::Harmonic);
        run(&mut hpss, &input, block)
    };
    let whole = render(input.len());
    for block in [1, 77, 128, 1_000] {
        assert_eq!(render(block), whole, "block {block}");
    }
}

/// One mask serves the channels, so identical channels stay identical bit for bit and each is the
/// mono run's output.
#[test]
fn identical_channels_stay_identical() {
    let mono = noise(6_000, 8);
    let both: Vec<f64> = mono.iter().chain(&mono).copied().collect();
    let rule = MaskRule::default();
    let mut stereo = Hpss::<f64>::new(
        ChannelCount::STEREO,
        geometry(),
        config(9, rule),
        Part::Harmonic,
    );
    let mut out = vec![0.0; both.len()];
    let counts = stereo
        .process(
            Planes::new(&both, ChannelCount::STEREO).unwrap(),
            PlanesMut::new(&mut out, ChannelCount::STEREO).unwrap(),
        )
        .unwrap();
    assert_eq!(counts.produced.get(), 6_000);
    let (left, right) = out.split_at(6_000);
    assert_eq!(left, right);
    let mut one = runner(config(9, rule), Part::Harmonic);
    assert_eq!(left, run(&mut one, &mono, 6_000));
}

/// The channels share one mask, read from their summed magnitude: a silent channel beside a signal
/// stays silent, and the signal's channel comes out as a mono run of it would.
#[test]
fn a_silent_channel_leaves_the_masks_to_the_other() {
    let right = noise(6_000, 4);
    let both: Vec<f64> = vec![0.0; 6_000]
        .into_iter()
        .chain(right.iter().copied())
        .collect();
    let rule = MaskRule::default();
    let mut stereo = Hpss::<f64>::new(
        ChannelCount::STEREO,
        geometry(),
        config(9, rule),
        Part::Harmonic,
    );
    let mut out = vec![0.0; both.len()];
    stereo
        .process(
            Planes::new(&both, ChannelCount::STEREO).unwrap(),
            PlanesMut::new(&mut out, ChannelCount::STEREO).unwrap(),
        )
        .unwrap();
    let (left, loud) = out.split_at(6_000);
    assert!(left.iter().all(|&x| x == 0.0));
    let mut mono = runner(config(9, rule), Part::Harmonic);
    assert_all_within(loud, &run(&mut mono, &right, 6_000), 0, 1e-12);
}

/// A block of the wrong width is refused and nothing is processed.
#[test]
fn a_block_of_the_wrong_width_is_refused() {
    let mut hpss = runner(HpssConfig::default(), Part::Harmonic);
    let input = [0.0f64; 256];
    let mut output = [0.0f64; 128];
    let result = hpss.process(
        Planes::new(&input, ChannelCount::STEREO).unwrap(),
        PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
    );
    assert!(matches!(result, Err(BlockMismatch::Input { .. })));
    assert_eq!(hpss.width(), ChannelCount::MONO);
}

/// A reset starts the stream again: the run after it is the bits of a fresh processor's.
#[test]
fn a_restart_is_a_fresh_processor() {
    let input = noise(5_000, 2);
    let mut used = runner(HpssConfig::default(), Part::Percussive);
    run(&mut used, &noise(3_000, 99), 400);
    used.restart();
    let mut fresh = runner(HpssConfig::default(), Part::Percussive);
    assert_eq!(run(&mut used, &input, 400), run(&mut fresh, &input, 400));
}

/// A non-finite input sample reaches the output for the frames whose windows hold it, and the
/// history is cleared after them: the frames that follow read silence, not the loud frames from
/// before it, and later signal is the bits of a fresh processor's.
#[test]
fn a_non_finite_sample_clears_the_history() {
    let nan_at = 4_096;
    let (loud, quiet_until, tail_at, len) = (noise(nan_at, 17), 8_192, 8_192, 12_288);
    let tail = noise(len - tail_at, 18);
    let mut input = vec![0.0; len];
    input[..nan_at].copy_from_slice(&loud);
    input[nan_at] = f64::NAN;
    input[tail_at..].copy_from_slice(&tail);
    assert!(quiet_until <= tail_at);

    let rule = MaskRule::default();
    let mut hpss = runner(config(9, rule), Part::Harmonic);
    let latency = hpss.latency().get().get();
    let out = run(&mut hpss, &input, 500);
    let last_nan = out
        .iter()
        .rposition(|x| !x.is_finite())
        .expect("the sample is passed on");
    assert!(last_nan > nan_at, "{last_nan}");
    // Silence goes in after the sample; the loud frames from before it must not come back.
    let quiet = &out[last_nan + 1..tail_at];
    assert!(quiet.len() > 2 * WINDOW);
    assert!(
        quiet.iter().all(|&x| x == 0.0),
        "stale history reached the output"
    );

    let mut zeros = vec![0.0; len];
    zeros[tail_at..].copy_from_slice(&tail);
    let mut fresh = runner(config(9, rule), Part::Harmonic);
    let want = run(&mut fresh, &zeros, 500);
    assert_eq!(out[tail_at + latency..], want[tail_at + latency..]);
}

/// Runs `input` through `hpss` and then `finish`: the output over the whole stream, the frames the
/// finish wrote and the `finish_len` asked before it. The finish's block is longer than
/// `finish_len` and filled with ones, so a frame written past it shows.
fn run_to_the_end(hpss: &mut Hpss<f64>, input: &[f64]) -> (Vec<f64>, usize, usize) {
    let mut output = run(hpss, input, 700);
    let finish_len = hpss.finish_len().get();
    let mut tail = vec![1.0; finish_len + 300];
    let written = hpss.finish(PlanesMut::mono(&mut tail)).unwrap().get();
    assert!(
        tail[finish_len..].iter().all(|&x| x == 0.0),
        "what follows the finish is silence"
    );
    output.extend_from_slice(&tail[..finish_len]);
    (output, finish_len, written)
}

/// The input delayed by `by` frames and zero-extended to `len`.
fn delayed_to(input: &[f64], by: usize, len: usize) -> Vec<f64> {
    let mut out = vec![0.0; by];
    out.extend_from_slice(input);
    out.resize(len, 0.0);
    out
}

/// `finish` gives the last `latency` frames: a click in the last window of the input comes out
/// whole in the percussive part, and a bin-centred sine in the harmonic part, each the input delayed
/// by `latency`, through the last sample and on to silence. The sine's frames at the end read the
/// future side of the median as silence, and the sine still wins the median there.
#[test]
fn a_finish_gives_the_delayed_input_through_the_last_sample() {
    let rate = SampleRate::new(48_000.0).unwrap();
    let len = 6_000;
    // A sine that fades out over its last 2_048 frames: an abrupt end is a click, which is the
    // percussive part's.
    let fade = 2_048;
    let mut tone = sine(len, Hz::new(20.0 * 48_000.0 / WINDOW as f64), rate);
    for (n, x) in tone[len - fade..].iter_mut().enumerate() {
        *x *= 0.5 * (1.0 + (core::f64::consts::PI * n as f64 / fade as f64).cos());
    }
    let mut click = vec![0.0; len];
    click[len - 40] = 1.0;
    for time in [9, 13, 17] {
        let rule = MaskRule::default();
        let cases = [(&tone, Part::Harmonic), (&click, Part::Percussive)];
        for (signal, part) in cases {
            let mut hpss = runner(config(time, rule), part);
            let latency = hpss.latency().get().get();
            let (out, finish_len, written) = run_to_the_end(&mut hpss, signal);
            assert_eq!(written, finish_len);
            assert!(finish_len >= latency, "{finish_len} frames hold {latency}");
            let want = delayed_to(signal, latency, out.len());
            // The sine's first frames are the stream's start, where a ring of silence and the sine's
            // onset make the median short of the sine; the oracle is the stream's steady part and
            // the whole of the tail.
            let from = if part == Part::Harmonic {
                latency + time * HOP
            } else {
                0
            };
            // The click is exact; the sine's mask is short of 1 by the leakage of its fade.
            let tolerance = if part == Part::Harmonic { 1e-3 } else { 1e-9 };
            assert_all_within(&out, &want, from, tolerance);
            assert_eq!(out.len(), len + finish_len);
        }
    }
}

/// The three parts of a finished stream sum to the input delayed by `latency`, in full: the
/// tail included, to silence.
#[test]
fn the_finished_parts_sum_to_the_delayed_input() {
    let input = noise(5_000, 31);
    for rule in [
        MaskRule::default(),
        MaskRule::Binary(Margin::NONE),
        MaskRule::Binary(Margin::new(2.0).unwrap()),
    ] {
        let mut sum = Vec::new();
        let mut latency = 0;
        for part in [Part::Harmonic, Part::Percussive, Part::Residual] {
            let mut hpss = runner(config(9, rule), part);
            latency = hpss.latency().get().get();
            let (out, ..) = run_to_the_end(&mut hpss, &input);
            sum.resize(out.len(), 0.0);
            for (s, x) in sum.iter_mut().zip(out) {
                *s += x;
            }
        }
        let want = delayed_to(&input, latency, sum.len());
        assert_all_within(&sum, &want, 0, 1e-9);
    }
}

/// `finish_len` is `window + hop - n % hop + time.half() * hop` for `n` frames taken since the
/// start: the transform's own plus the median's lookahead of `time.half()` hops, and the frames
/// written are that many, a stream that ended off the hop grid included.
#[test]
fn the_finish_len_is_the_window_and_the_lookahead() {
    for time in [1, 3, 9, 17, 33] {
        for len in [0, 100, 1_000, 3_333, 4_096] {
            let mut hpss = runner(config(time, MaskRule::default()), Part::Harmonic);
            let (_, finish_len, written) = run_to_the_end(&mut hpss, &noise(len, 3));
            assert_eq!(
                finish_len,
                WINDOW + HOP - len % HOP + time / 2 * HOP,
                "time {time}, {len} frames"
            );
            assert_eq!(written, finish_len, "time {time}, {len} frames");
        }
    }
}

/// A finish fills only as far as `output` reaches, and a block of the wrong width is refused with
/// nothing run.
#[test]
fn a_finish_into_a_short_block_writes_what_fits() {
    let input = noise(2_000, 6);
    let mut whole = runner(config(9, MaskRule::default()), Part::Harmonic);
    let (all, finish_len, _) = run_to_the_end(&mut whole, &input);
    let mut short = runner(config(9, MaskRule::default()), Part::Harmonic);
    let mut out = run(&mut short, &input, 700);
    let mut tail = vec![1.0; 700];
    let written = short.finish(PlanesMut::mono(&mut tail)).unwrap().get();
    assert_eq!(written, 700);
    assert!(finish_len > 700);
    out.extend_from_slice(&tail);
    assert_eq!(out[..], all[..input.len() + 700]);

    let mut hpss = runner(HpssConfig::default(), Part::Harmonic);
    let mut wide = [0.0f64; 256];
    let result = hpss.finish(PlanesMut::new(&mut wide, ChannelCount::STEREO).unwrap());
    assert!(matches!(result, Err(BlockMismatch::Output { .. })));
}

/// A finished processor that is reset is a fresh one, bit for bit: the finish leaves nothing the
/// reset does not clear.
#[test]
fn a_restart_after_a_finish_is_a_fresh_processor() {
    let input = noise(4_000, 12);
    let mut used = runner(HpssConfig::default(), Part::Percussive);
    run_to_the_end(&mut used, &noise(3_000, 77));
    used.restart();
    let mut fresh = runner(HpssConfig::default(), Part::Percussive);
    assert_eq!(run(&mut used, &input, 400), run(&mut fresh, &input, 400));
    assert_eq!(used.finish_len(), fresh.finish_len());
}

/// `discard` leaves the stream as `process` would: the same counts, and, a window on, the same
/// bits. The ring of past frames is the one state that cannot be rebuilt from the output, so equal
/// bits are the proof that it holds the frames as if they had been synthesised; the window right
/// after the discard is short of the overlap-add the discarded frames would have added.
#[test]
fn discard_leaves_the_stream_as_process_would_a_window_on() {
    let discarded = 2_048;
    let input = noise(12_000, 15);
    let total = 6_000;
    for time in [1, 9, 17] {
        let run_with = |discard: bool| {
            let mut hpss = runner(config(time, MaskRule::default()), Part::Harmonic);
            let mut out = vec![0.0; total];
            let needed = hpss.input_needed(Samples::new(discarded)).get();
            let first = if discard {
                hpss.discard(Planes::mono(&input[..needed]), Samples::new(discarded))
                    .unwrap()
            } else {
                hpss.process(
                    Planes::mono(&input[..needed]),
                    PlanesMut::mono(&mut out[..discarded]),
                )
                .unwrap()
            };
            assert_eq!(first.produced.get(), discarded);
            let rest = total - discarded;
            let more = hpss.input_needed(Samples::new(rest)).get();
            let at = first.consumed.get();
            let second = hpss
                .process(
                    Planes::mono(&input[at..at + more]),
                    PlanesMut::mono(&mut out[discarded..]),
                )
                .unwrap();
            assert_eq!(second.produced.get(), rest);
            (first, second, out)
        };
        let (kept_first, kept_second, kept) = run_with(false);
        let (dropped_first, dropped_second, dropped) = run_with(true);
        assert_eq!(dropped_first, kept_first, "time {time}");
        assert_eq!(dropped_second, kept_second, "time {time}");
        assert_eq!(
            &dropped[discarded + WINDOW..],
            &kept[discarded + WINDOW..],
            "time {time}"
        );
        let short = (discarded..discarded + WINDOW - HOP)
            .map(|n| (dropped[n] - kept[n]).abs())
            .fold(0.0, f64::max);
        assert!(short > 1e-3, "time {time}: the overlap-add was whole");
    }
}

/// A discarded stream that is reset is a fresh processor, bit for bit.
#[test]
fn a_restart_after_a_discard_is_a_fresh_processor() {
    let input = noise(4_000, 13);
    let mut used = runner(HpssConfig::default(), Part::Harmonic);
    let noisy = noise(3_000, 78);
    used.discard(Planes::mono(&noisy), Samples::new(1_500))
        .unwrap();
    used.restart();
    let mut fresh = runner(HpssConfig::default(), Part::Harmonic);
    assert_eq!(run(&mut used, &input, 400), run(&mut fresh, &input, 400));
}

/// A finish is the stream fed silence: the frames it writes are those of a stream given the input
/// and then `finish_len` zeros, bit for bit, the lookahead's frames included.
#[test]
fn a_finish_is_the_stream_fed_silence() {
    let input = noise(3_100, 41);
    for time in [3, 9, 17] {
        let fresh_runner = || runner(config(time, MaskRule::default()), Part::Harmonic);
        let mut ended = fresh_runner();
        let (ended_out, finish_len, _) = run_to_the_end(&mut ended, &input);
        let mut padded = fresh_runner();
        let mut with_zeros = input.clone();
        with_zeros.extend(std::iter::repeat_n(0.0, finish_len + 2 * WINDOW));
        let whole = run(&mut padded, &with_zeros, 700);
        assert_eq!(ended_out[..], whole[..ended_out.len()], "time {time}");
    }
}

/// A tone and a click that stop together, at every place on the hop grid: the masks of the frames
/// near the end differ from bin to bin, so their sound fills their windows. The output is exactly
/// silent after the tail, and some place sounds past a tail a hop shorter.
#[test]
fn the_tail_covers_the_ring_out_and_a_hop_less_does_not() {
    let rate = SampleRate::new(48_000.0).unwrap();
    let tone = sine(8 * WINDOW, Hz::new(1_234.5), rate);
    let mut longest = 0;
    for offset in 0..HOP {
        let rule = MaskRule::Binary(Margin::NONE);
        let mut percussive = runner(config(9, rule), Part::Percussive);
        let tail = percussive
            .tail(tutti_units::Db::new(-60.0))
            .samples()
            .unwrap()
            .get();
        assert_eq!(tail, WINDOW - 1);
        let last = 2_048 + offset;
        let mut input = vec![0.0; 8 * WINDOW];
        input[..=last].copy_from_slice(&tone[..=last]);
        input[last] = 4.0;
        let end = last + percussive.latency().get().get();
        let out = run(&mut percussive, &input, 700);
        assert!(
            out[end + tail + 1..].iter().all(|&v| v == 0.0),
            "the output sounds past the tail at offset {offset}"
        );
        let sounding = out[end + 1..=end + tail]
            .iter()
            .rposition(|v| v.abs() > 1e-9);
        longest = longest.max(sounding.map_or(0, |at| at + 1));
    }
    assert!(
        longest > WINDOW - 1 - HOP,
        "the longest ring-out is {longest}"
    );
}

/// The rule and the window along frequency changed while the stream runs apply from the next
/// frames, over the ring as it is: from a window on, the output is that of a processor built with
/// them, for a shorter and a longer window than the one it was built with.
#[test]
fn a_rule_and_a_frequency_window_changed_while_the_stream_runs_apply() {
    let input = noise(8_192, 31);
    let binary = MaskRule::Binary(Margin::new(1.5).unwrap());
    let built = config(9, MaskRule::Soft(Power::WIENER));
    for length in [3, 101] {
        let changed = HpssConfig::new(built.time, kernel(length), binary);
        let mut running = runner(built, Part::Harmonic);
        run(&mut running, &input[..4_096], 700);
        running.set_rule(binary);
        running.set_frequency(kernel(length));
        assert_eq!(running.config(), changed);
        let second = run(&mut running, &input[4_096..], 700);
        let want = run(&mut runner(changed, Part::Harmonic), &input, 700);
        let kept = run(&mut runner(built, Part::Harmonic), &input, 700);
        assert_eq!(second[2 * WINDOW..], want[4_096 + 2 * WINDOW..]);
        assert_ne!(second[2 * WINDOW..], kept[4_096 + 2 * WINDOW..]);
    }
}

/// Runs `input` (one plane of `width` channels after another) through `hpss` in blocks of `block`
/// frames and then to the end, and returns the output planes.
fn run_planes(hpss: &mut Hpss<f64>, input: &[f64], block: usize) -> Vec<Vec<f64>> {
    let (width, outputs) = (hpss.width(), hpss.output_width());
    let frames = input.len() / width.count();
    let mut planes = vec![Vec::new(); outputs.count()];
    let mut at = 0;
    while at < frames {
        let n = block.min(frames - at);
        let part: Vec<f64> = input
            .chunks(frames)
            .flat_map(|plane| plane[at..at + n].iter().copied())
            .collect();
        let mut out = vec![f64::NAN; outputs.count() * n];
        let counts = hpss
            .process(
                Planes::new(&part, width).unwrap(),
                PlanesMut::new(&mut out, outputs).unwrap(),
            )
            .unwrap();
        assert_eq!(counts.produced.get(), n);
        for (plane, chunk) in planes.iter_mut().zip(out.chunks(n)) {
            plane.extend_from_slice(chunk);
        }
        at += n;
    }
    let left = hpss.finish_len().get();
    let mut out = vec![f64::NAN; outputs.count() * left];
    let written = hpss
        .finish(PlanesMut::new(&mut out, outputs).unwrap())
        .unwrap();
    assert_eq!(written.get(), left);
    for (plane, chunk) in planes.iter_mut().zip(out.chunks(left)) {
        plane.extend_from_slice(chunk);
    }
    planes
}

/// One processor writes both parts: the sine of the left channel and the click of the right come
/// out in their own halves, the halves sum to the delayed input, and each half is what a processor
/// of that part writes, through a non-finite frame and to the last sample.
#[test]
fn both_parts_come_from_one_processor() {
    let frames = 8_192;
    let rate = SampleRate::new(48_000.0).unwrap();
    let mut input = sine(frames, Hz::new(1_500.0), rate);
    input.resize(2 * frames, 0.0);
    input[frames + 5_000] = 1.0;
    let config = config(17, MaskRule::Soft(Power::WIENER));
    let of = |part| Hpss::<f64>::new(ChannelCount::STEREO, geometry(), config, part);
    let mut both = of(Part::HarmonicAndPercussive);
    assert_eq!(both.output_width(), ChannelCount::from_count(4));
    let out = run_planes(&mut both, &input, 700);

    let latency = both.latency().get().get();
    for (c, plane) in input.chunks(frames).enumerate() {
        for n in 0..frames {
            let sum = out[c][n + latency] + out[2 + c][n + latency];
            assert!((sum - plane[n]).abs() <= 1e-9, "channel {c} frame {n}");
        }
    }
    let energy = |x: &[f64]| x.iter().map(|v| v * v).sum::<f64>();
    let steady = 2_048..4_096;
    assert!(energy(&out[2][steady.clone()]) < 0.01 * energy(&out[0][steady]));
    let click = 5_000 + latency;
    assert!(out[3][click] > 0.5 && out[1][click].abs() < 0.5);

    input[3_000] = f64::NAN;
    let mut both = of(Part::HarmonicAndPercussive);
    let out = run_planes(&mut both, &input, 700);
    for (first, part) in [(0, Part::Harmonic), (2, Part::Percussive)] {
        let alone = run_planes(&mut of(part), &input, 700);
        for c in 0..2 {
            let bits = |x: &[f64]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(
                bits(&out[first + c]),
                bits(&alone[c]),
                "{part:?} channel {c}"
            );
        }
    }
}

/// A runner with room for 33 frames along time, at a window of `time` of them.
fn roomy(time: usize, part: Part) -> Hpss<f64> {
    let mut hpss = runner(config(9, MaskRule::default()), part).with_longest_time(kernel(33));
    hpss.set_time(kernel(time));
    hpss
}

/// A tone that comes and goes, with clicks: what the two median windows mask differently.
fn mixed_signal(len: usize) -> Vec<f64> {
    let rate = SampleRate::new(48_000.0).unwrap();
    let mut x = sine(len, Hz::new(20.3 * 48_000.0 / WINDOW as f64), rate);
    for (n, x) in x.iter_mut().enumerate() {
        *x *= if (n / 1_500) % 2 == 0 { 0.5 } else { 0.05 };
        if n % 977 == 0 {
            *x += 0.5;
        }
    }
    x
}

/// The latency is that of the longest window along time, whatever window is in force: a click
/// lands there, and a short window on a long ring is that window's separation, later by the
/// lookahead it does not use.
#[test]
fn the_latency_is_the_longest_windows_and_the_window_is_what_is_in_force() {
    let input = mixed_signal(12_000);
    let mut short = runner(config(9, MaskRule::default()), Part::Harmonic);
    let mut long = roomy(9, Part::Harmonic);
    assert_eq!(long.longest_time(), kernel(33));
    assert_eq!(long.config().time, kernel(9));
    assert_eq!(long.latency().get().get(), WINDOW + 16 * HOP);
    assert_eq!(short.latency().get().get(), WINDOW + 4 * HOP);
    let by = (16 - 4) * HOP;
    let want = delayed(&run(&mut short, &input, 700), by);
    let got = run(&mut long, &input, 700);
    // Past the window of the stream's start, where the overlap-add is still filling.
    assert_all_within(
        &got,
        &want,
        by + short.latency().get().get() + WINDOW,
        1e-12,
    );
    long.set_time(kernel(65));
    assert_eq!(long.config().time, kernel(33), "no longer than the ring");
    assert_eq!(long.latency().get().get(), WINDOW + 16 * HOP);
}

/// Changing the window along time on a running processor is a fade of the synthesis window: the
/// output is the old window's to the frame it was changed at, the new window's from one window
/// after the frames already made, bit for bit, and between them it steps no more than either,
/// and a little for the fade.
#[test]
fn a_change_of_the_time_window_fades_within_one_window() {
    let input = mixed_signal(24_000);
    let (before, after) = (33, 3);
    let at = 12_000;
    for part in [Part::Harmonic, Part::Percussive] {
        let old = run(&mut roomy(before, part), &input, 500);
        let new = run(&mut roomy(after, part), &input, 500);
        let mut switched = roomy(before, part);
        let mut got = run(&mut switched, &input[..at], 500);
        switched.set_time(kernel(after));
        got.extend(run(&mut switched, &input[at..], 500));
        assert_eq!(got[..at], old[..at], "{part:?}");
        assert_eq!(got[at + WINDOW..], new[at + WINDOW..], "{part:?}");
        let differ = (at..at + 4_000)
            .map(|n| (old[n] - new[n]).abs())
            .fold(0.0, f64::max);
        assert!(differ > 1e-2, "{part:?}: the two windows mask alike");
        let step = |y: &[f64]| {
            y[at - 1..at + 2 * WINDOW]
                .windows(2)
                .fold(0.0f64, |m, w| m.max((w[1] - w[0]).abs()))
        };
        let bound = step(&old).max(step(&new)) + differ * 4.0 / WINDOW as f64;
        assert!(step(&got) <= bound, "{part:?}: {} over {bound}", step(&got));
    }
}

/// Toggling the window every few frames never steps the output further than the fade allows.
#[test]
fn toggling_the_time_window_does_not_click() {
    // A tone that fades in and out: no step of its own is more than its slope.
    let rate = SampleRate::new(48_000.0).unwrap();
    let mut input = sine(24_000, Hz::new(20.3 * 48_000.0 / WINDOW as f64), rate);
    for (n, x) in input.iter_mut().enumerate() {
        *x *= 0.275 - 0.225 * (core::f64::consts::TAU * n as f64 / 3_000.0).cos();
    }
    let step = |y: &[f64]| y.windows(2).fold(0.0f64, |m, w| m.max((w[1] - w[0]).abs()));
    for part in [Part::Harmonic, Part::Percussive] {
        let still = step(&run(&mut roomy(33, part), &input, 500)).max(step(&run(
            &mut roomy(3, part),
            &input,
            500,
        )));
        let mut hpss = roomy(33, part);
        let mut got = Vec::new();
        for (i, chunk) in input.chunks(HOP + 1).enumerate() {
            hpss.set_time(kernel(if i % 2 == 0 { 3 } else { 33 }));
            got.extend(run(&mut hpss, chunk, 500));
        }
        let heard = |y: &[f64]| y.iter().map(|x| x * x).sum::<f64>();
        let steady = heard(&run(&mut roomy(33, part), &input, 500)).min(heard(&run(
            &mut roomy(3, part),
            &input,
            500,
        )));
        assert!(
            heard(&got) >= 0.5 * steady,
            "{part:?}: the toggling lost the signal"
        );
        // Either window's output peaks at the input's half.
        let bound = still + 0.5 * 4.0 / WINDOW as f64;
        assert!(step(&got) <= bound, "{part:?}: {} over {bound}", step(&got));
    }
}
