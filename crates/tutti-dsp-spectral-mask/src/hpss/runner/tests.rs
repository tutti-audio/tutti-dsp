use tutti_buffers::{ChannelCount, Planes, PlanesMut};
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
        let latency = percussive.latency().samples().get();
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
    let latency = harmonic.latency().samples().get();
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
            latency = hpss.latency().samples().get();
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
fn a_reset_is_a_fresh_processor() {
    let input = noise(5_000, 2);
    let mut used = runner(HpssConfig::default(), Part::Percussive);
    run(&mut used, &noise(3_000, 99), 400);
    used.reset();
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
    let latency = hpss.latency().samples().get();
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
