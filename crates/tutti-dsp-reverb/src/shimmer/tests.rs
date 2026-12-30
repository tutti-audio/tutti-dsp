use super::*;
use crate::MaxDecay;
use crate::lowered::{FLOORS, assert_covers};
use alloc::vec::Vec;
use tutti_dsp_fixtures::noise;
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_dsp_stft::{HopSize, StftGeometry, WindowLength};
use tutti_units::{Hz, Seconds};

const RATE: SampleRate = SampleRate::HZ_48000;
const LINES: usize = 4;

fn geometry(length: usize, hop: usize) -> ColaGeometry {
    ColaGeometry::try_from(StftGeometry::new(
        RATE,
        WindowLength::new(Samples::new(length)).unwrap(),
        HopSize::new(Samples::new(hop)).unwrap(),
    ))
    .unwrap()
}

fn interval(cents: f64) -> PitchShift {
    PitchShift::new(cents).unwrap()
}

fn layout() -> FdnLayout {
    FdnLayout::tuned(RATE, LINES).with_width(ChannelCount::MONO)
}

fn controls(t60: f64) -> FdnControls {
    let t = Some(Seconds::new(t60));
    FdnControls {
        low: t,
        mid: t,
        high: t,
        ..FdnControls::DEFAULT
    }
}

fn shimmer(cents: f64, amount: f64, controls: &FdnControls) -> Shimmer<f64> {
    let mut shimmer = Shimmer::new(&layout(), RATE, interval(cents), geometry(1_024, 256)).unwrap();
    shimmer.retarget(controls).unwrap();
    shimmer.set_amount(Mix::new(amount).unwrap());
    shimmer.jump_to_target();
    shimmer
}

fn run(shimmer: &mut Shimmer<f64>, input: &[f64], block: usize) -> Vec<f64> {
    let mut out = vec![0.0; input.len()];
    for (x, y) in input.chunks(block).zip(out.chunks_mut(block)) {
        let mut b = Block::new(Planes::mono(x), PlanesMut::mono(y)).unwrap();
        shimmer.process(&mut b).unwrap();
    }
    out
}

/// `input` then silence, `frames` long.
fn padded(mut input: Vec<f64>, frames: usize) -> Vec<f64> {
    input.resize(frames, 0.0);
    input
}

fn energy(x: &[f64]) -> f64 {
    x.iter().map(|v| v * v).sum()
}

/// The squared magnitude of the DTFT of the Hann-windowed `x` at `f`, by Goertzel's recurrence.
fn power_at(x: &[f64], f: Hz) -> f64 {
    let n = x.len() as f64;
    let c = 2.0 * (core::f64::consts::TAU * f.get() / RATE.get()).cos();
    let (mut a, mut b) = (0.0, 0.0);
    for (i, &v) in x.iter().enumerate() {
        let w = 0.5 - 0.5 * (core::f64::consts::TAU * i as f64 / n).cos();
        (a, b) = (v * w + c * a - b, a);
    }
    a * a + b * b - c * a * b
}

/// With no share shifted the shimmer is the network with a delay of one chunk and the shifter's
/// latency in its feedback, bit for bit, and `loop_delay` states that delay.
#[test]
fn an_amount_of_zero_is_the_reverb_with_the_loop_delay_in_its_feedback() {
    let mut shimmer = shimmer(1_200.0, 0.0, &controls(1.0));
    let mut shifter = PitchShifter::<f64>::new(ChannelCount::MONO, geometry(1_024, 256));
    shifter.retarget(StretchFactor::UNITY, interval(1_200.0));
    let delay = 32 + shifter.latency().get().get();
    assert_eq!(shimmer.loop_delay(), Samples::new(delay));

    let mut reverb = FdnReverb::<f64>::new(&layout(), RATE).unwrap();
    reverb.retarget(&controls(1.0)).unwrap();
    reverb.jump_to_target();
    let x = padded(noise(500, 3), 12_000);
    let mut want = vec![0.0; x.len()];
    let mut held_back = vec![[0.0; LINES]; delay];
    let mut at = 0;
    let mut block = Block::new(Planes::mono(&x), PlanesMut::mono(&mut want)).unwrap();
    reverb
        .process_with(&mut block, |_, f| {
            for (f, d) in f.iter_mut().zip(&mut held_back[at]) {
                core::mem::swap(f, d);
            }
            at = (at + 1) % delay;
        })
        .unwrap();
    assert_eq!(run(&mut shimmer, &x, 512), want);
}

/// At no interval the shifter gives its input back after its latency, so the shimmer with all of
/// the feedback shifted is the one with none, to the bound `G` (within half a percent of 1 for a
/// whole ratio): the shifter's latency is counted into the delay. A frame off would differ by as
/// much as the noise itself.
#[test]
fn the_shifted_path_is_aligned_with_the_dry_one() {
    let x = padded(noise(500, 3), 9_000);
    let mut shifted = shimmer(0.0, 1.0, &controls(1.0));
    assert!((shifted.shifter_gain_bound() - 1.0).abs() < 5e-3);
    let got = run(&mut shifted, &x, 512);
    let want = run(&mut shimmer(0.0, 0.0, &controls(1.0)), &x, 512);
    let difference: Vec<f64> = got.iter().zip(&want).map(|(a, b)| a - b).collect();
    // Past the first trip, where the feedback is what is heard.
    assert!(energy(&want[4_000..]) > 1e-3);
    assert!(
        energy(&difference) < 1e-3 * energy(&want[4_000..]),
        "{} against {}",
        energy(&difference),
        energy(&want[4_000..])
    );
}

/// A shimmer an octave up moves what recirculates up an octave: a 1 kHz burst comes back at
/// 2 kHz, which the dry network does not make.
#[test]
fn an_octave_up_moves_the_recirculating_energy_an_octave_up() {
    let burst: Vec<f64> = tutti_dsp_fixtures::sine(4_800, Hz::new(1_000.0), RATE);
    let x = padded(burst, 24_000);
    let window = |y: &[f64]| y[8_000..16_192].to_vec();
    let dry = window(&run(&mut shimmer(1_200.0, 0.0, &controls(2.0)), &x, 512));
    let wet = window(&run(&mut shimmer(1_200.0, 1.0, &controls(2.0)), &x, 512));
    let (at_1k, at_2k) = (Hz::new(1_000.0), Hz::new(2_000.0));
    assert!(
        power_at(&wet, at_2k) > 1_000.0 * power_at(&dry, at_2k),
        "{} against {}",
        power_at(&wet, at_2k),
        power_at(&dry, at_2k)
    );
    assert!(power_at(&wet, at_2k) > 10.0 * power_at(&wet, at_1k));
    assert!(power_at(&dry, at_1k) > 100.0 * power_at(&dry, at_2k));
}

/// The stated tail covers the ring-out: past it the response to an impulse is under the floor, for
/// shares up to all of the feedback and intervals up, between and down.
#[test]
fn the_response_is_under_the_floor_past_the_stated_tail() {
    let floor = Db::new(-60.0);
    for (cents, amount) in [(1_200.0, 1.0), (700.0, 0.5), (-1_200.0, 1.0), (0.0, 1.0)] {
        let mut shimmer = shimmer(cents, amount, &controls(0.1));
        let Tail::Finite(tail) = shimmer.tail(floor) else {
            panic!("{cents}: {:?}", shimmer.tail(floor));
        };
        let tail = tail.get();
        assert!(tail < 60_000, "{cents} cents: {tail}");
        let y = run(&mut shimmer, &padded(vec![1.0], tail + 8_192), 512);
        let loudest = y[tail + 1..].iter().fold(0.0f64, |m, v| m.max(v.abs()));
        assert!(
            loudest < floor.to_amplitude().get(),
            "{cents} cents, {amount}: {loudest} past {tail}"
        );
        assert!(y[..tail].iter().any(|v| v.abs() > 0.01));
    }
}

/// The longest decay, the largest size and every frame of the feedback shifted: the loop falls,
/// since the shifted path loses `G` a trip. A lossless network is stated unbounded and does not
/// grow either.
#[test]
fn the_loop_does_not_grow_at_the_most_it_can_be_given() {
    let longest = FdnControls {
        size: Mix::WET,
        ..controls(MaxDecay::CAP.get())
    };
    let lossless = FdnControls {
        size: Mix::WET,
        ..FdnControls::LOSSLESS
    };
    for (cents, controls) in [(1_200.0, longest), (700.0, lossless), (1_200.0, lossless)] {
        let mut shimmer = shimmer(cents, 1.0, &controls);
        let x = padded(noise(12_000, 9), 96_000);
        let y = run(&mut shimmer, &x, 512);
        let second = |k: usize| energy(&y[k * 24_000..(k + 1) * 24_000]);
        assert!(second(1) < second(0), "{cents}");
        assert!(
            second(3) < 0.1 * second(1),
            "{cents}: {} {}",
            second(1),
            second(3)
        );
    }
    assert_eq!(
        shimmer(1_200.0, 1.0, &lossless).tail(Db::new(-60.0)),
        Tail::Unbounded
    );
}

/// `G` is at least what the shifter gains in amplitude on the signals tried, at whole and other
/// ratios, and at an octave up with four hops a window is `sqrt(2)`.
#[test]
fn the_shifter_gains_no_more_than_the_stated_bound() {
    let octave = bounds(geometry(1_024, 256), 2.0);
    assert!(
        octave.gain >= core::f64::consts::SQRT_2 && octave.gain < 1.01 * core::f64::consts::SQRT_2,
        "{}",
        octave.gain
    );
    let mut impulses = vec![0.0; 8_192];
    impulses.iter_mut().step_by(97).for_each(|v| *v = 1.0);
    let signals = [
        noise(8_192, 1),
        impulses,
        tutti_dsp_fixtures::sine(8_192, Hz::new(375.0), RATE),
        tutti_dsp_fixtures::sine(8_192, Hz::new(11_997.0), RATE),
    ];
    for cents in [1_900.0, 1_200.0, 700.0, 100.0, 0.0, -500.0, -1_200.0] {
        let ratio = interval(cents).ratio();
        let gain = bounds(geometry(1_024, 256), ratio).gain;
        for x in &signals {
            let mut shifter = PitchShifter::<f64>::new(ChannelCount::MONO, geometry(1_024, 256));
            shifter.retarget(StretchFactor::UNITY, interval(cents));
            let mut out = vec![0.0; 16_384];
            let input = padded(x.clone(), out.len());
            for (x, y) in input.chunks(32).zip(out.chunks_mut(32)) {
                shifter
                    .process(Planes::mono(x), PlanesMut::mono(y))
                    .unwrap();
            }
            // Past the window the shimmer silences.
            let got = energy(&out[1_024..]).sqrt() / energy(x).sqrt();
            assert!(got <= gain, "{cents} cents: {got} over {gain}");
        }
    }
}

/// An input frame reaches the shifter's output no later than the spread past its latency: the
/// reverb's loop delay, which the tail counts, is the latest a shifted echo arrives.
#[test]
fn a_shifted_echo_arrives_within_the_reverbs_loop_delay() {
    for cents in [1_200.0, 700.0, 0.0, -1_200.0] {
        let shimmer = shimmer(cents, 1.0, &controls(1.0));
        let latest = shimmer.reverb().loop_delay().get() - 32;
        for at in [1_000, 1_077, 1_131, 1_250] {
            let mut shifter = PitchShifter::<f64>::new(ChannelCount::MONO, geometry(1_024, 256));
            shifter.retarget(StretchFactor::UNITY, interval(cents));
            let mut x = vec![0.0; 8_192];
            x[at] = 1.0;
            let mut out = vec![0.0; x.len()];
            for (x, y) in x.chunks(32).zip(out.chunks_mut(32)) {
                shifter
                    .process(Planes::mono(x), PlanesMut::mono(y))
                    .unwrap();
            }
            let last = out.iter().rposition(|v| v.abs() > 1e-12).unwrap();
            assert!(
                last - at <= latest,
                "{cents} cents at {at}: {} over {latest}",
                last - at
            );
        }
    }
}

/// With lines that mix not at all, the echoes of the shimmer are not the exact echoes of a comb,
/// so its tail is the energy bound of the loop and longer than a comb's figure for the same delay.
#[test]
fn the_tail_of_unmixed_lines_is_the_energy_bound() {
    let parallel = FdnControls {
        diffusion: Mix::DRY,
        ..controls(1.0)
    };
    let shimmer = shimmer(1_200.0, 0.5, &parallel);
    let mut reverb = FdnReverb::<f64>::new(&layout(), RATE).unwrap();
    reverb.retarget(&parallel).unwrap();
    reverb.jump_to_target();
    reverb.set_loop_delay(shimmer.reverb().loop_delay());
    let floor = Db::new(-60.0);
    let (Tail::Finite(stated), Tail::Finite(comb)) = (shimmer.tail(floor), reverb.tail(floor))
    else {
        panic!("finite tails")
    };
    assert!(stated > comb, "{stated:?} {comb:?}");
}

/// The shifted part of a new shimmer is silent for the first window of the shifter's output, which
/// analysis frames from before the stream would have covered, though the feedback is loud from the
/// first frame. A reset keeps the stream's frames where they are: it then gives what one that ran
/// silence gives.
#[test]
fn the_shifted_part_starts_after_the_first_window() {
    fn feed(shimmer: &mut Shimmer<f64>, x: &[f64]) -> Vec<f64> {
        x.iter()
            .enumerate()
            .map(|(i, &v)| {
                let mut f = [v; LINES];
                shimmer.feedback.frame(i % 32, &mut f);
                f[0]
            })
            .collect()
    }
    let x = noise(4_096, 6);
    let mut reset = shimmer(1_200.0, 1.0, &controls(1.0));
    let out = feed(&mut reset, &x);
    // 384 frames of the shifter's output at an octave up, a chunk late.
    assert!(out[..32 + 384].iter().all(|&y| y == 0.0));
    assert!(energy(&out) > 1.0);
    reset.reset();
    let mut silent = shimmer(1_200.0, 1.0, &controls(1.0));
    feed(&mut silent, &vec![0.0; 4_096]);
    let (after, expected) = (feed(&mut reset, &x), feed(&mut silent, &x));
    for (frame, (y, z)) in after.iter().zip(&expected).enumerate() {
        assert!((y - z).abs() < 1e-9, "frame {frame}: {y} against {z}");
    }
    assert!(energy(&after) > 1.0);
}

/// What goes back into the lines is `(1 - amount) d + amount s / G`: `d` the feedback of
/// `loop_delay` frames before and `s` what a shifter of the test's own makes of the feedback, fed
/// in chunks of 32, past the first window.
#[test]
fn the_feedback_is_the_delayed_and_the_shifted_divided_by_the_bound() {
    let mut shimmer = shimmer(1_200.0, 0.25, &controls(1.0));
    let delay = shimmer.loop_delay().get();
    let gain = shimmer.shifter_gain_bound();
    // At an octave up the bound is at least `sqrt(2)`: the analysis frames are twice as dense as the synthesis.
    assert!(gain >= core::f64::consts::SQRT_2);
    let x = noise(8_192, 6);
    let mut shifter = PitchShifter::<f64>::new(ChannelCount::MONO, geometry(1_024, 256));
    shifter.retarget(StretchFactor::UNITY, interval(1_200.0));
    let mut shifted = vec![0.0; x.len()];
    for (x, y) in x.chunks(32).zip(shifted.chunks_mut(32)) {
        shifter
            .process(Planes::mono(x), PlanesMut::mono(y))
            .unwrap();
    }
    for (n, &v) in x.iter().enumerate() {
        let mut f = [v; LINES];
        shimmer.feedback.frame(n % 32, &mut f);
        // The first window of the shifter is silenced.
        if n >= delay && n >= 32 + 384 {
            let want = 0.75 * x[n - delay] + 0.25 * shifted[n - 32] / gain;
            assert!((f[0] - want).abs() < 1e-12, "frame {n}: {} {want}", f[0]);
        }
    }
}

#[test]
fn the_output_does_not_depend_on_the_blocks_and_the_tail_waits_for_the_amount() {
    let x = padded(noise(3_000, 5), 8_000);
    let start = |amount| shimmer(700.0, amount, &controls(1.0));
    let want = run(&mut start(0.8), &x, 8_000);
    for block in [1, 31, 33, 700] {
        assert_eq!(run(&mut start(0.8), &x, block), want, "blocks of {block}");
    }
    let mut moving = start(0.8);
    moving.set_amount(Mix::DRY);
    assert_eq!(moving.tail(Db::new(-60.0)), Tail::Unknown);
    run(&mut moving, &[0.0; 2_048], 512);
    assert!(moving.tail(Db::new(-60.0)).samples().is_some());
    assert_eq!(moving.amount(), Mix::DRY);
    assert_eq!(moving.latency(), Latency::ZERO);
}

/// A NaN or an infinity in the input resets the whole shimmer after its block, and `reset` does
/// the same: what follows is what a new shimmer makes.
#[test]
fn a_non_finite_input_and_a_reset_leave_a_new_shimmer() {
    let after = padded(noise(500, 8), 8_192);
    let start = || shimmer(1_200.0, 0.5, &controls(1.0));
    let want = run(&mut start(), &after, 512);
    for bad in [f64::NAN, f64::INFINITY] {
        let mut poisoned = start();
        run(&mut poisoned, &noise(8_192, 2), 512);
        let mut x = noise(512, 4);
        x[100] = bad;
        run(&mut poisoned, &x, 512);
        assert_eq!(run(&mut poisoned, &after, 512), want, "{bad}");
    }
    let mut cleared = start();
    run(&mut cleared, &noise(8_192, 2), 512);
    cleared.reset();
    assert_eq!(run(&mut cleared, &after, 512), want);
}

/// The frames of silence, in blocks of 32, after `x` until the shimmer is at rest.
fn frames_to_rest(shimmer: &mut Shimmer<f32>, x: &[f32], within: usize) -> usize {
    let mut out = [0.0f32; 32];
    let mut run32 = |shimmer: &mut Shimmer<f32>, x: &[f32]| {
        let mut b = Block::new(Planes::mono(x), PlanesMut::mono(&mut out[..x.len()])).unwrap();
        shimmer.process(&mut b).unwrap();
    };
    for x in x.chunks(32) {
        run32(shimmer, x);
    }
    let mut frames = 0;
    while !shimmer.is_at_rest() {
        run32(shimmer, &[0.0; 32]);
        frames += 32;
        assert!(frames <= within, "still ringing after {within} frames");
    }
    frames
}

fn single(layout: &FdnLayout, amount: f64, t60: f64) -> Shimmer<f32> {
    let mut shimmer = Shimmer::new(layout, RATE, interval(1_200.0), geometry(512, 128)).unwrap();
    shimmer.retarget(&controls(t60)).unwrap();
    shimmer.set_amount(Mix::new(amount).unwrap());
    shimmer.jump_to_target();
    shimmer
}

/// Lines far shorter than the loop's delay, so that they are often empty while the delayed
/// feedback and the shifter still ring.
fn short_lines() -> FdnLayout {
    let lengths = [7, 11, 13, 17].map(|m| core::num::NonZeroUsize::new(m).unwrap());
    FdnLayout::new(lengths.to_vec()).with_width(ChannelCount::MONO)
}

fn floats(x: Vec<f64>) -> Vec<f32> {
    x.into_iter().map(|v| v as f32).collect()
}

/// A shimmer comes to rest within the stated bound, and from there silence gives exact zeros.
#[test]
fn a_shimmer_at_rest_gives_exact_silence_and_gets_there_in_the_stated_time() {
    flush_denormals::with_no_denormals(|| {
        for (layout, amount) in [(layout(), 1.0), (layout(), 0.0), (short_lines(), 0.5)] {
            let mut shimmer = single(&layout, amount, 0.1);
            assert!(shimmer.is_at_rest());
            let longest = layout.lengths().iter().map(|m| m.get()).max().unwrap();
            let Tail::Finite(tail) = shimmer.tail(Db::new(-380.0)) else {
                panic!("{:?}", shimmer.tail(Db::new(-380.0)));
            };
            // 4 000 frames of the shelves' fall.
            let within = tail.get() + 2 * longest + 4_000 + shimmer.rest_frames().get();
            let x = floats(noise(2_000, 3));
            let frames = frames_to_rest(&mut shimmer, &x, within);
            assert!(frames >= shimmer.rest_frames().get(), "{frames}");
            let mut out = vec![0.0f32; 8_192];
            let silence = vec![0.0f32; 8_192];
            let mut b = Block::new(Planes::mono(&silence), PlanesMut::mono(&mut out)).unwrap();
            shimmer.process(&mut b).unwrap();
            assert!(out.iter().all(|&y| y == 0.0), "{amount}");
            assert!(shimmer.is_at_rest());
        }
    });
}

/// `advance` leaves a shimmer at rest where running the silence does: what comes after is the same,
/// bit for bit, whatever the stretch advanced and with a ramp in flight.
#[test]
fn advancing_a_shimmer_at_rest_is_running_the_silence() {
    flush_denormals::with_no_denormals(|| {
        let x = floats(noise(1_500, 8));
        let after = floats(padded(noise(1_500, 9), 8_000));
        for skipped in [0, 5, 32, 131, 1_000, 12_345] {
            let mut ran = single(&short_lines(), 0.5, 0.1);
            let mut frames = frames_to_rest(&mut ran, &x, 100_000);
            // Leave the chunk in the middle.
            let odd = |shimmer: &mut Shimmer<f32>, n: usize| {
                let silence = vec![0.0f32; n];
                let mut out = vec![0.0f32; n];
                let mut b = Block::new(Planes::mono(&silence), PlanesMut::mono(&mut out)).unwrap();
                shimmer.process(&mut b).unwrap();
            };
            odd(&mut ran, 17);
            frames += 17;
            ran.set_amount(Mix::new(0.9).unwrap());
            let mut advanced = ran.clone();
            odd(&mut ran, skipped);
            advanced.advance(Samples::new(skipped));
            assert!(advanced.is_at_rest(), "{frames}");
            let run32 = |shimmer: &mut Shimmer<f32>| {
                let mut out = vec![0.0f32; after.len()];
                let mut b = Block::new(Planes::mono(&after), PlanesMut::mono(&mut out)).unwrap();
                shimmer.process(&mut b).unwrap();
                out
            };
            let (want, got) = (run32(&mut ran), run32(&mut advanced));
            assert!(want.iter().any(|&y| y != 0.0));
            assert_eq!(got, want, "{skipped} frames skipped");
        }
    });
}

/// The lines filled at a long decay are still full when the decay is made short, so the figure after
/// the ramp is still that of the long one.
#[test]
fn the_tail_counts_what_an_earlier_longer_decay_left_in_the_loop() {
    for (amount, from, to) in [(0.0, 6.0, 0.2), (0.5, 6.0, 0.2)] {
        let mut s = shimmer(1_200.0, amount, &controls(from));
        run(&mut s, &vec![1.0; 200_000], 512);
        let before = FLOORS.map(|floor| s.tail(floor));
        s.retarget(&controls(to)).unwrap();
        run(&mut s, &[1.0; 2_000], 512);
        let stated = FLOORS.map(|floor| s.tail(floor));
        assert_eq!(stated, before, "{amount}");
        assert_covers("decay", stated, |x| vec![run(&mut s, x, 512)]);
    }
}

/// A share that changed mixed the paths' energies, which the loop's bound does not cover, and a
/// freeze left in the shifter what the reverb cannot see: no figure until the shimmer is silent.
#[test]
fn a_tail_after_the_share_moved_or_a_freeze_is_unknown_until_rest() {
    for freeze in [true, false] {
        let mut s = shimmer(1_200.0, 0.5, &controls(0.5));
        run(&mut s, &vec![1.0; 20_000], 512);
        if freeze {
            s.set_frozen(true);
            run(&mut s, &vec![0.0; 20_000], 512);
            s.set_frozen(false);
        } else {
            s.set_amount(Mix::new(0.2).unwrap());
        }
        run(&mut s, &[1.0; 8_000], 512);
        assert_eq!(s.tail(TAIL_FLOOR), Tail::Unknown, "{freeze}");
        flush_denormals::with_no_denormals(|| run(&mut s, &vec![0.0; 2_000_000], 512));
        assert!(s.is_at_rest(), "{freeze}");
        assert!(matches!(s.tail(TAIL_FLOOR), Tail::Finite(_)), "{freeze}");
        run(&mut s, &[1.0; 8], 8);
        assert!(matches!(s.tail(TAIL_FLOOR), Tail::Finite(_)), "{freeze}");
    }
}
