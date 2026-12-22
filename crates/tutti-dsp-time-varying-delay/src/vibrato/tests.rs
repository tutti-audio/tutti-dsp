use tutti_buffers::{BlockMismatch, PlanesMut};
use tutti_dsp_delay_line::{DelayTime, InterpolationMode};
use tutti_dsp_fixtures::{assert_tail_covers, channel, noise, render};
use tutti_dsp_interpolation::Offset;
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_units::{Phase, SampleRate};

use super::*;

const RATE: SampleRate = SampleRate::HZ_48000;
const TAU: f64 = core::f64::consts::TAU;

/// A layout of `width` channels on a line of 20 ms (960 frames), the channels a quarter apart.
fn layout(width: ChannelCount, mode: InterpolationMode) -> ModulatedDelayLayout {
    ModulatedDelayLayout::new(
        width,
        RATE,
        DelayTime::new(Seconds::new(0.02)).unwrap(),
        Samples::new(240),
    )
    .with_spread(Phase::new(0.25).unwrap())
    .with_interpolation(mode)
}

/// A linear mono or stereo vibrato in `f64` around `centre` frames.
fn fresh_vibrato(width: ChannelCount, centre: f64, swing: f64, rate: f64) -> Vibrato<f64> {
    Vibrato::new(
        &layout(width, InterpolationMode::Linear),
        Seconds::new(centre / RATE.get()),
        Cents::new(swing),
        Hz::new(rate),
    )
}

/// The depth in frames of a swing of `cents` at `hz`: `(2^(cents / 1200) - 1) / (2 pi hz)`
/// seconds.
fn depth(cents: f64, hz: f64) -> f64 {
    (2f64.powf(cents / 1200.0) - 1.0) / (TAU * hz) * RATE.get()
}

/// One offset per frame for each control, with its law.
struct Drive<F> {
    centre: (Offset, Vec<F>),
    swing: (Offset, Vec<F>),
    rate: (Offset, Vec<F>),
}

impl<F: Float> Drive<F> {
    fn zeros(frames: usize) -> Self {
        let none = || (Offset::Linear, vec![F::ZERO; frames]);
        Self {
            centre: none(),
            swing: none(),
            rate: none(),
        }
    }

    fn signals(&self, at: core::ops::Range<usize>) -> VibratoSignals<'_, F> {
        fn modulation<F>(
            signal: &(Offset, Vec<F>),
            at: core::ops::Range<usize>,
        ) -> Modulation<'_, F> {
            Modulation {
                law: signal.0,
                frames: &signal.1[at],
            }
        }
        VibratoSignals {
            centre: modulation(&self.centre, at.clone()),
            swing: modulation(&self.swing, at.clone()),
            rate: modulation(&self.rate, at),
        }
    }

    fn run(&self, vibrato: &mut Vibrato<F>, input: &[F], cut: usize) -> Vec<F> {
        render(vibrato.width(), vibrato.width(), input, cut, |at, block| {
            vibrato.process(self.signals(at), block).unwrap();
        })
    }
}

fn run(vibrato: &mut Vibrato<f64>, input: &[f64], cut: usize) -> Vec<f64> {
    Drive::zeros(input.len()).run(vibrato, input, cut)
}

fn ramp(width: usize, frames: usize) -> Vec<f64> {
    (0..width)
        .flat_map(|_| (0..frames).map(|n| n as f64))
        .collect()
}

/// The delay at each frame, read off the output of a ramp: `n - y[n]`.
fn delays(y: &[f64]) -> Vec<f64> {
    y.iter().enumerate().map(|(n, y)| n as f64 - y).collect()
}

fn assert_same_bits<F: Float>(a: &[F], b: &[F], what: &str) {
    assert_eq!(a.len(), b.len());
    let differs = a
        .iter()
        .zip(b)
        .position(|(&a, &b)| Into::<f64>::into(a).to_bits() != Into::<f64>::into(b).to_bits());
    assert_eq!(differs, None, "{what}: the first frame that differs");
}

/// With signals of zeros a vibrato is the modulated delay of `Sweep::vibrato_clamped`, bit for
/// bit, through a retarget; and a signal of frames that are not finite, which takes the per-frame
/// loop, gives the same bits.
#[test]
fn offsets_of_zero_are_the_modulated_delay_of_the_vibrato_sweep() {
    fn check<F: Float>(mode: InterpolationMode) {
        let frames = 3_000;
        let input: Vec<F> = tutti_dsp_fixtures::planar(2, frames)
            .iter()
            .map(|&v: &f64| F::from_design(v))
            .collect();
        let layout = layout(ChannelCount::STEREO, mode);
        let first = (Seconds::new(0.005), Cents::new(40.0), Hz::new(5.0));
        // A depth that ramps for longer than the delay, so the output shows it.
        let then = (Seconds::new(0.008), Cents::new(400.0), Hz::new(7.0));

        let mut delay =
            ModulatedDelay::<F>::new(&layout, &Sweep::vibrato_clamped(first.0, first.1, first.2));
        delay.retarget(&Sweep::vibrato_clamped(then.0, then.1, then.2));
        let zeros = vec![F::ZERO; frames];
        let none = Modulation {
            law: Offset::Linear,
            frames: &zeros,
        };
        let want = render(
            ChannelCount::STEREO,
            ChannelCount::STEREO,
            &input,
            333,
            |_, block| {
                let signals = crate::ModulatedDelaySignals {
                    centre: none,
                    depth: none,
                    rate: none,
                    feedback: none,
                };
                delay.process(signals, block).unwrap();
            },
        );

        let mut nans = Drive::<F>::zeros(frames);
        for signal in [&mut nans.centre, &mut nans.swing, &mut nans.rate] {
            signal.1.fill(F::from_design(f64::NAN));
        }
        for (drive, what) in [(Drive::zeros(frames), "zeros"), (nans, "not finite")] {
            let mut vibrato = Vibrato::<F>::new(&layout, first.0, first.1, first.2);
            vibrato.retarget(then.0, then.1, then.2);
            assert_same_bits(&drive.run(&mut vibrato, &input, 333), &want, what);
        }
    }
    for mode in [InterpolationMode::Linear, InterpolationMode::CubicHermite] {
        check::<f32>(mode);
        check::<f64>(mode);
    }
}

/// A swing offset bends the pitch by what the formula states: with 100 cents more on 100, the
/// delay read off a ramp climbs by at most `2^(200 / 1200)` frames a frame and at least by 2 less
/// that. A rate offset of an octave on top keeps the pitch swing and halves the depth.
#[test]
fn a_swing_offset_bends_the_pitch_by_the_stated_cents() {
    let frames = 36_000;
    let peak = 2f64.powf(200.0 / 1200.0);
    for octaves in [0.0, 1.0] {
        let mut drive = Drive::zeros(frames);
        drive.swing.1.fill(100.0);
        drive.rate = (Offset::Octaves, vec![octaves; frames]);
        let mut vibrato = fresh_vibrato(ChannelCount::MONO, 400.0, 100.0, 4.0);
        let y = drive.run(&mut vibrato, &ramp(1, frames), 512);
        let (least, most) = y[1_000..]
            .windows(2)
            .map(|y| y[1] - y[0])
            .fold((f64::MAX, f64::MIN), |(lo, hi), s| (lo.min(s), hi.max(s)));
        assert!((most - peak).abs() < 1e-6, "{octaves}: {most}");
        assert!((least - (2.0 - peak)).abs() < 1e-6, "{octaves}: {least}");
        let reach = delays(&y)[1_000..]
            .iter()
            .fold(0.0f64, |m, &d| m.max((d - 400.0).abs()));
        let want = depth(200.0, 4.0 * 2f64.powf(octaves));
        assert!((reach - want).abs() < 1e-3, "{octaves}: {reach} {want}");
    }
}

/// Every frame's delay is the law of that frame's controls: `centre(n) + depth(swing(n), rate(n))
/// sin(2 pi phase(n))`, the phase the sum of the rates of the frames before, on both channels; and
/// a later call of zeros runs on from there at the control's rate.
#[test]
fn each_frame_is_the_vibrato_of_its_own_controls() {
    let (driven, frames) = (3_000, 5_000);
    let swing = |n: usize| {
        if n < driven {
            (n % 11) as f64 * 10.0
        } else {
            0.0
        }
    };
    let octaves = |n: usize| {
        if n < driven {
            ((n / 700) % 3) as f64 - 1.0
        } else {
            0.0
        }
    };
    let centre = |n: usize| if n < driven { (n % 7) as f64 } else { 0.0 };
    let mut drive = Drive::zeros(frames);
    drive.centre.1 = (0..frames).map(|n| centre(n) / RATE.get()).collect();
    drive.swing.1 = (0..frames).map(swing).collect();
    drive.rate = (Offset::Octaves, (0..frames).map(octaves).collect());
    let mut vibrato = fresh_vibrato(ChannelCount::STEREO, 400.0, 50.0, 20.0);
    let y = drive.run(&mut vibrato, &ramp(2, frames), 1_000);
    let mut phase = vec![0.0f64; frames];
    for n in 1..frames {
        phase[n] = phase[n - 1] + 20.0 * 2f64.powf(octaves(n - 1)) / RATE.get();
    }
    for c in 0..2 {
        let d = delays(channel(&y, ChannelCount::STEREO, c));
        for n in 600..frames {
            let rate = 20.0 * 2f64.powf(octaves(n));
            let want = 400.0
                + centre(n)
                + depth(50.0 + swing(n), rate) * (TAU * (phase[n] + c as f64 * 0.25)).sin();
            assert!((d[n] - want).abs() < 1e-7, "{c} {n}: {} {want}", d[n]);
        }
    }
}

/// While the depth ramps after a retarget, a driven frame is its own figure plus what the ramp has
/// still to go: within that of the law, the move falling to nothing in a line over eight frames a
/// frame of it (rounded up), and the law itself once it lands.
#[test]
fn a_driven_depth_ramp_stays_within_what_it_has_to_go() {
    let frames = 4_000;
    let mut drive = Drive::zeros(frames);
    drive.swing.1.fill(50.0);
    let mut vibrato = fresh_vibrato(ChannelCount::MONO, 500.0, 50.0, 2.5);
    vibrato.retarget(
        Seconds::new(500.0 / RATE.get()),
        Cents::new(150.0),
        Hz::new(2.5),
    );
    let d = delays(&drive.run(&mut vibrato, &ramp(1, frames), 512));
    let moved = depth(150.0, 2.5) - depth(50.0, 2.5);
    // The ramp is still in flight at frame 700 and lands before the end.
    assert!(moved * 8.0 > 1_000.0 && moved * 8.0 < 2_000.0, "{moved}");
    let steps = (moved * 8.0).ceil();
    let to_go = |n: usize| moved * (1.0 - (n + 1) as f64 / steps).max(0.0);
    for (n, &d) in d.iter().enumerate().skip(600) {
        let want = 500.0 + depth(200.0, 2.5) * (TAU * 2.5 * n as f64 / RATE.get()).sin();
        let left = to_go(n);
        assert!((d - want).abs() <= left + 1e-8, "{n}: {d} {want} {left}");
    }
    // In flight it is the figure less what is to go, under the sine.
    let n = 700;
    let left = to_go(n);
    let want = 500.0 + (depth(200.0, 2.5) - left) * (TAU * 2.5 * n as f64 / RATE.get()).sin();
    assert!((d[n] - want).abs() < 1e-8);
}

/// The clamps are `Sweep::vibrato_clamped`'s and the line's: a swing or a rate summed under zero is
/// a plain delay at the centre, a huge swing a depth of the line, and the centre stays in the line.
#[test]
fn a_sum_past_either_end_is_clamped() {
    let frames = 3_000;
    let sine = |n: usize| (TAU * 70.0 * n as f64 / RATE.get()).sin();
    let check = |drive: &Drive<f64>, want: &dyn Fn(usize) -> f64, what: &str| {
        let mut vibrato = fresh_vibrato(ChannelCount::MONO, 300.0, 100.0, 70.0);
        let d = delays(&drive.run(&mut vibrato, &ramp(1, frames), 256));
        for (n, d) in d.into_iter().enumerate().skip(1_000) {
            assert!((d - want(n)).abs() < 1e-8, "{what} {n}: {d} {}", want(n));
        }
    };
    let under = |signal: fn(&mut Drive<f64>) -> &mut (Offset, Vec<f64>), what: &str| {
        let mut drive = Drive::zeros(frames);
        signal(&mut drive).1.fill(-1e9);
        check(&drive, &|_| 300.0, what);
    };
    under(|d| &mut d.swing, "swing under zero");

    // A rate under zero stops the LFO where it is, with no depth: the plain delay.
    under(|d| &mut d.rate, "rate under zero");

    let mut drive = Drive::zeros(frames);
    drive.swing.1.fill(1e9);
    check(
        &drive,
        &|n| (300.0 + 960.0 * sine(n)).clamp(0.0, 960.0),
        "swing high",
    );

    let small = depth(100.0, 70.0);
    for (offset, at) in [(1e9, 960.0), (-1e9, 0.0)] {
        let mut drive = Drive::zeros(frames);
        drive.centre.1.fill(offset);
        check(
            &drive,
            &|n| (at + small * sine(n)).clamp(0.0, 960.0),
            "centre",
        );
    }
}

/// A rate summed under zero stops the LFO, as a rate under zero does at the controls, and does not
/// run it backwards: when the offset goes, the sweep runs on from where it stood.
#[test]
fn a_rate_under_zero_stops_the_lfo_where_it_stands() {
    let (stopped, frames) = (1_000, 3_000);
    let mut drive = Drive::zeros(frames);
    // 37 Hz under zero.
    drive.rate.1[..stopped].fill(-107.0);
    let mut vibrato = fresh_vibrato(ChannelCount::MONO, 300.0, 100.0, 70.0);
    let d = delays(&drive.run(&mut vibrato, &ramp(1, frames), 256));
    for (n, &d) in d.iter().enumerate().skip(stopped) {
        let phase = 70.0 * (n - stopped) as f64 / RATE.get();
        let want = 300.0 + depth(100.0, 70.0) * (TAU * phase).sin();
        assert!((d - want).abs() < 1e-7, "{n}: {d} {want}");
    }
}

/// A swing whose depth is past the line is the line's before the ramp's share is added, as the
/// controls' depth is: while the depth ramps up, a driven frame is that far short of the line.
#[test]
fn a_depth_past_the_line_is_the_line_less_what_the_ramp_has_to_go() {
    let frames = 1_400;
    let mut drive = Drive::zeros(frames);
    drive.swing.1.fill(1e9);
    let mut vibrato = fresh_vibrato(ChannelCount::MONO, 500.0, 50.0, 2.5);
    vibrato.retarget(
        Seconds::new(500.0 / RATE.get()),
        Cents::new(150.0),
        Hz::new(2.5),
    );
    let d = delays(&drive.run(&mut vibrato, &ramp(1, frames), 512));
    let moved = depth(150.0, 2.5) - depth(50.0, 2.5);
    let steps = (moved * 8.0).ceil();
    for (n, &d) in d.iter().enumerate().skip(960) {
        let left = moved * (1.0 - (n + 1) as f64 / steps).max(0.0);
        let want =
            (500.0 + (960.0 - left) * (TAU * 2.5 * n as f64 / RATE.get()).sin()).clamp(0.0, 960.0);
        assert!((d - want).abs() < 1e-8, "{n}: {d} {want} {left}");
    }
}

/// A frame that is not finite is an offset of 0 among frames that are.
#[test]
fn a_frame_that_is_not_finite_is_an_offset_of_zero() {
    let frames = 2_000;
    let input = tutti_dsp_fixtures::planar(2, frames);
    let (mut bad, mut zeroed) = (moving(frames), moving(frames));
    for (signal, other) in [
        (&mut bad.centre, &mut zeroed.centre),
        (&mut bad.swing, &mut zeroed.swing),
        (&mut bad.rate, &mut zeroed.rate),
    ] {
        for n in (5..frames).step_by(7) {
            signal.1[n] = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY][n % 3];
            other.1[n] = 0.0;
        }
    }
    let render_drive = |drive: &Drive<f64>| {
        let mut vibrato = fresh_vibrato(ChannelCount::STEREO, 400.0, 60.0, 6.0);
        drive.run(&mut vibrato, &input, 300)
    };
    assert_same_bits(&render_drive(&bad), &render_drive(&zeroed), "not finite");
}

/// Offsets of every control that vary, with a stretch of zeros.
fn moving(frames: usize) -> Drive<f64> {
    let wave = |n: usize, period: usize, size: f64| {
        if (700..1_100).contains(&n) {
            0.0
        } else {
            ((n % period) as f64 / period as f64 - 0.5) * size
        }
    };
    Drive {
        centre: (
            Offset::Linear,
            (0..frames).map(|n| wave(n, 97, 0.002)).collect(),
        ),
        swing: (
            Offset::Linear,
            (0..frames).map(|n| wave(n, 131, 80.0)).collect(),
        ),
        rate: (
            Offset::Octaves,
            (0..frames).map(|n| wave(n, 53, 3.0)).collect(),
        ),
    }
}

/// Where the stream is cut changes no bit, with every control driven and a ramp in flight.
#[test]
fn any_cut_of_a_driven_stream_renders_the_same_bits() {
    let frames = 3_000;
    let input = tutti_dsp_fixtures::planar(2, frames);
    let drive = moving(frames);
    let render_cut = |cut: usize| {
        let mut vibrato = Vibrato::new(
            &layout(ChannelCount::STEREO, InterpolationMode::CubicHermite),
            Seconds::new(0.005),
            Cents::new(40.0),
            Hz::new(5.0),
        );
        vibrato.retarget(Seconds::new(0.008), Cents::new(90.0), Hz::new(7.0));
        drive.run(&mut vibrato, &input, cut)
    };
    let whole = render_cut(frames);
    for cut in [1, 17, 64, 512] {
        assert_same_bits(&render_cut(cut), &whole, &format!("cut {cut}"));
    }
}

/// A signal shorter than the block is refused for each control and nothing runs.
#[test]
fn a_signal_shorter_than_the_block_is_refused() {
    let input = [0.5f64; 32];
    for short in 0..3 {
        let mut drive = Drive::<f64>::zeros(32);
        for (i, signal) in [&mut drive.centre, &mut drive.swing, &mut drive.rate]
            .into_iter()
            .enumerate()
        {
            signal.1.fill(0.001);
            if i == short {
                signal.1.truncate(31);
            }
        }
        let mut vibrato = fresh_vibrato(ChannelCount::MONO, 300.0, 50.0, 7.0);
        let mut output = [9.0f64; 32];
        let mut block = Block::new(
            tutti_buffers::Planes::new(&input, ChannelCount::MONO).unwrap(),
            PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
        )
        .unwrap();
        let signals = VibratoSignals {
            centre: Modulation {
                law: drive.centre.0,
                frames: &drive.centre.1,
            },
            swing: Modulation {
                law: drive.swing.0,
                frames: &drive.swing.1,
            },
            rate: Modulation {
                law: drive.rate.0,
                frames: &drive.rate.1,
            },
        };
        assert_eq!(
            vibrato.process(signals, &mut block),
            Err(BlockMismatch::Frames {
                expected: Samples::new(32),
                found: Samples::new(31),
            }),
            "control {short}"
        );
        assert_eq!(output, [9.0; 32]);
        let mut fresh = fresh_vibrato(ChannelCount::MONO, 300.0, 50.0, 7.0);
        let heard = noise(500, 1);
        assert_same_bits(
            &run(&mut vibrato, &heard, 100),
            &run(&mut fresh, &heard, 100),
            "after a refusal",
        );
    }
}

/// While driven the tail is the line and the read's frames, finite for a cubic read too, and it
/// covers the ring-out with the delay pushed to the end of the line; after a call of zeros it is
/// the sweep's again.
#[test]
fn the_tail_while_driven_is_the_line() {
    for mode in [InterpolationMode::Linear, InterpolationMode::CubicHermite] {
        let mut vibrato = Vibrato::<f64>::new(
            &layout(ChannelCount::MONO, mode),
            Seconds::new(0.005),
            Cents::new(40.0),
            Hz::new(5.0),
        );
        let own = vibrato.tail(TAIL_FLOOR);
        let (heard, frames) = (2_000, 5_000);
        let mut drive = Drive::zeros(frames);
        drive.centre.1.fill(1.0);
        let mut input = vec![0.0f64; frames];
        input[..heard].fill(1.0);
        let y = drive.run(&mut vibrato, &input, 512);
        let tail = vibrato.tail(TAIL_FLOOR);
        assert_eq!(tail, Tail::Finite(Samples::new(960 + 3)), "{mode:?}");
        assert_eq!(
            vibrato.tail_at(Seconds::ZERO, Cents::new(0.0), Hz::ZERO, TAIL_FLOOR),
            tail
        );
        assert_tail_covers("driven", &input[..heard], 963, TAIL_FLOOR, &[&y]);
        // The sweep's own figure would not cover it.
        let Tail::Finite(own_frames) = own else {
            panic!("a finite tail")
        };
        assert!(y[heard + own_frames.get()..].iter().any(|&v| v.abs() > 0.5));
        run(&mut vibrato, &[0.0; 64], 64);
        assert_eq!(vibrato.tail(TAIL_FLOOR), own, "{mode:?}");
    }
}

/// `advance` after driven frames stands for silent frames of offsets of zero.
#[test]
fn advance_after_driven_frames_is_the_silent_frames_it_stands_for() {
    let drive = moving(1_000);
    let heard = noise(2 * 1_000, 1);
    let next = noise(2 * 2_000, 2);
    for n in [1usize, 97, 48_000] {
        let mut skipped = fresh_vibrato(ChannelCount::STEREO, 300.0, 50.0, 7.0);
        drive.run(&mut skipped, &heard, 1_000);
        assert!(!skipped.is_at_rest());
        let mut silent = skipped.clone();
        skipped.advance(Samples::new(n));
        assert!(skipped.is_at_rest());
        silent.reset();
        run(&mut silent, &vec![0.0; 2 * n], 4_096);
        assert_same_bits(
            &run(&mut skipped, &next, 2_000),
            &run(&mut silent, &next, 2_000),
            &format!("advance({n})"),
        );
    }
}

/// `advance` over no frames is no call at all: a vibrato whose line rings then renders the bits of
/// one that was not advanced.
#[test]
fn advance_over_no_frames_changes_nothing() {
    let mut vibrato = fresh_vibrato(ChannelCount::STEREO, 300.0, 50.0, 7.0);
    run(&mut vibrato, &noise(2 * 1_000, 1), 1_000);
    let mut advanced = vibrato.clone();
    advanced.advance(Samples::ZERO);
    let next = noise(2 * 2_000, 2);
    assert_same_bits(
        &run(&mut advanced, &next, 2_000),
        &run(&mut vibrato, &next, 2_000),
        "advance(0)",
    );
}
