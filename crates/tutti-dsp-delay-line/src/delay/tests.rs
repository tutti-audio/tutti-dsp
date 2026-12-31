use super::*;
use crate::DelayTime;
use crate::testing::binary_rate;
use tutti_buffers::{Planes, PlanesMut};
use tutti_dsp_fixtures::{assert_close, assert_tail_covers, impulse, tail_stimuli, wide_signal};
use tutti_dsp_interpolation::{Modulation, Offset};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_music::{NoteDuration, NoteValue};
use tutti_units::Db;

// The tests other than the `f64` ones pin the `f32` instantiation, the session's audio format, so
// their tolerances are `f32`'s.

const MAX: f64 = 1.0;

fn max_delay(seconds: f64) -> DelayTime {
    DelayTime::new(Seconds::new(seconds)).unwrap()
}

fn controls(time: f64, feedback: f64, cross: f64) -> DelayControls {
    DelayControls {
        sync: DelaySync::Free,
        time: Seconds::new(time),
        feedback: Feedback::clamped(feedback),
        cross_feedback: Feedback::clamped(cross),
    }
}

fn mono(mode: InterpolationMode) -> DelayLayout {
    DelayLayout::new(ChannelCount::MONO, max_delay(MAX))
        .unwrap()
        .with_interpolation(mode)
}

/// A stereo delay: the default swap routing, the channels linked in time.
fn stereo() -> DelayLayout {
    DelayLayout::new(ChannelCount::STEREO, max_delay(MAX)).unwrap()
}

/// A stereo delay with no routing between the channels and a time of its own for the right.
fn stereo_apart(right: f64) -> DelayLayout {
    stereo()
        .with_routing(FeedbackRouting::none(ChannelCount::STEREO))
        .unwrap()
        .with_times(ChannelTimes::try_from(&[Seconds::new(right)][..]).unwrap())
        .unwrap()
}

/// The steps of a 5 ms feedback ramp at `rate`.
fn gain_ramp(rate: SampleRate) -> Samples {
    Samples::new(<f64 as tutti_units::Real>::ceil(0.005 * rate.get()) as usize)
}

/// A delay as a node holds it.
struct Rig {
    delay: Delay<f32>,
}

impl Rig {
    /// `layout` at `rate`, at rest on `c`.
    fn at_rest(layout: &DelayLayout, c: &DelayControls, rate: SampleRate) -> Self {
        let mut rig = Self {
            delay: Delay::new(layout, rate, gain_ramp(rate)),
        };
        rig.retarget(c);
        rig.delay.jump_to_target();
        rig
    }

    fn retarget(&mut self, c: &DelayControls) {
        self.delay.retarget(c, None);
    }

    /// `audio` (one slice per channel) through the delay in blocks of `block`, with the time and
    /// feedback offsets (linear, in seconds and in feedback) where given and zeros where not.
    fn run_in(
        &mut self,
        audio: &[Vec<f32>],
        signals: [Option<&[f32]>; 2],
        block: usize,
    ) -> Vec<Vec<f32>> {
        let laws = [Offset::Linear; 2];
        self.run_with(audio, signals, laws, block)
    }

    /// [`run_in`](Self::run_in) with the law of each signal.
    fn run_with(
        &mut self,
        audio: &[Vec<f32>],
        signals: [Option<&[f32]>; 2],
        laws: [Offset; 2],
        block: usize,
    ) -> Vec<Vec<f32>> {
        let width = ChannelCount::clamped(audio.len());
        let n = audio[0].len();
        let mut out = vec![vec![0.0f32; n]; audio.len()];
        let mut at = 0;
        while at < n {
            let end = (at + block).min(n);
            let len = end - at;
            let flat: Vec<f32> = audio.iter().flat_map(|c| c[at..end].to_vec()).collect();
            let mut result = vec![0.0f32; flat.len()];
            let zeros = vec![0.0f32; len];
            let signals = DelaySignals {
                time: Modulation {
                    law: laws[0],
                    frames: signals[0].map_or(&zeros[..], |s| &s[at..]),
                },
                feedback: Modulation {
                    law: laws[1],
                    frames: signals[1].map_or(&zeros[..], |s| &s[at..]),
                },
            };
            let mut block = Block::new(
                Planes::new(&flat, width).unwrap(),
                PlanesMut::new(&mut result, width).unwrap(),
            )
            .unwrap();
            self.delay.process(signals, &mut block).unwrap();
            for (c, channel) in out.iter_mut().enumerate() {
                channel[at..end].copy_from_slice(&result[c * len..][..len]);
            }
            at = end;
        }
        out
    }

    fn run(&mut self, audio: &[Vec<f32>]) -> Vec<Vec<f32>> {
        self.run_in(audio, [None, None], 64)
    }

    /// The delay in frames each channel would reach if every ramp rested on its target now: a
    /// clone is jumped there and an impulse read off it. The linear read of an impulse is `1 - f` at
    /// the whole frame and `f` after it, which give the fraction `f`.
    fn at_target(&self) -> Vec<f64> {
        let mut copy = Rig {
            delay: self.delay.clone(),
        };
        copy.delay.jump_to_target();
        copy.delay.reset();
        let width = self.delay.width().count();
        let x = vec![impulse::<f32>(5_000); width];
        copy.run(&x)
            .iter()
            .map(|y| {
                let at = y.iter().position(|&s| s != 0.0).unwrap();
                at as f64 + f64::from(y[at + 1] / (y[at] + y[at + 1]))
            })
            .collect()
    }
}

/// A rig of `layout` at `c`, at the binary rate.
/// Offsets of zero for time and feedback.
fn silent<F: Float>(zeros: &[F]) -> DelaySignals<'_, F> {
    let zeros = Modulation {
        law: Offset::Linear,
        frames: zeros,
    };
    DelaySignals {
        time: zeros,
        feedback: zeros,
    }
}

fn runner(layout: &DelayLayout, c: &DelayControls) -> Rig {
    Rig::at_rest(layout, c, binary_rate())
}

/// The delay takes its constant loop when every offset of the call is zero and its per-frame loop
/// otherwise, and the two give the same bits: a signal of zeros, one of zeros and a NaN (an offset of
/// 0 that the scan does not see as zero, so the call runs per frame), one of negative zeros, and one
/// of zeros with a huge offset far past the block (read by no call) render alike, with the cells
/// at rest and in flight, on the uncoupled and the coupled loop, at any block size.
#[test]
fn the_constant_loop_and_the_per_frame_loop_give_the_same_bits() {
    let len = 1_500;
    let x: Vec<Vec<f32>> = (0..2)
        .map(|c| {
            (0..len)
                .map(|n| ((n * (7 + c) + 3) % 100) as f32 / 50.0 - 1.0)
                .collect()
        })
        .collect();
    let with = |frames: &[(usize, f32)], base: f32| {
        let mut s = vec![base; len + 6_000];
        for &(i, v) in frames {
            s[i] = v;
        }
        s
    };
    let signals = [
        with(&[], 0.0),
        with(&[(10, f32::NAN), (700, f32::INFINITY)], 0.0),
        with(&[], -0.0),
        with(&[(len + 5_000, 1e9)], 0.0),
    ];
    for layout in [
        mono(InterpolationMode::CubicHermite),
        stereo(),
        stereo_apart(40.0 / 1024.0),
    ] {
        for in_flight in [false, true] {
            for block in [1, 17, 64, 512] {
                let render = |s: &[f32]| {
                    let mut k =
                        Rig::at_rest(&layout, &controls(10.0 / 1024.0, 0.2, 0.1), binary_rate());
                    if in_flight {
                        k.retarget(&controls(300.0 / 1024.0, 0.7, 0.5));
                    }
                    k.run_in(&x[..layout.width().count()], [Some(s), Some(s)], block)
                };
                let want = render(&signals[0]);
                assert!(want[0].iter().any(|&v| v != 0.0));
                for s in &signals[1..] {
                    assert_eq!(render(s), want, "flight {in_flight}, blocks of {block}");
                }
            }
        }
    }
}

/// An integer delay is exact: an impulse is heard exactly `d` frames later, in each interpolation
/// mode, at every whole delay: the line is `d` frames long and nothing else is heard.
#[test]
fn an_impulse_arrives_at_exactly_the_delay() {
    for mode in [
        InterpolationMode::Nearest,
        InterpolationMode::Linear,
        InterpolationMode::CubicHermite,
    ] {
        for d in [1usize, 2, 3, 16, 100, 513] {
            let mut k = runner(&mono(mode), &controls(d as f64 / 1024.0, 0.0, 0.0));
            let y = k.run(&[impulse(d + 40)]).remove(0);
            for (i, &s) in y.iter().enumerate() {
                assert_eq!(s, f32::from(i == d), "{mode:?}, delay {d}, frame {i}");
            }
        }
    }
}

/// A delay of `k + f` frames blends the two frames around it: `1 - f` of the impulse at `k` and `f`
/// of it at `k + 1`, for the linear read; and the half frame of a delay under one frame blends the
/// impulse with the silence before it.
#[test]
fn a_fractional_delay_blends_the_frames_around_it_by_the_fraction() {
    for (d, at, f) in [
        (10.25f64, 10usize, 0.25f32),
        (7.5, 7, 0.5),
        (3.875, 3, 0.875),
        (0.5, 0, 0.5),
    ] {
        let mut k = runner(
            &mono(InterpolationMode::Linear),
            &controls(d / 1024.0, 0.0, 0.0),
        );
        let y = k.run(&[impulse(40)]).remove(0);
        for (i, &s) in y.iter().enumerate() {
            let want = if i == at {
                1.0 - f
            } else if i == at + 1 {
                f
            } else {
                0.0
            };
            assert_eq!(s, want, "delay {d}, frame {i}");
        }
    }
}

/// With feedback `g` and a whole delay of `D` frames the impulse response is `g^k` at `(k + 1) D`
/// and silence between: each echo is the last one scaled by the feedback, a period on.
#[test]
fn feedback_decays_by_the_gain_each_trip() {
    let (d, g) = (16usize, 0.6f64);
    let mut k = runner(
        &mono(InterpolationMode::Linear),
        &controls(d as f64 / 1024.0, g, 0.0),
    );
    let y = k.run(&[impulse(d * 12 + 5)]).remove(0);
    for (i, &s) in y.iter().enumerate() {
        let want = if i >= d && i % d == 0 {
            g.powi((i / d - 1) as i32)
        } else {
            0.0
        };
        assert!(
            (f64::from(s) - want).abs() < 1e-6,
            "frame {i}: {s}, want {want}"
        );
    }
}

/// The stereo ping-pong from the definition. An impulse in the left of equal delays `D` splits into
/// the common mode, which recirculates with the gain `g + c`, and the differential mode, with `g -
/// c` (the swap routing adds the other channel's tap): so the left is heard at `(n + 1) D` with
/// `((g + c)^n + (g - c)^n) / 2` and the right with `((g + c)^n - (g - c)^n) / 2`.
#[test]
fn a_ping_pong_splits_into_a_common_and_a_differential_mode() {
    let (d, g, c) = (8usize, 0.3f64, 0.4f64);
    let mut k = runner(&stereo(), &controls(d as f64 / 1024.0, g, c));
    let len = d * 10 + 3;
    let y = k.run(&[impulse(len), vec![0.0; len]]);
    for n in 0..9usize {
        let (sum, diff) = ((g + c).powi(n as i32), (g - c).powi(n as i32));
        for (ch, want) in [(0, (sum + diff) / 2.0), (1, (sum - diff) / 2.0)] {
            let got = f64::from(y[ch][(n + 1) * d]);
            assert!(
                (got - want).abs() < 1e-6,
                "channel {ch}, echo {n}: {got}, want {want}"
            );
        }
    }
    for (ch, channel) in y.iter().enumerate() {
        for (i, &s) in channel.iter().enumerate() {
            if i % d != 0 || i == 0 {
                assert_eq!(
                    s, 0.0,
                    "channel {ch}, frame {i}: nothing between the echoes"
                );
            }
        }
    }
}

/// With no routing the cross-feedback is inert, and a channel's time past the first is its own when
/// the channels are not linked and channel 0's when they are: the impulse of each channel comes back
/// at its own delay.
#[test]
fn channel_times_are_linked_or_each_their_own() {
    let both = vec![impulse(60), impulse(60)];
    let heard = |y: &[Vec<f32>]| {
        y.iter()
            .map(|c| c.iter().position(|&s| s != 0.0).unwrap())
            .collect::<Vec<_>>()
    };
    // Each its own: the right at 40 frames, the left at 10; the cross-feedback is inert.
    let mut k = runner(
        &stereo_apart(40.0 / 1024.0),
        &controls(10.0 / 1024.0, 0.0, 0.5),
    );
    assert_eq!(heard(&k.run(&both)), [10, 40]);
    // Linked: every channel follows the control.
    let linked = stereo()
        .with_routing(FeedbackRouting::none(ChannelCount::STEREO))
        .unwrap();
    let mut k = runner(&linked, &controls(10.0 / 1024.0, 0.0, 0.0));
    assert_eq!(heard(&k.run(&both)), [10, 10]);
    // Six channels with no routing never recirculate across channels, whatever the cross-feedback
    // says: an impulse in channel 3 is heard on channel 3 alone.
    let wide = DelayLayout::new(ChannelCount::from_count(6), max_delay(MAX)).unwrap();
    let mut k = runner(&wide, &controls(10.0 / 1024.0, 0.0, 0.9));
    let mut x = vec![vec![0.0; 60]; 6];
    x[3] = impulse(60);
    let y = k.run(&x);
    for (ch, c) in y.iter().enumerate() {
        assert_eq!(c.iter().any(|&s| s != 0.0), ch == 3, "channel {ch}");
    }
}

/// A delay moves no faster than [`DELAY_SLEW`] frames of delay per frame, however far its time is
/// moved, and arrives exactly on the time. A linear read of a ramp is exact, so the delay in use at
/// frame `n` is `n - y[n]`, read off the output: a time moved from 100 to 400 frames ramps for `300
/// / 0.125 = 2400` frames, never faster, and holds there.
#[test]
fn a_time_ramp_is_bounded_by_the_slew_and_lands_exactly() {
    let rate = SampleRate::new(1000.0).unwrap();
    let mut k = Rig::at_rest(
        &mono(InterpolationMode::Linear),
        &controls(100.0 / 1000.0, 0.0, 0.0),
        rate,
    );
    k.retarget(&controls(400.0 / 1000.0, 0.0, 0.0));
    let len = 4_000;
    let ramp: Vec<f32> = (0..len).map(|n| n as f32).collect();
    let y = k.run(&[ramp]).remove(0);
    let delay: Vec<f64> = (500..len).map(|n| n as f64 - f64::from(y[n])).collect();
    let worst = delay
        .windows(2)
        .map(|w| (w[1] - w[0]).abs())
        .fold(0.0, f64::max);
    assert!(
        worst <= DELAY_SLEW + 2e-3,
        "the delay moved {worst} frames in one"
    );
    assert!(
        delay.windows(2).all(|w| w[1] >= w[0] - 2e-3),
        "the ramp is monotone"
    );
    // At frame `n` the ramp has taken `n + 1` steps of the 2400: still short of 400 until the last,
    // and on it from then on.
    let delay_of_frame = |n: usize| delay[n - 500];
    assert!(
        (delay_of_frame(1000) - (100.0 + 300.0 * 1001.0 / 2400.0)).abs() < 2e-3,
        "{}",
        delay_of_frame(1000)
    );
    assert!(
        (delay_of_frame(2399) - 400.0).abs() < 2e-3,
        "arrived on the time: {}",
        delay_of_frame(2399)
    );
    assert!(
        (delay_of_frame(3999) - 400.0).abs() < 2e-3,
        "and fixed: {}",
        delay_of_frame(3999)
    );
}

/// A time offset, in seconds, is added to the delay of **every frame**: a ramp through a delay swept
/// by a sine (a flanger's) is the ramp at the cell's 20 frames plus the offset, `y[n] = n - tau[n]`,
/// read off the output frame by frame; a frame that is not finite is the cell's delay, one far past
/// the longest delay is the longest and one far below none is no delay.
#[test]
fn a_time_offset_is_added_to_the_delay_of_each_frame() {
    let layout = mono(InterpolationMode::Linear);
    let len = 4_000;
    let offset = |n: usize| -> f32 {
        match n % 500 {
            100 => f32::NAN,
            200 => f32::INFINITY,
            300 => 1e9,
            400 => -1e9,
            _ => (20.0 + 25.0 * (n as f32 * 0.01).sin()) / 1024.0,
        }
    };
    let signal: Vec<f32> = (0..len).map(offset).collect();
    let ramp: Vec<f32> = (0..len).map(|n| n as f32).collect();
    let mut k = runner(&layout, &controls(20.0 / 1024.0, 0.0, 0.0));
    let y = k.run_in(&[ramp], [Some(&signal), None], 64).remove(0);
    for n in 1_200..len {
        let want = match n % 500 {
            100 | 200 => 20.0,
            // Past the longest delay (1024 frames) the line holds only the zeros from before the
            // start: not compared.
            300 => continue,
            400 => 0.0,
            _ => 20.0 + f64::from(signal[n]) * 1024.0,
        };
        let got = n as f64 - f64::from(y[n]);
        assert!(
            (got - want).abs() < 2e-3,
            "frame {n}: delay {got}, want {want}"
        );
    }
    // The longest: an impulse swept to 1e9 s is heard 1024 frames on, not before and not never.
    let signal = vec![1e9f32; 1_300];
    let mut k = runner(&layout, &controls(20.0 / 1024.0, 0.0, 0.0));
    let y = k
        .run_in(&[impulse(1_300)], [Some(&signal), None], 64)
        .remove(0);
    assert_eq!(y.iter().position(|&s| s != 0.0), Some(1024));
    // None: an impulse swept to -1e9 s is heard at once.
    let signal = vec![-1e9f32; 64];
    let mut k = runner(&layout, &controls(20.0 / 1024.0, 0.0, 0.0));
    let y = k
        .run_in(&[impulse(64)], [Some(&signal), None], 64)
        .remove(0);
    assert_eq!(y.iter().position(|&s| s != 0.0), Some(0));
}

/// A time offset follows its law at every frame: an octave offset scales the cell's delay by
/// `2^offset` (16 frames at +1 is 32, at -1 is 8) and a decibel one by `10^(offset / 20)`.
#[test]
fn a_time_offset_follows_its_law_at_each_frame() {
    let layout = mono(InterpolationMode::Linear);
    let len = 3_000;
    let ramp: Vec<f32> = (0..len).map(|n| n as f32).collect();
    let steps = [0.0f32, 1.0, -1.0, 0.5, -0.25, 2.0];
    let signal: Vec<f32> = (0..len).map(|n| steps[(n / 7) % steps.len()]).collect();
    let mut k = runner(&layout, &controls(16.0 / 1024.0, 0.0, 0.0));
    let y = k
        .run_with(
            core::slice::from_ref(&ramp),
            [Some(&signal), None],
            [Offset::Octaves, Offset::Linear],
            64,
        )
        .remove(0);
    for (n, (&x, &out)) in signal.iter().zip(&y).enumerate().skip(1_200) {
        let want = 16.0 * f64::from(x).exp2();
        let got = n as f64 - f64::from(out);
        assert!(
            (got - want).abs() < 2e-3,
            "octaves, frame {n}: {got}, want {want}"
        );
    }
    // 20 log10(2) dB is a doubling.
    let doubling = 20.0 * core::f64::consts::LN_2 / core::f64::consts::LN_10;
    let signal = vec![doubling as f32; len];
    let mut k = runner(&layout, &controls(16.0 / 1024.0, 0.0, 0.0));
    let y = k
        .run_with(
            &[ramp],
            [Some(&signal), None],
            [Offset::Decibels, Offset::Linear],
            64,
        )
        .remove(0);
    for (n, &out) in y.iter().enumerate().skip(1_200) {
        let got = n as f64 - f64::from(out);
        assert!((got - 32.0).abs() < 2e-3, "decibels, frame {n}: {got}");
    }
}

/// The offset is added after the cell's ramp and never ramped itself: with the cell sliding from 20
/// frames to 600, an offset that steps by 10 frames at once moves the delay by exactly 10 at that
/// frame, on top of the slide the cell gives with no offset.
#[test]
fn an_offset_steps_at_once_while_a_cell_jump_still_ramps() {
    let layout = mono(InterpolationMode::Linear);
    let len = 3_000;
    let ramp: Vec<f32> = (0..len).map(|n| n as f32).collect();
    let step = 1_000;
    let signal: Vec<f32> = (0..len)
        .map(|n| if n < step { 0.0 } else { 10.0 / 1024.0 })
        .collect();
    let render = |signal: Option<&[f32]>| {
        let mut k = runner(&layout, &controls(20.0 / 1024.0, 0.0, 0.0));
        k.retarget(&controls(600.0 / 1024.0, 0.0, 0.0));
        k.run_in(core::slice::from_ref(&ramp), [signal, None], 64)
            .remove(0)
    };
    let (with, without) = (render(Some(&signal)), render(None));
    // The cell is still sliding at the step: a jump that was not ramped would be at 600 already.
    let slide = step as f64 - f64::from(without[step]);
    assert!(slide > 20.0 && slide < 590.0, "the cell is at {slide}");
    for n in 100..len {
        let extra = f64::from(without[n]) - f64::from(with[n]);
        let want = if n < step { 0.0 } else { 10.0 };
        assert!(
            (extra - want).abs() < 2e-3,
            "frame {n}: {extra}, want {want}"
        );
    }
}

/// While the delay is synced to a tempo its time is the notes', and a time offset moves nothing.
#[test]
fn a_time_offset_moves_nothing_while_the_delay_is_synced() {
    let layout = mono(InterpolationMode::Linear);
    let len = 2_000;
    let signal = vec![0.25f32; len];
    let render = |signal: Option<&[f32]>| {
        let mut rig = synced_at(&layout, bpm(120.0));
        rig.run_in(&[impulse(len)], [signal, None], 64).remove(0)
    };
    assert_eq!(render(Some(&signal)), render(None));
}

/// A feedback offset is added to the cell's feedback (0.5): the sum `g` is the echo train of a cell
/// at `g`; a frame that is not finite is the cell's 0.5; and a sum past the stable range is the
/// range's last (0.99), one below 0 is 0.
#[test]
fn a_feedback_offset_is_added_to_the_feedback_of_each_frame() {
    let (d, len) = (16usize, 16 * 8 + 5);
    let layout = mono(InterpolationMode::Linear);
    for (offset, g) in [
        (0.3f32, 0.8f32),
        (f32::NAN, 0.5),
        (f32::INFINITY, 0.5),
        (4.5, 0.99),
        (-2.0, 0.0),
    ] {
        let signal = vec![offset; len];
        let mut k = runner(&layout, &controls(d as f64 / 1024.0, 0.5, 0.0));
        let y = k
            .run_in(&[impulse(len)], [None, Some(&signal)], 64)
            .remove(0);
        for (i, &s) in y.iter().enumerate() {
            let want = if i >= d && i % d == 0 && (i / d == 1 || g > 0.0) {
                g.powi((i / d - 1) as i32)
            } else {
                0.0
            };
            assert!(
                (s - want).abs() < 1e-5,
                "offset {offset} gives {g}, frame {i}: {s}, want {want}"
            );
        }
    }
}

/// A feedback offset follows its law: a decibel offset of -6.0206 dB halves the cell's feedback
/// (0.5 to 0.25), and an octave one of +1 doubles it.
#[test]
fn a_feedback_offset_follows_its_law() {
    let (d, len) = (16usize, 16 * 5 + 5);
    let layout = mono(InterpolationMode::Linear);
    let halving = -20.0 * core::f64::consts::LN_2 / core::f64::consts::LN_10;
    for (law, offset, g) in [
        (Offset::Decibels, halving as f32, 0.25f32),
        (Offset::Octaves, 1.0, 1.0),
        (Offset::Octaves, -1.0, 0.25),
    ] {
        let signal = vec![offset; len];
        let mut k = runner(&layout, &controls(d as f64 / 1024.0, 0.5, 0.0));
        let y = k
            .run_with(
                &[impulse(len)],
                [None, Some(&signal)],
                [Offset::Linear, law],
                64,
            )
            .remove(0);
        // 1.0 is past the stable range: the sum is clamped to 0.99.
        let g = g.min(0.99);
        for n in 1..=3 {
            let got = y[n * d];
            let want = g.powi(n as i32 - 1);
            assert!(
                (got - want).abs() < 1e-5,
                "{law:?} {offset}: echo {n} {got}, want {want}"
            );
        }
    }
}

/// With every offset 0 the delay is its cells alone, to the bit: at integer delays and the feedback
/// 0.5 an impulse is heard at `(k + 1) d` frames with the amplitude `0.5^k` exactly and nowhere else,
/// in each interpolation mode, whatever the law of the zeros.
#[test]
fn an_offset_of_zero_is_the_cells_alone_to_the_bit() {
    let (d, len) = (24usize, 24 * 9);
    let zeros = vec![0.0f32; len];
    for mode in [
        InterpolationMode::Nearest,
        InterpolationMode::Linear,
        InterpolationMode::CubicHermite,
    ] {
        for law in [Offset::Linear, Offset::Octaves, Offset::Decibels] {
            let mut k = runner(&mono(mode), &controls(d as f64 / 1024.0, 0.5, 0.0));
            let y = k
                .run_with(
                    &[impulse(len)],
                    [Some(&zeros), Some(&zeros)],
                    [law, law],
                    64,
                )
                .remove(0);
            for (i, &s) in y.iter().enumerate() {
                let want = if i >= d && i % d == 0 {
                    0.5f32.powi((i / d - 1) as i32)
                } else {
                    0.0
                };
                assert_eq!(s.to_bits(), want.to_bits(), "{mode:?} {law:?} frame {i}");
            }
        }
    }
}

/// A feedback that moves ramps over its steps (5 ms: 240 frames at 48 kHz), counted on the stream.
/// The first echo has the feedback of its own frame: an echo at `2 D` is the feedback `D + 1` steps
/// into the ramp, so `D = 100` of the 240 steps from 0.2 to 0.8 is `0.2 + 0.6 * 101 / 240`, and one
/// past the ramp, `D = 300`, is 0.8.
#[test]
fn a_feedback_ramps_over_five_milliseconds_counted_on_the_stream() {
    let rate = SampleRate::new(48_000.0).unwrap();
    assert_eq!(gain_ramp(rate), Samples::new(240));
    let layout = mono(InterpolationMode::Linear);
    for (d, want) in [(100usize, 0.2 + 0.6 * 101.0 / 240.0), (300, 0.8)] {
        let controls_with = |fb| controls(d as f64 / rate.get(), fb, 0.0);
        let mut k = Rig::at_rest(&layout, &controls_with(0.2), rate);
        k.retarget(&controls_with(0.8));
        let y = k.run(&[impulse(2 * d + 8)]).remove(0);
        let got = f64::from(y[2 * d]);
        assert!((got - want).abs() < 1e-5, "D {d}: {got}, want {want}");
    }
}

/// A time past the longest, or not a time, is a delay the line holds: it reads as the longest, as
/// none, and as none.
#[test]
fn a_hostile_time_is_a_delay_within_the_line() {
    for (time, want) in [
        (1e9, Some(1024)),
        (-5.0, Some(0)),
        (f64::NAN, Some(0)),
        (f64::INFINITY, Some(0)),
        (0.5, Some(512)),
    ] {
        let mut k = runner(&mono(InterpolationMode::Linear), &controls(time, 0.0, 0.0));
        let y = k.run(&[impulse(1_100)]).remove(0);
        assert_eq!(y.iter().position(|&s| s != 0.0), want, "{time}");
    }
}

/// The feedback is bounded as a pair where it is read: a feedback asked at 5 rings as the greatest
/// stable one, 0.99, and one that is not a number as none.
#[test]
fn a_feedback_past_the_stable_range_is_the_greatest_stable_one() {
    let d = 16;
    for (ask, g) in [
        (5.0f64, Feedback::MAX_STABLE.get()),
        (f64::NAN, 0.0),
        (-1.0, 0.0),
    ] {
        let mut k = runner(
            &mono(InterpolationMode::Linear),
            &controls(d as f64 / 1024.0, ask, 0.0),
        );
        let y = k.run(&[impulse(d * 4 + 1)]).remove(0);
        assert!(
            (f64::from(y[2 * d]) - g).abs() < 1e-6,
            "asked {ask}: {}",
            y[2 * d]
        );
    }
}

/// The render is a function of the stream, not of where its blocks fall: a moving delay, both
/// feedbacks ramping and both signals driving give the same bits in any split of the stream, on the
/// coupled loop and the uncoupled one.
#[test]
fn any_split_of_the_stream_renders_the_same_bits() {
    let len = 1_500;
    let x: Vec<Vec<f32>> = (0..2)
        .map(|c| {
            (0..len)
                .map(|n| ((n * (7 + c) + 3) % 100) as f32 / 50.0 - 1.0)
                .collect()
        })
        .collect();
    let time: Vec<f32> = (0..len)
        .map(|n| match n % 400 {
            100 => f32::NAN,
            _ => (30.0 + 20.0 * (n as f32 * 0.02).sin()) / 1024.0,
        })
        .collect();
    let feedback: Vec<f32> = (0..len)
        .map(|n| 0.3 + 0.4 * (n as f32 * 0.003).sin())
        .collect();
    for layout in [stereo(), stereo_apart(40.0 / 1024.0)] {
        for signals in [[None, None], [Some(&time[..]), Some(&feedback[..])]] {
            let render = |block: usize| {
                let mut k =
                    Rig::at_rest(&layout, &controls(10.0 / 1024.0, 0.2, 0.1), binary_rate());
                k.retarget(&controls(300.0 / 1024.0, 0.7, 0.5));
                k.run_in(&x, signals, block)
            };
            let whole = render(len);
            for block in [1, 7, 16, 17, 64, 333, 512] {
                assert_eq!(render(block), whole, "blocks of {block}");
            }
            assert!(whole[0].iter().any(|&s| s != 0.0));
        }
    }
}

/// Reset is silence: after a loud stretch and a reset, silence in is exactly silence out, the echoes
/// in flight gone.
#[test]
fn reset_empties_every_line() {
    for layout in [stereo(), stereo_apart(40.0 / 1024.0)] {
        let mut k = runner(&layout, &controls(20.0 / 1024.0, 0.9, 0.5));
        let loud: Vec<Vec<f32>> = (0..2)
            .map(|c| {
                tutti_dsp_fixtures::noise(600, c)
                    .iter()
                    .map(|&v| v as f32)
                    .collect()
            })
            .collect();
        assert!(k.run(&loud)[0].iter().any(|&s| s != 0.0));
        k.delay.reset();
        let silent = k.run(&[vec![0.0; 600], vec![0.0; 600]]);
        assert!(silent.iter().flatten().all(|&s| s == 0.0));
    }
}

/// A clone keeps the lines' size and what is in them: an echo in flight in the original, a full
/// line's length away, is heard from the clone.
#[test]
fn a_clone_keeps_the_capacity_and_the_echoes_in_flight() {
    let mut k = runner(&mono(InterpolationMode::Linear), &controls(1e9, 0.0, 0.0));
    k.run(&[impulse(100)]);
    let mut copy = Rig {
        delay: k.delay.clone(),
    };
    let y = copy.run(&[vec![0.0f32; 1_100]]).remove(0);
    assert_eq!(y.iter().position(|&s| s != 0.0), Some(1024 - 100));
}

/// `x` (one slice per channel) through an `f64` delay of `layout` at `c`, in one block.
fn run_wide(layout: &DelayLayout, c: &DelayControls, x: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let mut delay = Delay::<f64>::new(layout, binary_rate(), Samples::new(1));
    delay.retarget(c, None);
    delay.jump_to_target();
    let width = ChannelCount::clamped(x.len());
    let len = x[0].len();
    let flat: Vec<f64> = x.iter().flatten().copied().collect();
    let mut out = vec![0.0f64; flat.len()];
    let mut block = Block::new(
        Planes::new(&flat, width).unwrap(),
        PlanesMut::new(&mut out, width).unwrap(),
    )
    .unwrap();
    let zeros = vec![0.0f64; len];
    delay.process(silent(&zeros), &mut block).unwrap();
    out.chunks(len).map(<[f64]>::to_vec).collect()
}

/// An `f64` delay keeps its state in `f64`: at a whole delay `d` with no feedback a signal of more
/// than 24 significant bits returns `d` frames later exactly, and with feedback `g` it is the loop
/// `v[n] = x[n] + g v[n - d]` heard at `y[n] = v[n - d]`, to `2^-45`; an `f32` state is off by 1e-8.
#[test]
fn an_f64_delay_returns_a_wide_signal_d_frames_later_and_runs_the_loop_in_f64() {
    let (d, len) = (16usize, 200usize);
    let x = wide_signal(len);
    let layout = mono(InterpolationMode::Linear);
    let time = d as f64 / 1024.0;
    let delayed = |v: &[f64]| -> Vec<f64> {
        (0..len)
            .map(|n| n.checked_sub(d).map_or(0.0, |k| v[k]))
            .collect()
    };
    let y = run_wide(&layout, &controls(time, 0.0, 0.0), std::slice::from_ref(&x));
    assert_close(&y[0], &delayed(&x), 0.0);

    let g = 0.6;
    let mut v = vec![0.0f64; len];
    for n in 0..len {
        v[n] = x[n] + g * n.checked_sub(d).map_or(0.0, |k| v[k]);
    }
    let y = run_wide(&layout, &controls(time, 0.6, 0.0), &[x]);
    assert_close(&y[0], &delayed(&v), 2.0f64.powi(-45));
}

/// The cross-fed loop of an `f64` delay is the two-channel recursion `v0[n] = x[n] + g v0[n - d] + c
/// v1[n - d]`, `v1[n] = g v1[n - d] + c v0[n - d]` of the swap routing, to `2^-45`.
#[test]
fn an_f64_ping_pong_runs_the_coupled_loop_in_f64() {
    let (d, len) = (8usize, 120usize);
    let x = wide_signal(len);
    let (g, c) = (0.3, 0.4);
    let (mut v0, mut v1) = (vec![0.0f64; len], vec![0.0f64; len]);
    for n in 0..len {
        let past = |v: &[f64]| n.checked_sub(d).map_or(0.0, |k| v[k]);
        let (p0, p1) = (past(&v0), past(&v1));
        v0[n] = x[n] + g * p0 + c * p1;
        v1[n] = g * p1 + c * p0;
    }
    let delayed = |v: &[f64]| -> Vec<f64> {
        (0..len)
            .map(|n| n.checked_sub(d).map_or(0.0, |k| v[k]))
            .collect()
    };
    let y = run_wide(
        &stereo(),
        &controls(d as f64 / 1024.0, 0.3, 0.4),
        &[x, vec![0.0; len]],
    );
    assert_close(&y[0], &delayed(&v0), 2.0f64.powi(-45));
    assert_close(&y[1], &delayed(&v1), 2.0f64.powi(-45));
}

/// A block of another width is refused and nothing is processed.
#[test]
fn a_block_of_another_width_is_refused() {
    let mut k = runner(&stereo(), &controls(0.01, 0.0, 0.0));
    let input = [1.0f32; 8];
    let mut output = [9.0f32; 8];
    let mut block = Block::new(
        Planes::new(&input, ChannelCount::MONO).unwrap(),
        PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
    )
    .unwrap();
    assert!(matches!(
        k.delay.process(silent(&[0.0f32; 8]), &mut block),
        Err(BlockMismatch::Input { .. })
    ));
    assert_eq!(output, [9.0; 8]);
}

/// A NaN or an infinity does not latch: one in the input at frame `k`, then a block of zeros, gives
/// the second block a fresh delay's output bit for bit, on the uncoupled loop, on the cross-fed one
/// and with a moving time. The block that wrote it is passed on.
#[test]
fn a_non_finite_input_does_not_latch() {
    let c = controls(10.0 / 1024.0, 0.7, 0.2);
    for layout in [mono(InterpolationMode::Linear), stereo()] {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let width = layout.width().count();
            let mut k = runner(&layout, &c);
            let mut first = vec![vec![0.25f32; 120]; width];
            first[0][30] = bad;
            // One block: the line that is pushed the NaN is reset at the block's end.
            let y = k.run_in(&first, [None, None], 120);
            assert!(
                !y[0][40..].iter().all(|v| v.is_finite()),
                "the block is passed on as written"
            );
            let zeros = vec![vec![0.0f32; 300]; width];
            let second = k.run_in(&zeros, [None, None], 300);
            let fresh = runner(&layout, &c).run_in(&zeros, [None, None], 300);
            let bits = |y: &[Vec<f32>]| -> Vec<Vec<u32>> {
                y.iter()
                    .map(|c| c.iter().map(|v| v.to_bits()).collect())
                    .collect()
            };
            assert_eq!(bits(&second), bits(&fresh), "{width} channels, {bad}");
        }
    }
}

/// A mono synced delay of `note` that holds up to four seconds.
fn synced(note: NoteDuration) -> DelayLayout {
    DelayLayout::new(ChannelCount::MONO, max_delay(4.0))
        .unwrap()
        .with_notes(NoteTimes::linked(note))
        .unwrap()
}

/// `time`, with no feedback, read while `sync`.
fn timed(sync: DelaySync, time: f64) -> DelayControls {
    DelayControls {
        sync,
        ..controls(time, 0.0, 0.0)
    }
}

/// A rig of `layout` at rest, synced, on `tempo`.
fn synced_at(layout: &DelayLayout, tempo: Bpm) -> Rig {
    let mut rig = Rig::at_rest(layout, &DelayControls::DEFAULT, binary_rate());
    rig.delay
        .retarget(&timed(DelaySync::Synced, 0.0), Some(tempo));
    rig.delay.jump_to_target();
    rig
}

fn bpm(tempo: f64) -> Bpm {
    Bpm::new(tempo).unwrap()
}

/// The time of a synced delay is `beats * 60 / bpm * rate` frames: a quarter is one beat, a dotted
/// note one and a half times its value and a triplet two thirds, at two tempos.
#[test]
fn a_synced_time_is_the_notes_beats_over_the_tempo_in_frames() {
    // (the note, its beats written out, not derived)
    let notes = [
        (NoteDuration::QUARTER, 1.0),
        (NoteDuration::new(NoteValue::QUARTER).dotted(), 1.5),
        (NoteDuration::new(NoteValue::QUARTER).triplet(), 2.0 / 3.0),
        (NoteDuration::new(NoteValue::EIGHTH).dotted(), 0.75),
        (NoteDuration::new(NoteValue::HALF), 2.0),
    ];
    for tempo in [120.0, 90.0] {
        for (note, beats) in notes {
            let rig = synced_at(&synced(note), bpm(tempo));
            let want = beats * 60.0 / tempo * binary_rate().get();
            let got = rig.at_target()[0];
            assert!(
                (got - want).abs() < 1e-4,
                "{note:?} at {tempo} bpm: {got} frames, wanted {want}"
            );
        }
    }
}

/// A tempo that moves moves the time at `DELAY_SLEW` frames of delay per frame, not at once. A
/// quarter note at 120 bpm is 512 frames and at 60 bpm 1024: an echo of a ramp input at frame `i`
/// after the change reads `i + 1` steps of 1/8 frame along, so the output is the input a delay of
/// `512 + (i + 1) / 8` frames earlier. A jump would read 1024 at once.
#[test]
fn a_tempo_change_ramps_the_time_at_the_slew() {
    let mut rig = synced_at(&synced(NoteDuration::QUARTER), bpm(120.0));
    let ramp =
        |from: usize, to: usize| -> Vec<f32> { (from..to).map(|g| g as f32 + 1.0).collect() };
    let steady = rig.run(&[ramp(0, 1024)]).remove(0);
    for (g, &y) in steady.iter().enumerate().skip(512) {
        assert!((y - (g as f32 + 1.0 - 512.0)).abs() < 1e-3, "frame {g}");
    }
    rig.delay
        .retarget(&timed(DelaySync::Synced, 0.0), Some(bpm(60.0)));
    let moved = rig.run(&[ramp(1024, 2048)]).remove(0);
    for (i, &y) in moved.iter().enumerate() {
        let delay = 512.0 + (i as f32 + 1.0) / 8.0;
        let want = (1024 + i) as f32 + 1.0 - delay;
        assert!(
            (y - want).abs() < 1e-3,
            "frame {i} after the change: {y}, wanted {want}"
        );
    }
}

/// The source not in use moves nothing, and is kept. A quarter note at 120 bpm is 512 frames: a time
/// control of any value while synced leaves it, and a switch to free then aims at that control (0.25
/// s, 256 frames). A tempo of any value while free leaves the 256, and a switch to synced then aims at
/// the note at that tempo (30 bpm: 2 s, 2048 frames).
#[test]
fn the_time_while_synced_and_the_tempo_while_free_move_nothing_and_are_kept() {
    let layout = synced(NoteDuration::QUARTER);
    let mut rig = synced_at(&layout, bpm(120.0));
    let tempo = Some(bpm(120.0));
    rig.delay.retarget(&timed(DelaySync::Synced, 0.25), tempo);
    assert_eq!(rig.at_target(), [512.0]);
    rig.delay.retarget(&timed(DelaySync::Free, 0.25), tempo);
    assert_eq!(rig.at_target(), [256.0]);

    let tempo = Some(bpm(30.0));
    rig.delay.retarget(&timed(DelaySync::Free, 0.25), tempo);
    assert_eq!(rig.at_target(), [256.0]);
    rig.delay.retarget(&timed(DelaySync::Synced, 0.25), tempo);
    assert_eq!(rig.at_target(), [2048.0]);
}

/// A synced delay with no tempo yet holds: its times stay aimed where they were (256 frames), and the
/// first tempo aims them at the note (a quarter at 120 bpm, 512 frames).
#[test]
fn a_synced_delay_with_no_tempo_yet_holds_its_times() {
    let mut rig = Rig::at_rest(
        &synced(NoteDuration::QUARTER),
        &timed(DelaySync::Free, 0.25),
        binary_rate(),
    );
    rig.delay.retarget(&timed(DelaySync::Synced, 0.25), None);
    assert_eq!(rig.at_target(), [256.0]);
    rig.delay
        .retarget(&timed(DelaySync::Synced, 0.25), Some(bpm(120.0)));
    assert_eq!(rig.at_target(), [512.0]);
}

/// A tempo too slow for a finite count of frames a beat reads as the longest delay the line holds.
#[test]
fn a_tempo_too_slow_for_a_frame_count_reads_as_the_longest_delay() {
    let rig = synced_at(&synced(NoteDuration::QUARTER), bpm(f64::MIN_POSITIVE));
    assert_eq!(rig.at_target(), [4096.0]);
}

/// A switch on a running delay keeps what the lines hold and moves each channel's time from where it
/// is to the other source's at `DELAY_SLEW` (1/8 frame of delay per frame), with no jump, in both
/// directions, for channels linked in seconds and for a channel with a time of its own.
///
/// The input is the ramp `x[g] = g + 1` on both channels, which a fractional read reproduces exactly,
/// so the output at frame `g` is `g + 1 - delay(g)`: the delay each channel has at that frame, read
/// off the output. `i` frames after a switch a channel `dist` frames from its new time is `min(i + 1,
/// 8 * dist) / 8` frames along.
///
/// At 1024 frames a second: free, channel 0 is 0.25 s (256 frames) and channel 1 follows it or holds
/// 0.75 s (768); synced at 120 bpm, channel 0 is a quarter (512) and channel 1 a half (1024).
#[test]
fn a_switch_on_a_running_delay_keeps_the_lines_and_slews_every_channel_from_where_it_was() {
    let notes =
        NoteTimes::try_from(&[NoteDuration::QUARTER, NoteDuration::new(NoteValue::HALF)][..])
            .unwrap();
    let base = DelayLayout::new(ChannelCount::STEREO, max_delay(4.0))
        .unwrap()
        .with_notes(notes)
        .unwrap();
    let own = ChannelTimes::try_from(&[Seconds::new(0.75)][..]).unwrap();
    let cases = [
        ("linked", base, [256.0f64, 256.0]),
        (
            "a time of its own",
            base.with_times(own).unwrap(),
            [256.0, 768.0],
        ),
    ];
    let synced_frames = [512.0f64, 1024.0];
    let tempo = Some(bpm(120.0));
    // Longer than the longest move: 768 frames of delay at 1/8 a frame.
    const FRAMES: usize = 6400;
    for (name, layout, free_frames) in cases {
        let mut rig = Rig::at_rest(&layout, &timed(DelaySync::Free, 0.25), binary_rate());
        let mut g = 0usize;
        let mut run = |rig: &mut Rig, len: usize| -> (usize, Vec<Vec<f32>>) {
            let x: Vec<f32> = (g..g + len).map(|g| g as f32 + 1.0).collect();
            let first = g;
            g += len;
            (first, rig.run(&[x.clone(), x]))
        };
        // At target, free: each channel reads its own seconds.
        let (first, y) = run(&mut rig, 2048);
        for c in 0..2 {
            let want = (first + 2047) as f64 + 1.0 - free_frames[c];
            assert!(
                (f64::from(y[c][2047]) - want).abs() < 1e-2,
                "{name}, channel {c}, at target"
            );
        }
        let switches = [
            (DelaySync::Synced, free_frames, synced_frames),
            (DelaySync::Free, synced_frames, free_frames),
        ];
        for (sync, from, to) in switches {
            rig.delay.retarget(&timed(sync, 0.25), tempo);
            let (first, y) = run(&mut rig, FRAMES);
            for c in 0..2 {
                let dist = (to[c] - from[c]).abs();
                let sign = (to[c] - from[c]).signum();
                for (i, &v) in y[c].iter().enumerate() {
                    let along = ((i + 1) as f64 / 8.0).min(dist);
                    let delay = if dist == 0.0 {
                        from[c]
                    } else {
                        from[c] + sign * along
                    };
                    let want = (first + i) as f64 + 1.0 - delay;
                    assert!(
                        (f64::from(v) - want).abs() < 1e-2,
                        "{name}, to {sync:?}, channel {c}, frame {i}: {v}, wanted {want}"
                    );
                }
            }
        }
    }
}

/// The tail's figure from its definition, written out: the first echo, then the trips after which what
/// an input of one sign can still add is under -60 dB of its peak at loop gain `g`: the echoes past the
/// `n`th sum to `g^n / (1 - g)`, so `ceil(ln(10^-3 (1 - g)) / ln g)` trips (none when `g` is 0), each
/// round the loop at most `d` frames of delay and the two frames a linear read spreads an echo by.
fn analytic_tail(g: f64, d: usize) -> usize {
    let trips = if g == 0.0 {
        0.0
    } else {
        ((1e-3 * (1.0 - g)).ln() / g.ln()).ceil()
    };
    ((1.0 + trips) * (d as f64 + 2.0)) as usize
}

/// The trips of a cubic read from the sum written out: the least `n` with `sum_{k > n} g^k sqrt(3 k + 6)`
/// (the energy of `k + 1` passes of a read of four frames is at most 1 and they span `3 k + 4` frames,
/// so their absolute sum is at most the square root of that) under -60 dB.
fn cubic_trips(g: f64) -> usize {
    let echo_sum = |n: usize| -> f64 {
        (n + 1..4_000_000)
            .map(|k| g.powi(k as i32) * (3.0 * k as f64 + 4.0).sqrt())
            .take_while(|&t| t > 1e-30)
            .sum()
    };
    (0..).find(|&n| echo_sum(n) <= 1e-3).unwrap()
}

/// The frames of a tail, which must be finite.
fn frames_of(tail: Tail) -> usize {
    let Tail::Finite(n) = tail else {
        panic!("a finite tail, not {tail:?}")
    };
    n.get()
}

fn rate_8_khz() -> SampleRate {
    SampleRate::new(8_000.0).unwrap()
}

/// The tail is the first echo and the trips to -60 dB at the loop gain, each at the longest channel's
/// delay: a 100 ms delay (800 frames) at feedback 0.5 is `ceil(ln 1e-3 / ln 0.5) = 10` trips, 11
/// periods; no feedback is the one echo; the cross-feedback adds to the gain (a pair over the stable
/// bound is scaled to it, so 0.99 is the most); the longer of two channels' times is the period; a
/// routing of none leaves the cross-feedback out.
#[test]
fn the_tail_is_the_first_echo_and_the_trips_to_the_floor_at_the_loop_gain() {
    let apart = |right: f64| {
        stereo()
            .with_times(ChannelTimes::try_from(&[Seconds::new(right)][..]).unwrap())
            .unwrap()
    };
    let one = mono(InterpolationMode::Linear);
    let cases = [
        ("feedback 0.5", one, controls(0.1, 0.5, 0.0), 0.5, 800),
        ("no feedback", one, controls(0.1, 0.0, 0.0), 0.0, 800),
        ("cross adds", stereo(), controls(0.1, 0.3, 0.4), 0.7, 800),
        (
            "past the bound",
            stereo(),
            controls(0.1, 0.9, 0.9),
            Feedback::MAX_STABLE.get(),
            800,
        ),
        (
            "the longer time",
            apart(0.2),
            controls(0.1, 0.5, 0.0),
            0.5,
            1600,
        ),
        (
            "no routing",
            stereo_apart(0.1),
            controls(0.1, 0.5, 0.9),
            0.5,
            800,
        ),
    ];
    for (name, layout, c, g, d) in cases {
        let rig = Rig::at_rest(&layout, &c, rate_8_khz());
        let got = frames_of(rig.delay.tail(TAIL_FLOOR));
        let want = analytic_tail(g, d);
        assert!(
            got.abs_diff(want) <= 1,
            "{name}: {got} frames, wanted {want}"
        );
    }
    assert_eq!(
        analytic_tail(0.5, 800),
        12 * 802,
        "eleven trips and the echo"
    );
    // The layout's ceiling is the loop at the greatest stable gain through the longest line.
    assert_eq!(
        frames_of(one.tail(rate_8_khz(), TAIL_FLOOR)).abs_diff(analytic_tail(0.99, 8_000)),
        0
    );
}

/// A ramp in flight rings out at the larger of where it is and where it goes: the tail of a delay at
/// rest at the long, loud setting is the long one's, in flight to a short, quiet one it is still the
/// long one's, and once landed it is the short one's.
#[test]
fn a_ramp_in_flight_is_the_longer_of_its_two_ends() {
    let layout = mono(InterpolationMode::Linear);
    let (long, short) = (controls(0.1, 0.9, 0.0), controls(0.01, 0.2, 0.0));
    let mut rig = Rig::at_rest(&layout, &long, rate_8_khz());
    assert_eq!(
        frames_of(rig.delay.tail(TAIL_FLOOR)),
        analytic_tail(0.9, 800),
        "at rest on the long setting"
    );
    rig.retarget(&short);
    assert_eq!(
        frames_of(rig.delay.tail(TAIL_FLOOR)),
        analytic_tail(0.9, 800),
        "in flight to the short one"
    );
    rig.delay.jump_to_target();
    assert_eq!(
        frames_of(rig.delay.tail(TAIL_FLOOR)),
        analytic_tail(0.2, 80),
        "landed on the short one"
    );
    rig.retarget(&long);
    assert_eq!(
        frames_of(rig.delay.tail(TAIL_FLOOR)),
        analytic_tail(0.9, 800),
        "aimed at the long one again"
    );
}

/// A cubic read reaches a frame beyond a linear one, which it adds to every trip of the tail, and its
/// negative weights make a pass keep more of the peak than the gain: the trips are those of the
/// sum of the passes' absolute values, which the tail is at or past and within 5% of.
#[test]
fn a_cubic_read_adds_a_frame_to_every_trip_and_its_absolute_sum_to_the_trips() {
    let c = controls(0.1, 0.5, 0.0);
    let tail_of = |mode| {
        frames_of(
            Rig::at_rest(&mono(mode), &c, rate_8_khz())
                .delay
                .tail(TAIL_FLOOR),
        )
    };
    let cubic = tail_of(InterpolationMode::CubicHermite);
    let want = (1 + cubic_trips(0.5)) * (800 + 3);
    assert!(cubic >= want, "{cubic} < {want}");
    assert!(
        cubic as f64 <= 1.05 * want as f64,
        "{cubic} > 1.05 * {want}"
    );
    assert!(cubic > tail_of(InterpolationMode::Linear));
}

/// `tail_at` is the tail at the controls it is given, read without taking them: the larger of the
/// two ends of each ramp, as in flight to them, and it changes nothing.
#[test]
fn tail_at_is_the_tail_after_taking_the_controls_and_changes_nothing() {
    let layout = mono(InterpolationMode::Linear);
    let (long, short) = (controls(0.1, 0.9, 0.0), controls(0.01, 0.2, 0.0));
    let mut rig = Rig::at_rest(&layout, &short, rate_8_khz());
    let at_rest = rig.delay.tail(TAIL_FLOOR);
    assert_eq!(frames_of(at_rest), analytic_tail(0.2, 80));
    // Asked of the long setting, the tail is the long one's, whether or not it is taken.
    let asked = rig.delay.tail_at(&long, TAIL_FLOOR);
    assert_eq!(frames_of(asked), analytic_tail(0.9, 800));
    assert_eq!(
        rig.delay.tail(TAIL_FLOOR),
        at_rest,
        "asking leaves the delay as it was"
    );
    rig.retarget(&long);
    assert_eq!(rig.delay.tail(TAIL_FLOOR), asked);
    rig.delay.jump_to_target();
    // At rest on the long setting, asked of the short one, the ramp would be leaving the long end.
    assert_eq!(
        frames_of(rig.delay.tail_at(&short, TAIL_FLOOR)),
        analytic_tail(0.9, 800)
    );
    // A synced delay is the longest the line holds, at any tempo.
    let synced = DelayControls {
        sync: DelaySync::Synced,
        ..short
    };
    assert_eq!(
        frames_of(rig.delay.tail_at(&synced, TAIL_FLOOR)),
        analytic_tail(0.9, 8_000)
    );
    // A routing of none leaves the cross-feedback out of the figure.
    let rig = Rig::at_rest(&stereo_apart(0.1), &short, rate_8_khz());
    assert_eq!(
        frames_of(rig.delay.tail_at(&controls(0.1, 0.5, 0.9), TAIL_FLOOR)),
        analytic_tail(0.5, 800)
    );
}

/// A synced delay's time is its note at a tempo that moves between blocks with no control moving, so
/// its tail is the longest the line holds: 4 s of line at 8 kHz is 32000 frames.
#[test]
fn a_synced_delay_rings_for_the_longest_line() {
    let c = DelayControls {
        sync: DelaySync::Synced,
        ..controls(0.0, 0.5, 0.0)
    };
    let rig = Rig::at_rest(&synced(NoteDuration::QUARTER), &c, rate_8_khz());
    assert_eq!(
        frames_of(rig.delay.tail(TAIL_FLOOR)),
        analytic_tail(0.5, 32_000)
    );
}

/// The reported tail covers the ring-out: for each stimulus (an impulse, a noise burst and a step,
/// four longest-periods long) every frame from the tail past the last input is at most the floor of
/// the input's peak, and under it from the input signed as the response reversed. No feedback, a mid feedback, the stable bound with the cross-feedback, two
/// channels of different times crossed and read by the cubic at a fractional delay, the cubic alone at
/// 0.2, 0.5 and 0.8 of a frame past 80 frames (a read that disperses and whose taps sum to as much as
/// 1.25 in magnitude) at a mid loop gain and at the stable bound, a delay in flight from a long, loud
/// setting to a short, quiet one, and a synced one under a tempo; at 8 kHz.
#[test]
fn the_tail_covers_the_ring_out_of_every_stimulus() {
    let own = |mode| {
        stereo()
            .with_interpolation(mode)
            .with_times(ChannelTimes::try_from(&[Seconds::new(0.0301)][..]).unwrap())
            .unwrap()
    };
    let linear = mono(InterpolationMode::Linear);
    let cubic = mono(InterpolationMode::CubicHermite);
    let tempo = bpm(480.0);
    // (name, layout, at rest on, aimed at, the longest period in frames, the tempo)
    let mut cases: Vec<(
        String,
        DelayLayout,
        DelayControls,
        DelayControls,
        usize,
        Option<Bpm>,
    )> = vec![
        (
            "no feedback".into(),
            linear,
            controls(0.05, 0.0, 0.0),
            controls(0.05, 0.0, 0.0),
            400,
            None,
        ),
        (
            "mid feedback".into(),
            linear,
            controls(0.04, 0.6, 0.0),
            controls(0.04, 0.6, 0.0),
            320,
            None,
        ),
        (
            "the bound crossed".into(),
            stereo(),
            controls(0.02, 0.9, 0.9),
            controls(0.02, 0.9, 0.9),
            160,
            None,
        ),
        (
            "two times, cubic".into(),
            own(InterpolationMode::CubicHermite),
            controls(0.0203, 0.5, 0.3),
            controls(0.0203, 0.5, 0.3),
            241,
            None,
        ),
        (
            "in flight".into(),
            linear,
            controls(0.1, 0.8, 0.0),
            controls(0.01, 0.2, 0.0),
            800,
            None,
        ),
        (
            "synced".into(),
            synced(NoteDuration::QUARTER),
            controls(0.0, 0.5, 0.0),
            controls(0.0, 0.5, 0.0),
            1_000,
            Some(tempo),
        ),
    ];
    for (name, time) in [("0.2", 0.010_025), ("0.5", 0.010_062_5), ("0.8", 0.0101)] {
        for (level, g) in [("mid", 0.6), ("the bound", 0.99)] {
            cases.push((
                format!("cubic at {name} of a frame, {level}"),
                cubic,
                controls(time, g, 0.0),
                controls(time, g, 0.0),
                81,
                None,
            ));
        }
    }
    for (name, layout, at, to, period, tempo) in cases {
        let sync = if tempo.is_some() {
            DelaySync::Synced
        } else {
            DelaySync::Free
        };
        let (at, to) = (DelayControls { sync, ..at }, DelayControls { sync, ..to });
        for (input_name, input) in tail_stimuli(4 * period) {
            let mut rig = Rig::at_rest(&layout, &at, rate_8_khz());
            rig.delay.retarget(&to, tempo);
            if sync == DelaySync::Synced {
                rig.delay.jump_to_target();
            }
            let tail = frames_of(rig.delay.tail(TAIL_FLOOR));
            let frames = input.len() + tail + period.max(tail / 5);
            let mut x = input.clone();
            x.resize(frames, 0.0);
            let y = rig.run(&vec![x; layout.width().count()]);
            let channels: Vec<&[f32]> = y.iter().map(Vec::as_slice).collect();
            assert_tail_covers(
                &format!("{name}, {input_name}"),
                &input,
                tail,
                TAIL_FLOOR,
                &channels,
            );
        }
    }
}

/// The tail to a floor is the first echo and `ceil(ln(floor (1 - g)) / ln(g))` trips: the figure at
/// -120 dB is the loop's twenty-one trips at a gain of one half where -60 dB is eleven, and the ring-out of
/// the worst input (the first frame from which the absolute values of the impulse response sum to
/// under the floor) is covered at each floor and within two trips of it (the figure counts the first
/// echo and the spread of each trip), so the longer floor is a longer figure and not only a looser one.
#[test]
fn the_tail_to_a_floor_covers_the_measured_ring_out_within_two_trips() {
    let layout = mono(InterpolationMode::Linear);
    let c = controls(0.04, 0.5, 0.0);
    let trip = 320 + 2;
    for (floor, trips) in [(Db::new(-60.0), 11), (Db::new(-120.0), 21)] {
        let tail = frames_of(Rig::at_rest(&layout, &c, rate_8_khz()).delay.tail(floor));
        assert_eq!(tail, (1 + trips) * trip, "{floor:?}");
        let mut rig = Rig::at_rest(&layout, &c, rate_8_khz());
        let mut x = vec![0.0f32; tail + 4 * trip];
        x[0] = 1.0;
        let y = rig.run(&[x]).remove(0);
        let level = floor.to_amplitude().get();
        // The first frame from which what the response still adds is at the floor of a peak of 1.
        let mut past = 0.0f64;
        let mut last = 0;
        for (n, v) in y.iter().enumerate().rev() {
            past += f64::from(*v).abs();
            if past > level {
                last = n;
                break;
            }
        }
        assert!(
            last < tail,
            "{floor:?}: ring-out {last} past the tail {tail}"
        );
        assert!(
            tail - last <= 2 * trip,
            "{floor:?}: ring-out {last}, tail {tail}"
        );
        assert_tail_covers("an impulse", &[1.0], tail, floor, &[&y]);
        tutti_dsp_fixtures::assert_tail_covers_worst_input(
            "the worst input",
            &[&y],
            tail,
            floor,
            tail,
            |x| {
                let mut rig = Rig::at_rest(&layout, &c, rate_8_khz());
                rig.run(&[x.to_vec()])
            },
        );
    }
}

/// The tail covers the worst input a peak allows, for every read and a whole and a fractional delay:
/// the input signed as the impulse response reversed holds the sum of the response's absolute values
/// past the tail at its first frame past it, and that is under the floor. A cubic read's negative
/// weights make that sum more than the gain's geometric series, which the figure allows for.
#[test]
fn the_tail_covers_the_input_signed_to_ring_longest_for_every_read() {
    let modes = [
        InterpolationMode::Nearest,
        InterpolationMode::Linear,
        InterpolationMode::CubicHermite,
        InterpolationMode::Lagrange(crate::LagrangeOrder::MID),
    ];
    for mode in modes {
        for time in [0.010_0, 0.010_025, 0.010_062_5, 0.0101] {
            for g in [0.6, 0.9] {
                for floor in [TAIL_FLOOR, Db::new(-120.0)] {
                    let layout = mono(mode);
                    let c = controls(time, g, 0.0);
                    let tail = frames_of(Rig::at_rest(&layout, &c, rate_8_khz()).delay.tail(floor));
                    let run =
                        |x: &[f32]| Rig::at_rest(&layout, &c, rate_8_khz()).run(&[x.to_vec()]);
                    let mut h = vec![0.0f32; 2 * tail + 1];
                    h[0] = 1.0;
                    let h = run(&h).remove(0);
                    tutti_dsp_fixtures::assert_tail_covers_worst_input(
                        &format!("{mode:?} at {time} s, feedback {g}, {floor:?}"),
                        &[&h],
                        tail,
                        floor,
                        tail,
                        run,
                    );
                }
            }
        }
    }
}

/// The tail covers the worst input of peak 1 for the Lagrange reads of every order, with the delay a
/// few frames from the newest frame as well as far from it: a read near the newest frame has the highest
/// centred order there is room for, whose response never exceeds 1, so the figure's bound through the
/// response holds. Off-centre, the order 5 read at half a frame boosts its Nyquist frequency 2.5 times a
/// pass and a loop of it at 0.9 rings far past the figure.
#[test]
fn the_tail_covers_the_input_signed_to_ring_longest_for_every_lagrange_order_near_the_newest_frame()
{
    for order in [2u8, 5, 7] {
        let mode = InterpolationMode::Lagrange(crate::LagrangeOrder::new(order).unwrap());
        // A loop of 1.5, 3.5 and 11.25 frames: the tap is read half a frame nearer than the output.
        // The feedback is 0.9, or the highest of 0.9, 0.8 .. 0.1 where the response at the frame the
        // probe reads is not exactly 0 (the line writes a word under `negligible` as 0): order 5 at
        // 1.5 frames is 0.7 and order 7 is 0.3.
        let first = match order {
            5 => 0.7,
            7 => 0.3,
            _ => 0.9,
        };
        for (time, g) in [
            (0.000_187_5, first),
            (0.000_437_5, 0.9),
            (0.001_406_25, 0.9),
        ] {
            let layout = mono(mode);
            let c = controls(time, g, 0.0);
            let tail = frames_of(
                Rig::at_rest(&layout, &c, rate_8_khz())
                    .delay
                    .tail(TAIL_FLOOR),
            );
            let run = |x: &[f32]| Rig::at_rest(&layout, &c, rate_8_khz()).run(&[x.to_vec()]);
            let mut h = vec![0.0f32; 2 * tail + 1];
            h[0] = 1.0;
            let h = run(&h).remove(0);
            tutti_dsp_fixtures::assert_tail_covers_worst_input(
                &format!("order {order} at {time} s, feedback {g}"),
                &[&h],
                tail,
                TAIL_FLOOR,
                tail,
                run,
            );
        }
    }
}

/// A floor at 0 dB is not the first echo alone: a full-scale step through a feedback of 0.9 reads
/// ten times its peak, and the echoes past the `n`th add to `0.9^n / 0.1`, under 1 from the 22nd, so
/// the first echo and 22 trips of 802 frames. The layout's ceiling to a floor is never below the
/// delay's.
#[test]
fn a_floor_at_full_scale_still_counts_the_echoes_and_the_layout_is_a_ceiling_at_each_floor() {
    let layout = mono(InterpolationMode::Linear);
    let rig = Rig::at_rest(&layout, &controls(0.1, 0.9, 0.0), rate_8_khz());
    assert_eq!(frames_of(rig.delay.tail(Db::new(0.0))), 23 * 802);
    for floor in [Db::new(-30.0), Db::new(-60.0), Db::new(-120.0)] {
        assert!(
            frames_of(rig.delay.tail(floor)) <= frames_of(layout.tail(rate_8_khz(), floor)),
            "{floor:?}"
        );
    }
}

/// A quiet delay whose feedback signal raises the gain to 0.99: the echoes are at that gain's level,
/// not the control's, and the figure covers them while the signal runs and after it has gone back
/// to zero, until the lines are silent.
#[test]
fn the_tail_covers_the_level_a_feedback_signal_drives() {
    let layout = mono(InterpolationMode::Linear);
    let rate = rate_8_khz();
    let c = controls(0.000_5, 0.1, 0.0);
    let quiet = frames_of(Rig::at_rest(&layout, &c, rate).delay.tail(TAIL_FLOOR));
    let ceiling = layout.tail(rate, TAIL_FLOOR);
    // A step fills the loop to 1 / (1 - 0.99) of its peak.
    let filled = 4_000;
    let tail = frames_of(ceiling);
    let mut x = vec![1.0f32; filled];
    x.resize(filled + tail + 100, 0.0);
    let offset = vec![0.89f32; x.len()];

    let mut rig = Rig::at_rest(&layout, &c, rate);
    let out = rig.run_in(&[x.clone()], [None, Some(&offset)], 512);
    assert_eq!(rig.delay.tail(TAIL_FLOOR), ceiling, "driven");
    assert_eq!(rig.delay.tail_at(&c, TAIL_FLOOR), ceiling, "driven");
    assert!(out[0][filled - 1] > 50.0, "the signal drives the level");
    assert_tail_covers("driven", &x[..filled], tail, TAIL_FLOOR, &[&out[0]]);
    assert!(
        out[0][filled + quiet..].iter().any(|y| y.abs() > 1e-3),
        "the control's own figure is short of the driven echoes"
    );

    // The signal back at zero: what is in the line was fed at 0.99.
    let mut rig = Rig::at_rest(&layout, &c, rate);
    rig.run_in(&[x[..filled].to_vec()], [None, Some(&offset)], 512);
    let silence = vec![0.0f32; tail + 100];
    let first = rig.run_in(&[silence[..8].to_vec()], [None, None], 8);
    let after = frames_of(rig.delay.tail(TAIL_FLOOR));
    assert!(after > 10 * quiet, "{after} against {quiet}");
    assert!(
        after < tail / 100,
        "the passes are as long as the delay is now: {after} against {tail}"
    );
    let rest = rig.run_in(&[silence], [None, None], 512);
    let out: Vec<f32> = vec![0.0; filled]
        .into_iter()
        .chain(first[0].iter().copied())
        .chain(rest[0].iter().copied())
        .collect();
    assert_tail_covers("signal gone", &x[..filled], after, TAIL_FLOOR, &[&out]);
    // Silent lines forget it.
    rig.delay.reset();
    assert_eq!(frames_of(rig.delay.tail(TAIL_FLOOR)), quiet);
}

/// A cubic delay past a gain of 0.75 feeds back through the limit, and its figure is the limit's,
/// finite at rest, with a time ramp on its way and while a signal drives it: `(1 + n)(trip + 2 +
/// 1288)` for the least `n` with `1.25 p^n / (1 - p)` at the floor, `p = (3 + g) / 4`.
#[test]
fn a_cubic_delay_at_a_high_gain_has_the_figure_of_its_limit() {
    let layout = mono(InterpolationMode::CubicHermite);
    let rate = rate_8_khz();
    let c = controls(0.01, 0.9, 0.0);
    let mut rig = Rig::at_rest(&layout, &c, rate);
    // p = 0.975: 1.25 * 0.975^428 / 0.025 is the first at 0.001. A delay of 80 frames and the
    // cubic read's one.
    let figure = |delay: usize| Tail::Finite(Samples::new(429 * (delay + 1 + 2 + 1_288)));
    assert_eq!(rig.delay.tail(TAIL_FLOOR), figure(80));

    rig.retarget(&controls(0.02, 0.9, 0.0));
    assert_eq!(rig.delay.tail(TAIL_FLOOR), figure(160), "a time ramp");
    rig.delay.jump_to_target();

    // A signal drives it: the longest line of 8000 frames at the highest gain, p = 0.9975 and
    // n = 5243.
    let offset = vec![0.001f32; 64];
    rig.run_in(&[vec![0.0; 64]], [Some(&offset), None], 64);
    assert_eq!(
        rig.delay.tail(TAIL_FLOOR),
        Tail::Finite(Samples::new(5_244 * (8_000 + 1 + 2 + 1_288))),
        "a time signal"
    );
}

/// Two cubic channels feeding each other, their times swapping between two fractions every frame at
/// a feedback and cross-feedback that sum to 0.99: the plain loop grows through these trajectories,
/// and the delay's stays within `1.25 / (1 - p)` of the input's peak and rings down.
#[test]
fn a_swept_cross_fed_cubic_delay_does_not_grow() {
    let layout = DelayLayout::new(ChannelCount::STEREO, max_delay(0.02))
        .unwrap()
        .with_interpolation(InterpolationMode::CubicHermite)
        .with_routing(FeedbackRouting::swap())
        .unwrap();
    // Around 6 frames of delay at 8 kHz, between 119 / 16 and 70 / 16 of a frame.
    let seconds = |frames: f64| frames / 8_000.0;
    let c = controls(seconds(6.0), 0.5, 0.49);
    let mut rig = Rig::at_rest(&layout, &c, rate_8_khz());
    let frames = 8_000;
    let offset: Vec<f32> = (0..frames)
        .map(|n| seconds(if n % 2 == 0 { 1.4375 } else { -1.625 }) as f32)
        .collect();
    let input: Vec<f32> = (0..frames)
        .map(|n| match n {
            0..64 => [1.0, -0.7, 0.9, 1.0, -1.0, 0.3, -0.9, 0.8][n % 8],
            _ => 0.0,
        })
        .collect();
    let out = rig.run_in(&[input.clone(), input], [Some(&offset), None], 512);
    let peak = |y: &[f32]| y.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    for y in &out {
        assert!(peak(y) <= 500.0, "{}", peak(y));
        let (early, late) = (peak(&y[..500]), peak(&y[frames - 500..]));
        assert!(late <= early, "{early} then {late}");
    }
}

/// A note too long for the line is the longest the line holds, not a wrap past it.
#[test]
fn a_note_longer_than_the_line_reads_as_the_longest() {
    let layout = DelayLayout::new(ChannelCount::MONO, max_delay(1.0))
        .unwrap()
        .with_notes(NoteTimes::linked(NoteDuration::new(NoteValue::WHOLE)))
        .unwrap();
    // A whole note at 60 bpm is 4 s on a 1 s line.
    let rig = synced_at(&layout, bpm(60.0));
    assert_eq!(rig.at_target(), [1024.0]);
}

/// A time or a feedback signal shorter than the block is refused, naming both lengths, and nothing is
/// processed; one as long, or longer, is taken.
#[test]
fn a_signal_shorter_than_the_block_is_refused() {
    let mut k = runner(&stereo(), &controls(0.01, 0.0, 0.0));
    let signal = [0.01f32; 8];
    let linear = |frames| Modulation {
        law: Offset::Linear,
        frames,
    };
    for which in 0..2 {
        let short = linear(&signal[..7]);
        let signals = if which == 0 {
            DelaySignals {
                time: short,
                feedback: linear(&signal),
            }
        } else {
            DelaySignals {
                time: linear(&signal),
                feedback: short,
            }
        };
        let input = [1.0f32; 16];
        let mut output = [9.0f32; 16];
        let mut block = Block::new(
            Planes::new(&input, ChannelCount::STEREO).unwrap(),
            PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
        )
        .unwrap();
        assert_eq!(
            k.delay.process(signals, &mut block),
            Err(BlockMismatch::Frames {
                expected: Samples::new(8),
                found: Samples::new(7)
            })
        );
        assert_eq!(output, [9.0; 16]);
    }
    let long = [0.01f32; 9];
    let signals = DelaySignals {
        time: linear(&long),
        feedback: linear(&signal),
    };
    let input = [1.0f32; 16];
    let mut output = [9.0f32; 16];
    let mut block = Block::new(
        Planes::new(&input, ChannelCount::STEREO).unwrap(),
        PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
    )
    .unwrap();
    assert_eq!(k.delay.process(signals, &mut block), Ok(()));
}

/// A stereo delay with cross feedback, its time driven by a signal that moves it over half a frame to
/// two, at the feedback and cross feedback the pair allows (`MAX_STABLE` in all), reaches
/// [`Delay::is_at_rest`] after the noise stops, under flush-to-zero, within the trips that bring a peak
/// to `negligible` (the loop gain `MAX_STABLE`, at the longest trip). At rest silence gives 0 for ever.
#[test]
fn a_delay_with_its_time_moving_reaches_rest_at_the_highest_feedback() {
    let rate = rate_8_khz();
    for mode in [InterpolationMode::Linear, InterpolationMode::CubicHermite] {
        let layout = DelayLayout::new(ChannelCount::STEREO, max_delay(MAX))
            .unwrap()
            .with_interpolation(mode);
        let c = controls(0.005, Feedback::MAX_STABLE.get(), 0.0);
        let mut rig = Rig::at_rest(&layout, &c, rate);
        assert!(rig.delay.is_at_rest());
        flush_denormals::with_no_denormals(|| {
            let burst = vec![
                tutti_dsp_fixtures::noise(300, 1)
                    .iter()
                    .map(|&v| v as f32)
                    .collect::<Vec<_>>();
                2
            ];
            let time = |n: usize| -> f32 { 0.000_15 * (n as f32 * 0.19).sin() };
            let drive = |rig: &mut Rig, audio: &[Vec<f32>], at: usize| {
                let t: Vec<f32> = (at..at + audio[0].len()).map(time).collect();
                rig.run_in(audio, [Some(&t), None], 64)
            };
            drive(&mut rig, &burst, 0);
            assert!(!rig.delay.is_at_rest());
            let (mut frames, mut at) = (0usize, 300usize);
            while !rig.delay.is_at_rest() {
                assert!(frames < 4_000_000, "{mode:?}: still ringing");
                let out = drive(&mut rig, &vec![vec![0.0f32; 64]; 2], at);
                assert!(out.iter().flatten().all(|v| v.is_finite()));
                frames += 64;
                at += 64;
            }
            // The longest trip: the time's upper reach, and the line's spare.
            let trip = (0.005_15 * 8_000.0 + 4.0) as usize;
            let trips = (f64::from(tutti_dsp_section::negligible::<f32>()).ln()
                / Feedback::MAX_STABLE.get().ln())
            .ceil() as usize;
            assert!(frames <= trips * trip + 64 + 40, "{mode:?}: {frames}");
            let out = drive(&mut rig, &vec![vec![0.0f32; 640]; 2], at);
            assert!(out.iter().flatten().all(|v| v.to_bits() == 0));
            assert!(rig.delay.is_at_rest());
        });
    }
}

/// `advance` on a delay whose lines are empty is a run of silence, bit for bit, with its ramps in
/// flight: the times gliding, the feedback and the cross-feedback ramping.
#[test]
fn advance_matches_rendering_silence_with_the_ramps_in_flight() {
    let zeros = vec![0.0f64; 2 * 4_096];
    let run = |delay: &mut Delay<f64>, input: &[f64], cut: usize| -> Vec<f64> {
        tutti_dsp_fixtures::render(
            ChannelCount::STEREO,
            ChannelCount::STEREO,
            input,
            cut,
            |range, block| {
                delay.process(silent(&zeros[..range.len()]), block).unwrap();
            },
        )
    };
    let rate = binary_rate();
    let layout = stereo();
    let x = wide_signal(2 * 4_096);
    for skipped in [0usize, 1, 15, 16, 17, 333, 5_000] {
        let mut ran = Delay::<f64>::new(&layout, rate, Samples::new(16));
        // Delays of a few frames, so the feedback is heard while its ramp is in flight, and
        // feedbacks that fall, so the tail tells where each ramp is.
        let aim = |delay: &mut Delay<f64>| {
            delay.retarget(&controls(12.0 / rate.get(), 0.6, 0.3), None);
            delay.jump_to_target();
            delay.retarget(&controls(3.0 / rate.get(), 0.2, 0.1), None);
        };
        aim(&mut ran);
        let mut skip = Delay::<f64>::new(&layout, rate, Samples::new(16));
        aim(&mut skip);
        run(&mut ran, &vec![0.0; 2 * skipped], 7);
        skip.advance(Samples::new(skipped));
        assert_eq!(skip.tail(TAIL_FLOOR), ran.tail(TAIL_FLOOR), "{skipped}");
        assert!(run(&mut skip, &x, 61) == run(&mut ran, &x, 61), "{skipped}");
    }
}

/// Runs `input` through a mono delay.
fn through(delay: &mut Delay<f64>, input: &[f64]) -> Vec<f64> {
    let mut output = vec![0.0; input.len()];
    let zeros = vec![0.0; input.len()];
    let mut block = Block::new(Planes::mono(input), PlanesMut::mono(&mut output)).unwrap();
    delay.process(silent(&zeros), &mut block).unwrap();
    output
}

/// A loop filled at a high feedback holds more than the input's peak; lowering the feedback does not
/// take that out, so the tail after the ramp has ended still counts from it.
#[test]
fn the_tail_counts_what_an_earlier_higher_feedback_left_in_the_lines() {
    for (mode, high, low) in [
        (InterpolationMode::Linear, 0.9, 0.5),
        (InterpolationMode::Linear, 0.99, 0.8),
        (InterpolationMode::CubicHermite, 0.7, 0.4),
    ] {
        let rate = binary_rate();
        let mut delay = Delay::<f64>::new(&mono(mode), rate, Samples::new(16));
        delay.retarget(&controls(100.0 / 1024.0, high, 0.0), None);
        delay.jump_to_target();
        through(&mut delay, &vec![1.0; 100_000]);
        delay.retarget(&controls(100.0 / 1024.0, low, 0.0), None);
        // The ramp ends, the input still on.
        through(&mut delay, &[1.0; 17]);
        let tail = delay.tail(TAIL_FLOOR).samples().unwrap().get();
        let out = through(&mut delay, &vec![0.0; 4 * tail]);
        let floor = TAIL_FLOOR.to_amplitude().get();
        let last = out
            .iter()
            .rposition(|y| y.abs() > floor)
            .map_or(0, |i| i + 1);
        assert!(
            last <= tail,
            "{mode:?} {high} to {low}: {last} against {tail}"
        );
        through(&mut delay, &vec![0.0; 1_000_000]);
        let mut fresh = Delay::<f64>::new(&mono(mode), rate, Samples::new(16));
        fresh.retarget(&controls(100.0 / 1024.0, low, 0.0), None);
        fresh.jump_to_target();
        assert_eq!(delay.tail(TAIL_FLOOR), fresh.tail(TAIL_FLOOR), "{mode:?}");
        through(&mut delay, &[1.0; 8]);
        assert_eq!(delay.tail(TAIL_FLOOR), fresh.tail(TAIL_FLOOR), "{mode:?}");
    }
}

/// A time ramp that ran while the loop rang: what it left is counted as of a moving read, which a
/// cubic one bounds through the sum of its weights, until the lines are silent.
#[test]
fn the_tail_after_a_time_ramp_is_still_that_of_a_moving_read() {
    let still = controls(100.0 / 1024.0, 0.7, 0.0);
    let make = || {
        let mut delay = Delay::<f64>::new(
            &mono(InterpolationMode::CubicHermite),
            binary_rate(),
            Samples::new(16),
        );
        delay.retarget(&still, None);
        delay.jump_to_target();
        delay
    };
    let rest = make().tail(TAIL_FLOOR);
    let mut delay = make();
    through(&mut delay, &vec![1.0; 1_000]);
    delay.retarget(&controls(50.0 / 1024.0, 0.7, 0.0), None);
    through(&mut delay, &vec![1.0; 1_000]);
    delay.retarget(&still, None);
    through(&mut delay, &vec![1.0; 1_000]);
    assert!(delay.tail(TAIL_FLOOR).samples() > rest.samples());
    through(&mut delay, &vec![0.0; 1_000_000]);
    assert_eq!(delay.tail(TAIL_FLOOR), rest);
}

/// A delay made longer and shorter again in silence: the echoes went round slowly meanwhile, and
/// still sound after as many short passes as a delay that was short all along would need.
#[test]
fn the_tail_counts_a_delay_that_was_longer_for_a_while() {
    use tutti_dsp_processor::StatefulProcessor;
    let (short, long) = (controls(0.003, 0.97, 0.0), controls(0.2, 0.97, 0.0));
    let mono = mono(InterpolationMode::Linear);
    let mut rig = Rig::at_rest(&mono, &short, SampleRate::HZ_48000);
    let loud = (0..4_800).map(|i| if (i / 20) % 2 == 0 { 1.0 } else { -0.7 });
    rig.run(&[loud.collect()]);
    rig.retarget(&long);
    rig.run(&[vec![0.0; 48_000]]);
    rig.retarget(&short);
    // As a skipper asks, which counts from the change.
    let mut silent = 0;
    loop {
        rig.run(&[vec![0.0; 64]]);
        silent += 64;
        let tail = rig.delay.tail(TAIL_FLOOR).samples().unwrap().get();
        if !StatefulProcessor::is_ramping(&rig.delay) && tail <= silent {
            break;
        }
    }
    let after = rig.run(&[vec![0.0; 100_000]]);
    let most = after[0].iter().fold(0.0f32, |most, y| most.max(y.abs()));
    assert!(
        f64::from(most) <= TAIL_FLOOR.to_amplitude().get(),
        "{most} after {silent}"
    );
}

/// A long delay made short while its input is silent: echoes still sound as the time slews, and go
/// round from then on in passes of the short time. The figure counts the silent frames up to the end
/// of the slew and those passes, not passes of the long time.
#[test]
fn the_tail_after_a_delay_is_made_short_counts_the_silent_frames_and_short_passes() {
    let layout = mono(InterpolationMode::Linear);
    let rate = rate_8_khz();
    let long = controls(0.5, 0.9, 0.0);
    let short = controls(0.000_5, 0.9, 0.0);
    let mut rig = Rig::at_rest(&layout, &long, rate);
    let heard = 64;
    let mut out = rig.run(&[vec![1.0; heard]]).remove(0);
    out.extend(rig.run(&[vec![0.0; 3_000]]).remove(0));
    rig.retarget(&short);
    // The slew covers 4,000 frames at an eighth of a frame per frame, and the figure is one figure
    // from its first block on.
    assert_eq!(
        rig.delay.tail_at(&short, TAIL_FLOOR),
        rig.delay.tail(TAIL_FLOOR)
    );
    let mut figures = Vec::new();
    for _ in 0..625 {
        out.extend(rig.run(&[vec![0.0; 64]]).remove(0));
        figures.push(frames_of(rig.delay.tail(TAIL_FLOOR)));
        // Settings not yet given: the figure for them is the one after giving them.
        if figures.len() == 100 {
            let other = controls(0.001, 0.9, 0.0);
            let asked = rig.delay.tail_at(&other, TAIL_FLOOR);
            let mut copy = rig.delay.clone();
            copy.retarget(&other, None);
            assert_eq!(copy.tail(TAIL_FLOOR), asked);
        }
    }
    assert_eq!(figures, vec![figures[0]; figures.len()]);
    let tail = frames_of(rig.delay.tail(TAIL_FLOOR));
    let whole = frames_of(Rig::at_rest(&layout, &long, rate).delay.tail(TAIL_FLOOR));
    assert!(tail > 3_000 && tail < whole / 8, "{tail} against {whole}");
    out.extend(rig.run(&[vec![0.0; tail + 100]]).remove(0));
    assert_tail_covers("made short", &vec![1.0; heard], tail, TAIL_FLOOR, &[&out]);
}

/// A long delay jumped to a short one, with no glide: once new sound has gone in, its echoes go
/// round in short passes, and the figure is for those.
#[test]
fn sound_after_a_jump_to_a_short_delay_has_the_figure_of_the_short_one() {
    let layout = mono(InterpolationMode::Linear);
    let rate = rate_8_khz();
    let long = controls(0.5, 0.9, 0.0);
    let short = controls(0.000_5, 0.9, 0.0);
    let mut rig = Rig::at_rest(&layout, &long, rate);
    rig.run(&[vec![1.0; 64]]);
    rig.retarget(&short);
    rig.delay.jump_to_target();
    let mut out = rig.run(&[vec![1.0; 64]]).remove(0);
    let tail = frames_of(rig.delay.tail(TAIL_FLOOR));
    let whole = frames_of(Rig::at_rest(&layout, &long, rate).delay.tail(TAIL_FLOOR));
    assert!(tail < whole / 8, "{tail} against {whole}");
    out.extend(rig.run(&[vec![0.0; tail + 100]]).remove(0));
    assert_tail_covers("jumped", &[1.0; 64], tail, TAIL_FLOOR, &[&out]);
}

/// New sound starts the count of silent frames again: after much silence, a slew made with sound
/// going in has the figure of one made after none.
#[test]
fn new_sound_starts_the_count_of_silent_frames_again() {
    let layout = mono(InterpolationMode::Linear);
    let rate = rate_8_khz();
    let long = controls(0.5, 0.9, 0.0);
    let short = controls(0.000_5, 0.9, 0.0);
    let after_silence = |frames: usize| {
        let mut rig = Rig::at_rest(&layout, &long, rate);
        rig.run(&[vec![1.0; 64]]);
        rig.run(&[vec![0.0; frames]]);
        rig.run(&[vec![1.0; 64]]);
        rig.retarget(&short);
        rig.run(&[vec![1.0; 40_000]]);
        rig.run(&[vec![0.0; 64]]);
        frames_of(rig.delay.tail(TAIL_FLOOR))
    };
    assert_eq!(after_silence(3_200), after_silence(0));
}
