use super::*;
use tutti_buffers::{Planes, PlanesMut};
use tutti_dsp_fixtures::{amplitude_at, channel, noise, render};
use tutti_dsp_interpolation::Offset;
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_dsp_recursive_design::{PhaseSplitter, QUADRATURE_ERROR};
use tutti_dsp_section::Section;
use tutti_units::Db;

const RATE: SampleRate = SampleRate::HZ_48000;

/// `process` with a signal of zeros: the controls alone.
trait Still<F: Float> {
    fn still(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch>;
}

impl<F: Float> Still<F> for FrequencyShifter<F> {
    fn still(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        let zeros = vec![F::ZERO; block.frames().get()];
        let shift = Modulation {
            law: Offset::Linear,
            frames: &zeros,
        };
        self.process(FrequencyShifterSignals { shift }, block)
    }
}

fn shifter<F: Float>(width: ChannelCount, shift: f64) -> FrequencyShifter<F> {
    FrequencyShifter::new(
        width,
        RATE,
        &FrequencyShifterControls {
            shift: Hz::new(shift),
        },
    )
}

/// The frames before the measurement: three times the tail, which is `-60 dB`,
/// so what is left is far below the figures the tests check.
fn warmup() -> usize {
    3 * shifter::<f64>(ChannelCount::MONO, 0.0)
        .tail(TAIL_FLOOR)
        .samples()
        .unwrap()
        .get()
}

/// A sine at `f` through a shifter by `s`, once steady, then `frames` frames (whole cycles of what is
/// measured, which the caller chooses).
fn shifted(f: f64, s: f64, frames: usize) -> Vec<f64> {
    let warmup = warmup();
    let x = tutti_dsp_fixtures::sine(warmup + frames, Hz::new(f), RATE);
    let mut shifter = shifter::<f64>(ChannelCount::MONO, s);
    let y = render(ChannelCount::MONO, ChannelCount::MONO, &x, 4_096, |_, b| {
        shifter.still(b).unwrap()
    });
    y[warmup..].to_vec()
}

/// The wanted sideband is at least `cos(e / 2)` of the input's amplitude, and the unwanted one at most
/// `sin(e / 2)`, for the quadrature error `e` (with `tan(e / 2)` their ratio). Over the stated band
/// `e` is at most `QUADRATURE_ERROR`.
fn bounds() -> (f64, f64) {
    let half = QUADRATURE_ERROR.get() / 2.0;
    (half.cos(), half.sin())
}

/// A sine moves by exactly the shift: up or down, at the frequency `f + s` (or its fold below zero)
/// with the unwanted sideband at `|f - s|` kept under the quadrature error's figure, and nothing at
/// the input's or the shift's frequency. 4800 frames hold whole cycles of every multiple of 10 Hz.
#[test]
fn a_sine_moves_by_the_shift_in_both_directions_with_the_other_sideband_suppressed() {
    let (wanted_least, image_most) = bounds();
    // (input, shift): up, down, down through zero (a fold), the band's low and high ends.
    for (f, s) in [
        (3_000.0, 1_000.0),
        (3_000.0, -1_000.0),
        (200.0, 5_000.0),
        (500.0, -1_000.0),
        (60.0, 1_000.0),
        (23_900.0, -100.0),
        (12_000.0, 7_000.0),
        (12_000.0, -7_000.0),
    ] {
        let y = shifted(f, s, 4_800);
        let amplitude_of = |hz: f64| amplitude_at(&y, Hz::new(hz), RATE);
        let wanted = amplitude_of((f + s).abs());
        let image = amplitude_of((f - s).abs());
        assert!(
            (wanted_least - 1e-9..=1.0 + 1e-9).contains(&wanted),
            "{f} Hz shifted by {s}: wanted sideband {wanted}"
        );
        assert!(
            image <= image_most + 1e-9,
            "{f} Hz shifted by {s}: image {image}"
        );
        // Nothing at the input's or the shift's own frequency, unless a sideband falls on it.
        for hz in [f, s.abs()] {
            if hz != (f + s).abs() && hz != (f - s).abs() {
                assert!(
                    amplitude_of(hz) < 1e-9,
                    "{f} Hz shifted by {s}: {} at {hz} Hz",
                    amplitude_of(hz)
                );
            }
        }
    }
}

/// The wanted sideband is more than 40 dB above the unwanted one, and the figure is the
/// `-44 dB` of `tan(QUADRATURE_ERROR / 2)`.
#[test]
fn the_suppression_is_the_figure_the_quadrature_error_implies() {
    let (_, image_most) = bounds();
    let db = 20.0 * (image_most / (QUADRATURE_ERROR.get() / 2.0).cos()).log10();
    assert!((-44.5..-44.0).contains(&db), "{db} dB");
    let y = shifted(3_000.0, 1_000.0, 4_800);
    let (wanted, image) = (
        amplitude_at(&y, Hz::new(4_000.0), RATE),
        amplitude_at(&y, Hz::new(2_000.0), RATE),
    );
    assert!(20.0 * (image / wanted).log10() < -40.0);
}

/// The frequency is the shift to better than a bin of a 2 s window: a shift that is not a multiple of
/// the bin spacing puts the sine on `f + s` exactly, and a half hertz either side of it is empty.
#[test]
fn the_output_is_at_exactly_the_input_plus_the_shift() {
    let frames = 96_000;
    for s in [1_234.5, -1_234.5] {
        let f = 3_000.0;
        let y = shifted(f, s, frames);
        let amplitude_of = |hz: f64| amplitude_at(&y, Hz::new(hz), RATE);
        assert!(
            amplitude_of(f + s) > 0.99,
            "shift {s}: {}",
            amplitude_of(f + s)
        );
        assert!(
            amplitude_of(f + s + 0.5) < 1e-3 && amplitude_of(f + s - 0.5) < 1e-3,
            "shift {s}"
        );
    }
}

/// No shift passes the sine at its own frequency with unit gain: the network is all-pass.
#[test]
fn no_shift_is_unit_gain() {
    for f in [100.0, 3_000.0, 20_000.0] {
        let y = shifted(f, 0.0, 4_800);
        assert!(
            (amplitude_at(&y, Hz::new(f), RATE) - 1.0).abs() < 1e-9,
            "{f} Hz"
        );
    }
}

/// The two directions are mirror images: a shift down is the shift up of the same input conjugated, so
/// the sine at `f` shifted by `-s` and by `s` have the wanted sidebands at `f - s` and `f + s`.
#[test]
fn the_sign_of_the_shift_picks_the_direction() {
    let up = shifted(5_000.0, 1_500.0, 4_800);
    let down = shifted(5_000.0, -1_500.0, 4_800);
    assert!(
        amplitude_at(&up, Hz::new(6_500.0), RATE) > 0.99
            && amplitude_at(&up, Hz::new(3_500.0), RATE) < 0.01
    );
    assert!(
        amplitude_at(&down, Hz::new(3_500.0), RATE) > 0.99
            && amplitude_at(&down, Hz::new(6_500.0), RATE) < 0.01
    );
}

/// A shift past half the sample rate in magnitude is half the sample rate, and one that is not finite
/// is none.
#[test]
fn a_shift_is_clamped_to_the_nyquist_frequency_and_a_non_finite_one_is_none() {
    let x = tutti_dsp_fixtures::noise(2_000, 5);
    let run = |shift: f64| {
        let mut s = shifter::<f64>(ChannelCount::MONO, shift);
        render(ChannelCount::MONO, ChannelCount::MONO, &x, 2_000, |_, b| {
            s.still(b).unwrap()
        })
    };
    assert_eq!(run(50_000.0), run(24_000.0));
    assert_eq!(run(f64::NAN), run(0.0));
    assert_eq!(run(f64::INFINITY), run(0.0));
}

/// Any cut of the stream into blocks gives the bits of one call, and every channel has its own
/// network on the one carrier, with a retarget at a frame the cuts share (frame 100).
#[test]
fn any_cut_into_blocks_renders_the_same_bits_and_the_channels_agree() {
    let w = ChannelCount::STEREO;
    let one = tutti_dsp_fixtures::noise(200, 11);
    let x: Vec<f64> = one.iter().chain(&one).copied().collect();
    let run = |cut: usize| {
        let mut s = shifter::<f64>(w, -2_345.0);
        render(w, w, &x, cut, |frames, b| {
            if frames.start == 100 {
                s.retarget(&FrequencyShifterControls {
                    shift: Hz::new(777.0),
                });
            }
            s.still(b).unwrap();
        })
    };
    // Two calls with the retarget between them.
    let whole = run(100);
    assert_eq!(channel(&whole, w, 0), channel(&whole, w, 1));
    for cut in [1, 2, 4, 5, 10, 20, 25, 50] {
        assert_eq!(run(cut), whole, "cut {cut}");
    }
}

/// A reset and a restart after a retarget are a fresh shifter at the new shift: the carrier starts over at the new
/// rate.
#[test]
fn reset_and_restart_after_a_retarget_are_fresh_at_the_new_shift() {
    let w = ChannelCount::MONO;
    let x = tutti_dsp_fixtures::noise(300, 4);
    let mut s = shifter::<f64>(w, 200.0);
    s.retarget(&FrequencyShifterControls {
        shift: Hz::new(-1_300.0),
    });
    let _ = render(w, w, &x[..111], 111, |_, b| s.still(b).unwrap());
    s.reset();
    s.restart();
    let mut fresh = shifter::<f64>(w, -1_300.0);
    let again = render(w, w, &x, 300, |_, b| s.still(b).unwrap());
    let want = render(w, w, &x, 300, |_, b| fresh.still(b).unwrap());
    assert_eq!(again, want);
}

/// A change of the shift, even one that flips its sign, keeps the carrier's phase: the output is
/// `cos(Phi)` for the input's phase plus the carrier's, which moves at most `2 pi (f + s) / fs` a
/// frame, so a frame-to-frame step above that (a little over, for the quadrature error) is a jump.
#[test]
fn a_change_of_the_shift_does_not_jump_the_carrier() {
    let f = 2_000.0;
    let warmup = warmup();
    let x = tutti_dsp_fixtures::sine(warmup + 6_000, Hz::new(f), RATE);
    let mut s = shifter::<f64>(ChannelCount::MONO, 500.0);
    let mid = warmup + 3_000;
    let mut y = render(
        ChannelCount::MONO,
        ChannelCount::MONO,
        &x[..mid],
        3_000,
        |_, b| s.still(b).unwrap(),
    );
    s.retarget(&FrequencyShifterControls {
        shift: Hz::new(-1_500.0),
    });
    y.extend(render(
        ChannelCount::MONO,
        ChannelCount::MONO,
        &x[mid..],
        3_000,
        |_, b| s.still(b).unwrap(),
    ));
    // Before the change the phase moves by 2 pi 2500 / fs a frame, after it by 2 pi 500 / fs.
    let bound = core::f64::consts::TAU * 2_500.0 / 48_000.0 * 1.03;
    for (n, pair) in y.windows(2).enumerate().skip(warmup) {
        assert!((pair[1] - pair[0]).abs() <= bound, "frame {n}");
    }
    // The step across the change is the carrier's own, not a flip of the sideband's sign.
    assert!((y[mid] - y[mid - 1]).abs() <= bound);
}

/// A clone carries on from where the original is, and a reset with a restart is a fresh shifter.
#[test]
fn a_clone_continues_and_a_reset_and_restart_are_fresh() {
    let x = tutti_dsp_fixtures::noise(512, 2);
    let mut a = shifter::<f64>(ChannelCount::MONO, 777.0);
    let first = render(ChannelCount::MONO, ChannelCount::MONO, &x, 512, |_, b| {
        a.still(b).unwrap()
    });
    let mut b = a.clone();
    let from_a = render(ChannelCount::MONO, ChannelCount::MONO, &x, 512, |_, blk| {
        a.still(blk).unwrap()
    });
    let from_b = render(ChannelCount::MONO, ChannelCount::MONO, &x, 512, |_, blk| {
        b.still(blk).unwrap()
    });
    assert_eq!(from_a, from_b);
    a.reset();
    a.restart();
    assert_eq!(
        render(ChannelCount::MONO, ChannelCount::MONO, &x, 512, |_, blk| a
            .still(blk)
            .unwrap()),
        first
    );
}

/// A NaN reaches one channel's state: the block that wrote it is passed on, and the next block of
/// that channel starts from silence, like a fresh shifter's; the other channel is untouched.
#[test]
fn a_nan_resets_its_channel_and_only_that_channel() {
    let w = ChannelCount::STEREO;
    let noise = tutti_dsp_fixtures::noise(64, 9);
    let clean: Vec<f32> = noise.iter().map(|&v| v as f32).collect();
    let mut poisoned = vec![0.0f32; 64];
    poisoned[5] = f32::NAN;
    let planar = |left: &[f32]| left.iter().chain(&clean).copied().collect::<Vec<f32>>();
    let blocks = |left: &[f32]| {
        let mut s = shifter::<f32>(w, 900.0);
        let first = render(w, w, &planar(left), 64, |_, b| s.still(b).unwrap());
        let second = render(w, w, &vec![0.0f32; 128], 64, |_, b| s.still(b).unwrap());
        (first, second)
    };
    let (bad_first, bad_second) = blocks(&poisoned);
    let (ref_first, ref_second) = blocks(&[0.0; 64]);
    assert!(channel(&bad_first, w, 0).iter().any(|y| y.is_nan()));
    // The second block of the poisoned channel is silence; the other channel's is as if nothing
    // had been poisoned, bit for bit.
    assert!(channel(&bad_second, w, 0).iter().all(|&y| y == 0.0));
    assert_eq!(channel(&bad_first, w, 1), channel(&ref_first, w, 1));
    assert_eq!(channel(&bad_second, w, 1), channel(&ref_second, w, 1));
    assert!(channel(&bad_second, w, 1).iter().any(|&y| y != 0.0));
}

/// The declared tail covers the ring-out after an impulse, a noise burst and a step, up and down, at
/// -60 dB and at -120 dB.
#[test]
fn the_tail_covers_the_ring_out() {
    for floor in [TAIL_FLOOR, Db::new(-120.0)] {
        for shift in [1_234.0, -1_234.0, 0.5] {
            let probe = shifter::<f32>(ChannelCount::MONO, shift);
            let tail = probe.tail(floor).samples().unwrap().get();
            for (what, burst) in tutti_dsp_fixtures::tail_stimuli(1_500) {
                let mut x = burst.clone();
                x.resize(burst.len() + tail + 2_000, 0.0);
                let mut s = shifter::<f32>(ChannelCount::MONO, shift);
                let y = render(ChannelCount::MONO, ChannelCount::MONO, &x, 1_000, |_, b| {
                    s.still(b).unwrap()
                });
                tutti_dsp_fixtures::assert_tail_covers(
                    &format!("{what}, shift {shift}, {floor:?}"),
                    &burst,
                    tail,
                    floor,
                    &[&y],
                );
            }
        }
    }
}

/// The output is the sum of the two chains' outputs scaled by the carrier, so each chain is asked for
/// half the amplitude (6.02 dB more) and the tail is longer than the chains' own tail to the floor.
#[test]
fn the_tail_leaves_room_for_the_two_chains_to_add() {
    let splitter = PhaseSplitter::<f64>::new();
    for floor in [TAIL_FLOOR, Db::new(-120.0)] {
        let own = splitter.tail(floor);
        let halved = Db::new(floor.get() - 20.0 * 2.0f64.log10());
        let stated = shifter::<f64>(ChannelCount::MONO, 100.0).tail(floor);
        assert!(
            stated.samples() > own.samples(),
            "{floor:?}: {stated:?} against {own:?}"
        );
        assert_eq!(stated, splitter.tail(halved));
    }
}

/// The impulse responses of the two chains, in `f64`, over `frames` frames.
fn chain_responses(frames: usize) -> (Vec<f64>, Vec<f64>) {
    let splitter = PhaseSplitter::<f64>::new();
    let (in_phase, quadrature) = (splitter.in_phase(), splitter.quadrature());
    let (mut i_state, mut q_state) = Default::default();
    let (mut h_i, mut h_q) = (Vec::with_capacity(frames), Vec::with_capacity(frames));
    for n in 0..frames {
        let x = if n == 0 { 1.0 } else { 0.0 };
        h_i.push(in_phase.tick(&mut i_state, x));
        h_q.push(quadrature.tick(&mut q_state, x));
    }
    (h_i, h_q)
}

/// Frames of impulse response read, and of the worst input before its end.
const RESPONSE: usize = 30_000;
const DRIVEN: usize = 15_000;

/// The shifter's response at carrier phase `phase`: `h_i cos + h_q sin`.
fn at_phase(h: &(Vec<f64>, Vec<f64>), phase: f64) -> Vec<f64> {
    h.0.iter()
        .zip(&h.1)
        .map(|(i, q)| i * phase.cos() + q * phase.sin())
        .collect()
}

/// The last `j` where `sum |h[k]|` for `k >= j` is above `amplitude`: the most an input of peak 1
/// leaves `j` frames after its last.
fn last_above(h: &[f64], amplitude: f64) -> usize {
    let mut sum = 0.0;
    for j in (1..h.len()).rev() {
        sum += h[j].abs();
        if sum > amplitude {
            return j;
        }
    }
    0
}

/// The output `j` frames after the last frame of the input of peak 1 that favours it at carrier
/// phase `phase`, from the shifter itself: its carrier is at `phase` at that frame.
fn worst_output(h: &[f64], phase: f64, j: usize) -> f64 {
    let n = DRIVEN - 1 + j;
    let mut x: Vec<f64> = (0..DRIVEN).map(|t| h[n - t].signum()).collect();
    x.resize(n + 1, 0.0);
    // The carrier is at `2 pi shift n / rate` frames in.
    let shift = phase * RATE.get() / (2.0 * core::f64::consts::PI * n as f64);
    let mut s = shifter::<f64>(ChannelCount::MONO, shift);
    let y = render(ChannelCount::MONO, ChannelCount::MONO, &x, 4_096, |_, b| {
        s.still(b).unwrap()
    });
    y[n].abs()
}

/// The declared tail is at or past the ring-out of the worst input a peak allows, at every carrier
/// phase, and within 1.3 times it: a floor off by 30 dB or a margin 6 dB too wide is caught. The worst
/// input signs are those of the response at the phase, reversed; it is left above the floor at the
/// measured frame and under it from the frame past the declared tail.
#[test]
fn the_tail_covers_the_worst_input_and_is_close_to_it() {
    let h = chain_responses(RESPONSE);
    let phases: Vec<f64> = (0..45)
        .map(|k| f64::from(k) * 4.0f64.to_radians())
        .collect();
    for floor in [TAIL_FLOOR, Db::new(-120.0)] {
        let amplitude = floor.to_amplitude().get();
        let stated = shifter::<f64>(ChannelCount::MONO, 100.0)
            .tail(floor)
            .samples()
            .unwrap()
            .get();
        let (mut measured, mut worst_phase) = (0, 0.0);
        for &phase in &phases {
            let j = last_above(&at_phase(&h, phase), amplitude);
            if j > measured {
                (measured, worst_phase) = (j, phase);
            }
        }
        assert!(stated >= measured, "{floor:?}: {stated} < {measured}");
        assert!(
            (stated as f64) < 1.3 * measured as f64,
            "{floor:?}: {stated} / {measured}"
        );
        let at = at_phase(&h, worst_phase);
        assert!(
            worst_output(&at, worst_phase, measured) > amplitude,
            "{floor:?}: the measured frame {measured} is not a real output"
        );
        for &phase in &phases {
            let at = at_phase(&h, phase);
            assert!(
                worst_output(&at, phase, stated + 1) <= amplitude * (1.0 + 1e-9),
                "{floor:?}, phase {phase}"
            );
        }
    }
}

/// A deeper floor rings longer, and the tail is the same whatever the shift: the carrier is not in
/// the ring-out's bound.
#[test]
fn a_deeper_floor_rings_longer() {
    let probe = shifter::<f32>(ChannelCount::MONO, 100.0);
    let (shallow, deep) = (probe.tail(TAIL_FLOOR), probe.tail(Db::new(-120.0)));
    assert!(deep.samples().unwrap() > shallow.samples().unwrap());
    assert_eq!(
        shifter::<f32>(ChannelCount::MONO, -900.0).tail(TAIL_FLOOR),
        shallow
    );
}

#[test]
fn a_block_of_another_width_is_refused() {
    let mut s = shifter::<f32>(ChannelCount::STEREO, 100.0);
    let input = [1.0f32; 8];
    let mut output = [7.0f32; 8];
    let mut block = Block::new(
        Planes::new(&input, ChannelCount::MONO).unwrap(),
        PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
    )
    .unwrap();
    assert!(s.still(&mut block).is_err());
    assert_eq!(output, [7.0; 8]);
}

#[test]
fn it_has_no_latency() {
    assert_eq!(
        shifter::<f32>(ChannelCount::MONO, 0.0).latency(),
        Latency::ZERO
    );
}

/// The shifter moves to the audio thread and is shared by reference.
#[test]
fn it_is_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<FrequencyShifter<f32>>();
    assert_send_sync::<FrequencyShifter<f64>>();
}

/// For a shifter whose networks are silent, `advance(n)` then a block renders the same bits as `n`
/// frames of silence then the block: the carrier is integer arithmetic and identical, and a silent
/// network stays silent. After input, `advance` also clears the networks: silent input then gives
/// silence.
#[test]
fn advance_is_the_silent_frames_it_stands_for() {
    let next = noise(2_000, 2);
    for n in [0usize, 1, 97, 1_000, 48_000, 1_000_003] {
        let fresh_shifter = || {
            let mut s = shifter::<f64>(ChannelCount::MONO, 300.0);
            s.retarget(&FrequencyShifterControls {
                shift: Hz::new(-1_234.5),
            });
            s
        };
        let play = |s: &mut FrequencyShifter<f64>, x: &[f64]| {
            render(
                ChannelCount::MONO,
                ChannelCount::MONO,
                x,
                x.len().max(1),
                |_, b| s.still(b).unwrap(),
            )
        };
        let mut skipped = fresh_shifter();
        skipped.advance(Samples::new(n));
        let got = play(&mut skipped, &next);

        let mut run = fresh_shifter();
        play(&mut run, &vec![0.0; n]);
        let want = play(&mut run, &next);

        assert!(
            got.iter()
                .zip(&want)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "advance({n})"
        );
    }

    let mut ringing = shifter::<f64>(ChannelCount::MONO, 300.0);
    let mut sound = noise(500, 3);
    render(
        ChannelCount::MONO,
        ChannelCount::MONO,
        &sound,
        500,
        |_, b| ringing.still(b).unwrap(),
    );
    ringing.advance(Samples::new(10));
    sound.fill(0.0);
    let quiet = render(
        ChannelCount::MONO,
        ChannelCount::MONO,
        &sound,
        500,
        |_, b| ringing.still(b).unwrap(),
    );
    assert!(quiet.iter().all(|&y| y == 0.0));
}

/// One call on a mono block with `shift` as the offsets.
fn driven(s: &mut FrequencyShifter<f64>, x: &[f64], law: Offset, shift: &[f64]) -> Vec<f64> {
    let w = ChannelCount::MONO;
    render(w, w, x, x.len(), |_, b| {
        let shift = Modulation { law, frames: shift };
        s.process(FrequencyShifterSignals { shift }, b).unwrap();
    })
}

/// `I cos(theta) + Q sin(theta)` over the splitter's own chains, `theta` at each frame the sum of
/// the steps of the frames before it, for the shift in hertz of each frame.
fn single_sideband(x: &[f64], hertz: impl IntoIterator<Item = f64>) -> Vec<f64> {
    let splitter = PhaseSplitter::<f64>::new();
    let (in_phase, quadrature) = (splitter.in_phase(), splitter.quadrature());
    let (mut i_state, mut q_state) = Default::default();
    let mut phase = 0.0f64;
    x.iter()
        .zip(hertz)
        .map(|(&x, s)| {
            let i = in_phase.tick(&mut i_state, x);
            let q = quadrature.tick(&mut q_state, x);
            let theta = core::f64::consts::TAU * phase;
            phase = (phase + s / RATE.get()).fract();
            i * theta.cos() + q * theta.sin()
        })
        .collect()
}

fn assert_close(got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len());
    for (n, (a, b)) in got.iter().zip(want).enumerate() {
        assert!((a - b).abs() < 1e-9, "frame {n}: {a} for {b}");
    }
}

fn bits(x: &[f64]) -> Vec<u64> {
    x.iter().map(|x| x.to_bits()).collect()
}

/// A moving offset in hertz, through zero shift and back.
fn moving(frames: usize) -> Vec<f64> {
    (0..frames)
        .map(|n| 2_000.0 * (n as f64 * 0.013).sin())
        .collect()
}

#[test]
fn every_frame_of_the_offset_follows_its_law() {
    let x = noise(900, 5);
    let hertz = moving(900);
    let y = driven(
        &mut shifter(ChannelCount::MONO, 300.0),
        &x,
        Offset::Linear,
        &hertz,
    );
    assert_close(&y, &single_sideband(&x, hertz.iter().map(|h| 300.0 + h)));
    let octaves: Vec<f64> = hertz.iter().map(|h| h / 2_000.0).collect();
    let y = driven(
        &mut shifter(ChannelCount::MONO, -700.0),
        &x,
        Offset::Octaves,
        &octaves,
    );
    assert_close(
        &y,
        &single_sideband(&x, octaves.iter().map(|o| -700.0 * o.exp2())),
    );
}

#[test]
fn a_frame_that_is_not_finite_is_the_control() {
    let x = noise(7, 5);
    let offsets = [
        500.0,
        f64::NAN,
        f64::INFINITY,
        500.0,
        f64::NEG_INFINITY,
        500.0,
        0.0,
    ];
    let y = driven(
        &mut shifter(ChannelCount::MONO, 3_000.0),
        &x,
        Offset::Linear,
        &offsets,
    );
    let hertz = [3_500.0, 3e3, 3e3, 3_500.0, 3e3, 3_500.0, 3e3];
    assert_close(&y, &single_sideband(&x, hertz));
}

/// A sum past half the sample rate, either way, is half the sample rate that way. The unclamped
/// sums here are 30 kHz either way, whose carrier is another.
#[test]
fn the_sum_is_clamped_at_both_ends() {
    let x = noise(64, 5);
    for (offset, clamped) in [(24_000.0, 24_000.0), (-36_000.0, -24_000.0)] {
        let mut offsets = [offset; 64];
        offsets[0] = 0.0;
        let y = driven(
            &mut shifter(ChannelCount::MONO, 6_000.0),
            &x,
            Offset::Linear,
            &offsets,
        );
        let mut hertz = [clamped; 64];
        hertz[0] = 6_000.0;
        assert_close(&y, &single_sideband(&x, hertz));
    }
}

#[test]
fn a_signal_shorter_than_the_block_is_refused_and_nothing_runs() {
    let mut s = shifter::<f64>(ChannelCount::MONO, 1_000.0);
    let input = [1.0f64; 8];
    let mut output = [7.0f64; 8];
    let mut block = Block::new(
        Planes::new(&input, ChannelCount::MONO).unwrap(),
        PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
    )
    .unwrap();
    for short in [[0.0; 7], [0.5; 7]] {
        let shift = Modulation {
            law: Offset::Linear,
            frames: &short,
        };
        assert_eq!(
            s.process(FrequencyShifterSignals { shift }, &mut block),
            Err(BlockMismatch::Frames {
                expected: Samples::new(8),
                found: Samples::new(7),
            })
        );
    }
    assert_eq!(output, [7.0; 8]);
    let x = noise(8, 5);
    assert_eq!(
        driven(&mut s, &x, Offset::Linear, &[0.0; 8]),
        driven(
            &mut shifter(ChannelCount::MONO, 1_000.0),
            &x,
            Offset::Linear,
            &[0.0; 8]
        )
    );
}

#[test]
fn any_cut_of_a_moving_offset_renders_the_same_bits_and_the_channels_agree() {
    let w = ChannelCount::STEREO;
    let one: Vec<f64> = noise(1_536, 5);
    let x: Vec<f64> = one.iter().chain(&one).copied().collect();
    let offsets = moving(1_536);
    let run = |cut: usize| {
        let mut s = shifter::<f64>(w, 250.0);
        render(w, w, &x, cut, |frames, b| {
            let shift = Modulation {
                law: Offset::Linear,
                frames: &offsets[frames],
            };
            s.process(FrequencyShifterSignals { shift }, b).unwrap();
        })
    };
    let whole = run(1_536);
    assert_eq!(channel(&whole, w, 0), channel(&whole, w, 1));
    assert_close(
        channel(&whole, w, 1),
        &single_sideband(&one, offsets.iter().map(|h| 250.0 + h)),
    );
    for cut in [1, 17, 64, 512] {
        assert_eq!(bits(&run(cut)), bits(&whole), "cut {cut}");
    }
}

/// A NaN frame moves nothing and takes the call to the loop that reads the signal: its bits are
/// those of the loop that reads none.
#[test]
fn the_loop_with_a_signal_and_the_loop_without_give_the_same_bits() {
    let x = noise(500, 5);
    let zeros = [0.0; 500];
    let mut nans = zeros;
    nans[499] = f64::NAN;
    let mut a = shifter::<f64>(ChannelCount::MONO, 1_234.5);
    let mut b = a.clone();
    for _ in 0..3 {
        assert_eq!(
            bits(&driven(&mut a, &x, Offset::Linear, &zeros)),
            bits(&driven(&mut b, &x, Offset::Linear, &nans))
        );
    }
}

/// After a call with offsets the carrier runs on at the control's shift, with a signal of zeros and
/// through [`FrequencyShifter::advance`].
#[test]
fn after_a_moving_offset_the_carrier_is_at_the_control_again() {
    let mut offsets = moving(100);
    offsets.resize(300, 0.0);
    let x = noise(300, 5);
    let whole = driven(
        &mut shifter(ChannelCount::MONO, 1_000.0),
        &x,
        Offset::Linear,
        &offsets,
    );
    let mut s = shifter::<f64>(ChannelCount::MONO, 1_000.0);
    let _ = driven(&mut s, &x[..100], Offset::Linear, &offsets[..100]);
    let mut skipped = s.clone();
    assert_eq!(
        bits(&driven(&mut s, &x[100..], Offset::Linear, &offsets[100..])),
        bits(&whole[100..])
    );
    // Silent networks and the carrier where 250 frames leave it: the one a run of silence reaches.
    skipped.advance(Samples::new(150));
    let mut run = shifter::<f64>(ChannelCount::MONO, 1_000.0);
    let _ = driven(&mut run, &x[..100], Offset::Linear, &offsets[..100]);
    run.reset();
    let _ = driven(&mut run, &[0.0; 150], Offset::Linear, &offsets[100..250]);
    assert_eq!(
        bits(&driven(
            &mut skipped,
            &x[250..],
            Offset::Linear,
            &offsets[250..]
        )),
        bits(&driven(
            &mut run,
            &x[250..],
            Offset::Linear,
            &offsets[250..]
        ))
    );
}

/// `reset` silences the networks and keeps the carrier's phase: a shifter that ran sound, was reset
/// and skipped is one that ran as many frames of silence, bit for bit.
#[test]
fn reset_keeps_the_phase_of_the_carrier() {
    let w = ChannelCount::MONO;
    let x = tutti_dsp_fixtures::noise(300, 4);
    let run =
        |s: &mut FrequencyShifter<f64>, x: &[f64]| render(w, w, x, 64, |_, b| s.still(b).unwrap());
    for (sound, skipped) in [(17, 0), (61, 5), (17, 43), (61, 10_003)] {
        let mut silent = shifter::<f64>(w, 440.0);
        run(&mut silent, &vec![0.0; sound + skipped]);
        let mut reset = shifter::<f64>(w, 440.0);
        run(&mut reset, &x[..sound]);
        reset.reset();
        reset.advance(Samples::new(skipped));
        assert_eq!(
            run(&mut reset, &x),
            run(&mut silent, &x),
            "{sound} {skipped}"
        );
    }
}

/// `advance` over no frames is no call at all: a shifter whose networks ring then renders the bits of
/// one that was not advanced.
#[test]
fn advance_over_no_frames_changes_nothing() {
    let w = ChannelCount::MONO;
    let run =
        |s: &mut FrequencyShifter<f64>, x: &[f64]| render(w, w, x, 64, |_, b| s.still(b).unwrap());
    let mut shifter = shifter::<f64>(w, 300.0);
    run(&mut shifter, &tutti_dsp_fixtures::noise(500, 3));
    let mut advanced = shifter.clone();
    advanced.advance(Samples::ZERO);
    let next = tutti_dsp_fixtures::noise(500, 4);
    assert_eq!(
        bits(&run(&mut advanced, &next)),
        bits(&run(&mut shifter, &next))
    );
}
