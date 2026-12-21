use super::*;
use tutti_buffers::{Planes, PlanesMut};
use tutti_dsp_fixtures::{amplitude_at, channel, noise, render};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_dsp_recursive_design::{PhaseSplitter, QUADRATURE_ERROR};
use tutti_units::Db;

const RATE: SampleRate = SampleRate::HZ_48000;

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
        shifter.process(b).unwrap()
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
        let at = |hz: f64| amplitude_at(&y, Hz::new(hz), RATE);
        let wanted = at((f + s).abs());
        let image = at((f - s).abs());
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
                    at(hz) < 1e-9,
                    "{f} Hz shifted by {s}: {} at {hz} Hz",
                    at(hz)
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
        let at = |hz: f64| amplitude_at(&y, Hz::new(hz), RATE);
        assert!(at(f + s) > 0.99, "shift {s}: {}", at(f + s));
        assert!(
            at(f + s + 0.5) < 1e-3 && at(f + s - 0.5) < 1e-3,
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
            s.process(b).unwrap()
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
            s.process(b).unwrap();
        })
    };
    // Two calls with the retarget between them.
    let whole = run(100);
    assert_eq!(channel(&whole, w, 0), channel(&whole, w, 1));
    for cut in [1, 2, 4, 5, 10, 20, 25, 50] {
        assert_eq!(run(cut), whole, "cut {cut}");
    }
}

/// A reset after a retarget is a fresh shifter at the new shift: the carrier starts over at the new
/// rate.
#[test]
fn reset_after_a_retarget_is_fresh_at_the_new_shift() {
    let w = ChannelCount::MONO;
    let x = tutti_dsp_fixtures::noise(300, 4);
    let mut s = shifter::<f64>(w, 200.0);
    s.retarget(&FrequencyShifterControls {
        shift: Hz::new(-1_300.0),
    });
    let _ = render(w, w, &x[..111], 111, |_, b| s.process(b).unwrap());
    s.reset();
    let mut fresh = shifter::<f64>(w, -1_300.0);
    let again = render(w, w, &x, 300, |_, b| s.process(b).unwrap());
    let want = render(w, w, &x, 300, |_, b| fresh.process(b).unwrap());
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
        |_, b| s.process(b).unwrap(),
    );
    s.retarget(&FrequencyShifterControls {
        shift: Hz::new(-1_500.0),
    });
    y.extend(render(
        ChannelCount::MONO,
        ChannelCount::MONO,
        &x[mid..],
        3_000,
        |_, b| s.process(b).unwrap(),
    ));
    // Before the change the phase moves by 2 pi 2500 / fs a frame, after it by 2 pi 500 / fs.
    let bound = core::f64::consts::TAU * 2_500.0 / 48_000.0 * 1.03;
    for (n, pair) in y.windows(2).enumerate().skip(warmup) {
        assert!((pair[1] - pair[0]).abs() <= bound, "frame {n}");
    }
    // The step across the change is the carrier's own, not a flip of the sideband's sign.
    assert!((y[mid] - y[mid - 1]).abs() <= bound);
}

/// A clone carries on from where the original is, and a reset is a fresh shifter.
#[test]
fn a_clone_continues_and_a_reset_is_fresh() {
    let x = tutti_dsp_fixtures::noise(512, 2);
    let mut a = shifter::<f64>(ChannelCount::MONO, 777.0);
    let first = render(ChannelCount::MONO, ChannelCount::MONO, &x, 512, |_, b| {
        a.process(b).unwrap()
    });
    let mut b = a.clone();
    let from_a = render(ChannelCount::MONO, ChannelCount::MONO, &x, 512, |_, blk| {
        a.process(blk).unwrap()
    });
    let from_b = render(ChannelCount::MONO, ChannelCount::MONO, &x, 512, |_, blk| {
        b.process(blk).unwrap()
    });
    assert_eq!(from_a, from_b);
    a.reset();
    assert_eq!(
        render(ChannelCount::MONO, ChannelCount::MONO, &x, 512, |_, blk| a
            .process(blk)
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
        let first = render(w, w, &planar(left), 64, |_, b| s.process(b).unwrap());
        let second = render(w, w, &vec![0.0f32; 128], 64, |_, b| s.process(b).unwrap());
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
                    s.process(b).unwrap()
                });
                tutti_dsp_fixtures::assert_tail_covers(
                    &format!("{what}, shift {shift}, {floor:?}"),
                    burst.len(),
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
        s.process(b).unwrap()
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
    assert!(s.process(&mut block).is_err());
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
        let make = || {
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
                |_, b| s.process(b).unwrap(),
            )
        };
        let mut skipped = make();
        skipped.advance(Samples::new(n));
        let got = play(&mut skipped, &next);

        let mut run = make();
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
        |_, b| ringing.process(b).unwrap(),
    );
    ringing.advance(Samples::new(10));
    sound.fill(0.0);
    let quiet = render(
        ChannelCount::MONO,
        ChannelCount::MONO,
        &sound,
        500,
        |_, b| ringing.process(b).unwrap(),
    );
    assert!(quiet.iter().all(|&y| y == 0.0));
}
