use tutti_buffers::{BlockMismatch, PlanesMut};
use tutti_dsp_fixtures::{assert_tail_covers, noise, sine, tail_stimuli};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_dsp_section::SvfState;

use super::*;
use crate::testing::{
    CUTS, amplitude, decibels, exact_floor, linear, octaves, render, silence_frames,
};

/// A call on the band's own signal whose offsets are all zero.
fn run_still<F: Float>(e: &mut DynamicEq<F>, b: &mut Block<'_, F>) {
    let zeros = vec![F::ZERO; b.frames().get()];
    e.process(still(&zeros), b.input(), b).unwrap();
}

/// As [`run_still`] with a key, and the refusal.
fn try_run_still<F: Float>(
    e: &mut DynamicEq<F>,
    key: Planes<'_, F>,
    b: &mut Block<'_, F>,
) -> Result<(), BlockMismatch> {
    let zeros = vec![F::ZERO; b.frames().get()];
    e.process(still(&zeros), key, b)
}

/// Signals that move nothing, of `zeros`.
fn still<F: Float>(zeros: &[F]) -> DynamicEqSignals<'_, F> {
    let still = linear(zeros);
    DynamicEqSignals {
        centre: still,
        q: still,
        threshold: still,
        attack: still,
        release: still,
        range: still,
    }
}

const RATE: SampleRate = SampleRate::HZ_48000;

fn controls(mode: DynamicMode, threshold: f64, ratio: f64) -> DynamicEqControls {
    DynamicEqControls {
        centre: Hz::new(1_000.0),
        q: Q::new(2.0).unwrap(),
        mode,
        threshold: Db::new(threshold),
        ratio: Some(CompressionRatio::new(ratio).unwrap()),
        times: Ballistics::new(Seconds::new(0.005), Seconds::new(0.005)).unwrap(),
        range: Db::new(12.0),
        ..DynamicEqControls::default()
    }
}

fn eq<F: Float>(c: &DynamicEqControls) -> DynamicEq<F> {
    let mut e = DynamicEq::new(ChannelCount::MONO, RATE, Samples::new(16)).unwrap();
    e.retarget(c).unwrap();
    e.jump_to_target();
    e
}

fn run(e: &mut DynamicEq<f64>, input: &[f64]) -> Vec<f64> {
    render(ChannelCount::MONO, input, usize::MAX, |_, b| {
        run_still(e, b);
    })
}

fn rms(x: &[f64]) -> f64 {
    (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64).sqrt()
}

/// A tone through the band at `frequency` and `level` dBFS for a second, and the gain it converges to
/// (the RMS of the last 100 ms against the input's), in dB.
fn steady_gain(c: &DynamicEqControls, frequency: f64, level: f64) -> f64 {
    let mut e = eq::<f64>(c);
    let input: Vec<f64> = sine(48_000, Hz::new(frequency), RATE)
        .iter()
        .map(|&x| amplitude(level) * x)
        .collect();
    let out = run(&mut e, &input);
    decibels(rms(&out[43_200..]) / rms(&input[43_200..]))
}

/// A band that does nothing leaves the signal bit for bit: the bell at 0 dB is the identity, with a
/// threshold never reached, in either mode.
#[test]
fn a_band_that_never_acts_is_the_identity() {
    let input: Vec<f64> = noise(4_000, 8).iter().map(|&x| 0.5 * x).collect();
    for (mode, threshold) in [
        (DynamicMode::Downward, 300.0),
        (DynamicMode::Upward, -300.0),
    ] {
        let mut e = eq::<f64>(&controls(mode, threshold, 4.0));
        assert_eq!(run(&mut e, &input), input, "{mode:?}");
        assert_eq!(e.gain(), Db::UNITY);
    }
    // And a ratio of 1, whatever the threshold.
    let mut e = eq::<f64>(&controls(DynamicMode::Downward, -100.0, 1.0));
    assert_eq!(run(&mut e, &input), input);
}

/// A tone at the band's centre over the threshold is turned down by what the compressor's curve
/// gives for its level (hard knee: `(1 - 1/R)(x - T)`), the bell's
/// gain at its centre being its design gain; and clamped to the range when the curve asks for more.
#[test]
fn a_tone_at_the_centre_is_turned_down_by_the_curve_and_limited_to_the_range() {
    let c = controls(DynamicMode::Downward, -20.0, 4.0);
    let want = -0.75 * (-6.0206 + 20.0);
    let got = steady_gain(&c, 1_000.0, -6.0206);
    assert!((got - want).abs() < 0.1, "{got} against {want}");
    // 0 dBFS asks for 15 dB, the range is 12.
    let got = steady_gain(&c, 1_000.0, 0.0);
    assert!((got + 12.0).abs() < 0.1, "{got}");
    // Under the threshold nothing is done.
    let got = steady_gain(&c, 1_000.0, -30.0);
    assert!(got.abs() < 0.01, "{got}");
}

/// The upward band lifts a tone under the threshold by the curve mirrored about it: a tone 15 dB
/// under a threshold of -20 dB is given `(1 - 1/R)` of the 15 dB it is under, 11.25 dB at 4:1.
#[test]
fn the_upward_band_lifts_what_is_under_the_threshold() {
    let c = controls(DynamicMode::Upward, -20.0, 4.0);
    let got = steady_gain(&c, 1_000.0, -35.0);
    assert!((got - 0.75 * 15.0).abs() < 0.1, "{got}");
    assert!(
        steady_gain(&c, 1_000.0, -10.0).abs() < 0.01,
        "a loud tone is left alone"
    );
}

/// The detector hears the band only: a loud tone far from the centre is 30 dB down in the
/// band-pass, under the threshold, and the output is the input.
#[test]
fn a_loud_tone_outside_the_band_does_not_move_it() {
    let c = controls(DynamicMode::Downward, -20.0, 4.0);
    let input: Vec<f64> = sine(24_000, Hz::new(15_000.0), RATE)
        .iter()
        .map(|&x| 0.9 * x)
        .collect();
    let mut e = eq::<f64>(&c);
    assert_eq!(run(&mut e, &input), input);
}

/// Any cut of the stream into blocks renders the same bits, in both modes, with the gain moving.
#[test]
fn the_output_does_not_depend_on_how_the_stream_is_cut() {
    let input: Vec<f32> = noise(2 * 1_500, 5)
        .iter()
        .map(|&x| 0.6 * x as f32)
        .collect();
    for (mode, threshold) in [(DynamicMode::Downward, -50.0), (DynamicMode::Upward, -18.0)] {
        let fresh_dynamic_eq = || {
            let mut e =
                DynamicEq::<f32>::new(ChannelCount::STEREO, RATE, Samples::new(16)).unwrap();
            e.retarget(&controls(mode, threshold, 5.0)).unwrap();
            e.jump_to_target();
            e
        };
        let whole = {
            let mut e = fresh_dynamic_eq();
            render(ChannelCount::STEREO, &input, usize::MAX, |_, b| {
                run_still(&mut e, b)
            })
        };
        assert!(whole != input);
        for cut in CUTS {
            let mut e = fresh_dynamic_eq();
            let got = render(ChannelCount::STEREO, &input, cut, |_, b| {
                run_still(&mut e, b)
            });
            assert_eq!(got, whole, "{mode:?} cut {cut}");
        }
    }
}

/// The band rings for the tail it reports, at its largest boost or cut, for an impulse, a noise burst
/// and a step.
#[test]
fn the_tail_covers_the_ring_out() {
    for mode in [DynamicMode::Downward, DynamicMode::Upward] {
        for (name, input) in tail_stimuli(400) {
            let mut e = DynamicEq::<f32>::new(ChannelCount::MONO, RATE, Samples::new(16)).unwrap();
            let c = controls(mode, -150.0, 20.0);
            e.retarget(&c).unwrap();
            e.jump_to_target();
            let Tail::Finite(tail) = e.tail_at(&c, TAIL_FLOOR) else {
                panic!("a finite tail");
            };
            let mut padded = input.clone();
            padded.resize(input.len() + tail.get() + 4_000, 0.0);
            let out = render(ChannelCount::MONO, &padded, usize::MAX, |_, b| {
                run_still(&mut e, b)
            });
            assert_tail_covers(name, &input, tail.get(), TAIL_FLOOR, &[&out]);
        }
    }
}

/// A NaN or an infinity in the signal passes and the bell's channel resets after the block: the
/// output after it is the finite signal's.
#[test]
fn a_non_finite_sample_does_not_latch() {
    let mut e = eq::<f32>(&controls(DynamicMode::Downward, -20.0, 4.0));
    let wave: Vec<f32> = sine(30_000, Hz::new(1_000.0), RATE)
        .iter()
        .map(|&x| 0.5 * x as f32)
        .collect();
    let mut input = wave.clone();
    input[100] = f32::NAN;
    input[200] = f32::INFINITY;
    let mut out = render(ChannelCount::MONO, &input, 1_000, |_, b| {
        run_still(&mut e, b)
    });
    let tail = out.split_off(10_000);
    assert!(tail.iter().all(|y| y.is_finite()), "the bell recovers");

    // The block after a block that contained one reads as a fresh band does, bit for bit.
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let run = |e: &mut DynamicEq<f32>, input: &[f32]| {
            render(ChannelCount::MONO, input, usize::MAX, |_, b| {
                run_still(e, b)
            })
        };
        let c = controls(DynamicMode::Downward, -20.0, 4.0);
        let mut hit = eq::<f32>(&c);
        let mut zeros = vec![0.0f32; 64];
        zeros[5] = bad;
        run(&mut hit, &zeros);
        let next: Vec<f32> = noise(64, 9).iter().map(|&x| 0.5 * x as f32).collect();
        let after = run(&mut hit, &next);
        let mut fresh = eq::<f32>(&c);
        assert_eq!(after, run(&mut fresh, &next), "{bad}");
        assert!(after.iter().any(|&y| y != 0.0));
    }
}

/// Controls that cannot run are refused by name and change nothing; the interval is 1 to 64 frames;
/// another width or a key at another frame count is refused.
#[test]
fn what_cannot_run_is_refused() {
    assert!(DynamicEq::<f32>::new(ChannelCount::MONO, RATE, Samples::new(0)).is_err());
    assert!(DynamicEq::<f32>::new(ChannelCount::MONO, RATE, Samples::new(65)).is_err());
    let mut e = eq::<f32>(&controls(DynamicMode::Downward, -20.0, 4.0));
    let before = e.design;
    for bad in [
        DynamicEqControls {
            centre: Hz::new(24_000.0),
            ..DynamicEqControls::default()
        },
        DynamicEqControls {
            centre: Hz::new(0.0),
            ..DynamicEqControls::default()
        },
        DynamicEqControls {
            range: Db::new(101.0),
            ..DynamicEqControls::default()
        },
        DynamicEqControls {
            range: Db::new(-1.0),
            ..DynamicEqControls::default()
        },
        DynamicEqControls {
            threshold: Db::new(f64::NAN),
            ..DynamicEqControls::default()
        },
    ] {
        assert!(e.retarget(&bad).is_err(), "{bad:?}");
        assert_eq!(e.design, before);
    }
    let input = [0.5f32; 16];
    let mut out = [7.0f32; 16];
    let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut out)).unwrap();
    let key = [0.0f32; 3];
    assert!(matches!(
        try_run_still(&mut e, Planes::mono(&key), &mut block),
        Err(BlockMismatch::Frames { .. })
    ));
    assert_eq!(out, [7.0; 16]);
    assert_eq!(e.latency(), Latency::ZERO);
}

/// `tail_at(c)` is the `tail()` of a band that took `c`, over centres, qualities and ranges, in both
/// floats; a longer ring-out (a lower centre, a higher `Q`, more range) is a longer tail; a control
/// `retarget` refuses has the tail `Unknown`; and asking changes nothing.
#[test]
fn tail_at_is_the_tail_after_the_controls_are_taken() {
    let probe = eq::<f32>(&controls(DynamicMode::Downward, -20.0, 4.0));
    let mut previous = 0;
    for centre in [4_000.0, 1_000.0, 250.0, 60.0] {
        let c = DynamicEqControls {
            centre: Hz::new(centre),
            ..controls(DynamicMode::Downward, -20.0, 4.0)
        };
        let asked = probe.tail_at(&c, TAIL_FLOOR);
        let mut taken = eq::<f32>(&c);
        assert_eq!(taken.tail(TAIL_FLOOR), asked, "centre {centre}");
        assert_eq!(
            eq::<f64>(&c).tail(TAIL_FLOOR),
            probe_f64().tail_at(&c, TAIL_FLOOR)
        );
        let Tail::Finite(frames) = asked else {
            panic!("a finite tail at {centre} Hz")
        };
        assert!(frames.get() > previous, "{centre} Hz: {frames:?}");
        previous = frames.get();
        taken.reset();
    }
    // A threshold at full scale leaves the bell's ring-out the longer of the two, so the range shows.
    let wide = DynamicEqControls {
        centre: Hz::new(60.0),
        range: Db::new(24.0),
        ..controls(DynamicMode::Downward, 0.0, 4.0)
    };
    let narrow = DynamicEqControls {
        range: Db::new(6.0),
        ..wide
    };
    assert_ne!(
        probe.tail_at(&wide, TAIL_FLOOR),
        probe.tail_at(&narrow, TAIL_FLOOR)
    );
    for bad in [
        DynamicEqControls {
            range: Db::new(101.0),
            ..wide
        },
        DynamicEqControls {
            range: Db::new(f64::NAN),
            ..wide
        },
        DynamicEqControls {
            centre: Hz::new(30_000.0),
            ..wide
        },
    ] {
        assert_eq!(probe.tail_at(&bad, TAIL_FLOOR), Tail::Unknown, "{bad:?}");
    }
}

fn probe_f64() -> DynamicEq<f64> {
    eq::<f64>(&controls(DynamicMode::Downward, -20.0, 4.0))
}

/// The detector's mean square is smoothed over eight periods of the centre: a sine at the centre
/// that starts at frame 0 reads `A sqrt(1 - e^(-t / tau))` after `t`, `tau` eight periods, so after
/// one `tau` (384 frames at 1 kHz and 48 kHz) the level is 1.99 dB under the sine's. A window of
/// four periods reads 0.63 dB under there. With a ratio of `None`, a floor of -100 dB and a range of
/// 100 dB the band's gain is minus the level over the floor, instantly.
#[test]
fn the_detector_averages_over_eight_periods_of_the_centre() {
    let mut e = eq::<f64>(&DynamicEqControls {
        threshold: Db::new(-100.0),
        ratio: None,
        times: Ballistics::new(Seconds::ZERO, Seconds::ZERO).unwrap(),
        range: Db::new(100.0),
        ..controls(DynamicMode::Downward, -100.0, 4.0)
    });
    let a = amplitude(-20.0);
    let input: Vec<f64> = sine(384, Hz::new(1_000.0), RATE)
        .iter()
        .map(|&x| a * x)
        .collect();
    run(&mut e, &input);
    let level = -e.gain().get() - 100.0;
    let want = -20.0 + 10.0 * (1.0 - (-1.0f64).exp()).log10();
    assert!((level - want).abs() < 0.35, "{level} dB against {want} dB");
}

/// A ratio of `None` has no limit, as the infinity it replaces: the band cuts the whole excess of
/// its level over the threshold (slope 1, a tone 2 dB over is cut 2 dB), where a ratio of 4 cuts
/// 3/4 of it.
#[test]
fn a_ratio_of_none_cuts_the_whole_excess() {
    let none = DynamicEqControls {
        ratio: None,
        times: Ballistics::new(Seconds::ZERO, Seconds::ZERO).unwrap(),
        ..controls(DynamicMode::Downward, -20.0, 4.0)
    };
    let tone = |c: &DynamicEqControls| {
        let mut e = eq::<f64>(c);
        let a = amplitude(-18.0);
        let input: Vec<f64> = sine(4_800, Hz::new(1_000.0), RATE)
            .iter()
            .map(|&x| a * x)
            .collect();
        run(&mut e, &input);
        e.gain().get()
    };
    let cut = tone(&none);
    assert!((cut - -2.0).abs() < 0.02, "{cut}");
    let four = DynamicEqControls {
        ratio: Some(CompressionRatio::new(4.0).unwrap()),
        ..none
    };
    assert!((tone(&four) - 0.75 * cut).abs() < 1e-6, "{}", tone(&four));
}

/// `retarget_clamped` takes controls `retarget` accepts exactly as it does, and a control `retarget`
/// refuses at the nearest edge of its range, with nothing refused.
#[test]
fn retarget_clamped_is_retarget_inside_the_ranges_and_the_nearest_edge_outside() {
    let input: Vec<f64> = sine(4_800, Hz::new(1_000.0), RATE)
        .iter()
        .map(|&x| 0.3 * x)
        .collect();
    let render_with = |apply: &dyn Fn(&mut DynamicEq<f64>)| {
        let mut e = DynamicEq::<f64>::new(ChannelCount::MONO, RATE, Samples::new(16)).unwrap();
        apply(&mut e);
        e.jump_to_target();
        run(&mut e, &input)
    };
    let base = controls(DynamicMode::Downward, -20.0, 4.0);
    let nyquist_edge = Svf::<f64>::cutoff_range(RATE).end().get();
    let with = |centre: f64, q: f64, threshold: f64, knee: f64, range: f64| DynamicEqControls {
        centre: Hz::new(centre),
        q: Q::new(q).unwrap(),
        threshold: Db::new(threshold),
        knee: Db::new(knee),
        range: Db::new(range),
        ..base
    };
    for inside in [
        with(1_000.0, 2.0, -20.0, 0.0, 12.0),
        with(80.0, 0.01, -400.0, 400.0, 0.0),
        with(nyquist_edge, 1_000.0, 400.0, 6.0, 100.0),
    ] {
        assert_eq!(
            render_with(&|e| e.retarget(&inside).unwrap()),
            render_with(&|e| e.retarget_clamped(&inside)),
        );
    }
    let nan = f64::NAN;
    for (asked, edge) in [
        (
            with(30_000.0, 2.0, -20.0, 0.0, 12.0),
            with(nyquist_edge, 2.0, -20.0, 0.0, 12.0),
        ),
        (
            with(-5.0, 2.0, -20.0, 0.0, 12.0),
            with(1.0, 2.0, -20.0, 0.0, 12.0),
        ),
        (
            with(nan, 2.0, -20.0, 0.0, 12.0),
            with(1.0, 2.0, -20.0, 0.0, 12.0),
        ),
        (
            with(1_000.0, 2.0, 401.0, 0.0, 12.0),
            with(1_000.0, 2.0, 400.0, 0.0, 12.0),
        ),
        (
            with(1_000.0, 2.0, -20.0, 401.0, 12.0),
            with(1_000.0, 2.0, -20.0, 400.0, 12.0),
        ),
        (
            with(1_000.0, 2.0, -20.0, 0.0, 101.0),
            with(1_000.0, 2.0, -20.0, 0.0, 100.0),
        ),
        (
            with(1_000.0, 2.0, nan, nan, nan),
            with(1_000.0, 2.0, 0.0, 0.0, 0.0),
        ),
    ] {
        let mut probe = DynamicEq::<f64>::new(ChannelCount::MONO, RATE, Samples::new(16)).unwrap();
        assert!(probe.retarget(&asked).is_err(), "{asked:?}");
        assert_eq!(
            render_with(&|e| e.retarget_clamped(&asked)),
            render_with(&|e| e.retarget(&edge).unwrap()),
            "{asked:?}"
        );
    }
    // A Q past the range is not refused, and is limited when clamped.
    let loud = with(1_000.0, 1e6, -20.0, 0.0, 12.0);
    assert!(
        DynamicEq::<f64>::new(ChannelCount::MONO, RATE, Samples::new(16))
            .unwrap()
            .retarget(&loud)
            .is_ok()
    );
    assert_eq!(
        render_with(&|e| e.retarget_clamped(&loud)),
        render_with(&|e| e
            .retarget(&with(1_000.0, 1_000.0, -20.0, 0.0, 12.0))
            .unwrap()),
    );
}

/// A full-scale tone at the centre, for a second, then `frames` frames of silence: the band's gain in
/// dB before the first silent frame and after each of them.
fn gain_after_silence(e: &mut DynamicEq<f64>, frames: usize) -> Vec<f64> {
    let tone: Vec<f64> = sine(48_000, Hz::new(1_000.0), RATE);
    run(e, &tone);
    let silence = [0.0];
    let mut gain = vec![e.gain().get()];
    for _ in 0..frames {
        run(e, &silence);
        gain.push(e.gain().get());
    }
    gain
}

/// The steps from the first silent frame until the gain is within `floor` of the distance it was from
/// `rest` when the silence began, and stays there.
fn steps_to_rest(gain: &[f64], rest: f64, floor: Db) -> usize {
    let bound = floor.to_amplitude().get() * (gain[0] - rest).abs();
    gain.iter()
        .rposition(|g| (g - rest).abs() > bound)
        .map_or(0, |n| n + 1)
}

/// A band whose threshold is far under the tone's level, so that the movement outlasts the bell's
/// ring-out and sets the tail.
fn movement(mode: DynamicMode, release: f64, range: f64) -> DynamicEqControls {
    DynamicEqControls {
        times: Ballistics::new(Seconds::ZERO, Seconds::new(release)).unwrap(),
        range: Db::new(range),
        knee: Db::UNITY,
        ..controls(mode, -80.0, 4.0)
    }
}

/// After a full-scale tone stops the band's gain comes back to 0 dB (downward) or lifts to the range
/// (upward) inside the tail; with an instant follower the tail is no more than the two intervals the
/// bell takes to follow and 8 frames over what is measured.
#[test]
fn the_tail_covers_the_movement_and_is_close_to_it() {
    for (mode, range, rest) in [
        (DynamicMode::Downward, 12.0, 0.0),
        (DynamicMode::Upward, 12.0, 12.0),
    ] {
        for floor in [Db::new(-60.0), Db::new(-120.0)] {
            let c = movement(mode, 0.0, range);
            let mut e = eq::<f64>(&c);
            let tail = e.tail_at(&c, floor).samples().expect("a finite tail").get();
            let gain = gain_after_silence(&mut e, tail + 4_000);
            let measured = steps_to_rest(&gain, rest, floor);
            assert!(measured <= tail, "{mode:?} {floor:?}: {measured} > {tail}");
            assert!(
                tail <= measured + 2 * 16 + 8,
                "{mode:?} {floor:?}: {tail} vs {measured}"
            );
        }
    }
}

/// A follower with a release adds it: the tail covers the measured return to rest, over it by no more
/// than the release's own tail, and a longer release gives a longer tail.
#[test]
fn a_release_lengthens_the_tail_by_at_most_its_own() {
    for floor in [Db::new(-60.0), Db::new(-120.0)] {
        let mut e = eq::<f64>(&movement(DynamicMode::Downward, 0.02, 12.0));
        let tail = e.tail(floor).samples().expect("a finite tail").get();
        let release = Follower::<f64>::new(
            Ballistics::new(Seconds::ZERO, Seconds::new(0.02)).unwrap(),
            RATE,
        )
        .release_tail(floor)
        .samples()
        .expect("a finite tail")
        .get();
        let gain = gain_after_silence(&mut e, tail + 4_000);
        let measured = steps_to_rest(&gain, 0.0, floor);
        assert!(measured <= tail, "{floor:?}: {measured} > {tail}");
        assert!(
            tail <= measured + release,
            "{floor:?}: {tail} vs {measured}"
        );
        let slower = eq::<f64>(&movement(DynamicMode::Downward, 0.04, 12.0));
        assert!(slower.tail(floor).samples().unwrap().get() > tail);
    }
}

/// The ring-out at floor: a floor farther down gives a longer tail, and a band that does not move (a
/// range of 0, a ratio of 1) has the bell's ring-out alone.
#[test]
fn a_lower_floor_is_a_longer_tail_and_a_band_that_does_not_move_rings_alone() {
    let e = eq::<f64>(&movement(DynamicMode::Downward, 0.02, 12.0));
    let frames = |floor| e.tail(Db::new(floor)).samples().unwrap().get();
    assert!(frames(-120.0) > frames(-60.0));
    let still = eq::<f64>(&DynamicEqControls {
        range: Db::UNITY,
        ..movement(DynamicMode::Downward, 0.5, 12.0)
    });
    let bell = SvfCoefficients::from(
        Svf::<f64>::peaking(Hz::new(1_000.0), Q::new(2.0).unwrap(), Db::UNITY, RATE).unwrap(),
    )
    .tail(TAIL_FLOOR);
    assert_eq!(still.tail(TAIL_FLOOR), bell);
}

// The rest: where the band comes to while the signal and the key are silent.

/// A loud 1 kHz sine that is its own key, for `frames` frames.
fn lead<F: Float>(e: &mut DynamicEq<F>, frames: usize) {
    let tone: Vec<F> = sine(frames, Hz::new(1_000.0), RATE)
        .iter()
        .map(|&x| F::from_design(0.7 * x))
        .collect();
    render(ChannelCount::MONO, &tone, usize::MAX, |_, b| {
        run_still(e, b);
    });
}

fn silence<F: Float>(e: &mut DynamicEq<F>, frames: usize) {
    render(
        ChannelCount::MONO,
        &vec![F::ZERO; frames],
        usize::MAX,
        |_, b| {
            run_still(e, b);
        },
    );
}

/// The output on a 1 kHz tone at -3 dB that is its own key, once the sound is back.
fn sound_back<F: Float>(e: &mut DynamicEq<F>) -> Vec<F> {
    let input: Vec<F> = sine(2_048, Hz::new(1_000.0), RATE)
        .iter()
        .map(|&x| F::from_design(0.7 * x))
        .collect();
    render(ChannelCount::MONO, &input, usize::MAX, |_, b| {
        run_still(e, b);
    })
}

/// A band of `interval` frames' design interval at `c`, after a loud tone.
fn after_lead<F: Float>(c: &DynamicEqControls, interval: usize) -> DynamicEq<F> {
    let mut e = DynamicEq::<F>::new(ChannelCount::MONO, RATE, Samples::new(interval)).unwrap();
    e.retarget(c).unwrap();
    e.jump_to_target();
    lead(&mut e, 4_800);
    e
}

/// The frames of silence, in steps of 64, until `e` is at rest, or `None` past `limit`.
fn frames_to_rest<F: Float>(e: &mut DynamicEq<F>, limit: usize) -> Option<usize> {
    (0..=limit / 64).find_map(|n| {
        if e.is_at_rest() {
            return Some(n * 64);
        }
        silence(e, 64);
        None
    })
}

/// The frames to count on before the band is at rest: the tail at twice the float's precision, and
/// 745 time constants of the detector's mean square and of the key's band-pass, which fall to the
/// smallest floats.
fn rest_bound<F: Float>(e: &DynamicEq<F>) -> usize {
    let key = Svf::<f64>::bandpass_clamped(e.design.centre, e.design.q, e.rate);
    let radius: f64 = key.spectral_radius();
    let ring: f64 = (745.0 / -tutti_units::Real::ln(radius)).ceil();
    let decay: f64 = e.design.mean.decay().into();
    let mean: f64 = (745.0 / -tutti_units::Real::ln(decay)).ceil();
    silence_frames(e.tail(exact_floor::<F>()))
        .max(ring as usize)
        .max(mean as usize)
        + 64
}

/// A band that has run silence until `is_at_rest`, and is then skipped with `advance`, gives the
/// bits of one that ran the silence on, once the sound is back: for an upward band that lifts silence
/// and a downward one, with times of 0 and real ones, a design interval of 7 frames that the silence
/// does not divide, in both floats, under the flush-to-zero the nodes run in.
#[test]
fn a_band_at_rest_skipped_gives_the_bits_of_rendering_silence() {
    fn check<F: Float>(c: &DynamicEqControls) {
        flush_denormals::with_no_denormals(|| {
            let mut ran = after_lead::<F>(c, 7);
            assert!(!ran.is_at_rest());
            let bound = rest_bound(&ran);
            let rest = frames_to_rest(&mut ran, bound + 64);
            assert!(rest.is_some(), "{c:?}: not at rest in {bound}");
            let mut skipped = ran.clone();
            silence(&mut ran, 5_003);
            skipped.advance(Samples::new(5_003));
            assert!(ran.is_at_rest() && skipped.is_at_rest());
            assert!(sound_back(&mut ran) == sound_back(&mut skipped), "{c:?}");
        });
    }
    for mode in [DynamicMode::Upward, DynamicMode::Downward] {
        for (attack, release) in [(0.0, 0.0), (0.01, 0.002)] {
            let c = DynamicEqControls {
                times: Ballistics::new(Seconds::new(attack), Seconds::new(release)).unwrap(),
                ..controls(mode, -10.0, 4.0)
            };
            check::<f64>(&c);
            check::<f32>(&c);
        }
    }
}

/// When `is_at_rest` is true one more frame of silence changes no bit of the band's state but the
/// design interval, which `advance` moves, and the filters' states, which are 0: the detector, the movement, the bell's design and the interval agree after it.
#[test]
fn a_silent_frame_changes_nothing_of_a_band_at_rest_but_the_interval() {
    flush_denormals::with_no_denormals(|| {
        let c = DynamicEqControls {
            times: Ballistics::new(Seconds::new(0.01), Seconds::new(0.002)).unwrap(),
            ..controls(DynamicMode::Upward, -10.0, 4.0)
        };
        let mut e = after_lead::<f32>(&c, 16);
        let bound = rest_bound(&e);
        assert!(frames_to_rest(&mut e, bound + 64).is_some());
        let view = |e: &DynamicEq<f32>| {
            std::format!(
                "{:?} {:?} {:?} {:?}",
                e.mean_square,
                e.moved,
                e.designed,
                (e.bell.target(), e.bell.is_ramping(), &e.tuning)
            )
        };
        let before = view(&e);
        let phase = e.phase;
        silence(&mut e, 1);
        assert_eq!(view(&e), before);
        let mut moved = e.clone();
        moved.phase = phase;
        moved.advance(Samples::new(1));
        assert_eq!(moved.phase, e.phase);
    });
}

/// A band that has not come to its lift, or whose bell has not been designed for its movement, is
/// not at rest; one that has seen only silence and rests at 0 dB is.
#[test]
fn a_band_that_is_still_moving_is_not_at_rest() {
    let up = controls(DynamicMode::Upward, -10.0, 4.0);
    assert!(!eq::<f64>(&up).is_at_rest(), "it is to move to its lift");
    let down = controls(DynamicMode::Downward, -10.0, 4.0);
    let mut e = eq::<f64>(&down);
    assert!(e.is_at_rest(), "it rests at 0 dB");
    lead(&mut e, 4_800);
    assert!(!e.is_at_rest());
}

/// The exact landing, where `is_at_rest` turns true, is inside the bound and, for an upward band, later
/// than the tail at -120 dB: the tail is to a millionth of the distance, the landing is on the lift.
#[test]
fn the_landing_is_inside_the_bound() {
    let c = DynamicEqControls {
        times: Ballistics::new(Seconds::new(0.01), Seconds::new(0.02)).unwrap(),
        ..controls(DynamicMode::Upward, -10.0, 4.0)
    };
    let mut e = after_lead::<f64>(&c, 16);
    let tail = e
        .tail_at(&c, Db::new(-120.0))
        .samples()
        .expect("a finite tail")
        .get();
    let bound = rest_bound(&e);
    let landed = flush_denormals::with_no_denormals(|| frames_to_rest(&mut e, bound + 64));
    let landed = landed.expect("the band comes to rest");
    assert!(
        landed <= bound + 64 && landed > tail,
        "{tail} {landed} {bound}"
    );
    assert_eq!(e.gain(), Db::new(12.0));
}

/// A band at rest stops being at rest when its bell is not the design of its movement, is ramping, or
/// is ringing, each with the rest of the band untouched.
#[test]
fn a_band_at_rest_with_a_stale_or_moving_or_ringing_bell_is_not_at_rest() {
    flush_denormals::with_no_denormals(|| {
        let c = DynamicEqControls {
            times: Ballistics::new(Seconds::new(0.0), Seconds::new(0.0)).unwrap(),
            ..controls(DynamicMode::Upward, -10.0, 4.0)
        };
        let mut rested = after_lead::<f64>(&c, 16);
        let bound = rest_bound(&rested);
        assert!(frames_to_rest(&mut rested, bound + 64).is_some());

        let mut stale = rested.clone();
        stale.designed = None;
        assert!(
            !stale.is_at_rest(),
            "the bell is not designed for the movement"
        );

        let mut ramping = rested.clone();
        let other =
            Svf::<f64>::peaking_clamped(Hz::new(2_000.0), Q::new(2.0).unwrap(), Db::new(6.0), RATE);
        ramping.bell.retarget(other.into());
        assert!(!ramping.is_at_rest(), "the bell is ramping");

        let mut ringing = rested.clone();
        let input = [1.0f64; 1];
        let mut output = [0.0f64; 1];
        let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
        ringing.bell.process(&mut block).unwrap();
        assert!(!ringing.is_at_rest(), "the bell rings");

        assert!(rested.is_at_rest());
    });
}

/// Runs silence in steps of one interval until the band states a tail, and returns the frames it
/// ran, or `None` past `limit`.
fn frames_to_a_tail<F: Float>(e: &mut DynamicEq<F>, limit: usize) -> Option<usize> {
    let silence = [F::ZERO; 16];
    flush_denormals::with_no_denormals(|| {
        (0..=limit / 16).find_map(|n| {
            if e.tail(TAIL_FLOOR) != Tail::Unknown {
                return Some(n * 16);
            }
            render(ChannelCount::MONO, &silence, usize::MAX, |_, b| {
                run_still(e, b)
            });
            None
        })
    })
}

/// While the bell can still move on silence the tail is not known. A downward band gets it within 40
/// release time constants, it is the figure of a band that saw no sound, and the bell's
/// coefficients stay as they are from then on.
fn a_moving_bell_has_no_tail_in<F: Float>() {
    let c = controls(DynamicMode::Downward, -20.0, 4.0);
    let fresh = eq::<F>(&c);
    let asked = fresh.tail(TAIL_FLOOR);
    assert!(matches!(asked, Tail::Finite(_)));
    let mut e = fresh.clone();
    let loud: Vec<F> = sine(4_800, Hz::new(1_000.0), RATE)
        .iter()
        .map(|&x| F::from_design(x))
        .collect();
    render(ChannelCount::MONO, &loud, usize::MAX, |_, b| {
        run_still(&mut e, b)
    });
    assert_eq!(e.tail(TAIL_FLOOR), Tail::Unknown);
    let limit = 45 * 240;
    let frames = frames_to_a_tail(&mut e, limit).expect("a tail inside 45 release times");
    assert!(frames > 0);
    assert_eq!(e.tail(TAIL_FLOOR), asked);
    let arrived = e.bell.target();
    flush_denormals::with_no_denormals(|| {
        for _ in 0..400 {
            render(ChannelCount::MONO, &[F::ZERO; 16], usize::MAX, |_, b| {
                run_still(&mut e, b)
            });
            assert_eq!(e.bell.target(), arrived);
            assert_eq!(e.tail(TAIL_FLOOR), asked);
        }
    });
}

#[test]
fn a_moving_bell_has_no_tail() {
    a_moving_bell_has_no_tail_in::<f32>();
    a_moving_bell_has_no_tail_in::<f64>();
}

/// Each way the bell can still move on silence, alone: it is ramping; its target is not the design
/// of silence; the movement, the detector's mean square or the key filter's ring would design
/// another.
#[test]
fn each_way_a_bell_can_still_move_states_no_tail() {
    let c = controls(DynamicMode::Downward, -20.0, 4.0);
    let rested = eq::<f64>(&c);
    assert!(matches!(rested.tail(TAIL_FLOOR), Tail::Finite(_)));
    let other: SvfCoefficients<f64> = rested.bell_at(-6.0);

    let mut ramping = rested.clone();
    ramping.bell.retarget(other);
    ramping.bell.jump_to_target();
    ramping.bell.retarget(rested.bell_at(0.0));
    assert_eq!(ramping.tail(TAIL_FLOOR), Tail::Unknown, "ramping");

    let mut elsewhere = rested.clone();
    elsewhere.bell.retarget(other);
    elsewhere.bell.jump_to_target();
    assert_eq!(elsewhere.tail(TAIL_FLOOR), Tail::Unknown, "the target");

    let mut moved = rested.clone();
    lead(&mut moved, 200);
    moved.mean_square = OnePoleState::ZERO;
    moved.key.reset();
    moved.bell.reset();
    moved.designed = Some(0.0);
    moved.bell.retarget(rested.bell_at(0.0));
    moved.bell.jump_to_target();
    assert!(moved.moved.get() > 0.0);
    assert_eq!(moved.tail(TAIL_FLOOR), Tail::Unknown, "the movement");

    let mut loud = rested.clone();
    lead(&mut loud, 512);
    loud.moved = OnePoleState::ZERO;
    loud.designed = Some(0.0);
    loud.bell.retarget(rested.bell_at(0.0));
    loud.bell.jump_to_target();
    let mean = loud.mean_square;
    loud.key.reset();
    assert_eq!(loud.tail(TAIL_FLOOR), Tail::Unknown, "the mean square");

    let mut ringing = loud.clone();
    ringing.mean_square = OnePoleState::ZERO;
    assert!(matches!(ringing.tail(TAIL_FLOOR), Tail::Finite(_)));
    lead(&mut ringing, 200);
    ringing.mean_square = OnePoleState::ZERO;
    ringing.moved = OnePoleState::ZERO;
    ringing.designed = Some(0.0);
    ringing.bell.retarget(rested.bell_at(0.0));
    ringing.bell.jump_to_target();
    assert_eq!(ringing.tail(TAIL_FLOOR), Tail::Unknown, "the key's ring");
    assert!(mean.ne(&OnePoleState::ZERO));
}

/// A band whose movement stays where it is still designs its bell again for a new centre or `Q`,
/// and states no tail until the bell has arrived there.
#[test]
fn a_new_centre_or_q_moves_a_bell_whose_gain_stays() {
    let c = DynamicEqControls {
        times: Ballistics::new(Seconds::ZERO, Seconds::ZERO).unwrap(),
        ..controls(DynamicMode::Upward, 400.0, 4.0)
    };
    for to in [
        DynamicEqControls {
            centre: Hz::new(100.0),
            ..c
        },
        DynamicEqControls {
            q: Q::new(8.0).unwrap(),
            ..c
        },
    ] {
        let mut e = eq::<f64>(&c);
        run(&mut e, &[0.0; 64]);
        assert_eq!(e.gain(), Db::new(12.0));
        e.retarget(&to).unwrap();
        assert_eq!(e.tail(TAIL_FLOOR), Tail::Unknown);
        assert!(!e.is_at_rest());
        run(&mut e, &[0.0; 64]);
        assert_eq!(e.bell.target(), eq::<f64>(&to).bell_at(12.0));
        assert_eq!(e.tail(TAIL_FLOOR), e.tail_at(&to, TAIL_FLOOR));
    }
}

/// The figure given once a retargeted bell has arrived covers the worst input. An upward band with
/// a threshold over every level lifts by its range always, so it is one system, and the bell's
/// ring-out is the figure.
#[test]
fn a_retargeted_band_covers_the_worst_input_once_arrived() {
    let c = DynamicEqControls {
        times: Ballistics::new(Seconds::ZERO, Seconds::ZERO).unwrap(),
        ..controls(DynamicMode::Upward, 400.0, 4.0)
    };
    let to = DynamicEqControls {
        centre: Hz::new(100.0),
        q: Q::new(8.0).unwrap(),
        ..c
    };
    for floor in [Db::new(-60.0), Db::new(-120.0)] {
        let mut e = eq::<f64>(&c);
        run(&mut e, &[0.0; 64]);
        e.retarget(&to).unwrap();
        run(&mut e, &[0.0; 8]);
        assert_eq!(e.tail(floor), Tail::Unknown, "ramping");
        run(&mut e, &[0.0; 56]);
        let tail = e.tail(floor);
        assert_eq!(tail, e.tail_at(&to, floor));
        let tail = tail.samples().expect("a finite tail").get();
        let arrived = e;
        let strike = |x: &[f64]| vec![run(&mut arrived.clone(), x)];
        let h = strike(&tutti_dsp_fixtures::impulse::<f64>(2 * tail + 1));
        tutti_dsp_fixtures::assert_tail_covers_worst_input(
            &format!("at {floor:?}"),
            &[&h[0]],
            tail,
            floor,
            tail,
            strike,
        );
    }
}

/// A downward curve with its threshold under [`Db::FLOOR`] cuts silence and eases below it, where a
/// mean square on its way to 0 reads: with the cut still at its range the band states no tail while
/// the mean square is over 0, and one once it is 0.
#[test]
fn a_mean_square_under_the_floor_states_no_tail_where_the_curve_still_moves() {
    let c = DynamicEqControls {
        times: Ballistics::new(Seconds::ZERO, Seconds::ZERO).unwrap(),
        ..controls(DynamicMode::Downward, -200.0, 4.0)
    };
    let mut e = eq::<f64>(&c);
    run(&mut e, &[0.0; 64]);
    assert_eq!(e.gain(), Db::new(-12.0));
    assert!(matches!(e.tail(TAIL_FLOOR), Tail::Finite(_)));
    let mean = e.design.mean;
    mean.step(&mut e.mean_square, 1e-16);
    assert_eq!(e.tail(TAIL_FLOOR), Tail::Unknown);
}

/// One offset a frame for each control: the centre and the times in octaves, `Q`, the threshold and
/// the range added.
#[derive(Clone)]
struct Drive<F> {
    centre: Vec<F>,
    q: Vec<F>,
    threshold: Vec<F>,
    attack: Vec<F>,
    release: Vec<F>,
    range: Vec<F>,
}

impl<F: Float> Drive<F> {
    fn all(value: F, frames: usize) -> Self {
        let v = vec![value; frames];
        Self {
            centre: v.clone(),
            q: v.clone(),
            threshold: v.clone(),
            attack: v.clone(),
            release: v.clone(),
            range: v,
        }
    }

    /// Offsets that change at every frame, each control on a cycle of its own.
    fn varying(frames: usize) -> Self {
        let cycle = |period: usize, scale: f64| {
            (0..frames)
                .map(|i| F::from_design(scale * ((i % period) as f64 / period as f64 - 0.5)))
                .collect()
        };
        Self {
            centre: cycle(37, 3.0),
            q: cycle(23, 2.0),
            threshold: cycle(41, 20.0),
            attack: cycle(19, 4.0),
            release: cycle(31, 4.0),
            range: cycle(29, 10.0),
        }
    }

    fn all_mut(&mut self) -> [&mut Vec<F>; 6] {
        [
            &mut self.centre,
            &mut self.q,
            &mut self.threshold,
            &mut self.attack,
            &mut self.release,
            &mut self.range,
        ]
    }

    /// With every offset 0 over every other stretch of 101 frames, so that calls inside one take
    /// the loop that reads no signal where the blocks are short.
    fn with_still_stretches(mut self) -> Self {
        for v in self.all_mut() {
            for stretch in v.chunks_mut(101).step_by(2) {
                stretch.fill(F::ZERO);
            }
        }
        self
    }

    /// The signals of `range`.
    fn signals(&self, range: core::ops::Range<usize>) -> DynamicEqSignals<'_, F> {
        DynamicEqSignals {
            centre: octaves(&self.centre[range.clone()]),
            q: linear(&self.q[range.clone()]),
            threshold: linear(&self.threshold[range.clone()]),
            attack: octaves(&self.attack[range.clone()]),
            release: octaves(&self.release[range.clone()]),
            range: linear(&self.range[range]),
        }
    }
}

/// Renders mono `x`, its own key, with the offsets of `drive`, in blocks of `cut` frames.
fn driven<F: Float>(e: &mut DynamicEq<F>, x: &[F], drive: &Drive<F>, cut: usize) -> Vec<F> {
    render(ChannelCount::MONO, x, cut, |range, b| {
        e.process(drive.signals(range), b.input(), b).unwrap();
    })
}

/// The bell's gain in dB after each frame of `x`, its own key, with the offsets of `drive`.
fn gains(e: &mut DynamicEq<f64>, x: &[f64], drive: &Drive<f64>) -> Vec<f64> {
    (0..x.len())
        .map(|i| {
            let mut y = [0.0];
            let mut block =
                Block::new(Planes::mono(&x[i..i + 1]), PlanesMut::mono(&mut y)).unwrap();
            e.process(drive.signals(i..i + 1), block.input(), &mut block)
                .unwrap();
            e.gain().get()
        })
        .collect()
}

fn loud_noise<F: Float>(frames: usize, seed: u64) -> Vec<F> {
    noise(frames, seed)
        .iter()
        .map(|&x| F::from_design(0.8 * x))
        .collect()
}

/// A band whose curve asks for its whole range of any level, silence included, with instant times:
/// the movement is 12 dB from the first frame, and the bell is at -12 dB.
fn full_cut<F: Float>() -> DynamicEq<F> {
    let c = DynamicEqControls {
        ratio: None,
        times: Ballistics::new(Seconds::ZERO, Seconds::ZERO).unwrap(),
        ..controls(DynamicMode::Downward, -400.0, 4.0)
    };
    let mut e = eq::<F>(&c);
    e.design.follower.step(&mut e.moved, F::lit(12.0));
    e.jump_to_target();
    e
}

/// Offsets that move nothing give the bits of the band as it is defined with no signal. Signals of
/// zeros of either sign take the loop that reads no signal; frames that are not finite run the
/// driven loop, which gives the same bits, at every block size, with a retarget between blocks.
#[test]
fn offsets_that_move_nothing_are_the_band_with_no_signal() {
    let first = controls(DynamicMode::Downward, -30.0, 4.0);
    let second = DynamicEqControls {
        centre: Hz::new(2_500.0),
        ..controls(DynamicMode::Upward, -10.0, 3.0)
    };
    let x: Vec<f32> = loud_noise(1_024, 4);
    let run = |odd: f32, cut: usize| {
        let mut e = eq::<f32>(&first);
        let drive = Drive::all(odd, 512);
        let mut out = driven(&mut e, &x[..512], &drive, cut);
        e.retarget(&second).unwrap();
        out.extend(driven(&mut e, &x[512..], &drive, cut));
        out
    };
    let want = run(0.0, usize::MAX);
    for odd in [0.0, -0.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for cut in [1, 17, 64, 512] {
            assert_eq!(run(odd, cut), want, "{odd} in blocks of {cut}");
        }
    }
}

/// A driven stride runs the bell designed from the centre and `Q` at its first frame, each moved by
/// its offset, at the gain the band has. The offsets of the frames between are not read, and a frame
/// that is not finite is 0.
#[test]
fn a_driven_stride_is_the_bell_of_the_offset_centre_and_q() {
    let x: Vec<f64> = loud_noise(512, 5);
    let mut drive = Drive::<f64>::all(0.0, x.len());
    let varying = Drive::<f64>::varying(x.len());
    drive.centre = varying.centre;
    drive.q = varying.q;
    drive.centre[40] = f64::NAN;
    drive.q[64] = f64::INFINITY;
    let got = driven(&mut full_cut(), &x, &drive, usize::MAX);
    let finite = |x: f64| if x.is_finite() { x } else { 0.0 };
    let mut state = SvfState::default();
    let mut coefficients = SvfCoefficients::<f64>::IDENTITY;
    for i in 0..x.len() {
        if i % 8 == 0 {
            let centre = Hz::new(1_000.0 * finite(drive.centre[i]).exp2());
            let q = Q::new(2.0 + finite(drive.q[i])).unwrap();
            coefficients = Svf::peaking_clamped(centre, q, Db::new(-12.0), RATE).into();
        }
        let want = coefficients.tick(&mut state, x[i]);
        assert!(
            (got[i] - want).abs() < 1e-12,
            "frame {i}: {} {want}",
            got[i]
        );
    }
}

/// While the bell's gain ramps toward a new design, a driven stride is the bell of the gain as it
/// stands at its first frame.
#[test]
fn a_driven_stride_is_the_bell_of_the_gain_as_it_ramps() {
    let c = DynamicEqControls {
        ratio: None,
        times: Ballistics::new(Seconds::ZERO, Seconds::ZERO).unwrap(),
        ..controls(DynamicMode::Downward, -400.0, 4.0)
    };
    let x: Vec<f64> = loud_noise(96, 12);
    let mut drive = Drive::<f64>::all(0.0, x.len());
    drive.centre.fill(1.0);
    let got = driven(&mut eq(&c), &x, &drive, usize::MAX);
    // The movement is there from the first frame, so the design at frame 16 is the first to have
    // it, and the gain reaches it in 16 frames.
    let mut gain = Ramp::new(0.0f64).with_steps(Samples::new(16));
    let mut state = SvfState::default();
    let mut coefficients = SvfCoefficients::<f64>::IDENTITY;
    for i in 0..x.len() {
        if i == 16 {
            gain.retarget(-12.0);
        }
        let now = gain.block(Samples::new(1)).value_at(0);
        if i % 8 == 0 {
            let q = Q::new(2.0).unwrap();
            coefficients = Svf::peaking_clamped(Hz::new(2_000.0), q, Db::new(now), RATE).into();
        }
        let want = coefficients.tick(&mut state, x[i]);
        assert!(
            (got[i] - want).abs() < 1e-12,
            "frame {i}: {} {want}",
            got[i]
        );
    }
}

/// The detector reads the key through the band-pass designed once a stride from the offset centre
/// and `Q`, and smooths its mean square over eight periods of that centre.
#[test]
fn a_driven_stride_moves_the_detector_with_the_centre_and_q() {
    let x: Vec<f64> = loud_noise(480, 6);
    let c = controls(DynamicMode::Downward, -30.0, 4.0);
    let mut drive = Drive::<f64>::all(0.0, x.len());
    let varying = Drive::<f64>::varying(x.len());
    drive.centre = varying.centre;
    drive.q = varying.q;
    let mut e = eq::<f64>(&c);
    let got = gains(&mut e, &x, &drive);

    let follower = Follower::<f64>::new(c.times, RATE);
    let mut band = SvfState::default();
    let (mut mean_square, mut moved) = (OnePoleState::ZERO, OnePoleState::ZERO);
    let mut design = (SvfCoefficients::<f64>::IDENTITY, OnePole::<f64>::HOLD);
    for i in 0..x.len() {
        if i % 8 == 0 {
            let centre = 1_000.0 * drive.centre[i].exp2();
            let q = Q::new(2.0 + drive.q[i]).unwrap();
            let tau = Seconds::new((8.0 / centre).min(0.025));
            design = (
                Svf::bandpass(Hz::new(centre), q, RATE).unwrap().into(),
                OnePole::from_time_constant(Some(tau), RATE),
            );
        }
        let level = design.0.tick(&mut band, x[i]).abs();
        let mean = design.1.step(&mut mean_square, level * level);
        let db = 20.0 * (2.0 * mean).sqrt().log10();
        let asked = (0.75 * (db + 30.0)).clamp(0.0, 12.0);
        let want = -follower.step(&mut moved, asked);
        assert!((got[i] - want).abs() < 1e-9, "frame {i}: {} {want}", got[i]);
    }
}

/// The threshold and the range take their offsets at every frame: with a follower that jumps and no
/// ratio limit, the cut is the level over the offset threshold, up to the offset range.
#[test]
fn the_threshold_and_range_follow_their_offsets_every_frame() {
    let x: Vec<f64> = loud_noise(400, 7);
    let controls_with = |range: f64| DynamicEqControls {
        ratio: None,
        times: Ballistics::new(Seconds::ZERO, Seconds::ZERO).unwrap(),
        range: Db::new(range),
        ..controls(DynamicMode::Downward, -30.0, 4.0)
    };
    // With no limit the curve asks for 100 dB of any level over the threshold, so a ratio of
    // 1000 reads the level: the cut is 0.999 of what is over -100 dB.
    let reader = DynamicEqControls {
        ratio: Some(CompressionRatio::new(1_000.0).unwrap()),
        threshold: Db::new(-100.0),
        ..controls_with(100.0)
    };
    let zeros = Drive::all(0.0, x.len());
    let levels: Vec<f64> = gains(&mut eq(&reader), &x, &zeros)
        .iter()
        .map(|cut| -cut / 0.999 - 100.0)
        .collect();

    let mut drive = Drive::<f64>::all(0.0, x.len());
    drive.threshold = (0..x.len()).map(|i| (i % 13) as f64 * 3.0 - 20.0).collect();
    drive.range = (0..x.len()).map(|i| (i % 7) as f64 * 2.0 - 6.0).collect();
    let got = gains(&mut eq(&controls_with(12.0)), &x, &drive);
    let mut seen = (false, false);
    for i in 0..x.len() {
        let over = levels[i] > -30.0 + drive.threshold[i];
        let range = 12.0 + drive.range[i];
        let by = (levels[i] + 30.0 - drive.threshold[i]).max(0.0);
        let want = -by.min(range);
        assert!((got[i] - want).abs() < 1e-9, "frame {i}: {} {want}", got[i]);
        seen = (seen.0 | over, seen.1 | !over);
    }
    assert_eq!(seen, (true, true));
}

/// The attack and the release take their offsets at every frame: the movement toward the range
/// covers it by the product of the decays of the frames' time constants, and falls by theirs.
#[test]
fn the_times_follow_their_offsets_every_frame() {
    let (attack, release) = (0.002, 0.004);
    let c = DynamicEqControls {
        ratio: None,
        times: Ballistics::new(Seconds::new(attack), Seconds::new(release)).unwrap(),
        ..controls(DynamicMode::Downward, -200.0, 4.0)
    };
    let x = vec![0.5; 200];
    let mut drive = Drive::<f64>::all(0.0, x.len());
    drive.attack = (0..x.len()).map(|i| (i % 5) as f64 - 2.0).collect();
    drive.release = (0..x.len()).map(|i| (i % 3) as f64 - 1.0).collect();
    // From frame 100 the threshold is at 400 dB, over every level: the movement eases.
    for t in &mut drive.threshold[100..] {
        *t = 600.0;
    }
    let got = gains(&mut eq(&c), &x, &drive);
    let mut left = 12.0f64;
    for i in 0..x.len() {
        let (time, offset) = if i < 100 {
            (attack, drive.attack[i])
        } else {
            (release, drive.release[i])
        };
        left *= (-1.0 / (time * offset.exp2() * RATE.get())).exp();
        let want = if i < 100 { -(12.0 - left) } else { -left };
        assert!((got[i] - want).abs() < 1e-9, "frame {i}: {} {want}", got[i]);
        if i == 99 {
            left = -got[i];
        }
    }
}

/// Each sum is clamped into its control's domain: an offset far past an end of it renders as the
/// offset that reaches that end.
#[test]
fn each_offset_is_clamped_into_the_domain_of_its_control() {
    let c = controls(DynamicMode::Downward, -30.0, 4.0);
    let x: Vec<f64> = loud_noise(512, 8);
    let top = *Svf::<f64>::cutoff_range(RATE).end();
    for (control, far, near) in [
        (0, 40.0, (top.get() / 1_000.0).log2()),
        (0, -40.0, -1_000f64.log2()),
        (1, 1e9, 998.0),
        (1, -1e9, -1.99),
        (2, 1e9, 430.0),
        (2, -1e9, -370.0),
        (3, 1e9, 88.0),
        (3, -1e9, -12.0),
    ] {
        let run = |value: f64| {
            let mut drive = Drive::<f64>::all(0.0, x.len());
            let frames = match control {
                0 => &mut drive.centre,
                1 => &mut drive.q,
                2 => &mut drive.threshold,
                _ => &mut drive.range,
            };
            frames.fill(value);
            driven(&mut eq(&c), &x, &drive, usize::MAX)
        };
        for (a, b) in run(far).iter().zip(&run(near)) {
            assert!((a - b).abs() < 1e-9, "control {control} at {far}: {a} {b}");
        }
    }
    // A time under 0 reads as 0.
    let times = |c: &DynamicEqControls, value: f64| {
        let (zeros, times) = (vec![0.0; x.len()], vec![value; x.len()]);
        let signals = DynamicEqSignals {
            attack: linear(&times),
            release: linear(&times),
            ..still(&zeros)
        };
        let mut y = vec![0.0; x.len()];
        let mut block = Block::new(Planes::mono(&x), PlanesMut::mono(&mut y)).unwrap();
        eq::<f64>(c)
            .process(signals, block.input(), &mut block)
            .unwrap();
        y
    };
    let instant = DynamicEqControls {
        times: Ballistics::new(Seconds::ZERO, Seconds::ZERO).unwrap(),
        ..c
    };
    assert_eq!(times(&c, -1e9), times(&instant, 0.0));
}

/// A signal shorter than the block is refused by name, and nothing is processed.
#[test]
fn a_short_signal_is_refused() {
    let zeros = [0.0f64; 8];
    for short in 0..6 {
        let mut e = full_cut::<f64>();
        let len = |control| if control == short { 7 } else { 8 };
        let signals = DynamicEqSignals {
            centre: linear(&zeros[..len(0)]),
            q: linear(&zeros[..len(1)]),
            threshold: linear(&zeros[..len(2)]),
            attack: linear(&zeros[..len(3)]),
            release: linear(&zeros[..len(4)]),
            range: linear(&zeros[..len(5)]),
        };
        let x = [1.0; 8];
        let mut y = [7.0; 8];
        let mut block = Block::new(Planes::mono(&x), PlanesMut::mono(&mut y)).unwrap();
        assert!(matches!(
            e.process(signals, block.input(), &mut block),
            Err(BlockMismatch::Frames { .. })
        ));
        assert_eq!(y, [7.0; 8], "signal {short}");
        assert_eq!(e.mean_square, OnePoleState::ZERO);
    }
}

/// With every control driven, and with stretches of zeros between, any cut of the stream renders
/// the same bits.
#[test]
fn a_driven_output_does_not_depend_on_how_the_stream_is_cut() {
    let c = controls(DynamicMode::Downward, -30.0, 4.0);
    let x: Vec<f32> = loud_noise(1_200, 3);
    let varying = Drive::<f32>::varying(x.len());
    for drive in [varying.clone(), varying.with_still_stretches()] {
        let whole = driven(&mut eq(&c), &x, &drive, usize::MAX);
        assert!(whole != x);
        for cut in [1, 17, 64, 512] {
            assert_eq!(driven(&mut eq(&c), &x, &drive, cut), whole, "cut {cut}");
        }
    }
}

/// `advance` is a run of silence at offsets of zero, bit for bit, from any frame of a stride: the
/// design of a driven stride in progress stays while the skip is inside it and goes once the skip
/// leaves it, and the strides after are anchored where the silence puts them.
#[test]
fn a_skip_matches_rendering_silence_through_a_driven_stride() {
    let x: Vec<f64> = loud_noise(256, 11);
    let drive = Drive::<f64>::varying(x.len());
    // The offsets of the filters alone leave the movement where it rests.
    let mut filters = Drive::<f64>::all(0.0, x.len());
    filters.centre = drive.centre.clone();
    filters.q = drive.q.clone();
    for skipped in [1, 2, 4, 5, 9, 16, 10_003] {
        // Three silent frames, driven, leave the band at rest inside a stride.
        let mut start = full_cut::<f64>();
        driven(&mut start, &[0.0; 3], &filters, usize::MAX);
        assert!(start.is_at_rest());
        for moving in [false, true] {
            let after = if moving {
                drive.clone()
            } else {
                Drive::all(0.0, x.len())
            };
            let mut ran = start.clone();
            silence(&mut ran, skipped);
            let mut skip = start.clone();
            skip.advance(Samples::new(skipped));
            assert_eq!(
                driven(&mut skip, &x, &after, usize::MAX),
                driven(&mut ran, &x, &after, usize::MAX),
                "{skipped} {moving}"
            );
        }
    }
}

/// The band states no tail after a call in which an offset moved it, nor after the rest of a stride
/// that runs its designs; a call whose offsets are all zero, or a reset, brings it back.
#[test]
fn a_driven_band_states_no_tail_until_a_call_of_zeros() {
    let mut e = eq::<f64>(&controls(DynamicMode::Downward, -30.0, 4.0));
    let stated = e.tail(TAIL_FLOOR);
    assert!(matches!(stated, Tail::Finite(_)));
    let zeros = Drive::<f64>::all(0.0, 16);
    let moving = Drive::<f64>::all(1.0, 16);
    driven(&mut e, &[0.0; 3], &moving, usize::MAX);
    assert_eq!(e.tail(TAIL_FLOOR), Tail::Unknown);
    driven(&mut e, &[0.0; 3], &zeros, usize::MAX);
    assert_eq!(e.tail(TAIL_FLOOR), Tail::Unknown);
    driven(&mut e, &[0.0; 2], &zeros, usize::MAX);
    driven(&mut e, &[0.0; 3], &zeros, usize::MAX);
    assert_eq!(e.tail(TAIL_FLOOR), stated);
    driven(&mut e, &[0.0; 3], &moving, usize::MAX);
    e.reset();
    assert_eq!(e.tail(TAIL_FLOOR), stated);
}

/// `reset` clears the signal alone: a band that ran sound, was reset and skipped is one that ran as
/// many frames of silence, bit for bit, wherever in the design interval and in a stride the reset
/// falls.
#[test]
fn reset_keeps_the_frames_the_designs_fall_on() {
    let c = controls(DynamicMode::Downward, -30.0, 4.0);
    let x: Vec<f64> = loud_noise(256, 11);
    let drive = Drive::<f64>::varying(x.len());
    for (sound, skipped) in [(17, 0), (61, 5), (17, 43), (61, 10_003)] {
        for after in [drive.clone(), Drive::all(0.0, x.len())] {
            let mut ran = eq::<f64>(&c);
            silence(&mut ran, sound + skipped);
            let mut reset = eq::<f64>(&c);
            driven(&mut reset, &x[..sound], &drive, usize::MAX);
            reset.reset();
            reset.advance(Samples::new(skipped));
            assert_eq!(
                driven(&mut reset, &x, &after, usize::MAX),
                driven(&mut ran, &x, &after, usize::MAX),
                "{sound} {skipped}"
            );
        }
    }
}

/// After the tail a tone resumed comes out within the floor of what a band that never moved makes
/// of it: a cut of 57 dB, counted past the floor of its distance.
#[test]
fn a_tone_resumed_after_the_tail_is_within_the_floor_of_one_that_rested() {
    let floor = Db::new(-100.0);
    let c = DynamicEqControls {
        ratio: CompressionRatio::new(20.0),
        range: Db::new(60.0),
        times: Ballistics::new(Seconds::new(0.001), Seconds::new(0.2)).unwrap(),
        ..controls(DynamicMode::Downward, -60.0, 4.0)
    };
    let (mut moved, mut rested) = (eq::<f64>(&c), eq::<f64>(&c));
    let tone = sine(48_000, Hz::new(1_000.0), RATE);
    run(&mut moved, &tone);
    let tail = moved
        .tail_at(&c, floor)
        .samples()
        .expect("a finite tail")
        .get();
    run(&mut moved, &vec![0.0; tail]);
    // As many frames, so that both design their bells on the same ones.
    run(&mut rested, &vec![0.0; tone.len() + tail]);
    let worst = run(&mut moved, &tone[..64])
        .iter()
        .zip(run(&mut rested, &tone[..64]))
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    let bound = floor.to_amplitude().get();
    assert!(worst <= bound, "{worst:e} over {bound:e}");
}

/// A band whose range drops from 40 dB to 1 dB keeps the states the loud boost built, which ring
/// past the figure of the mild band.
#[test]
fn a_band_made_milder_counts_what_it_was_ringing() {
    let floor = Db::new(-60.0);
    let strong = DynamicEqControls {
        centre: Hz::new(100.0),
        q: Q::new(30.0).unwrap(),
        range: Db::new(40.0),
        times: Ballistics::new(Seconds::new(0.001), Seconds::new(0.001)).unwrap(),
        ..controls(DynamicMode::Upward, -20.0, 100.0)
    };
    let mild = DynamicEqControls {
        range: Db::new(1.0),
        ..strong
    };
    let level = 0.001;
    let tone: Vec<f64> = sine(96_000, Hz::new(100.0), RATE)
        .iter()
        .map(|x| level * x)
        .collect();
    let mut e = eq::<f64>(&strong);
    run(&mut e, &tone);
    let asked = e.tail_at(&mild, floor);
    e.retarget(&mild).unwrap();
    let tail = loop {
        match e.tail(floor) {
            Tail::Unknown => drop(run(&mut e, &[0.0; 64])),
            tail => break tail,
        }
    };
    // What `tail_at` said before the change counts the states too.
    assert!(
        asked.samples().expect("a finite tail") >= tail.samples().expect("a finite tail"),
        "{asked:?} against {tail:?}"
    );
    run(
        &mut e,
        &vec![0.0; tail.samples().expect("a finite tail").get()],
    );
    let past = run(&mut e, &vec![0.0; 24_000])
        .iter()
        .fold(0.0, |most: f64, y| most.max(y.abs()));
    let bound = level * floor.to_amplitude().get();
    assert!(past <= bound, "{past:e} over {bound:e}");
}
