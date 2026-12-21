use tutti_buffers::{Planes, PlanesMut};
use tutti_dsp_fixtures::sine;
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_dsp_section::Section;
use tutti_units::Hz;

use super::*;
use crate::k_weighting::KWeighting;
use crate::testing::{CUTS, amp, exact_floor, render, silence_frames};
use crate::weights::ChannelWeight;

const RATE: SampleRate = SampleRate::HZ_48000;
const MONO: [ChannelWeight; 1] = [ChannelWeight::Unity];

/// A 997 Hz sine of `loudness` LKFS in one channel: its level is `loudness + 3.01` dBFS (Annex 1).
fn tone(seconds: f64, loudness: f64) -> Vec<f64> {
    let wave = sine((seconds * 48_000.0) as usize, Hz::new(997.0), RATE);
    wave.iter().map(|&x| amp(loudness + 3.01) * x).collect()
}

fn controls(target: f64, attack: f64, release: f64) -> LevellerControls {
    LevellerControls {
        target: Db::new(target),
        times: Ballistics::new(Seconds::new(attack), Seconds::new(release)).unwrap(),
        ..LevellerControls::default()
    }
}

fn leveller<F: Float>(controls: &LevellerControls) -> Leveller<F> {
    let mut l = Leveller::new(RATE, &ChannelWeights::new(MONO).unwrap()).unwrap();
    l.retarget(controls).unwrap();
    l
}

fn run(l: &mut Leveller<f64>, input: &[f64]) -> Vec<f64> {
    render(ChannelCount::MONO, input, usize::MAX, |_, b| {
        l.process(b).unwrap()
    })
}

/// A programme 7 dB under the target is lifted by 7 dB: the gain converges to `target - loudness`
/// (the loudness of the sine is `-3.01 + 20 log10 amplitude`, Annex 1), and a meter reading the
/// output finds the target.
#[test]
fn a_programme_is_moved_to_the_target() {
    let mut l = leveller::<f64>(&controls(-23.0, 0.2, 0.2));
    let out = run(&mut l, &tone(30.0, -30.0));
    assert!((l.gain().get() - 7.0).abs() < 0.02, "{:?}", l.gain());
    assert!((l.short_term().unwrap().get() + 30.0).abs() < 0.02);

    let weights = ChannelWeights::new(MONO).unwrap();
    let mut meter = LoudnessMeter::<f64>::new(RATE, &weights, Seconds::ZERO).unwrap();
    meter.process(&Planes::mono(&out)).unwrap();
    assert!((meter.short_term().unwrap().get() + 23.0).abs() < 0.05);
}

/// The boost and the cut are limits: a programme 22 dB under the target is lifted by 12 dB only, and
/// one 15 dB over it is cut by 12.
#[test]
fn the_boost_and_the_cut_are_limits() {
    let mut l = leveller::<f64>(&controls(-23.0, 0.1, 0.1));
    run(&mut l, &tone(20.0, -45.0));
    assert!((l.gain().get() - 12.0).abs() < 1e-3, "{:?}", l.gain());
    let mut l = leveller::<f64>(&controls(-23.0, 0.1, 0.1));
    run(&mut l, &tone(20.0, -8.0));
    assert!((l.gain().get() + 12.0).abs() < 1e-3, "{:?}", l.gain());
}

/// Under the gate the gain does not rise: a programme at -60 LKFS, under -50, is left alone, and
/// so is silence.
#[test]
fn the_gain_does_not_rise_under_the_gate() {
    let mut l = leveller::<f64>(&controls(-23.0, 0.1, 0.1));
    let out = run(&mut l, &tone(10.0, -60.0));
    assert_eq!(l.gain(), Db::UNITY);
    assert!(out.iter().zip(tone(10.0, -60.0)).all(|(&y, x)| y == x));
    run(&mut l, &vec![0.0; 48_000]);
    assert_eq!(l.gain(), Db::UNITY);
}

/// Until the first hop of 100 ms there is no reading and the gain is 0 dB: the first 4800 frames
/// come out as they went in, bit for bit.
#[test]
fn the_first_hop_passes_unchanged() {
    let mut l = leveller::<f64>(&controls(-23.0, 0.0, 0.0));
    let input = tone(1.0, -40.0);
    let out = run(&mut l, &input);
    assert_eq!(out[..4_800], input[..4_800]);
    assert!(
        out[4_800..]
            .iter()
            .zip(&input[4_800..])
            .any(|(y, x)| y != x)
    );
}

/// The gain follows its aim with the release while it rises and the attack while it falls: after one
/// time constant of frames it has covered `1 - 1/e` of the distance. The aim moves by 6 dB when the
/// target does, the programme being steady.
#[test]
fn the_gain_moves_with_the_attack_and_release_time_constants() {
    // A rise: release 0.1 s (4800 frames), attack 0.3 s.
    let mut l = leveller::<f64>(&controls(-23.0, 0.3, 0.1));
    let input = tone(60.0, -30.0);
    let first = &input[..30 * 48_000];
    let rest = &input[30 * 48_000..];
    run(&mut l, first);
    let from = l.gain().get();
    l.retarget(&controls(-19.0, 0.3, 0.1)).unwrap();
    let mut gains = Vec::new();
    let mut block = [0.0f64; 1];
    for x in rest[..20_000].chunks(1) {
        let mut b = Block::new(Planes::mono(x), PlanesMut::mono(&mut block)).unwrap();
        l.process(&mut b).unwrap();
        gains.push(l.gain().get());
    }
    // The programme is at -30 LKFS, so the aim is `target + 30`: 11 dB, 4 dB over where the gain was.
    let covered = (11.0 - from) * (1.0 - (-1.0f64).exp());
    // Frame 4799 is 4800 steps in; the hop boundaries leave the aim as it was (a steady loudness).
    assert!(
        (gains[4_799] - from - covered).abs() < 6e-3,
        "{} against {covered}",
        gains[4_799] - from
    );

    // A fall: the target drops to -29, an aim of 1 dB, with the 0.3 s attack (14 400 frames).
    let from = l.gain().get();
    l.retarget(&controls(-29.0, 0.3, 0.1)).unwrap();
    let mut last = 0.0;
    for x in rest[20_000..20_000 + 14_400].chunks(1) {
        let mut b = Block::new(Planes::mono(x), PlanesMut::mono(&mut block)).unwrap();
        l.process(&mut b).unwrap();
        last = l.gain().get();
    }
    let covered = (from - 1.0) * (1.0 - (-1.0f64).exp());
    assert!(
        (from - last - covered).abs() < 6e-3,
        "{} against {covered}",
        from - last
    );
}

/// Any cut of the stream renders the same bits: the gain is aimed at the hops, not at the blocks.
#[test]
fn the_output_does_not_depend_on_how_the_stream_is_cut() {
    let input: Vec<f32> = tone(3.0, -35.0).iter().map(|&x| x as f32).collect();
    let make = || leveller::<f32>(&controls(-23.0, 0.05, 0.05));
    let whole = {
        let mut l = make();
        render(ChannelCount::MONO, &input, usize::MAX, |_, b| {
            l.process(b).unwrap()
        })
    };
    assert!(whole != input);
    for cut in CUTS.into_iter().chain([4_800, 4_799, 4_801]) {
        let mut l = make();
        let got = render(ChannelCount::MONO, &input, cut, |_, b| {
            l.process(b).unwrap()
        });
        assert_eq!(got, whole, "cut {cut}");
    }
}

/// A NaN counts for nothing and comes out as NaN; the gain after it is the finite signal's.
#[test]
fn a_non_finite_sample_does_not_latch() {
    let mut l = leveller::<f32>(&controls(-23.0, 0.1, 0.1));
    let mut input: Vec<f32> = tone(12.0, -30.0).iter().map(|&x| x as f32).collect();
    input[1_000] = f32::NAN;
    let out = render(ChannelCount::MONO, &input, usize::MAX, |_, b| {
        l.process(b).unwrap()
    });
    assert!(out[1_000].is_nan());
    assert!(out[1_001..].iter().all(|y| y.is_finite()));
    assert!((l.gain().get() - 7.0).abs() < 0.05, "{:?}", l.gain());
}

/// Another width and controls that cannot run are refused; a reset starts over.
#[test]
fn what_cannot_run_is_refused_and_reset_starts_over() {
    let mut l = leveller::<f32>(&controls(-23.0, 0.1, 0.1));
    let stereo = [0.0f32; 8];
    let mut out = [7.0f32; 8];
    let mut block = Block::new(
        Planes::new(&stereo, ChannelCount::STEREO).unwrap(),
        PlanesMut::new(&mut out, ChannelCount::STEREO).unwrap(),
    )
    .unwrap();
    assert!(matches!(
        l.process(&mut block),
        Err(BlockMismatch::Input { .. })
    ));
    assert_eq!(out, [7.0; 8]);
    let before = l.settings;
    for bad in [
        LevellerControls {
            target: Db::new(f64::NAN),
            ..LevellerControls::default()
        },
        LevellerControls {
            gate: Db::new(f64::INFINITY),
            ..LevellerControls::default()
        },
        LevellerControls {
            max_boost: Db::new(61.0),
            ..LevellerControls::default()
        },
        LevellerControls {
            max_cut: Db::new(-1.0),
            ..LevellerControls::default()
        },
    ] {
        assert!(l.retarget(&bad).is_err(), "{bad:?}");
        assert_eq!(l.settings, before);
    }
    let input: Vec<f32> = tone(3.0, -35.0).iter().map(|&x| x as f32).collect();
    render(ChannelCount::MONO, &input, usize::MAX, |_, b| {
        l.process(b).unwrap()
    });
    assert!(l.short_term().is_some() && l.gain() != Db::UNITY);
    l.reset();
    assert_eq!((l.short_term(), l.gain()), (None, Db::UNITY));
    assert_eq!(l.latency(), Latency::ZERO);
}

/// `retarget_clamped` takes controls `retarget` accepts exactly as it does, and a control `retarget`
/// refuses at the nearest edge of its range, with nothing refused.
#[test]
fn retarget_clamped_is_retarget_inside_the_ranges_and_the_nearest_edge_outside() {
    let settings = |apply: &dyn Fn(&mut Leveller<f64>)| {
        let mut l = Leveller::<f64>::new(RATE, &ChannelWeights::new(MONO).unwrap()).unwrap();
        apply(&mut l);
        (l.settings, l.aim)
    };
    let with = |target: f64, gate: f64, boost: f64, cut: f64| LevellerControls {
        target: Db::new(target),
        gate: Db::new(gate),
        max_boost: Db::new(boost),
        max_cut: Db::new(cut),
        ..controls(-23.0, 0.3, 1.5)
    };
    for inside in [
        with(-23.0, -50.0, 12.0, 12.0),
        with(-400.0, 400.0, 0.0, 60.0),
        with(400.0, -400.0, 60.0, 0.0),
    ] {
        assert_eq!(
            settings(&|l| l.retarget(&inside).unwrap()),
            settings(&|l| l.retarget_clamped(&inside)),
        );
    }
    let nan = f64::NAN;
    for (asked, edge) in [
        (
            with(401.0, -50.0, 12.0, 12.0),
            with(400.0, -50.0, 12.0, 12.0),
        ),
        (
            with(f64::NEG_INFINITY, -50.0, 12.0, 12.0),
            with(-400.0, -50.0, 12.0, 12.0),
        ),
        (with(-23.0, 1e9, 12.0, 12.0), with(-23.0, 400.0, 12.0, 12.0)),
        (
            with(-23.0, -50.0, 61.0, 12.0),
            with(-23.0, -50.0, 60.0, 12.0),
        ),
        (
            with(-23.0, -50.0, 12.0, -1.0),
            with(-23.0, -50.0, 12.0, 0.0),
        ),
        (with(nan, nan, nan, nan), with(0.0, 0.0, 0.0, 0.0)),
        (
            with(-23.0, -50.0, f64::INFINITY, 12.0),
            with(-23.0, -50.0, 60.0, 12.0),
        ),
    ] {
        let mut probe = Leveller::<f64>::new(RATE, &ChannelWeights::new(MONO).unwrap()).unwrap();
        assert!(probe.retarget(&asked).is_err(), "{asked:?}");
        assert_eq!(
            settings(&|l| l.retarget_clamped(&asked)),
            settings(&|l| l.retarget(&edge).unwrap()),
            "{asked:?}"
        );
    }
}

/// The gain in dB before the first frame of silence that follows the programme `lead`, then after
/// each of `frames` frames of it.
fn gain_after_silence(l: &mut Leveller<f64>, lead: &[f64], frames: usize) -> Vec<f64> {
    run(l, lead);
    silence_gains(l, frames)
}

/// The gain before the first of `frames` frames of silence and after each of them.
fn silence_gains(l: &mut Leveller<f64>, frames: usize) -> Vec<f64> {
    let silence = [0.0];
    let mut gain = vec![l.gain().get()];
    for _ in 0..frames {
        run(l, &silence);
        gain.push(l.gain().get());
    }
    gain
}

/// The frames from the first silent one until the gain is within `floor` of the distance it was from
/// `rest` when the silence began and stays there: the steps the gain takes, as the gate's test counts
/// them.
fn frames_to_rest(gain: &[f64], rest: f64, floor: Db) -> usize {
    let bound = floor.to_amplitude().get() * (gain[0] - rest).abs();
    gain.iter()
        .rposition(|g| (g - rest).abs() > bound)
        .map_or(0, |n| n + 1)
}

fn tail_frames(l: &Leveller<f64>, floor: Db) -> usize {
    l.tail(floor).samples().expect("a finite tail").get()
}

/// A gain that rises toward a louder aim stops when the window empties, inside the tail; one that is
/// over its aim falls with the attack time from where it was, and the tail is no more than 3 frames longer
/// than the measured count.
#[test]
fn the_tail_covers_the_gain_after_silence_and_is_close_to_it_for_a_fall() {
    for floor in [Db::new(-60.0), Db::new(-120.0)] {
        // A -10 LKFS programme is cut to the target, then the window empties and the gain rises.
        let rising = LevellerControls {
            max_cut: Db::new(30.0),
            ..controls(-23.0, 0.3, 0.5)
        };
        let mut l = leveller::<f64>(&rising);
        let tail = tail_frames(&l, floor);
        let gain = gain_after_silence(&mut l, &tone(6.0, -10.0), tail + 48_000);
        let rest = *gain.last().expect("gains");
        let measured = frames_to_rest(&gain, rest, floor);
        assert!(measured <= tail, "rise {floor:?}: {measured} > {tail}");
        assert!(measured > 140_000, "the rise runs while the window drains");

        // A -40 LKFS programme is lifted by 17 dB; a cap of 5 dB on the boost then pulls the gain
        // down by 12 dB at the attack time, with the window still full.
        let lifted = LevellerControls {
            max_boost: Db::new(20.0),
            ..controls(-23.0, 0.5, 0.3)
        };
        let mut l = leveller::<f64>(&lifted);
        run(&mut l, &tone(6.0, -40.0));
        assert!((l.gain().get() - 17.0).abs() < 0.05, "{:?}", l.gain());
        l.retarget(&LevellerControls {
            max_boost: Db::new(5.0),
            ..lifted
        })
        .unwrap();
        let tail = tail_frames(&l, floor);
        let gain = silence_gains(&mut l, tail + 48_000);
        let measured = frames_to_rest(&gain, 5.0, floor);
        assert!(measured <= tail, "fall {floor:?}: {measured} > {tail}");
        assert!(tail <= measured + 3, "fall {floor:?}: {tail} vs {measured}");
    }
}

/// The window is the floor of the tail (31 hops of 100 ms at 48 kHz with instant times), and a longer
/// attack time gives a longer tail once its pole is the longer; the release time is the rising pole's
/// and does not count.
#[test]
fn the_tail_is_the_window_or_the_attack_pole_whichever_is_longer() {
    let tail = |attack: f64, release: f64| {
        let l = leveller::<f64>(&controls(-23.0, attack, release));
        l.tail(TAIL_FLOOR).samples().unwrap().get()
    };
    assert_eq!(tail(0.0, 0.0), 31 * 4_800);
    assert_eq!(tail(0.05, 0.0), 31 * 4_800);
    let slow = tail(2.0, 0.0);
    assert!(slow > 31 * 4_800);
    assert!(tail(4.0, 0.0) > slow);
    assert_eq!(tail(2.0, 10.0), slow);
}

// The rest: where the gain comes to while the input is silent.

/// The output on a tone at -30 LKFS once the sound is back.
fn sound_back(l: &mut Leveller<f64>) -> Vec<f64> {
    run(l, &tone(1.0, -30.0))
}

/// The frames of silence, in steps of 4800, until `l` is at rest, or `None` past `limit`.
fn frames_until_rest(l: &mut Leveller<f64>, limit: usize) -> Option<usize> {
    (0..=limit / 4_800).find_map(|n| {
        if l.is_at_rest() {
            return Some(n * 4_800);
        }
        run(l, &vec![0.0; 4_800]);
        None
    })
}

/// The cases: a cut that recovers while the window empties, a cut the gate keeps, a boost, a boost the
/// controls now cap, a programme that stops mid-cycle and times of 0.
fn rest_cases() -> Vec<(&'static str, LevellerControls, LevellerControls, Vec<f64>)> {
    let cut_30 = LevellerControls {
        max_cut: Db::new(30.0),
        ..controls(-23.0, 0.3, 0.5)
    };
    let gated = LevellerControls {
        gate: Db::new(-20.0),
        ..cut_30
    };
    let boost = controls(-23.0, 0.3, 0.5);
    let capped = LevellerControls {
        max_boost: Db::new(3.0),
        ..boost
    };
    let instant = LevellerControls {
        max_cut: Db::new(30.0),
        ..controls(-23.0, 0.0, 0.0)
    };
    vec![
        ("recovering cut", cut_30, cut_30, tone(6.0, -10.0)),
        ("gated cut", gated, gated, tone(6.0, -10.0)),
        ("boost", boost, boost, tone(6.0, -40.0)),
        ("capped boost", boost, capped, tone(6.0, -40.0)),
        ("stopped mid-cycle", cut_30, cut_30, tone(5.013, -10.0)),
        ("instant", instant, instant, tone(5.0, -10.0)),
    ]
}

/// A leveller that has run silence until `is_at_rest`, and is then skipped with `advance`, gives the
/// bits of one that ran the silence on, once the sound is back, under the flush-to-zero the nodes
/// run in. The silence does not end on a hop.
#[test]
fn a_leveller_at_rest_skipped_gives_the_bits_of_the_run_of_silence() {
    for (name, first, then, lead) in rest_cases() {
        flush_denormals::with_no_denormals(|| {
            let mut ran = leveller::<f64>(&first);
            run(&mut ran, &lead);
            ran.retarget(&then).unwrap();
            assert!(!ran.is_at_rest(), "{name}");
            let cap = 31 * 4_800 + silence_frames(ran.tail(exact_floor::<f64>())) + 4_800;
            let rest = frames_until_rest(&mut ran, cap);
            assert!(rest.is_some(), "{name}: not at rest in {cap}");
            let mut skipped = ran.clone();
            run(&mut ran, &vec![0.0; 5_003 * 3 + 37]);
            skipped.advance(Samples::new(5_003 * 3 + 37));
            assert!(ran.is_at_rest() && skipped.is_at_rest(), "{name}");
            let (a, b) = (sound_back(&mut ran), sound_back(&mut skipped));
            assert!(
                a == b,
                "{name}: {} against {}",
                ran.gain().get(),
                skipped.gain().get()
            );
        });
    }
}

/// When `is_at_rest` is true one more frame of silence changes no bit of the leveller's state but the
/// hop's position and the counts of hops, which `advance` moves and nothing reads (the head of
/// the ring, a slot no reading shows, apart): the gain, the aim, the loudness and the window agree after it.
#[test]
fn a_silent_frame_changes_nothing_of_a_leveller_at_rest() {
    flush_denormals::with_no_denormals(|| {
        for (name, first, then, lead) in rest_cases() {
            let mut l = leveller::<f64>(&first);
            run(&mut l, &lead);
            l.retarget(&then).unwrap();
            let cap = 31 * 4_800 + silence_frames(l.tail(exact_floor::<f64>())) + 4_800;
            assert!(frames_until_rest(&mut l, cap).is_some(), "{name}");
            while l.meter.window().frames_to_hop() == 1 {
                run(&mut l, &[0.0]);
            }
            let view = |l: &Leveller<f64>| {
                std::format!("{:?} {:?} {:?} {:?}", l.gain, l.aim, l.loudness, l.applied)
            };
            let before = view(&l);
            let sums = l.meter.window().power_over(30);
            run(&mut l, &[0.0]);
            assert_eq!(view(&l), before, "{name}");
            assert_eq!(l.meter.window().power_over(30), sums, "{name}");
            assert!(l.is_at_rest(), "{name}");
        }
    });
}

/// A leveller that still has a programme in its window, or whose gain is still falling to its aim, is
/// not at rest; a fresh one that has seen only silence and has no programme is not either, until its
/// window has filled with the silence.
#[test]
fn a_programme_in_the_window_or_a_gain_in_motion_is_not_at_rest() {
    let mut l = leveller::<f64>(&controls(-23.0, 0.3, 0.5));
    assert!(!l.is_at_rest(), "the window is not full of silence yet");
    flush_denormals::with_no_denormals(|| {
        run(&mut l, &vec![0.0; 31 * 4_800]);
        assert!(l.is_at_rest());
        run(&mut l, &tone(0.5, -30.0));
        assert!(!l.is_at_rest());
    });
}

fn run_in<F: Float>(l: &mut Leveller<F>, input: &[f64]) -> Vec<F> {
    let input: Vec<F> = input.iter().map(|&x| F::from_design(x)).collect();
    render(ChannelCount::MONO, &input, usize::MAX, |_, b| {
        l.process(b).unwrap()
    })
}

/// The frames of silence, in steps of 16, until `l` is at rest, or `None` past `limit`.
fn silence_until_rest<F: Float>(l: &mut Leveller<F>, limit: usize) -> Option<usize> {
    (0..=limit / 16).find_map(|n| {
        if l.is_at_rest() {
            return Some(n * 16);
        }
        run_in(l, &[0.0; 16]);
        None
    })
}

/// A leveller that has cut a loud programme comes to rest on silence in `f32` as in `f64`, in the
/// frames of the weighting's ring to the level (a section's state under it is 0) and the 32 hops after
/// the hop that ring ends in, which leave the window: the weighting's ring ends at exactly 0, so
/// the window's power sums are 0 once the ring's hops have left it. Not before the 31 hops of the
/// window. A skip of the silence that follows gives the bits of the run of it.
#[test]
fn a_cut_leveller_comes_to_rest_within_the_weighting_ring_and_the_window_in_both_floats() {
    fn check<F: Float>() -> usize {
        flush_denormals::with_no_denormals(|| {
            let cut = LevellerControls {
                max_cut: Db::new(30.0),
                ..controls(-23.0, 0.3, 0.5)
            };
            let hop = 4_800;
            let mut ran = leveller::<F>(&cut);
            run_in(&mut ran, &tone(6.0, -10.0));
            assert!(!ran.is_at_rest());
            let level = Db::new(20.0 * f64::log10(tutti_dsp_section::negligible::<F>().into()));
            let ring = KWeighting::new(RATE)
                .unwrap()
                .sections::<F>()
                .tail(level)
                .samples()
                .unwrap()
                .get();
            let bound = ring.div_ceil(hop) * hop + 32 * hop;
            let rest = silence_until_rest(&mut ran, bound).unwrap_or_else(|| {
                panic!("{}: not at rest in {bound}", core::any::type_name::<F>())
            });
            assert!(
                rest >= 31 * hop,
                "the window holds the programme until then"
            );
            let mut skipped = ran.clone();
            run_in(&mut ran, &vec![0.0; 5_003 * 3 + 37]);
            skipped.advance(Samples::new(5_003 * 3 + 37));
            assert!(ran.is_at_rest() && skipped.is_at_rest());
            let back = tone(1.0, -30.0);
            assert!(run_in(&mut ran, &back) == run_in(&mut skipped, &back));
            rest
        })
    }
    check::<f32>();
    check::<f64>();
}
