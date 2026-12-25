use tutti_buffers::{Planes, PlanesMut};
use tutti_dsp_fixtures::{assert_tail_covers, noise, sine, tail_stimuli};
use tutti_dsp_interpolation::Ramp;
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_dsp_section::SvfState;

use super::*;
use crate::testing::{CUTS, Rested, assert_resumes_as_rested, linear, octaves, render};

const RATE: SampleRate = SampleRate::HZ_48000;

fn times(attack: f64, release: f64) -> Ballistics {
    Ballistics::new(Seconds::new(attack), Seconds::new(release)).unwrap()
}

fn controls(depth: f64, attack: f64, release: f64) -> EnvelopeFilterControls {
    EnvelopeFilterControls {
        base: Hz::new(500.0),
        depth: Semitones::new(depth),
        q: Q::new(2.0).unwrap(),
        times: times(attack, release),
    }
}

fn wah<F: Float>(response: FilterResponse, c: &EnvelopeFilterControls) -> EnvelopeFilter<F> {
    let mut w = EnvelopeFilter::new(ChannelCount::MONO, RATE, response, Samples::new(16)).unwrap();
    w.retarget(c).unwrap();
    w.jump_to_target();
    w
}

/// A call whose offsets are all zero.
fn run<F: Float>(w: &mut EnvelopeFilter<F>, b: &mut Block<'_, F>) {
    try_run(w, b).unwrap();
}

/// As [`run`], with the refusal.
fn try_run<F: Float>(w: &mut EnvelopeFilter<F>, b: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
    let zeros = vec![F::ZERO; b.frames().get()];
    let still = linear(&zeros);
    let signals = EnvelopeFilterSignals {
        base: still,
        depth: still,
        q: still,
        attack: still,
        release: still,
    };
    w.process(signals, b)
}

fn rms(x: &[f64]) -> f64 {
    (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64).sqrt()
}

/// A tone of amplitude `a` at 1500 Hz, whose samples include its peaks exactly (a quarter cycle is
/// 8 frames), so a peak-holding level reads `a`.
fn tone(a: f64, frames: usize) -> Vec<f64> {
    (0..frames)
        .map(|n| a * (core::f64::consts::TAU * n as f64 / 32.0).sin())
        .collect()
}

/// The gain of the steady filter on the tone, against the response of the section designed at the
/// cutoff the controls give for that level: `base * 2^(depth * level / 12)`.
#[test]
fn a_steady_level_sets_the_cutoff_the_controls_give_it() {
    let hold = f64::MAX;
    for response in [
        FilterResponse::LowPass,
        FilterResponse::BandPass,
        FilterResponse::HighPass,
    ] {
        for (depth, a) in [(12.0, 1.0), (12.0, 0.5), (-12.0, 0.75), (24.0, 0.25)] {
            let c = controls(depth, 0.0, hold);
            let mut w = wah::<f64>(response, &c);
            let input = tone(a, 4_800);
            let out = render(ChannelCount::MONO, &input, usize::MAX, |_, b| {
                run(&mut w, b)
            });
            let got = rms(&out[3_200..]) / rms(&input[3_200..]);

            let cutoff = Hz::new(500.0 * 2f64.powf(depth * a / 12.0));
            let svf = response
                .design::<f64>(cutoff, Q::new(2.0).unwrap(), RATE)
                .unwrap();
            let z = svf.response(Hz::new(1_500.0), RATE);
            let want = z.re.hypot(z.im);
            assert!(
                (got - want).abs() < 2e-3 * want.max(1.0),
                "{response:?} depth {depth} level {a}: {got} against {want}"
            );
        }
    }
}

/// A quiet input leaves the cutoff at the base: a tone a millionth of full scale reads the section's
/// response at the base cutoff, and a depth of 0 does not move it whatever the level.
#[test]
fn a_quiet_input_or_no_depth_leaves_the_cutoff_at_the_base() {
    let base = FilterResponse::LowPass
        .design::<f64>(Hz::new(500.0), Q::new(2.0).unwrap(), RATE)
        .unwrap()
        .response(Hz::new(1_500.0), RATE);
    let want = base.re.hypot(base.im);
    for (depth, a) in [(24.0, 1e-6), (0.0, 1.0)] {
        let mut w = wah::<f64>(FilterResponse::LowPass, &controls(depth, 0.0, f64::MAX));
        let input = tone(a, 4_800);
        let out = render(ChannelCount::MONO, &input, usize::MAX, |_, b| {
            run(&mut w, b)
        });
        let got = rms(&out[3_200..]) / rms(&input[3_200..]);
        assert!(
            (got - want).abs() < 1e-4,
            "depth {depth} level {a}: {got} against {want}"
        );
    }
}

/// The level is an attack and a release time constant: a full-scale input for one attack constant
/// reads `1 - 1/e`, and silence for one release constant after reads `1/e` of that.
#[test]
fn the_level_rises_and_falls_with_the_time_constants() {
    let mut w = wah::<f64>(FilterResponse::LowPass, &controls(12.0, 0.010, 0.020));
    let input = vec![1.0f64; 480];
    render(ChannelCount::MONO, &input, usize::MAX, |_, b| {
        run(&mut w, b)
    });
    let rise = 1.0 - (-1.0f64).exp();
    assert!((w.level.get() - rise).abs() < 1e-9, "{}", w.level.get());
    render(
        ChannelCount::MONO,
        &vec![0.0f64; 960],
        usize::MAX,
        |_, b| run(&mut w, b),
    );
    assert!(
        (w.level.get() - rise * (-1.0f64).exp()).abs() < 1e-9,
        "{}",
        w.level.get()
    );
}

/// A level over full scale is full scale: the cutoff stops at `base * 2^(depth / 12)`.
#[test]
fn a_level_over_full_scale_is_clamped_to_it() {
    let c = controls(12.0, 0.0, f64::MAX);
    let loud = tone(8.0, 4_800);
    let mut w = wah::<f64>(FilterResponse::LowPass, &c);
    let out = render(ChannelCount::MONO, &loud, usize::MAX, |_, b| run(&mut w, b));
    assert_eq!(w.level.get(), 1.0);
    let svf = FilterResponse::LowPass
        .design::<f64>(Hz::new(1_000.0), Q::new(2.0).unwrap(), RATE)
        .unwrap();
    let z = svf.response(Hz::new(1_500.0), RATE);
    assert!((rms(&out[3_200..]) / rms(&loud[3_200..]) - z.re.hypot(z.im)).abs() < 2e-3);
}

/// Any cut of the stream into blocks renders the same bits, with the cutoff moving.
#[test]
fn the_output_does_not_depend_on_how_the_stream_is_cut() {
    let input: Vec<f32> = noise(2 * 1_500, 3)
        .iter()
        .map(|&x| 0.7 * x as f32)
        .collect();
    let whole = {
        let mut w = EnvelopeFilter::<f32>::new(
            ChannelCount::STEREO,
            RATE,
            FilterResponse::BandPass,
            Samples::new(16),
        )
        .unwrap();
        w.retarget(&controls(18.0, 0.002, 0.03)).unwrap();
        render(ChannelCount::STEREO, &input, usize::MAX, |_, b| {
            run(&mut w, b)
        })
    };
    assert!(whole != input);
    for cut in CUTS {
        let mut w = EnvelopeFilter::<f32>::new(
            ChannelCount::STEREO,
            RATE,
            FilterResponse::BandPass,
            Samples::new(16),
        )
        .unwrap();
        w.retarget(&controls(18.0, 0.002, 0.03)).unwrap();
        let got = render(ChannelCount::STEREO, &input, cut, |_, b| run(&mut w, b));
        assert_eq!(got, whole, "cut {cut}");
    }
}

/// The filter rings for the tail it reports, at either end of the sweep, for an impulse, a noise burst
/// and a step, at three floors.
#[test]
fn the_tail_covers_the_ring_out() {
    for floor in [TAIL_FLOOR, Db::new(-60.0), Db::new(-120.0)] {
        for (name, input) in tail_stimuli(400) {
            let mut w = wah::<f32>(FilterResponse::LowPass, &controls(-12.0, 0.0, 0.05));
            let Tail::Finite(tail) = w.tail(floor) else {
                panic!("a finite tail");
            };
            let mut padded = input.clone();
            padded.resize(input.len() + tail.get() + 4_000, 0.0);
            let out = render(ChannelCount::MONO, &padded, usize::MAX, |_, b| {
                run(&mut w, b)
            });
            assert_tail_covers(name, &input, tail.get(), floor, &[&out]);
        }
    }
}

/// A NaN or an infinity resets the channel after the block and the level reads it as quiet or full
/// scale: the output after it is finite.
#[test]
fn a_non_finite_sample_does_not_latch() {
    let mut w = wah::<f32>(FilterResponse::LowPass, &controls(12.0, 0.001, 0.01));
    let mut input: Vec<f32> = tone(0.5, 30_000).iter().map(|&x| x as f32).collect();
    input[100] = f32::NAN;
    input[200] = f32::INFINITY;
    let mut out = render(ChannelCount::MONO, &input, 1_000, |_, b| run(&mut w, b));
    let tail = out.split_off(10_000);
    assert!(tail.iter().all(|y| y.is_finite()));
    assert!(w.level.get().is_finite());

    // The block after a block that contained one reads as a fresh filter does, bit for bit.
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let run = |w: &mut EnvelopeFilter<f32>, input: &[f32]| {
            render(ChannelCount::MONO, input, usize::MAX, |_, b| run(w, b))
        };
        let c = controls(12.0, 0.001, 0.01);
        let mut hit = wah::<f32>(FilterResponse::LowPass, &c);
        let mut zeros = vec![0.0f32; 64];
        zeros[5] = bad;
        run(&mut hit, &zeros);
        let next: Vec<f32> = noise(64, 9).iter().map(|&x| 0.5 * x as f32).collect();
        let after = run(&mut hit, &next);
        let mut fresh = wah::<f32>(FilterResponse::LowPass, &c);
        assert_eq!(after, run(&mut fresh, &next), "{bad}");
        assert!(after.iter().any(|&y| y != 0.0));
    }
}

/// Controls and intervals that cannot run are refused by name and change nothing; another width is
/// refused.
#[test]
fn what_cannot_run_is_refused() {
    assert!(
        EnvelopeFilter::<f32>::new(
            ChannelCount::MONO,
            RATE,
            FilterResponse::LowPass,
            Samples::new(0)
        )
        .is_err()
    );
    assert!(
        EnvelopeFilter::<f32>::new(
            ChannelCount::MONO,
            RATE,
            FilterResponse::LowPass,
            Samples::new(65)
        )
        .is_err()
    );
    let mut w = wah::<f32>(FilterResponse::LowPass, &controls(12.0, 0.0, 0.1));
    let before = w.controls;
    for bad in [
        EnvelopeFilterControls {
            base: Hz::new(24_000.0),
            ..controls(0.0, 0.0, 0.0)
        },
        EnvelopeFilterControls {
            base: Hz::new(0.0),
            ..controls(0.0, 0.0, 0.0)
        },
        controls(121.0, 0.0, 0.0),
        controls(f64::NAN, 0.0, 0.0),
    ] {
        assert!(w.retarget(&bad).is_err(), "{bad:?}");
        assert_eq!(w.controls, before);
    }
    let stereo = [0.0f32; 8];
    let mut out = [7.0f32; 8];
    let mut block = Block::new(
        Planes::new(&stereo, ChannelCount::STEREO).unwrap(),
        PlanesMut::new(&mut out, ChannelCount::STEREO).unwrap(),
    )
    .unwrap();
    assert!(matches!(
        try_run(&mut w, &mut block),
        Err(BlockMismatch::Input { .. })
    ));
    assert_eq!(w.latency(), Latency::ZERO);
}

/// `tail_at(c)` is the `tail()` of a filter that took `c`, for every response, in both floats; a lower
/// base is a longer tail (with a release short enough that the ring-out is the longer part); controls `retarget` refuses have the tail `Unknown`.
#[test]
fn tail_at_is_the_tail_after_the_controls_are_taken() {
    let mut previous = 0;
    for base in [1_000.0, 250.0, 60.0, 20.0] {
        let c = EnvelopeFilterControls {
            base: Hz::new(base),
            ..controls(12.0, 0.01, 0.001)
        };
        for response in [
            FilterResponse::LowPass,
            FilterResponse::BandPass,
            FilterResponse::HighPass,
        ] {
            let before = wah::<f32>(response, &controls(12.0, 0.01, 0.001));
            let asked = before.tail_at(&c, TAIL_FLOOR);
            assert_eq!(
                wah::<f32>(response, &c).tail(TAIL_FLOOR),
                asked,
                "{response:?} {base}"
            );
            assert_eq!(
                wah::<f64>(response, &c).tail(TAIL_FLOOR),
                wah::<f64>(response, &controls(0.0, 0.0, 0.0)).tail_at(&c, TAIL_FLOOR),
                "{response:?} {base}"
            );
        }
        let Tail::Finite(frames) = wah::<f32>(FilterResponse::LowPass, &c).tail(TAIL_FLOOR) else {
            panic!("a finite tail");
        };
        assert!(frames.get() > previous, "{base} Hz");
        previous = frames.get();
    }
    let probe = wah::<f32>(FilterResponse::LowPass, &controls(12.0, 0.01, 0.001));
    for bad in [
        EnvelopeFilterControls {
            depth: Semitones::new(121.0),
            ..controls(12.0, 0.01, 0.001)
        },
        EnvelopeFilterControls {
            base: Hz::new(30_000.0),
            ..controls(12.0, 0.01, 0.001)
        },
    ] {
        assert_eq!(probe.tail_at(&bad, TAIL_FLOOR), Tail::Unknown, "{bad:?}");
    }
}

/// After a loud steady tone stops, the level that sets the cutoff falls with the release; the frames
/// until it is within `floor` of where it was are no more than the tail, and the tail is no more than
/// the two intervals the cutoff takes to follow and 3 frames over them.
#[test]
fn the_tail_covers_the_cutoff_coming_to_rest_and_is_close_to_it() {
    for floor in [Db::new(-60.0), Db::new(-120.0)] {
        // A high base keeps the filter's own ring short, so the release sets the tail.
        let c = EnvelopeFilterControls {
            base: Hz::new(8_000.0),
            ..controls(12.0, 0.0, 0.02)
        };
        let mut w = wah::<f64>(FilterResponse::LowPass, &c);
        let tail = w.tail(floor).samples().expect("a finite tail").get();
        let loud = vec![1.0; 20_000];
        render(ChannelCount::MONO, &loud, usize::MAX, |_, b| {
            run(&mut w, b);
        });
        assert!((w.level.get() - 1.0).abs() < 1e-9);
        let bound = floor.to_amplitude().get();
        let mut measured = None;
        for n in 1..=tail + 16 {
            render(ChannelCount::MONO, &[0.0], usize::MAX, |_, b| {
                run(&mut w, b);
            });
            if measured.is_none() && w.level.get() <= bound {
                measured = Some(n);
            }
        }
        let measured = measured.expect("the level falls within the floor in the frames rendered");
        assert!(measured <= tail, "{floor:?}: {measured} > {tail}");
        assert!(
            tail <= measured + 2 * 16 + 3,
            "{floor:?}: {tail} vs {measured}"
        );
    }
}

/// A longer release gives a longer tail once the cutoff's movement is the longer part.
#[test]
fn a_longer_release_gives_a_longer_tail() {
    let tail = |release: f64| {
        let c = EnvelopeFilterControls {
            base: Hz::new(8_000.0),
            ..controls(12.0, 0.0, release)
        };
        wah::<f32>(FilterResponse::LowPass, &c)
            .tail(TAIL_FLOOR)
            .samples()
            .unwrap()
            .get()
    };
    assert!(tail(0.04) > tail(0.02));
    assert!(tail(0.02) > tail(0.01));
}

/// `retarget_clamped` takes controls `retarget` accepts exactly as it does, and any others at the
/// nearest edge of their ranges, with nothing refused and a NaN at its stated value.
#[test]
fn retarget_clamped_is_retarget_inside_the_ranges_and_the_nearest_edge_outside() {
    let render_with = |apply: &dyn Fn(&mut EnvelopeFilter<f64>)| {
        let mut w = EnvelopeFilter::<f64>::new(
            ChannelCount::MONO,
            RATE,
            FilterResponse::BandPass,
            Samples::new(16),
        )
        .unwrap();
        apply(&mut w);
        w.jump_to_target();
        render(ChannelCount::MONO, &tone(0.7, 2_048), usize::MAX, |_, b| {
            run(&mut w, b)
        })
    };
    let edge = *Svf::<f64>::cutoff_range(RATE).end();
    let with = |base: f64, depth: f64, q: f64| EnvelopeFilterControls {
        base: Hz::new(base),
        depth: Semitones::new(depth),
        q: Q::new(q).unwrap(),
        times: times(0.002, 0.05),
    };
    for inside in [
        with(500.0, 12.0, 2.0),
        with(1.0, -120.0, 0.01),
        with(edge.get(), 120.0, 1_000.0),
    ] {
        assert_eq!(
            render_with(&|w| w.retarget(&inside).unwrap()),
            render_with(&|w| w.retarget_clamped(&inside)),
            "{inside:?}",
        );
    }
    let pairs = [
        (with(30_000.0, 0.0, 2.0), with(edge.get(), 0.0, 2.0)),
        (with(0.0, 0.0, 2.0), with(1.0, 0.0, 2.0)),
        (with(-5.0, 0.0, 2.0), with(1.0, 0.0, 2.0)),
        (with(500.0, 500.0, 2.0), with(500.0, 120.0, 2.0)),
        (with(500.0, -500.0, 2.0), with(500.0, -120.0, 2.0)),
        (with(500.0, f64::INFINITY, 2.0), with(500.0, 120.0, 2.0)),
        (with(500.0, f64::NAN, 2.0), with(500.0, 0.0, 2.0)),
        (with(f64::NAN, 12.0, 2.0), with(1.0, 12.0, 2.0)),
        (with(500.0, 12.0, 1e9), with(500.0, 12.0, 1_000.0)),
    ];
    for (asked, nearest) in pairs {
        let mut probe = wah::<f64>(FilterResponse::BandPass, &controls(0.0, 0.0, 0.0));
        let before = probe.controls;
        let refused = probe.retarget(&asked).is_err();
        // A `Q` past the range is not refused, only limited when clamped.
        assert!(refused || asked.q.get() > 1_000.0, "{asked:?}");
        if refused {
            assert_eq!(probe.controls, before);
        }
        assert_eq!(asked.clamped(RATE), nearest, "{asked:?}");
        assert!(probe.retarget(&asked.clamped(RATE)).is_ok());
        assert_eq!(
            render_with(&|w| w.retarget_clamped(&asked)),
            render_with(&|w| w.retarget(&nearest).unwrap()),
            "{asked:?}",
        );
    }
}

/// Runs `frames` frames of silence in steps of one interval until the filter states a tail, and
/// returns the frames it ran, or `None` past `limit`.
fn frames_to_a_tail<F: Float>(w: &mut EnvelopeFilter<F>, limit: usize) -> Option<usize> {
    let silence = [F::ZERO; 16];
    flush_denormals::with_no_denormals(|| {
        (0..=limit / 16).find_map(|n| {
            if w.tail(TAIL_FLOOR) != Tail::Unknown {
                return Some(n * 16);
            }
            render(ChannelCount::MONO, &silence, usize::MAX, |_, b| run(w, b));
            None
        })
    })
}

/// While the cutoff can still move on silence the tail is not known. It is given within 40 release
/// time constants, it is the figure of a filter that saw no sound, and the coefficients stay as
/// they are from then on. A depth of 0 moves no cutoff, so sound alone costs it nothing.
fn a_moving_cutoff_has_no_tail_in<F: Float>() {
    let release = 0.01;
    let c = controls(24.0, 0.0, release);
    let fresh = wah::<F>(FilterResponse::LowPass, &c);
    let mut w = fresh.clone();
    let loud = [F::ONE; 16];
    render(ChannelCount::MONO, &loud, usize::MAX, |_, b| run(&mut w, b));
    // The one design so far is of silence, and the level is up.
    assert_eq!(w.filter.target(), fresh.filter.target());
    assert_eq!(w.tail(TAIL_FLOOR), Tail::Unknown, "the level is up");
    let limit = (40.0 * release * 48_000.0) as usize;
    let frames = frames_to_a_tail(&mut w, limit).expect("a tail inside 40 release times");
    assert!(frames > 0);
    assert_eq!(w.tail(TAIL_FLOOR), fresh.tail(TAIL_FLOOR));
    let arrived = w.filter.target();
    for _ in 0..200 {
        render(ChannelCount::MONO, &[F::ZERO; 16], usize::MAX, |_, b| {
            run(&mut w, b)
        });
        assert_eq!(w.filter.target(), arrived);
        assert_eq!(w.tail(TAIL_FLOOR), fresh.tail(TAIL_FLOOR));
    }

    let still = controls(0.0, 0.0, release);
    let mut w = wah::<F>(FilterResponse::LowPass, &still);
    render(ChannelCount::MONO, &loud, usize::MAX, |_, b| run(&mut w, b));
    assert_eq!(
        w.tail(TAIL_FLOOR),
        wah::<F>(FilterResponse::LowPass, &still).tail(TAIL_FLOOR)
    );
}

#[test]
fn a_moving_cutoff_has_no_tail() {
    a_moving_cutoff_has_no_tail_in::<f32>();
    a_moving_cutoff_has_no_tail_in::<f64>();
}

/// New controls have no tail until they are designed and arrived; the arrived figure covers the
/// worst input. With a depth of 0 the filter is one system, so the worst input is exact.
#[test]
fn a_retargeted_filter_covers_the_worst_input_once_arrived() {
    let to = EnvelopeFilterControls {
        base: Hz::new(60.0),
        ..controls(0.0, 0.0, 0.0)
    };
    for response in [
        FilterResponse::LowPass,
        FilterResponse::BandPass,
        FilterResponse::HighPass,
    ] {
        for floor in [Db::new(-60.0), Db::new(-120.0)] {
            let mut w = wah::<f64>(response, &controls(0.0, 0.0, 0.0));
            w.retarget(&to).unwrap();
            assert_eq!(w.tail(floor), Tail::Unknown, "not designed yet");
            let run = |w: &mut EnvelopeFilter<f64>, x: &[f64]| {
                render(ChannelCount::MONO, x, usize::MAX, |_, b| run(w, b))
            };
            run(&mut w, &[0.0; 1]);
            assert_eq!(w.tail(floor), Tail::Unknown, "ramping");
            run(&mut w, &[0.0; 15]);
            let tail = w.tail(floor);
            assert_eq!(tail, w.tail_at(&to, floor));
            let tail = tail.samples().expect("a finite tail").get();
            let arrived = w;
            let strike = |x: &[f64]| vec![run(&mut arrived.clone(), x)];
            let h = strike(&tutti_dsp_fixtures::impulse::<f64>(2 * tail + 1));
            tutti_dsp_fixtures::assert_tail_covers_worst_input(
                &format!("{response:?} at {floor:?}"),
                &[&h[0]],
                tail,
                floor,
                tail,
                strike,
            );
        }
    }
}

/// One offset a frame for each control: the base in octaves, the depth and `Q` added, the times in
/// octaves.
#[derive(Clone)]
struct Drive<F> {
    base: Vec<F>,
    depth: Vec<F>,
    q: Vec<F>,
    attack: Vec<F>,
    release: Vec<F>,
}

impl<F: Float> Drive<F> {
    fn all(value: F, frames: usize) -> Self {
        let v = vec![value; frames];
        Self {
            base: v.clone(),
            depth: v.clone(),
            q: v.clone(),
            attack: v.clone(),
            release: v,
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
            base: cycle(37, 3.0),
            depth: cycle(29, 24.0),
            q: cycle(23, 2.0),
            attack: cycle(19, 4.0),
            release: cycle(31, 4.0),
        }
    }

    fn all_mut(&mut self) -> [&mut Vec<F>; 5] {
        [
            &mut self.base,
            &mut self.depth,
            &mut self.q,
            &mut self.attack,
            &mut self.release,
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
    fn signals(&self, range: core::ops::Range<usize>) -> EnvelopeFilterSignals<'_, F> {
        EnvelopeFilterSignals {
            base: octaves(&self.base[range.clone()]),
            depth: linear(&self.depth[range.clone()]),
            q: linear(&self.q[range.clone()]),
            attack: octaves(&self.attack[range.clone()]),
            release: octaves(&self.release[range]),
        }
    }
}

/// Renders mono `x` with the offsets of `drive`, in blocks of `cut` frames.
fn driven<F: Float>(w: &mut EnvelopeFilter<F>, x: &[F], drive: &Drive<F>, cut: usize) -> Vec<F> {
    render(ChannelCount::MONO, x, cut, |range, b| {
        w.process(drive.signals(range), b).unwrap();
    })
}

fn loud_noise<F: Float>(frames: usize, seed: u64) -> Vec<F> {
    noise(frames, seed)
        .iter()
        .map(|&x| F::from_design(0.8 * x))
        .collect()
}

/// Offsets that move nothing give the bits of the filter as it is defined with no signal: the level
/// of the input followed frame by frame, and a `Filter` over the response designed for it every 16
/// frames. Signals of zeros of either sign take the loop that reads no signal; frames that are not
/// finite run the driven loop, which gives the same bits, at every block size.
#[test]
fn offsets_that_move_nothing_are_the_filter_of_the_level() {
    let c = controls(18.0, 0.002, 0.03);
    let x: Vec<f32> = loud_noise(1_000, 4);
    let want = {
        let mut reference = wah::<f32>(FilterResponse::BandPass, &c);
        let design = |level: f32| {
            let cutoff = 500.0 * (18.0 * f64::from(level) / 12.0).exp2();
            SvfCoefficients::from(
                Svf::<f32>::bandpass(Hz::new(cutoff), Q::new(2.0).unwrap(), RATE).unwrap(),
            )
        };
        let follower = Follower::<f32>::new(c.times, RATE);
        let mut level = OnePoleState::ZERO;
        let mut filter = Filter::new(ChannelCount::MONO, design(0.0), Samples::new(16));
        reference.reset();
        let mut out = vec![0.0f32; x.len()];
        for (x, y) in x.chunks(16).zip(out.chunks_mut(16)) {
            filter.retarget(design(level.get()));
            for &v in x {
                follower.step(&mut level, v.abs().min(1.0));
            }
            let mut block = Block::new(Planes::mono(x), PlanesMut::mono(y)).unwrap();
            filter.process(&mut block).unwrap();
        }
        out
    };
    for odd in [0.0, -0.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for cut in [1, 17, 64, 512] {
            let mut w = wah::<f32>(FilterResponse::BandPass, &c);
            let got = driven(&mut w, &x, &Drive::all(odd, x.len()), cut);
            assert_eq!(got, want, "{odd} in blocks of {cut}");
        }
    }
}

/// A driven stride runs the response designed from the values at its first frame: the base, which
/// ramps over the interval after a retarget, moved by its offset in octaves, the depth moved by its
/// own times the level (1 here), and `Q` moved by its own. The offsets of the frames between are not
/// read, and a frame that is not finite is 0.
#[test]
fn a_driven_stride_is_the_design_of_the_offset_controls() {
    const FRAMES: usize = 256;
    let first = controls(12.0, 0.0, f64::MAX);
    let second = EnvelopeFilterControls {
        base: Hz::new(900.0),
        ..first
    };
    let x = tone(1.0, FRAMES);
    let mut drive = Drive::<f64>::varying(FRAMES);
    drive.attack.fill(0.0);
    drive.release.fill(0.0);
    drive.base[40] = f64::NAN;
    drive.depth[64] = f64::INFINITY;
    drive.q[64] = f64::NAN;

    let mut w = wah::<f64>(FilterResponse::LowPass, &first);
    // A full level from the first frame, which a release of any length keeps.
    w.follower.step(&mut w.level, 1.0);
    w.jump_to_target();
    let mut got = Vec::new();
    for (i, range) in [0..64, 64..FRAMES].into_iter().enumerate() {
        if i == 1 {
            w.retarget(&second).unwrap();
        }
        let mut out = vec![0.0; range.len()];
        let mut block =
            Block::new(Planes::mono(&x[range.clone()]), PlanesMut::mono(&mut out)).unwrap();
        w.process(drive.signals(range), &mut block).unwrap();
        got.extend(out);
    }

    let mut base = Ramp::new(500.0f64).with_steps(Samples::new(16));
    let mut state = SvfState::default();
    let mut coefficients = SvfCoefficients::<f64>::IDENTITY;
    let finite = |x: f64| if x.is_finite() { x } else { 0.0 };
    for i in 0..FRAMES {
        if i == 64 {
            base.retarget(900.0);
        }
        let now = base.block(Samples::new(1)).value_at(0);
        if i % 8 == 0 {
            let cutoff = now
                * finite(drive.base[i]).exp2()
                * ((12.0 + finite(drive.depth[i])) / 12.0).exp2();
            let q = Q::new(2.0 + finite(drive.q[i])).unwrap();
            coefficients = SvfCoefficients::from(Svf::lowpass_clamped(Hz::new(cutoff), q, RATE));
        }
        let want = coefficients.tick(&mut state, x[i]);
        // The order of the two powers is not the order the filter takes them in.
        assert!(
            (got[i] - want).abs() < 1e-11,
            "frame {i}: {} {want}",
            got[i]
        );
    }
}

/// The attack and the release take their offsets at every frame: the level of a step is one minus
/// the product of the decays of the frames' time constants, and it falls by their product.
#[test]
fn the_times_follow_their_offsets_every_frame() {
    let (attack, release) = (0.002, 0.004);
    let drive = Drive::<f64> {
        attack: (0..200).map(|i| f64::from(i % 5) - 2.0).collect(),
        release: (0..200).map(|i| f64::from(i % 3) - 1.0).collect(),
        ..Drive::all(0.0, 200)
    };
    let mut w = wah::<f64>(FilterResponse::LowPass, &controls(12.0, attack, release));
    let mut left = 1.0f64;
    for i in 0..200 {
        let x = [if i < 100 { 1.0 } else { 0.0 }];
        let mut y = [0.0];
        let mut block = Block::new(Planes::mono(&x), PlanesMut::mono(&mut y)).unwrap();
        w.process(drive.signals(i..i + 1), &mut block).unwrap();
        let (time, offset) = if i < 100 {
            (attack, drive.attack[i])
        } else {
            (release, drive.release[i])
        };
        let decay = (-1.0 / (time * offset.exp2() * RATE.get())).exp();
        left *= decay;
        let want = if i < 100 { 1.0 - left } else { left };
        assert!((w.level.get() - want).abs() < 1e-9, "frame {i}");
        if i == 99 {
            // The release starts from the level the attack reached.
            left = w.level.get();
        }
    }
}

/// Each sum is clamped into its control's domain: an offset far past an end of it renders as the
/// controls at that end.
#[test]
fn each_offset_is_clamped_into_the_domain_of_its_control() {
    let c = controls(12.0, 0.002, 0.03);
    let x: Vec<f64> = loud_noise(512, 8);
    let top = *Svf::<f64>::cutoff_range(RATE).end();
    let out_of = |control: usize, value: f64| {
        let mut drive = Drive::<f64>::all(0.0, x.len());
        let frames = match control {
            0 => &mut drive.base,
            1 => &mut drive.depth,
            _ => &mut drive.q,
        };
        frames.fill(value);
        drive
    };
    for (control, far, near) in [
        (0, 40.0, (top.get() / 500.0).log2()),
        (0, -40.0, -500f64.log2()),
        (1, 1e9, 108.0),
        (1, -1e9, -132.0),
        (2, 1e9, 998.0),
        (2, -1e9, -1.99),
    ] {
        let run = |value: f64| {
            let mut w = wah::<f64>(FilterResponse::LowPass, &c);
            driven(&mut w, &x, &out_of(control, value), usize::MAX)
        };
        let got = run(far);
        let want = run(near);
        for (a, b) in got.iter().zip(&want) {
            assert!((a - b).abs() < 1e-9, "control {control} at {far}: {a} {b}");
        }
    }
    // A time under 0 reads as 0.
    let added = |w: &mut EnvelopeFilter<f64>, value: f64| {
        let mut y = vec![0.0; x.len()];
        let mut block = Block::new(Planes::mono(&x), PlanesMut::mono(&mut y)).unwrap();
        let (zeros, times) = (vec![0.0; x.len()], vec![value; x.len()]);
        let signals = EnvelopeFilterSignals {
            base: linear(&zeros),
            depth: linear(&zeros),
            q: linear(&zeros),
            attack: linear(&times),
            release: linear(&times),
        };
        w.process(signals, &mut block).unwrap();
        y
    };
    let got = added(&mut wah(FilterResponse::LowPass, &c), -1e9);
    let mut instant = wah(FilterResponse::LowPass, &controls(12.0, 0.0, 0.0));
    assert_eq!(got, added(&mut instant, 0.0));
}

/// A signal shorter than the block is refused by name, and nothing is processed.
#[test]
fn a_short_signal_is_refused() {
    let zeros = [0.0f64; 8];
    for short in 0..5 {
        let mut w = wah::<f64>(FilterResponse::LowPass, &controls(12.0, 0.002, 0.03));
        let len = |control| if control == short { 7 } else { 8 };
        let signals = EnvelopeFilterSignals {
            base: linear(&zeros[..len(0)]),
            depth: linear(&zeros[..len(1)]),
            q: linear(&zeros[..len(2)]),
            attack: linear(&zeros[..len(3)]),
            release: linear(&zeros[..len(4)]),
        };
        let x = [1.0; 8];
        let mut y = [7.0; 8];
        let mut block = Block::new(Planes::mono(&x), PlanesMut::mono(&mut y)).unwrap();
        assert!(matches!(
            w.process(signals, &mut block),
            Err(BlockMismatch::Frames { .. })
        ));
        assert_eq!(y, [7.0; 8], "signal {short}");
        assert_eq!(w.level.get(), 0.0);
    }
}

/// With every control driven, and with stretches of zeros between, any cut of the stream renders
/// the same bits.
#[test]
fn a_driven_output_does_not_depend_on_how_the_stream_is_cut() {
    let c = controls(18.0, 0.002, 0.03);
    let x: Vec<f32> = loud_noise(1_200, 3);
    let varying = Drive::<f32>::varying(x.len());
    for drive in [varying.clone(), varying.with_still_stretches()] {
        let whole = driven(
            &mut wah::<f32>(FilterResponse::BandPass, &c),
            &x,
            &drive,
            usize::MAX,
        );
        for cut in [1, 17, 64, 512] {
            let mut w = wah::<f32>(FilterResponse::BandPass, &c);
            assert_eq!(driven(&mut w, &x, &drive, cut), whole, "cut {cut}");
        }
    }
}

/// The filter states no tail after a call in which an offset moved it, nor after the rest of a
/// stride that runs its design; a call whose offsets are all zero, or a reset, brings it back.
#[test]
fn a_driven_filter_states_no_tail_until_a_call_of_zeros() {
    let c = controls(0.0, 0.002, 0.03);
    let mut w = wah::<f64>(FilterResponse::LowPass, &c);
    let stated = w.tail(TAIL_FLOOR);
    assert!(matches!(stated, Tail::Finite(_)));
    let silence = [0.0f64; 16];
    let moving = Drive::<f64>::all(1.0, 16);
    driven(&mut w, &silence[..3], &moving, usize::MAX);
    assert_eq!(w.tail(TAIL_FLOOR), Tail::Unknown);
    // The design of the stride in progress is still the filter.
    driven(&mut w, &silence[..3], &Drive::all(0.0, 16), usize::MAX);
    assert_eq!(w.tail(TAIL_FLOOR), Tail::Unknown);
    driven(&mut w, &silence[..2], &Drive::all(0.0, 16), usize::MAX);
    driven(&mut w, &silence[..3], &Drive::all(0.0, 16), usize::MAX);
    assert_eq!(w.tail(TAIL_FLOOR), stated);
    driven(&mut w, &silence[..3], &moving, usize::MAX);
    w.reset();
    assert_eq!(w.tail(TAIL_FLOOR), stated);
}

/// `advance` on a filter at rest is a run of silence at offsets of zero, bit for bit, from any frame
/// of a stride and of the design interval: the design of a driven stride in progress stays while the
/// skip is inside it and goes once the skip leaves it.
#[test]
fn a_skip_matches_rendering_silence() {
    let c = controls(12.0, 0.002, 0.03);
    let x: Vec<f64> = loud_noise(256, 11);
    let drive = Drive::<f64>::varying(x.len());
    for skipped in [1, 2, 4, 5, 9, 16, 23, 10_003] {
        // Three silent frames, driven, leave the filter at rest inside a stride.
        let mut start = wah::<f64>(FilterResponse::LowPass, &c);
        driven(&mut start, &[0.0; 3], &drive, usize::MAX);
        for after in [drive.clone(), Drive::all(0.0, x.len())] {
            let mut ran = start.clone();
            driven(
                &mut ran,
                &vec![0.0; skipped],
                &Drive::all(0.0, skipped),
                usize::MAX,
            );
            let mut skip = start.clone();
            skip.advance(Samples::new(skipped));
            assert_eq!(
                driven(&mut skip, &x, &after, usize::MAX),
                driven(&mut ran, &x, &after, usize::MAX),
                "{skipped}"
            );
        }
    }
}

/// `reset` clears the signal alone: a filter that ran sound, was reset and skipped is one that ran
/// as many frames of silence, bit for bit, wherever in the design interval and in a stride the reset
/// falls.
#[test]
fn reset_keeps_the_frames_the_designs_fall_on() {
    let c = controls(12.0, 0.002, 0.03);
    let x: Vec<f64> = loud_noise(256, 11);
    let drive = Drive::<f64>::varying(x.len());
    for (sound, skipped) in [(17, 0), (61, 5), (17, 43), (61, 10_003)] {
        for after in [drive.clone(), Drive::all(0.0, x.len())] {
            let mut ran = wah::<f64>(FilterResponse::LowPass, &c);
            let silent = sound + skipped;
            driven(
                &mut ran,
                &vec![0.0; silent],
                &Drive::all(0.0, silent),
                usize::MAX,
            );
            let mut reset = wah::<f64>(FilterResponse::LowPass, &c);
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

/// New controls after a reset are taken by the next design and ramp from it: advancing replays
/// both, wherever in the design interval the retarget falls and wherever in the ramp the skip
/// ends, however the silence is cut into two skips.
#[test]
fn advance_replays_the_design_of_new_controls() {
    let x: Vec<f64> = loud_noise(256, 11);
    let drive = Drive::<f64>::varying(x.len());
    let new = EnvelopeFilterControls {
        base: Hz::new(3_000.0),
        q: Q::new(0.8).unwrap(),
        ..controls(6.0, 0.002, 0.03)
    };
    for sound in [16, 17, 31] {
        for (first, second) in [
            (0, 0),
            (1, 0),
            (7, 0),
            (15, 1),
            (16, 0),
            (17, 9),
            (33, 0),
            (10_003, 2),
        ] {
            for after in [drive.clone(), Drive::all(0.0, x.len())] {
                let mut ran = wah::<f64>(FilterResponse::LowPass, &controls(12.0, 0.002, 0.03));
                driven(&mut ran, &x[..sound], &drive, usize::MAX);
                ran.reset();
                ran.retarget(&new).unwrap();
                let mut skip = ran.clone();
                let silent = first + second;
                driven(
                    &mut ran,
                    &vec![0.0; silent],
                    &Drive::all(0.0, silent),
                    usize::MAX,
                );
                skip.advance(Samples::new(first));
                skip.advance(Samples::new(second));
                let at = (sound, first, second);
                assert_eq!(skip.tail(TAIL_FLOOR), ran.tail(TAIL_FLOOR), "{at:?}");
                assert_eq!(
                    driven(&mut skip, &x, &after, usize::MAX),
                    driven(&mut ran, &x, &after, usize::MAX),
                    "{at:?}"
                );
            }
        }
    }
}

/// A filter whose `Q` drops from 30 to 0.5 keeps the states its resonance built, which ring past the
/// figure of the mild filter.
#[test]
fn a_filter_made_milder_counts_what_it_was_ringing() {
    let floor = Db::new(-60.0);
    let narrow = EnvelopeFilterControls {
        base: Hz::new(100.0),
        q: Q::new(30.0).unwrap(),
        ..controls(0.0, 0.001, 0.001)
    };
    let wide = EnvelopeFilterControls {
        q: Q::new(0.5).unwrap(),
        ..narrow
    };
    let mut w = wah::<f64>(FilterResponse::LowPass, &narrow);
    let play = |w: &mut EnvelopeFilter<f64>, input: &[f64]| {
        render(ChannelCount::MONO, input, usize::MAX, |_, b| run(w, b))
    };
    play(&mut w, &sine(96_000, Hz::new(100.0), RATE));
    let asked = w.tail_at(&wide, floor);
    w.retarget(&wide).unwrap();
    let tail = loop {
        match w.tail(floor) {
            Tail::Unknown => drop(play(&mut w, &[0.0; 64])),
            tail => break tail.samples().expect("a finite tail").get(),
        }
    };
    // What `tail_at` said before the change counts the states too.
    let asked = asked.samples().expect("a finite tail").get();
    assert!(asked >= tail, "{asked} against {tail}");
    play(&mut w, &vec![0.0; tail]);
    let past = play(&mut w, &vec![0.0; 24_000])
        .iter()
        .fold(0.0, |most: f64, y| most.max(y.abs()));
    let bound = floor.to_amplitude().get();
    assert!(past <= bound, "{past:e} over {bound:e}");
}

#[test]
fn a_signal_resumed_after_the_tail_is_within_the_floor_of_one_that_rested() {
    let tone = sine(24_000, Hz::new(1_000.0), RATE);
    for response in [
        FilterResponse::LowPass,
        FilterResponse::BandPass,
        FilterResponse::HighPass,
    ] {
        for depth in [36.0, -36.0] {
            let c = EnvelopeFilterControls {
                q: Q::new(8.0).unwrap(),
                ..controls(depth, 0.001, 0.02)
            };
            assert_resumes_as_rested(
                &format!("{response:?} at a depth of {depth}"),
                wah::<f64>(response, &c),
                wah::<f64>(response, &c),
                [&tone, &tone, &tone],
                (Db::new(-100.0), Rested::Unheard),
                EnvelopeFilter::tail,
                |w, input, _| render(ChannelCount::MONO, input, usize::MAX, |_, b| run(w, b)),
            );
        }
    }
}
