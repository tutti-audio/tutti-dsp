use tutti_buffers::{Planes, PlanesMut};
use tutti_dsp_fixtures::{assert_tail_covers, dtft, impulse, noise, tail_stimuli};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_test_support::range_contract::{RangeContract, check_range_contract};

use super::*;
use crate::lowered::{FLOORS, assert_covers};

const RATE: SampleRate = SampleRate::HZ_48000;

fn layout(stages: usize, length: f64, width: usize) -> SpringLayout {
    SpringLayout::DEFAULT
        .with_width(ChannelCount::clamped(width))
        .with_stages(StageCount::new(stages).unwrap())
        .with_length(SpringLength::new(Seconds::new(length)).unwrap())
}

fn controls(decay: f64, tone: f64, dispersion: f64) -> SpringControls {
    SpringControls {
        decay: Some(Seconds::new(decay)),
        tone: Hz::new(tone),
        dispersion: Mix::new(dispersion).unwrap(),
    }
}

fn fresh_spring<F: Float>(
    l: &SpringLayout,
    rate: SampleRate,
    c: &SpringControls,
) -> SpringReverb<F> {
    let mut spring = SpringReverb::new(l, rate).unwrap();
    spring.retarget(c).unwrap();
    spring.jump_to_target();
    spring
}

/// `x` (planar) through `spring` in blocks of `block`, one vector per channel.
fn run<F: Float>(spring: &mut SpringReverb<F>, x: &[F], block: usize) -> Vec<Vec<F>> {
    let width = spring.width;
    let frames = x.len() / width.count();
    let mut out = vec![Vec::new(); width.count()];
    for start in (0..frames).step_by(block) {
        let end = (start + block).min(frames);
        let n = end - start;
        let mut input = Vec::new();
        for c in 0..width.count() {
            input.extend_from_slice(&x[c * frames + start..c * frames + end]);
        }
        let mut y = vec![F::ZERO; width.count() * n];
        spring
            .process(
                &mut Block::new(
                    Planes::new(&input, width).unwrap(),
                    PlanesMut::new(&mut y, width).unwrap(),
                )
                .unwrap(),
            )
            .unwrap();
        for (c, o) in out.iter_mut().enumerate() {
            o.extend_from_slice(&y[c * n..(c + 1) * n]);
        }
    }
    out
}

/// At zero dispersion the cascades are plain delays of `M K` frames and the spring is a comb: the echo
/// `k` of an impulse is at `k (N + M K)` and `g^(k - 1)` high, the loop gain being the one that makes the
/// trip fall 60 dB in the decay asked for, so the first echo under 1e-3 of the first is within one
/// trip of the decay time, and the network states that decay.
#[test]
fn at_zero_dispersion_the_echoes_fall_sixty_decibels_in_the_decay_time() {
    let l = layout(10, 0.01, 1);
    for decay in [0.5, 1.5, 4.0] {
        let mut spring = fresh_spring::<f64>(&l, RATE, &controls(decay, 100_000.0, 0.0));
        let trip = 480 + 10 * 4;
        let network = spring.network();
        let Stage::Fdn(fdn) = &network.stages[0] else {
            panic!("a loop")
        };
        assert_eq!(fdn.lines[0].length.get(), trip);
        assert!((network.rt60()[0].unwrap().get() / decay - 1.0).abs() < 1e-9);
        let g = fdn.lines[0].absorption.gain().get();
        let frames = (decay * 1.2 * RATE.get()) as usize;
        let h = run(&mut spring, &impulse(frames), 480).remove(0);
        for k in 1..(frames / trip) {
            assert!(
                (h[k * trip] - g.powi(k as i32 - 1)).abs() < 1e-12,
                "echo {k}"
            );
        }
        let echoes = frames / trip;
        assert!((1..echoes).filter(|k| h[k * trip] == 0.0).count() == 0);
        assert!(
            (0..frames)
                .filter(|n| n % trip != 0)
                .all(|n| h[n].abs() < 1e-12)
        );
        let first_below = (1..echoes).find(|&k| h[k * trip].abs() < 1e-3).unwrap();
        let measured = (first_below - 1) as f64 * trip as f64 / RATE.get();
        assert!(
            (measured - decay).abs() <= trip as f64 / RATE.get(),
            "{measured} for {decay}"
        );
    }
}

/// The path is the mean of two all-pass cascades: its DC gain is one (`sum h = P(1) = 1`) and its
/// magnitude never above one, and at the lowest frequencies its group delay is the cascades' mean,
/// `M K ((1 + g_low) / (1 - g_low) + (1 + g_high) / (1 - g_high)) / 2` frames: 468.6 frames for 40 stages
/// against the 160 of a plain delay, so the lows arrive after the loop's delay by far more than a
/// plain delay of the same stages would hold them.
#[test]
fn the_path_is_the_mean_of_two_cascades_and_the_lows_are_late() {
    let l = layout(40, 0.2, 1);
    let n = 9_600;
    let mut spring = fresh_spring::<f64>(&l, RATE, &controls(60.0, 100_000.0, 1.0));
    let h = run(&mut spring, &impulse(2 * n - 1_000), 4_800).remove(0);
    // The first echo is the path's response, delayed by the loop; the second starts at 2 N + ...
    let echo = &h[n..2 * n - 1_000];
    let sum: f64 = echo.iter().sum();
    assert!((sum - 1.0).abs() < 1e-6, "DC gain {sum}");
    for k in 0..64 {
        let w = core::f64::consts::PI * f64::from(k) / 63.0;
        let (re, im) = dtft(echo, w);
        assert!(re.hypot(im) <= 1.0 + 1e-9, "|P| at {w}: {}", re.hypot(im));
    }
    let w = 0.002;
    let (re, im) = dtft(echo, w);
    let delay = -im.atan2(re) / w;
    let (gl, gh) = (0.6, 0.3);
    let want = 40.0 * 4.0 * ((1.0 + gl) / (1.0 - gl) + (1.0 + gh) / (1.0 - gh)) / 2.0;
    assert!(
        (delay / want - 1.0).abs() < 0.01,
        "group delay {delay} against {want}"
    );
    assert!(delay > 2.0 * 160.0);
}

/// The loop gain is under one at every frequency whatever the controls (a bounded response for a
/// sweep of dispersion, tone and decay), and a decay that the gain ceiling cannot hold rings at the
/// ceiling: the network's loop gain is at most 0.99.
#[test]
fn the_loop_is_stable_for_every_control() {
    let l = layout(20, 0.01, 1);
    for decay in [0.05, 2.0, 8.0] {
        for tone in [20.0, 1_000.0, 100_000.0] {
            for dispersion in [0.0, 0.5, 1.0] {
                let mut spring = fresh_spring::<f64>(&l, RATE, &controls(decay, tone, dispersion));
                let h = run(&mut spring, &impulse(4 * 48_000), 480).remove(0);
                assert!(h.iter().all(|y| y.is_finite() && y.abs() <= 1.0 + 1e-9));
                let energy =
                    |from: usize, to: usize| h[from..to].iter().map(|y| y * y).sum::<f64>();
                let (early, late) = (energy(0, 48_000), energy(3 * 48_000, 4 * 48_000));
                // It falls: by 60 dB in the decay asked, so a decay of 2 s or less is down by 40 dB in 3 s.
                assert!(
                    late < early,
                    "{decay} {tone} {dispersion}: {late} against {early}"
                );
                if decay <= 2.0 {
                    assert!(
                        late < 1e-4 * early,
                        "{decay} {tone} {dispersion}: {late} against {early}"
                    );
                }
                let g = spring.network().stages.iter().find_map(|s| match s {
                    Stage::Fdn(f) => Some(f.lines[0].absorption.gain().get()),
                    _ => None,
                });
                assert!(g.unwrap() <= 0.99 + 1e-12);
            }
        }
    }
}

/// The declared tail covers the ring-out: an impulse, a full-scale noise burst and a full-scale step
/// (over a trip) at the corners of the decay, tone and dispersion, at 8 kHz and at 48 kHz.
#[test]
fn the_declared_tail_covers_the_ring_out() {
    for floor in [TAIL_FLOOR, Db::new(-120.0)] {
        let low = SampleRate::new(8_000.0).unwrap();
        let l = layout(20, 0.01, 2);
        let settings = [
            (low, controls(0.3, 100_000.0, 0.0)),
            (low, controls(8.0, 100_000.0, 1.0)),
            (low, controls(2.0, 60.0, 1.0)),
            (low, controls(8.0, 20.0, 0.5)),
            (RATE, SpringControls::DEFAULT),
        ];
        for (rate, c) in settings {
            let mut spring = fresh_spring::<f32>(&l, rate, &c);
            let Tail::Finite(tail) = spring.tail(floor) else {
                panic!("finite")
            };
            let burst = 3 * spring.length;
            for (name, input) in tail_stimuli(burst) {
                spring.reset();
                let mut x = input.clone();
                x.resize(input.len() + tail.get() + 1_000, 0.0);
                let both: Vec<f32> = x.iter().chain(&x).copied().collect();
                let y = run(&mut spring, &both, 480);
                assert_tail_covers(
                    &format!("{rate:?} {c:?}, {name}"),
                    &input,
                    tail.get(),
                    floor,
                    &[&y[0], &y[1]],
                );
            }
            let mut strike = |x: &[f32]| {
                spring.reset();
                let both: Vec<f32> = x.iter().chain(x).copied().collect();
                run(&mut spring, &both, 480)
            };
            let h = strike(&tutti_dsp_fixtures::impulse::<f32>(2 * tail.get() + 1));
            tutti_dsp_fixtures::assert_tail_covers_worst_input(
                &format!("{rate:?} {c:?} {floor:?}"),
                &[&h[0]],
                tail.get(),
                floor,
                tail.get(),
                strike,
            );
            assert!(spring.tail(floor).samples() <= spring.tail_ceiling(floor).samples());
        }
    }
}

/// A channel with no input stays silent, any cut of the stream renders the same bits with the controls
/// moving through it, and a NaN in one channel resets that channel and leaves the other alone.
#[test]
fn channels_are_independent_blocks_do_not_matter_and_nan_does_not_latch() {
    let l = layout(20, 0.01, 2);
    let mut spring = fresh_spring::<f32>(&l, RATE, &SpringControls::DEFAULT);
    let mut x = vec![0.0f32; 2 * 3_000];
    x[0] = 1.0;
    let y = run(&mut spring, &x, 700);
    assert!(y[1].iter().all(|&s| s == 0.0) && y[0].iter().any(|&s| s != 0.0));

    let noise: Vec<f32> = (0..2)
        .flat_map(|c| noise(4_000, 8 + c))
        .map(|v| v as f32)
        .collect();
    let render = |block: usize| {
        let mut s = fresh_spring::<f32>(&l, RATE, &controls(0.5, 800.0, 0.2));
        s.retarget(&controls(3.0, 5_000.0, 0.9)).unwrap();
        run(&mut s, &noise, block)
    };
    let whole = render(4_000);
    for block in [1, 31, 32, 33, 777] {
        assert_eq!(render(block), whole, "blocks of {block}");
    }

    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut s = fresh_spring::<f32>(&l, RATE, &SpringControls::DEFAULT);
        let mut dirty = vec![0.0f32; 2 * 900];
        dirty[400] = bad;
        let mut quiet = dirty.clone();
        quiet[900 + 100] = 0.5;
        dirty[900 + 100] = 0.5;
        run(&mut s, &dirty, 900);
        // After the block, channel 0 is as a fresh one's; channel 1 kept its own history.
        let mut fresh = fresh_spring::<f32>(&l, RATE, &SpringControls::DEFAULT);
        let mut probe = vec![0.0f32; 2 * 3_000];
        probe[0] = 1.0;
        let after = run(&mut s, &probe, 700);
        let reference = run(&mut fresh, &probe, 700);
        assert_eq!(after[0], reference[0], "{bad}");
        assert_ne!(after[1], reference[1], "channel 1 keeps what it was sent");
    }
}

/// A NaN that is still in the loop's line at the end of the block (it entered within one loop delay of
/// the end) is dropped with the line: the next block, silent, is silent, as a fresh reverb's is.
#[test]
fn a_non_finite_value_still_in_the_line_at_the_end_of_a_block_is_reset() {
    let l = layout(20, 0.01, 1);
    for bad in [f32::NAN, f32::INFINITY] {
        let mut s = fresh_spring::<f32>(&l, RATE, &SpringControls::DEFAULT);
        let mut dirty = vec![0.0f32; 900];
        dirty[895] = bad;
        run(&mut s, &dirty, 900);
        let after = run(&mut s, &vec![0.0f32; 900], 900);
        let mut fresh = fresh_spring::<f32>(&l, RATE, &SpringControls::DEFAULT);
        let reference = run(&mut fresh, &vec![0.0f32; 900], 900);
        assert!(after[0].iter().all(|y| y.is_finite()), "{bad}");
        assert_eq!(after, reference, "{bad}");
    }
}

/// A decay of `None` is the longest decay the layout takes, as the infinity it replaces was clamped
/// to: the same network and the same tail as `Some(max_decay)`.
#[test]
fn a_decay_of_none_is_the_layouts_longest() {
    let with = |decay: Option<Seconds>| {
        fresh_spring::<f64>(
            &layout(10, 0.04, 2),
            RATE,
            &SpringControls {
                decay,
                ..SpringControls::DEFAULT
            },
        )
    };
    let none = with(None);
    let longest = with(Some(MaxDecay::DEFAULT.get()));
    assert_eq!(none.network(), longest.network());
    assert_eq!(none.tail(TAIL_FLOOR), longest.tail(TAIL_FLOOR));
    assert_ne!(none.network(), with(Some(Seconds::new(1.0))).network());
    let mut spring = with(None);
    assert!(matches!(
        spring.retarget(&SpringControls {
            decay: Some(Seconds::new(f64::INFINITY)),
            ..SpringControls::DEFAULT
        }),
        Err(SpringControlError::Decay(AbsorptionError::Decay(_)))
    ));
}

/// What cannot be built or asked is refused by name, and a block of another width is refused whole.
#[test]
fn what_cannot_be_asked_or_built_is_refused() {
    let new = |l: SpringLayout| SpringReverb::<f32>::new(&l, RATE).err();
    assert_eq!(new(layout(10, 0.04, 0)), Some(SpringError::Width));
    assert_eq!(new(layout(512, 1.0, 1)), None);
    let mut spring = fresh_spring::<f32>(&layout(10, 0.04, 2), RATE, &SpringControls::DEFAULT);
    let before = spring.network();
    for bad in [0.0, -1.0, f64::NAN] {
        assert!(matches!(
            spring.retarget(&controls(bad, 1_000.0, 0.5)),
            Err(SpringControlError::Decay(AbsorptionError::Decay(_)))
        ));
    }
    assert!(matches!(
        spring.retarget(&controls(1.0, f64::INFINITY, 0.5)),
        Err(SpringControlError::Tone(_))
    ));
    assert_eq!(spring.network(), before);
    let mut out = [0.0f32; 4];
    let err = spring
        .process(&mut Block::new(Planes::mono(&[0.0; 4]), PlanesMut::mono(&mut out)).unwrap())
        .unwrap_err();
    assert!(matches!(err, BlockMismatch::Input { .. }));
}

/// `tail_at(c)` is the `tail()` of a spring that took `c` and reached steady state, over a grid of the three
/// controls; it does not fall as any control moves toward its longest (a longer decay, a darker tone,
/// more dispersion); a control `retarget` refuses answers the ceiling; and asking it changes no
/// state: the render with the asks is the render without them.
#[test]
fn tail_at_is_the_tail_after_the_controls_converge() {
    let l = layout(20, 0.02, 2);
    let decays = [0.05, 0.3, 1.0, 4.0, 8.0, 100.0];
    let tones = [100_000.0, 8_000.0, 1_000.0, 100.0, 20.0, 1.0];
    let dispersions = [0.0, 0.25, 0.5, 1.0];
    let reference = SpringReverb::<f32>::new(&l, RATE).unwrap();
    for &d in &decays {
        for &t in &tones {
            for &p in &dispersions {
                let c = controls(d, t, p);
                assert_eq!(
                    reference.tail_at(&c, TAIL_FLOOR),
                    fresh_spring::<f32>(&l, RATE, &c).tail(TAIL_FLOOR),
                    "{c:?}"
                );
            }
        }
    }
    let tail_frames = |d: f64, t: f64, p: f64| {
        reference
            .tail_at(&controls(d, t, p), TAIL_FLOOR)
            .samples()
            .unwrap()
            .get()
    };
    for (i, &d) in decays.iter().enumerate() {
        for (j, &t) in tones.iter().enumerate() {
            for (k, &p) in dispersions.iter().enumerate() {
                let here = tail_frames(d, t, p);
                if let Some(&next) = decays.get(i + 1) {
                    assert!(here <= tail_frames(next, t, p), "decay {d} {t} {p}");
                }
                if let Some(&next) = tones.get(j + 1) {
                    assert!(
                        here <= tail_frames(d, next, p),
                        "tone {d} {t} {p}: {here} {}",
                        tail_frames(d, next, p)
                    );
                }
                if let Some(&next) = dispersions.get(k + 1) {
                    assert!(here <= tail_frames(d, t, next), "dispersion {d} {t} {p}");
                }
            }
        }
    }
    for bad in [
        controls(0.0, 1_000.0, 0.5),
        controls(f64::NAN, 1_000.0, 0.5),
    ] {
        assert_eq!(
            reference.tail_at(&bad, TAIL_FLOOR),
            reference.tail_ceiling(TAIL_FLOOR)
        );
    }
    assert_eq!(
        reference.tail_at(&controls(1.0, f64::NAN, 0.5), TAIL_FLOOR),
        reference.tail_ceiling(TAIL_FLOOR)
    );

    let x: Vec<f32> = noise(4_000, 4).iter().map(|&v| v as f32).collect();
    let both: Vec<f32> = x.iter().chain(&x).copied().collect();
    let moving = |ask: bool| {
        let mut s = fresh_spring::<f32>(&l, RATE, &controls(0.5, 8_000.0, 0.2));
        s.retarget(&controls(4.0, 500.0, 0.9)).unwrap();
        if ask {
            let _ = s.tail_at(&controls(8.0, 20.0, 1.0), TAIL_FLOOR);
        }
        run(&mut s, &both, 300)
    };
    assert_eq!(moving(true), moving(false));
}

/// The tail never falls as a control that lengthens the trip rises: with a long decay and a short loop
/// the figure is on the falling side of its curve, where a longer trip alone would give a shorter tail,
/// and the figure of the shortest trip (no dispersion, no tone) holds it up.
#[test]
fn the_tail_does_not_fall_as_the_dispersion_rises() {
    let l = layout(5, 0.01, 1);
    for decay in [4.0, 8.0] {
        let spring = fresh_spring::<f64>(&l, RATE, &controls(decay, 100_000.0, 0.0));
        let tail_at = |dispersion: f64| {
            let t = spring.tail_at(&controls(decay, 100_000.0, dispersion), TAIL_FLOOR);
            t.samples().map(|s| s.get()).unwrap()
        };
        let mut last = tail_at(0.0);
        for step in 1..=10 {
            let now = tail_at(f64::from(step) / 10.0);
            assert!(
                now >= last,
                "decay {decay}, dispersion {step}/10: {now} < {last}"
            );
            last = now;
        }
    }
}

/// The stage count is from 1 to 512, and the loop length from 5 ms to 1 s: `new` refuses the rest,
/// and a layout holds nothing else.
#[test]
fn the_layout_ranges_are_range_types() {
    check_range_contract(&RangeContract {
        new: StageCount::new,
        get: StageCount::get,
        valid: &[1, 2, 40, 511, 512],
        invalid: &[0, 513, 1_000, usize::MAX],
    });
    check_range_contract(&RangeContract {
        new: SpringLength::new,
        get: SpringLength::get,
        valid: &[Seconds::new(0.005), Seconds::new(0.04), Seconds::new(1.0)],
        invalid: &[
            Seconds::new(0.0),
            Seconds::new(0.004_999),
            Seconds::new(1.000_1),
            Seconds::new(-0.04),
            Seconds::new(f64::NAN),
            Seconds::new(f64::INFINITY),
        ],
    });
}

/// A render as bits, so that a NaN or a signed zero differs from another.
fn bits(out: &[Vec<f32>]) -> Vec<Vec<u32>> {
    out.iter()
        .map(|c| c.iter().map(|y| y.to_bits()).collect())
        .collect()
}

/// `advance(n)` leaves the spring where `n` frames of silent input leave it, bit for bit: the next
/// block is the same as after the silence, from every place in a chunk, with the controls moving, and
/// two advances are one. A spring that is not advanced past 4,000 frames renders differently.
#[test]
fn advance_is_running_silence_bit_for_bit() {
    let l = layout(20, 0.01, 2);
    let aim = controls(0.4, 1_000.0, 0.2);
    let one: Vec<f32> = noise(6_000, 5).iter().map(|&v| v as f32).collect();
    let x: Vec<f32> = one.iter().chain(&one).copied().collect();
    for lead in [0, 17, 32, 45] {
        for n in [0, 1, 31, 32, 33, 95, 96, 97, 640, 4_000, 20_001] {
            let mut ran = fresh_spring::<f32>(&l, RATE, &controls(2.0, 4_000.0, 1.0));
            ran.retarget(&aim).unwrap();
            run(&mut ran, &vec![0.0; 2 * lead], 480);
            let (mut jumped, mut split, mut idle) = (ran.clone(), ran.clone(), ran.clone());
            run(&mut ran, &vec![0.0; 2 * n], 480);
            jumped.advance(Samples::new(n));
            let part = n / 3;
            split.advance(Samples::new(part));
            split.advance(Samples::new(n - part));
            let want = bits(&run(&mut ran, &x, 480));
            let what = format!("lead {lead}, {n} frames");
            assert_eq!(bits(&run(&mut jumped, &x, 480)), want, "{what}");
            assert_eq!(bits(&run(&mut split, &x, 480)), want, "{what}, in two");
            if n >= 4_000 {
                assert_ne!(bits(&run(&mut idle, &x, 480)), want, "{what}: not advanced");
            }
        }
    }
}

/// `retarget_clamped` takes what `retarget` refuses as the controls the rules name: a decay at or under
/// zero, `-inf` or NaN is 50 ms, one past the layout's `MaxDecay` or `+inf` is that; a tone that is NaN
/// or at infinity is no filter and one at `-inf` is the lowest, 20 Hz. What `retarget` takes is taken
/// as it does.
#[test]
fn retarget_clamped_moves_what_retarget_refuses_into_range() {
    let l = layout(20, 0.01, 2);
    let top = MaxDecay::DEFAULT.get().get();
    let say = |c: &SpringControls| {
        let mut s = fresh_spring::<f32>(&l, RATE, &SpringControls::DEFAULT);
        s.retarget_clamped(c);
        format!("{:?} {:?} {:?}", s.taken, s.decay, s.tone)
    };
    let valid = |c: &SpringControls| {
        let mut s = fresh_spring::<f32>(&l, RATE, &SpringControls::DEFAULT);
        s.retarget(c).unwrap();
        format!("{:?} {:?} {:?}", s.taken, s.decay, s.tone)
    };
    for (asked, taken) in [
        (controls(0.0, 1_000.0, 0.5), controls(0.05, 1_000.0, 0.5)),
        (controls(-3.0, 1_000.0, 0.5), controls(0.05, 1_000.0, 0.5)),
        (
            controls(f64::NEG_INFINITY, 1_000.0, 0.5),
            controls(0.05, 1_000.0, 0.5),
        ),
        (
            controls(f64::NAN, 1_000.0, 0.5),
            controls(0.05, 1_000.0, 0.5),
        ),
        (
            controls(f64::INFINITY, 1_000.0, 0.5),
            controls(top, 1_000.0, 0.5),
        ),
        (controls(1.0, f64::NAN, 0.5), controls(1.0, 1e9, 0.5)),
        (controls(1.0, f64::INFINITY, 0.5), controls(1.0, 1e9, 0.5)),
        (
            controls(1.0, f64::NEG_INFINITY, 0.5),
            controls(1.0, 20.0, 0.5),
        ),
    ] {
        let mut checked = fresh_spring::<f32>(&l, RATE, &SpringControls::DEFAULT);
        assert!(checked.retarget(&asked).is_err(), "{asked:?} is refused");
        assert_eq!(say(&asked), valid(&taken), "{asked:?}");
    }
    assert_eq!(
        say(&controls(1e9, 1_000.0, 0.5)),
        valid(&controls(top, 1_000.0, 0.5))
    );
    for c in [
        SpringControls::DEFAULT,
        SpringControls {
            decay: None,
            ..SpringControls::DEFAULT
        },
        controls(3.0, 800.0, 0.6),
    ] {
        assert_eq!(say(&c), valid(&c), "{c:?}");
    }
}

/// A floor twice as deep takes more frames, under twice as many, and `tail_at` and the ceiling keep to
/// it.
#[test]
fn the_tail_follows_the_floor() {
    let l = layout(20, 0.01, 2);
    let deep = Db::new(-120.0);
    let c = controls(1.5, 4_000.0, 0.5);
    let spring = fresh_spring::<f32>(&l, RATE, &c);
    let frames = |t: Tail| t.samples().unwrap().get();
    let (shallow, long) = (frames(spring.tail(TAIL_FLOOR)), frames(spring.tail(deep)));
    assert!(shallow < long && long < 2 * shallow, "{shallow} {long}");
    assert_eq!(spring.tail_at(&c, deep), spring.tail(deep));
    assert!(frames(spring.tail_ceiling(deep)) >= long);
}

/// With the dispersion above 0 the cascades of all-passes smear every echo, and the tail bounds the
/// smear: the worst input of a spring of 5 stages and 20 ms at 8 kHz, a decay of 0.3 s and a dispersion
/// of 0.25 and 0.5 (and 1 s over 50 ms), to 60 and 120 dB, is covered. The figure that took the echo train
/// of the undispersed trip, 2927 frames for the first, is past by that input.
#[test]
fn the_tail_bounds_the_smear_of_the_dispersion_cascade() {
    let rate = SampleRate::new(8_000.0).unwrap();
    for floor in [TAIL_FLOOR, Db::new(-120.0)] {
        for (decay, length) in [(0.3, 0.02), (1.0, 0.05)] {
            for dispersion in [0.25, 0.5, 1.0] {
                let l = layout(5, length, 1);
                let c = controls(decay, 100_000.0, dispersion);
                let mut spring = fresh_spring::<f32>(&l, rate, &c);
                let Tail::Finite(tail) = spring.tail(floor) else {
                    panic!("finite")
                };
                let mut strike = |x: &[f32]| {
                    spring.reset();
                    run(&mut spring, x, 480)
                };
                let h = strike(&tutti_dsp_fixtures::impulse::<f32>(2 * tail.get() + 1));
                if floor == TAIL_FLOOR && (decay, length, dispersion) == (0.3, 0.02, 0.25) {
                    // The input signed for the undispersed figure rings on past it.
                    let worst = tutti_dsp_fixtures::ring_longest_input(&h[0], 2_927, tail.get());
                    let mut padded = worst.clone();
                    padded.resize(2 * tail.get() + 2_927, 0.0);
                    let out = strike(&padded);
                    let last = out[0].iter().rposition(|y| y.abs() > 1e-3).unwrap();
                    assert!(last >= worst.len() + 2_927, "{last}");
                    assert!(last < worst.len() + tail.get(), "{last}");
                }
                tutti_dsp_fixtures::assert_tail_covers_worst_input(
                    &format!("{decay} s {length} s dispersion {dispersion} {floor:?}"),
                    &[&h[0]],
                    tail.get(),
                    floor,
                    tail.get(),
                    strike,
                );
            }
        }
    }
}

/// Two channels of noise, `frames` long, planar.
fn planar_noise(frames: usize, seed: u64) -> Vec<f32> {
    let one: Vec<f32> = noise(frames, seed).iter().map(|&v| v as f32).collect();
    let two: Vec<f32> = noise(frames, seed + 1).iter().map(|&v| v as f32).collect();
    one.into_iter().chain(two).collect()
}

/// `spring` fed `burst` frames of noise and then silence in blocks of 480 frames: the frames of
/// silence until [`SpringReverb::is_at_rest`], which it is not at the burst's end. `None` if it is not
/// within `limit`.
fn frames_to_rest(spring: &mut SpringReverb<f32>, burst: usize, limit: usize) -> Option<usize> {
    run(spring, &planar_noise(burst, 21), 480);
    assert!(!spring.is_at_rest());
    let silence = vec![0.0f32; 2 * 480];
    for blocks in 0..=limit / 480 {
        if spring.is_at_rest() {
            return Some(blocks * 480);
        }
        let out = run(spring, &silence, 480);
        assert!(out.iter().all(|c| c.iter().all(|y| y.is_finite())));
    }
    None
}

/// At its longest decay, with the tone off and full dispersion, a spring comes to rest after the sound
/// stops: the slowest trip falls 60 dB in a decay time, so from a full-scale burst to the level of
/// `negligible()` (1e-19, 380 dB under full scale) takes 380 / 60 decay times, a quarter more for the
/// loop's own gain over the input's and the burst's, and the line to empty. At 16 kHz with the decay of
/// 2 s that is 6.33 * 2 * 1.25 * 16000 + 2 lines (about 15.8 s of silence and the lines); the figure
/// is the same in decay times at 48 kHz.
#[test]
fn a_spring_at_its_longest_decay_comes_to_rest() {
    flush_denormals::with_no_denormals(|| {
        let rate = SampleRate::new(16_000.0).unwrap();
        let top = MaxDecay::new(Seconds::new(2.0)).unwrap();
        let l = layout(20, 0.03, 2).with_max_decay(top);
        let mut spring = fresh_spring::<f32>(&l, rate, &controls(2.0, 20_000.0, 1.0));
        assert!(spring.is_at_rest(), "a new spring");
        let limit = (380.0 / 60.0 * 2.0 * 1.25 * rate.get()) as usize + 2 * spring.length;
        let landed = frames_to_rest(&mut spring, 2_000, limit);
        assert!(landed.is_some(), "not at rest in {limit} frames");
        // At rest silence stays silence, to the bit, and the state stays 0.
        let out = run(&mut spring, &vec![0.0f32; 2 * 4_800], 480);
        assert!(out.iter().all(|c| c.iter().all(|y| y.to_bits() == 0)));
        assert!(spring.is_at_rest());
        // Sound makes it not at rest and reset makes it at rest again.
        run(&mut spring, &vec![1.0f32; 2 * 64], 64);
        assert!(!spring.is_at_rest());
        spring.reset();
        assert!(spring.is_at_rest());
    });
}

/// A spring that skipped the silence after it came to rest (`advance` by the frames, the lines, the
/// cascades and the tone untouched) renders a sound that returns to the bit what one that ran the
/// silence renders, with the controls moving and the silence not a whole count of chunks.
#[test]
fn a_spring_that_skipped_its_rest_renders_the_bits_of_one_that_ran_it() {
    flush_denormals::with_no_denormals(|| {
        let rate = SampleRate::new(16_000.0).unwrap();
        let top = MaxDecay::new(Seconds::new(0.5)).unwrap();
        let l = layout(12, 0.01, 2).with_max_decay(top);
        let fresh_spring = || fresh_spring::<f32>(&l, rate, &controls(0.5, 3_000.0, 0.8));
        let burst = planar_noise(700, 5);
        let again = planar_noise(3_000, 6);
        // A new control reaches the skipped one as it reaches the other.
        let c2 = controls(0.3, 1_000.0, 0.2);
        let (mut ran, mut skipped) = (fresh_spring(), fresh_spring());
        for s in [&mut ran, &mut skipped] {
            run(s, &burst, 480);
        }
        let silence = 150_000 + 17;
        let mut at_rest = None;
        for done in (0..silence).step_by(32) {
            if skipped.is_at_rest() {
                at_rest = Some(done);
                break;
            }
            run(&mut skipped, &[0.0f32; 64], 32);
        }
        let at_rest = at_rest.expect("it comes to rest");
        assert!(at_rest < silence);
        run(&mut ran, &vec![0.0f32; 2 * silence], 480);
        assert!(ran.is_at_rest());
        skipped.advance(Samples::new(silence - at_rest));
        for s in [&mut ran, &mut skipped] {
            s.retarget(&c2).unwrap();
        }
        let want = bits(&run(&mut ran, &again, 480));
        assert_eq!(bits(&run(&mut skipped, &again, 480)), want);
        assert!(
            want.iter().flatten().any(|&b| f32::from_bits(b) != 0.0),
            "it sounds"
        );
    });
}

/// Each state the next frame reads, alone, makes a spring not at rest: in each channel the line, every
/// all-pass of both cascades and the tone filter.
#[test]
fn any_one_state_of_a_spring_with_sound_in_it_is_not_at_rest() {
    let l = layout(6, 0.01, 2);
    let at_rest = fresh_spring::<f32>(&l, RATE, &controls(0.5, 2_000.0, 0.5));
    assert!(at_rest.is_at_rest());
    for c in 0..2 {
        let mut s = at_rest.clone();
        s.springs[c].line.push(1.0);
        assert!(!s.is_at_rest(), "the line of channel {c}");
        let mut s = at_rest.clone();
        s.springs[c].tone = OnePoleState::new(1e-3);
        assert!(!s.is_at_rest(), "the tone of channel {c}");
        for i in 0..at_rest.springs[c].low.len() {
            let mut s = at_rest.clone();
            s.springs[c].low[i].tick(1.0);
            assert!(!s.is_at_rest(), "low all-pass {i} of channel {c}");
        }
        for i in 0..at_rest.springs[c].high.len() {
            let mut s = at_rest.clone();
            s.springs[c].high[i].tick(1.0);
            assert!(!s.is_at_rest(), "high all-pass {i} of channel {c}");
        }
    }
}

/// `advance` takes constant time: half of every frame count there is comes back, which a walk of the
/// chunks would not.
#[test]
fn advance_of_any_count_returns() {
    let mut s = fresh_spring::<f32>(&layout(20, 0.01, 2), RATE, &controls(2.0, 4_000.0, 1.0));
    s.retarget(&controls(0.4, 1_000.0, 0.2)).unwrap();
    s.advance(Samples::new(usize::MAX / 2));
    s.advance(Samples::new(usize::MAX / 2));
}

/// `reset` clears the signal and ends the ramps: a reverb that ran sound, was reset and skipped is
/// one that ran as many frames of silence and jumped to its target where the reset fell, bit for
/// bit, wherever in a chunk that is.
#[test]
fn reset_keeps_the_frames_the_chunks_fall_on() {
    let x: Vec<f64> = noise(6_000, 6).to_vec();
    for (sound, skipped) in [(17, 0), (61, 5), (17, 43), (61, 3_001)] {
        let moving = || {
            let mut r =
                fresh_spring::<f64>(&layout(20, 0.01, 2), RATE, &controls(2.0, 4_000.0, 1.0));
            r.retarget(&controls(0.4, 1_000.0, 0.2))
                .unwrap_or_else(|_| panic!("the controls"));
            r
        };
        let mut ran = moving();
        run(&mut ran, &vec![0.0; 2 * sound], 480);
        ran.jump_to_target();
        run(&mut ran, &vec![0.0; 2 * skipped], 480);
        let mut reset = moving();
        run(&mut reset, &x[..2 * sound], 480);
        reset.reset();
        reset.advance(Samples::new(skipped));
        assert_eq!(
            run(&mut reset, &x, 480),
            run(&mut ran, &x, 480),
            "{sound} {skipped}"
        );
    }
}

/// The springs filled at a long decay are still full when the decay is made short, so the figure
/// after the ramp still counts from the long one, until they are silent. The figure of 0.2 s alone
/// is short of the ring-out of what 60 s left.
#[test]
fn the_tail_counts_what_an_earlier_longer_decay_left_in_the_springs() {
    let l = layout(1, 0.03, 1).with_max_decay(MaxDecay::new(Seconds::new(60.0)).unwrap());
    for (from, to) in [
        (controls(60.0, 20_000.0, 0.0), controls(0.2, 20_000.0, 0.0)),
        (controls(5.0, 500.0, 1.0), controls(0.2, 20_000.0, 0.0)),
    ] {
        let mut spring = fresh_spring::<f64>(&l, RATE, &from);
        run(&mut spring, &vec![1.0; 2_500_000], 512);
        let before = FLOORS.map(|floor| spring.tail(floor));
        spring.retarget(&to).unwrap();
        assert_eq!(FLOORS.map(|floor| spring.tail_at(&to, floor)), before);
        run(&mut spring, &[1.0; 2_000], 512);
        let stated = FLOORS.map(|floor| spring.tail(floor));
        assert_covers("decay", stated, |x| run(&mut spring, x, 512));
        assert_eq!(stated, before);
        let fresh = fresh_spring::<f64>(&l, RATE, &to).tail(TAIL_FLOOR);
        // Fed at the long decay again, then one block of silence at whose end the springs are at
        // rest; then input again.
        spring.retarget(&from).unwrap();
        run(&mut spring, &[1.0; 4_000], 512);
        spring.retarget(&to).unwrap();
        flush_denormals::with_no_denormals(|| {
            run(&mut spring, &vec![0.0; 2_000_000], 2_000_000);
        });
        assert!(spring.is_at_rest());
        assert_eq!(spring.tail(TAIL_FLOOR), fresh);
        run(&mut spring, &[1.0; 8], 8);
        assert_eq!(spring.tail(TAIL_FLOOR), fresh);
    }
}
