use tutti_units::Phase;

use super::*;
use crate::PhaserLayoutError;
use tutti_dsp_fixtures::{
    assert_tail_covers, channel, dtft, dtft_magnitude, impulse, noise, render, tail_stimuli,
};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_units::Db;

const RATE: SampleRate = SampleRate::HZ_48000;

fn stages(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).unwrap()
}

fn range(min: f64, max: f64) -> SweepRange {
    SweepRange::new(Hz::new(min), Hz::new(max)).unwrap()
}

fn controls(rate: f64, depth: f64, feedback: f64) -> PhaserControls {
    PhaserControls {
        rate: Hz::new(rate),
        depth: Normalized::new(depth).unwrap(),
        feedback: Feedback::new(feedback).unwrap(),
    }
}

fn build(
    width: ChannelCount,
    n: usize,
    range: SweepRange,
    controls: &PhaserControls,
) -> Phaser<f64> {
    Phaser::new(
        &PhaserLayout::new(width, RATE, stages(n), range, Samples::new(240))
            .unwrap()
            .with_spread(Phase::new(0.25).unwrap()),
        controls,
    )
}

fn run(phaser: &mut Phaser<f64>, input: &[f64], cut: usize) -> Vec<f64> {
    render(phaser.width(), phaser.width(), input, cut, |_, block| {
        phaser.process(block).unwrap()
    })
}

/// A phaser at a frozen break frequency: the range is one frequency, so the LFO has nothing to move.
fn frozen(n: usize, break_frequency: f64, feedback: f64) -> Phaser<f64> {
    build(
        ChannelCount::MONO,
        n,
        range(break_frequency, break_frequency),
        &controls(0.5, 1.0, feedback),
    )
}

/// The notch frequencies of `n` all-pass stages of the break frequency `f`, from the phase `-2 N
/// atan(tan(w/2) / g)` of the chain passing the odd multiples of a half turn: `tan(pi f_m / fs) = g
/// tan((2m + 1) pi / (2N))` with `g = tan(pi f / fs)`, `m = 0 .. floor(N / 2)`.
fn notches(n: usize, break_frequency: f64) -> Vec<f64> {
    let g = (core::f64::consts::PI * break_frequency / RATE.get()).tan();
    (0..n / 2)
        .map(|m| {
            let odd = (2 * m + 1) as f64;
            RATE.get() / core::f64::consts::PI
                * (g * (odd * core::f64::consts::PI / (2.0 * n as f64)).tan()).atan()
        })
        .collect()
}

/// The sum of the direct and the wet signal of a frozen phaser of `n` stages: its impulse response.
fn dry_plus_wet(n: usize, break_frequency: f64) -> Vec<f64> {
    let mut phaser = frozen(n, break_frequency, 0.0);
    let mut h = run(&mut phaser, &impulse::<f64>(2_000), 500);
    h[0] += 1.0;
    h
}

/// Two stages put their one notch at the break frequency itself: each stage is a quarter turn behind
/// there, so the pair is a half turn behind and cancels the direct signal.
#[test]
fn two_stages_notch_at_the_break_frequency() {
    for f in [300.0, 1_000.0, 5_000.0] {
        let h = dry_plus_wet(2, f);
        let w = core::f64::consts::TAU * f / RATE.get();
        assert!(dtft_magnitude(&h, w) < 1e-9, "{f} Hz");
        assert!((notches(2, f)[0] - f).abs() < 1e-9);
    }
}

/// `N` stages have `floor(N / 2)` notches, at the frequencies the break frequency gives: the sum is
/// zero at each, and the phase of the wet signal, followed over a fine grid of the whole band, passes
/// an odd multiple of a half turn exactly there and nowhere else.
#[test]
fn a_phaser_of_n_stages_has_n_over_two_notches_where_its_break_frequency_puts_them() {
    for n in [2, 4, 6, 8] {
        for f in [500.0, 2_000.0] {
            let h = dry_plus_wet(n, f);
            let at = notches(n, f);
            assert_eq!(at.len(), n / 2);
            for &notch in &at {
                let w = core::f64::consts::TAU * notch / RATE.get();
                assert!(
                    dtft_magnitude(&h, w) < 1e-8,
                    "{n} stages at {f} Hz: no notch at {notch} Hz"
                );
            }
            // The wet signal's phase, unwrapped, and where it passes `-(2m + 1) pi`.
            let mut wet = h.clone();
            wet[0] -= 1.0;
            let grid = 4_000;
            let step = RATE.get() / 2.0 / grid as f64;
            let (mut phase, mut previous) = (0.0f64, 0.0f64);
            let mut found = Vec::new();
            for i in 1..=grid {
                let (re, im) = dtft(&wet, core::f64::consts::PI * i as f64 / grid as f64);
                let mut next = im.atan2(re);
                while next > previous + core::f64::consts::PI {
                    next -= core::f64::consts::TAU;
                }
                while next < previous - core::f64::consts::PI {
                    next += core::f64::consts::TAU;
                }
                let odd = |p: f64| ((-p / core::f64::consts::PI + 1.0) / 2.0).floor();
                if odd(phase + (next - previous)) > odd(phase) {
                    found.push(i as f64 * step);
                }
                phase += next - previous;
                previous = next;
            }
            assert_eq!(found.len(), n / 2, "{n} stages at {f} Hz: {found:?}");
            for (&hz, &notch) in found.iter().zip(&at) {
                assert!((hz - notch).abs() <= step, "{hz} against {notch}");
            }
        }
    }
}

/// A chain of all-passes has gain 1 at every frequency, with no feedback.
#[test]
fn the_wet_signal_has_unit_gain_at_every_frequency() {
    let mut phaser = frozen(5, 1_500.0, 0.0);
    let h = run(&mut phaser, &impulse::<f64>(2_000), 500);
    for i in 0..=64 {
        let w = core::f64::consts::PI * i as f64 / 64.0;
        assert!((dtft_magnitude(&h, w) - 1.0).abs() < 1e-9, "{w}");
    }
}

/// The audio-rate sweep: the break frequency is moved across the whole band every few frames, by an LFO
/// at 1, 12 and 23.9 kHz. With no feedback each stage's state is a contraction (`|s'| <= (1 - c^2)|x| +
/// |c||s|`), so the output of the chain of `N` stages is under `(1 + 2 c_max)^N` times the peak of its input,
/// whatever the order of the coefficients.
#[test]
fn the_sweep_is_bounded_at_audio_rate() {
    let r = range(20.0, 21_600.0);
    let c_max = {
        let g = |f: f64| (core::f64::consts::PI * f / RATE.get()).tan();
        let c = |f: f64| ((g(f) - 1.0) / (g(f) + 1.0)).abs();
        c(20.0).max(c(21_600.0))
    };
    let x = noise(48_000, 9);
    let peak = x.iter().fold(0.0f64, |p, v| p.max(v.abs()));
    for lfo in [1_000.0, 12_000.0, 23_900.0] {
        for n in [1, 4, 8] {
            let mut phaser = build(ChannelCount::MONO, n, r, &controls(lfo, 1.0, 0.0));
            let y = run(&mut phaser, &x, 480);
            let top = y.iter().fold(0.0f64, |p, v| p.max(v.abs()));
            let bound = (1.0 + 2.0 * c_max).powi(n as i32) * peak;
            assert!(top <= bound, "{lfo} Hz, {n} stages: {top} over {bound}");
            assert!(top.is_finite());
        }
    }
}

fn energy(x: &[f64]) -> f64 {
    x.iter().map(|v| v * v).sum()
}

/// A frozen phaser is the chain of `n` `FirstOrder::allpass` sections of that break frequency (the
/// stage's own equality with it is `section`'s test): the chain is wired in series, one state each.
#[test]
fn a_frozen_phaser_is_a_series_of_first_order_all_passes() {
    let x = noise(4_000, 5);
    for (n, f) in [(1, 800.0), (4, 300.0), (6, 7_000.0)] {
        let mut phaser = frozen(n, f, 0.0);
        let y = run(&mut phaser, &x, 333);
        let section = FirstOrder::<f64>::allpass(Hz::new(f), RATE).unwrap();
        let mut states = vec![Default::default(); n];
        let want: Vec<f64> = x
            .iter()
            .map(|&x| states.iter_mut().fold(x, |v, s| section.tick(s, v)))
            .collect();
        tutti_dsp_fixtures::assert_close(&y, &want, 1e-12);
    }
}

/// The loop's feedback gain is the transfer function `H = A / (1 - g z^-1 A)` of the frozen chain `A`,
/// whose stages are 1 at DC and -1 at Nyquist: so `H(1) = 1 / (1 - g)` for every chain, and
/// `H(-1) = 1 / (1 + g)` for an even chain and `-1 / (1 - g)` for an odd one. A feedback of half the
/// gain would give `1 / (1 - g / 2)` at DC.
#[test]
fn the_feedback_gain_is_the_loop_the_transfer_function_says() {
    for n in [1, 2, 3, 4] {
        for g in [0.3, 0.6, 0.9] {
            let mut phaser = frozen(n, 1_500.0, g);
            let h = run(&mut phaser, &impulse::<f64>(40_000), 4_000);
            let (dc, dc_im) = dtft(&h, 0.0);
            let (ny, ny_im) = dtft(&h, core::f64::consts::PI);
            let want_ny = if n % 2 == 0 {
                1.0 / (1.0 + g)
            } else {
                -1.0 / (1.0 - g)
            };
            assert!(
                (dc - 1.0 / (1.0 - g)).abs() < 1e-9 && dc_im.abs() < 1e-9,
                "{n} stages, g {g}: DC {dc}"
            );
            assert!(
                (ny - want_ny).abs() < 1e-9 && ny_im.abs() < 1e-9,
                "{n} stages, g {g}: Nyquist {ny}"
            );
        }
    }
}

/// With no feedback the chain never gains energy, whatever the sweep: a stage is a rotation of its
/// input and state, so what leaves is at most what came in.
#[test]
fn a_swept_chain_never_gains_energy_at_audio_rate() {
    let r = range(20.0, 21_600.0);
    let x = noise(48_000, 9);
    for lfo in [1.0, 1_000.0, 12_000.0, 23_900.0] {
        for n in [1, 4, 8, 12] {
            let mut phaser = build(ChannelCount::MONO, n, r, &controls(lfo, 1.0, 0.0));
            let y = run(&mut phaser, &x, 480);
            assert!(
                energy(&y) <= energy(&x) * (1.0 + 1e-12),
                "{lfo} Hz, {n} stages"
            );
        }
    }
}

/// The swept loop is the operator `g z^-1 A` with `A` a contraction, so the energy of its output is
/// at most `1 / (1 - g)` of the input's, for the greatest feedback, at every sweep rate and chain length.
#[test]
fn the_swept_loop_is_bounded_at_audio_rate() {
    let r = range(20.0, 21_600.0);
    let g = Feedback::MAX_STABLE.get();
    let x = noise(96_000, 11);
    for lfo in [0.5, 50.0, 1_000.0, 12_000.0, 23_900.0] {
        for n in [2, 4, 8, 12] {
            let mut phaser = build(ChannelCount::MONO, n, r, &controls(lfo, 1.0, g));
            let y = run(&mut phaser, &x, 480);
            let (out, bound) = (energy(&y).sqrt(), energy(&x).sqrt() / (1.0 - g));
            assert!(
                out <= bound * (1.0 + 1e-9),
                "{lfo} Hz, {n} stages: {out} over {bound}"
            );
        }
    }
}

/// The default range is a range (`default()` is `DEFAULT`), and it is a band a phaser can be built to at
/// every rate from 11.025 kHz up: its bottom is above 0 Hz and its top below Nyquist.
#[test]
fn the_default_sweep_range_is_inside_the_band_at_every_supported_rate() {
    assert_eq!(SweepRange::default(), SweepRange::DEFAULT);
    for rate in [11_025.0, 22_050.0, 44_100.0, 48_000.0, 96_000.0, 192_000.0] {
        let rate = SampleRate::new(rate).unwrap();
        let (min, max) = (SweepRange::DEFAULT.min(), SweepRange::DEFAULT.max());
        assert!(
            min.get() > 0.0 && max < Hz::new(rate.get() / 2.0),
            "{rate:?}"
        );
        let _ = Phaser::<f32>::new(
            &PhaserLayout::new(
                ChannelCount::MONO,
                rate,
                stages(4),
                SweepRange::DEFAULT,
                Samples::new(16),
            )
            .unwrap(),
            &PhaserControls::DEFAULT,
        );
    }
}

#[test]
fn a_sweep_range_refuses_what_it_cannot_sweep() {
    let new = |a: f64, b: f64| SweepRange::new(Hz::new(a), Hz::new(b));
    assert!(new(200.0, 4_000.0).is_ok() && new(500.0, 500.0).is_ok());
    assert!(matches!(
        new(f64::NAN, 1.0),
        Err(SweepRangeError::NotFinite { .. })
    ));
    assert!(matches!(
        new(1.0, f64::INFINITY),
        Err(SweepRangeError::NotFinite { .. })
    ));
    assert!(matches!(
        new(0.0, 1.0),
        Err(SweepRangeError::NotPositive(_))
    ));
    assert!(matches!(
        new(-5.0, 1.0),
        Err(SweepRangeError::NotPositive(_))
    ));
    assert!(matches!(new(2.0, 1.0), Err(SweepRangeError::Order { .. })));
}

/// A top above the ceiling (90 percent of Nyquist, 21.6 kHz at 48 kHz) is refused with the ceiling it
/// was clamped to, and the ceiling itself is taken.
#[test]
fn a_range_with_its_top_above_the_ceiling_is_refused() {
    let layout = |top: f64| {
        PhaserLayout::new(
            ChannelCount::MONO,
            RATE,
            stages(4),
            range(100.0, top),
            Samples::new(16),
        )
    };
    let ceiling = SweepRange::ceiling(RATE);
    assert_eq!(ceiling, Hz::new(21_600.0));
    for top in [21_600.5, 23_999.0, 24_000.0, 30_000.0] {
        assert_eq!(
            layout(top).unwrap_err(),
            PhaserLayoutError::TooHigh {
                max: Hz::new(top),
                ceiling
            },
            "{top}"
        );
    }
    assert!(layout(21_600.0).is_ok());
}

/// At the ceiling the phaser's tail is bounded by the figure the type's docs derive: `ln(floor (1 - g)) /
/// ln(g)` trips of the frame of the loop and `N` stage delays (the larger of `1 / tan(pi f / fs)` at the
/// bottom and `tan(pi f / fs)` at the top), and `N` stage ring-outs of `ln(floor) / ln|c|` frames; the
/// stage's own tail errs a few frames long, which the 0.1 percent allows.
#[test]
fn the_tail_at_the_ceiling_is_the_derived_bound() {
    for floor in [TAIL_FLOOR, Db::new(-120.0)] {
        let level = floor.to_amplitude().get();
        let n = 12;
        let (bottom, top) = (1_000.0, SweepRange::ceiling(RATE).get());
        let g = Feedback::MAX_STABLE;
        let phaser = Phaser::<f64>::new(
            &PhaserLayout::new(
                ChannelCount::MONO,
                RATE,
                stages(n),
                range(bottom, top),
                Samples::new(16),
            )
            .unwrap(),
            &PhaserControls::DEFAULT,
        );
        let tan = |f: f64| (core::f64::consts::PI * f / RATE.get()).tan();
        let delay = (1.0 / tan(bottom)).max(tan(top));
        let trips = ((level * (1.0 - g.get())).ln() / g.get().ln()).ceil();
        let radius = |f: f64| ((tan(f) - 1.0) / (tan(f) + 1.0)).abs();
        let ring = (level.ln() / radius(bottom).max(radius(top)).ln()).ceil() + 2.0;
        let bound = (1.0 + trips) * (1.0 + n as f64 * delay) + n as f64 * ring;
        let Tail::Finite(tail) = phaser.tail_ceiling(g, floor) else {
            panic!("a phaser at the ceiling has a finite tail")
        };
        assert!(
            (tail.get() as f64) <= 1.001 * bound && (tail.get() as f64) >= 0.5 * bound,
            "{floor:?}: {} against {bound}",
            tail.get()
        );
    }
}

#[test]
fn any_cut_of_the_blocks_renders_the_same_bits() {
    let input = tutti_dsp_fixtures::planar(2, 3_000);
    let mut renders = Vec::new();
    for cut in [1, 7, 64, 3_000] {
        let mut phaser = build(
            ChannelCount::STEREO,
            4,
            SweepRange::DEFAULT,
            &controls(0.3, 0.2, 0.1),
        );
        phaser.retarget(&controls(40.0, 1.0, 0.9));
        renders.push(run(&mut phaser, &input, cut));
    }
    for other in &renders[1..] {
        assert!(
            renders[0]
                .iter()
                .zip(other)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
}

#[test]
fn a_block_of_another_width_is_refused() {
    let mut phaser = build(
        ChannelCount::STEREO,
        2,
        SweepRange::DEFAULT,
        &PhaserControls::DEFAULT,
    );
    let input = [0.0f64; 8];
    let mut output = [0.0f64; 8];
    let mut block = Block::new(
        tutti_buffers::Planes::new(&input, ChannelCount::MONO).unwrap(),
        tutti_buffers::PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
    )
    .unwrap();
    assert!(phaser.process(&mut block).is_err());
}

#[test]
fn a_rate_that_is_not_finite_is_not_taken() {
    let x = noise(2_000, 2);
    let mut a = build(
        ChannelCount::MONO,
        4,
        SweepRange::DEFAULT,
        &PhaserControls::DEFAULT,
    );
    let mut b = a.clone();
    b.retarget(&PhaserControls {
        rate: Hz::new(f64::NAN),
        ..PhaserControls::DEFAULT
    });
    assert_eq!(run(&mut a, &x, 100), run(&mut b, &x, 100));
}

/// A NaN or an infinity in the input drops the channel's chain with it after the block: the next block
/// of silence is silent, where a feedback loop would carry it for ever.
#[test]
fn a_non_finite_input_does_not_latch() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for feedback in [0.0, 0.7] {
            let mut phaser = build(
                ChannelCount::STEREO,
                4,
                SweepRange::DEFAULT,
                &controls(2.0, 1.0, feedback),
            );
            let mut poisoned = vec![0.25f64; 2 * 400];
            poisoned[100] = bad;
            let first = run(&mut phaser, &poisoned, 400);
            assert!(first[..400].iter().any(|y| !y.is_finite()));
            assert!(first[400..].iter().all(|y| y.is_finite()));
            let after = run(&mut phaser, &vec![0.0; 2 * 3_000], 400);
            let after = channel(&after, ChannelCount::STEREO, 0);
            let at = after.iter().position(|y| *y != 0.0);
            assert!(
                at.is_none(),
                "{bad} with feedback {feedback} latched at {at:?}"
            );
        }
    }
}

/// The tail covers the ring-out: past it every frame is under the floor of what the render carried.
#[test]
fn the_tail_covers_the_ring_out() {
    let cases = [
        (2, range(200.0, 4_000.0), controls(0.5, 1.0, 0.0)),
        (4, range(200.0, 4_000.0), controls(0.5, 1.0, 0.5)),
        (6, range(100.0, 2_000.0), controls(3.0, 0.5, 0.9)),
        (4, range(1_000.0, 20_000.0), controls(200.0, 1.0, 0.95)),
        (
            4,
            range(200.0, 4_000.0),
            controls(30.0, 1.0, Feedback::MAX_STABLE.get()),
        ),
    ];
    for floor in [TAIL_FLOOR, Db::new(-120.0)] {
        for (n, r, c) in &cases {
            let mut phaser = Phaser::<f32>::new(
                &PhaserLayout::new(
                    ChannelCount::STEREO,
                    RATE,
                    stages(*n),
                    *r,
                    Samples::new(240),
                )
                .unwrap()
                .with_spread(Phase::new(0.25).unwrap()),
                c,
            );
            let Tail::Finite(tail) = phaser.tail(floor) else {
                panic!("a phaser rings for ever")
            };
            for (name, input) in tail_stimuli(4_000) {
                phaser.reset();
                let frames = input.len() + tail.get() + 2_000;
                let planar: Vec<f32> = (0..2)
                    .flat_map(|_| {
                        input
                            .iter()
                            .copied()
                            .chain(core::iter::repeat_n(0.0, frames - input.len()))
                    })
                    .collect();
                let y = render(
                    ChannelCount::STEREO,
                    ChannelCount::STEREO,
                    &planar,
                    512,
                    |_, b| phaser.process(b).unwrap(),
                );
                for ch in 0..2 {
                    assert_tail_covers(
                        &format!("{n} stages {name} {c:?} {floor:?}"),
                        &input,
                        tail.get(),
                        floor,
                        &[channel(&y, ChannelCount::STEREO, ch)],
                    );
                }
            }
        }
    }
}

/// The ceiling is the tail at the greatest feedback the node allows, whatever the feedback is now: it
/// is the tail of a phaser aimed at that feedback and is no shorter than the tail at any lower one.
#[test]
fn the_ceiling_is_the_tail_at_the_greatest_feedback() {
    let r = range(200.0, 4_000.0);
    let low = build(ChannelCount::MONO, 4, r, &controls(0.5, 1.0, 0.2));
    for max in [0.2, 0.7, Feedback::MAX_STABLE.get()] {
        let aimed = build(ChannelCount::MONO, 4, r, &controls(0.5, 1.0, max));
        assert_eq!(
            low.tail_ceiling(Feedback::new(max).unwrap(), TAIL_FLOOR),
            aimed.tail(TAIL_FLOOR),
            "{max}"
        );
    }
    let ceiling = low.tail_ceiling(Feedback::MAX_STABLE, TAIL_FLOOR);
    assert_eq!(Tail::max(low.tail(TAIL_FLOOR), ceiling), ceiling);
    assert_ne!(low.tail(TAIL_FLOOR), ceiling);
}

/// The stages are the width of the phaser, and a phaser has no latency.
#[test]
fn a_phaser_reports_its_shape() {
    let phaser = build(
        ChannelCount::STEREO,
        6,
        SweepRange::DEFAULT,
        &PhaserControls::DEFAULT,
    );
    assert_eq!(
        (phaser.width(), phaser.stages().get(), phaser.latency()),
        (ChannelCount::STEREO, 6, Latency::ZERO)
    );
}

/// `tail_at` is the tail after taking the controls, read without taking them: it grows with the
/// feedback asked for and, from a loud setting, stays at the one the ramp is leaving.
#[test]
fn tail_at_is_the_tail_after_retarget_and_changes_nothing() {
    let r = range(200.0, 4_000.0);
    let (quiet, loud) = (controls(0.5, 0.5, 0.2), controls(0.5, 0.5, 0.9));
    for (from, to) in [(quiet, loud), (loud, quiet), (loud, loud)] {
        let mut phaser = build(ChannelCount::STEREO, 4, r, &from);
        let before = phaser.tail(TAIL_FLOOR);
        let asked = phaser.tail_at(&to, TAIL_FLOOR);
        assert_eq!(phaser.tail(TAIL_FLOOR), before, "asking changes nothing");
        phaser.retarget(&to);
        assert_eq!(phaser.tail(TAIL_FLOOR), asked);
    }
    let phaser = build(ChannelCount::MONO, 4, r, &quiet);
    let (Tail::Finite(low), Tail::Finite(high)) = (
        phaser.tail_at(&quiet, TAIL_FLOOR),
        phaser.tail_at(&loud, TAIL_FLOOR),
    ) else {
        panic!("finite")
    };
    assert!(high > low);
    // Asked of a lower feedback while at a higher one, the ramp leaves the higher.
    let at_rest = build(ChannelCount::MONO, 4, r, &loud);
    assert_eq!(
        at_rest.tail_at(&quiet, TAIL_FLOOR),
        at_rest.tail(TAIL_FLOOR)
    );
}

/// With no feedback the tail is the first echo of the chain and the ring-out of each stage: the chain's
/// group delay at its largest, `1 / tan(pi f / fs)` frames a stage for a break frequency under a
/// quarter of the rate, plus one frame, and `n` times the ring-out of one stage to the floor. Removing
/// either term shortens it.
#[test]
fn the_tail_without_feedback_is_the_chain_delay_and_the_stage_ring_out() {
    for (floor, (n, f)) in [TAIL_FLOOR, Db::new(-120.0)]
        .into_iter()
        .flat_map(|fl| [(2usize, 300.0), (4, 300.0), (6, 1_000.0)].map(move |c| (fl, c)))
    {
        let phaser = frozen(n, f, 0.0);
        let Tail::Finite(tail) = phaser.tail(floor) else {
            panic!("finite")
        };
        let delay = 1.0 / (core::f64::consts::PI * f / RATE.get()).tan();
        let first = (1.0 + n as f64 * delay).ceil() as usize;
        let Tail::Finite(ring) = FirstOrder::<f64>::allpass(Hz::new(f), RATE)
            .unwrap()
            .tail(floor)
        else {
            panic!("finite")
        };
        assert_eq!(tail.get(), first + n * ring.get(), "{n} stages at {f} Hz");
        assert!(ring.get() > 0);
    }
}

/// `advance(n)` leaves the phaser where `n` frames of silence would, as far as its LFOs, its ramps and its
/// chains go: after noise that leaves the chains ringing and a depth still in flight, `advance(n)`
/// then a block renders the same bits as `n` silent frames then the block, on both channels (whose
/// LFOs sit a quarter turn apart), for `n` before, inside and after the ramps' flight.
#[test]
fn advance_is_the_silent_frames_it_stands_for() {
    let from = controls(0.7, 1.0, 0.5);
    let to = controls(1.3, 0.3, 0.2);
    let heard = noise(2 * 100, 1);
    let next = noise(2 * 2_000, 2);
    for n in [0usize, 1, 97, 150, 1_000, 48_000, 1_000_003] {
        let mut skipped = build(ChannelCount::STEREO, 4, SweepRange::DEFAULT, &from);
        skipped.retarget(&to);
        run(&mut skipped, &heard, 100);
        skipped.advance(Samples::new(n));
        let got = run(&mut skipped, &next, 2_000);

        let mut silent = build(ChannelCount::STEREO, 4, SweepRange::DEFAULT, &from);
        silent.retarget(&to);
        run(&mut silent, &heard, 100);
        silent.reset();
        run(&mut silent, &vec![0.0; 2 * n], 4_096);
        let want = run(&mut silent, &next, 2_000);

        assert!(
            got.iter()
                .zip(&want)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "advance({n})"
        );
        assert!(got.iter().any(|&v| v != 0.0));
    }
}

/// `advance` silences the chains even for no frames, and moves the LFOs: the same noise gives a
/// different output after a different advance.
#[test]
fn advance_silences_the_chains_and_moves_the_sweep() {
    let c = controls(0.7, 1.0, 0.5);
    let heard = noise(2 * 300, 3);
    let mut phaser = build(ChannelCount::STEREO, 4, SweepRange::DEFAULT, &c);
    run(&mut phaser, &heard, 100);
    phaser.advance(Samples::ZERO);
    let silence = run(&mut phaser, &vec![0.0; 2 * 500], 500);
    assert!(silence.iter().all(|&v| v == 0.0));

    let probe = noise(2 * 1_000, 4);
    let mut a = build(ChannelCount::STEREO, 4, SweepRange::DEFAULT, &c);
    let mut b = a.clone();
    a.advance(Samples::new(10_000));
    b.advance(Samples::new(20_000));
    assert_ne!(run(&mut a, &probe, 1_000), run(&mut b, &probe, 1_000));
}

/// The cases of the worst-input test: the stages, the range, the controls and how many frames before
/// the first frame past the tail the input reaches (tens of trips of the loop where the feedback is
/// high, which is most of the sum of the echoes).
fn worst_input_cases() -> [(usize, SweepRange, PhaserControls, usize); 5] {
    [
        (2, range(200.0, 4_000.0), controls(0.5, 1.0, 0.0), 250),
        (4, range(200.0, 4_000.0), controls(0.5, 1.0, 0.5), 300),
        (4, range(2_000.0, 4_000.0), controls(3.0, 1.0, 0.7), 500),
        (2, range(2_000.0, 4_000.0), controls(30.0, 1.0, 0.9), 600),
        (
            1,
            range(4_000.0, 8_000.0),
            controls(40.0, 1.0, Feedback::MAX_STABLE.get()),
            200,
        ),
    ]
}

/// The tail covers the worst input a peak allows: the input signed as the response of the first frame
/// past the tail to each input frame (the sweep moves the response with the frame). An input of one
/// sign adds every echo, so the sum of the echoes `g^n / (1 - g)` is in the frame the tail is read at:
/// the cases run to the feedback's maximum, and the sweep is on (the rates are many cycles over the
/// tail).
fn assert_tail_covers_worst_input(floor: Db) {
    for (n, r, c, length) in worst_input_cases() {
        let layout =
            PhaserLayout::new(ChannelCount::MONO, RATE, stages(n), r, Samples::new(240)).unwrap();
        let Tail::Finite(tail) = Phaser::<f32>::new(&layout, &c).tail(floor) else {
            panic!("a phaser rings for ever")
        };
        tutti_dsp_fixtures::assert_tail_covers_probed_worst_input(
            &format!("{n} stages {c:?} {floor:?}"),
            tail.get(),
            floor,
            length,
            |x: &[f32]| {
                let mut phaser = Phaser::<f32>::new(&layout, &c);
                vec![render(
                    ChannelCount::MONO,
                    ChannelCount::MONO,
                    x,
                    512,
                    |_, b| phaser.process(b).unwrap(),
                )]
            },
        );
    }
}

#[test]
fn the_tail_covers_the_input_signed_to_ring_longest() {
    assert_tail_covers_worst_input(TAIL_FLOOR);
}

#[test]
fn the_deep_tail_covers_the_input_signed_to_ring_longest() {
    assert_tail_covers_worst_input(Db::new(-120.0));
}
