use tutti_units::Phase;

use super::*;
use crate::PhaserLayoutError;
use tutti_buffers::{Planes, PlanesMut};
use tutti_dsp_fixtures::{
    assert_tail_covers, assert_tail_covers_probed_worst_input, channel, dtft, dtft_magnitude,
    impulse, noise, render,
};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_dsp_section::FirstOrder;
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

fn fresh_phaser(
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
    fresh_phaser(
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
            let mut phaser = fresh_phaser(ChannelCount::MONO, n, r, &controls(lfo, 1.0, 0.0));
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
            let mut phaser = fresh_phaser(ChannelCount::MONO, n, r, &controls(lfo, 1.0, 0.0));
            let y = run(&mut phaser, &x, 480);
            assert!(
                energy(&y) <= energy(&x) * (1.0 + 1e-12),
                "{lfo} Hz, {n} stages"
            );
        }
    }
}

/// The swept loop is the operator `g z^-1 A` with `A` a contraction, so the norm of its output is
/// at most `1 / (1 - g)` of the input's, for the greatest feedback, at every sweep rate and chain length.
#[test]
fn the_swept_loop_is_bounded_at_audio_rate() {
    let r = range(20.0, 21_600.0);
    let g = Feedback::MAX_STABLE.get();
    let x = noise(96_000, 11);
    for lfo in [0.5, 50.0, 1_000.0, 12_000.0, 23_900.0] {
        for n in [2, 4, 8, 12] {
            let mut phaser = fresh_phaser(ChannelCount::MONO, n, r, &controls(lfo, 1.0, g));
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

#[test]
fn any_cut_of_the_blocks_renders_the_same_bits() {
    let input = tutti_dsp_fixtures::planar(2, 3_000);
    let mut renders = Vec::new();
    for cut in [1, 7, 64, 3_000] {
        let mut phaser = fresh_phaser(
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
    let mut phaser = fresh_phaser(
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
    let mut a = fresh_phaser(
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
            let mut phaser = fresh_phaser(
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

/// The stages are the width of the phaser, and a phaser has no latency.
#[test]
fn a_phaser_reports_its_shape() {
    let phaser = fresh_phaser(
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
    for n in [1usize, 97, 150, 1_000, 48_000, 1_000_003] {
        let mut skipped = fresh_phaser(ChannelCount::STEREO, 4, SweepRange::DEFAULT, &from);
        skipped.retarget(&to);
        run(&mut skipped, &heard, 100);
        skipped.advance(Samples::new(n));
        let got = run(&mut skipped, &next, 2_000);

        let mut silent = fresh_phaser(ChannelCount::STEREO, 4, SweepRange::DEFAULT, &from);
        silent.retarget(&to);
        run(&mut silent, &heard, 100);
        silent.silence();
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

/// `advance` silences the chains even for one frame, and moves the LFOs: the same noise gives a
/// different output after a different advance.
#[test]
fn advance_silences_the_chains_and_moves_the_sweep() {
    let c = controls(0.7, 1.0, 0.5);
    let heard = noise(2 * 300, 3);
    let mut phaser = fresh_phaser(ChannelCount::STEREO, 4, SweepRange::DEFAULT, &c);
    run(&mut phaser, &heard, 100);
    phaser.advance(Samples::new(1));
    let silence = run(&mut phaser, &vec![0.0; 2 * 500], 500);
    assert!(silence.iter().all(|&v| v == 0.0));

    let probe = noise(2 * 1_000, 4);
    let mut a = fresh_phaser(ChannelCount::STEREO, 4, SweepRange::DEFAULT, &c);
    let mut b = a.clone();
    a.advance(Samples::new(10_000));
    b.advance(Samples::new(20_000));
    assert_ne!(run(&mut a, &probe, 1_000), run(&mut b, &probe, 1_000));
}

fn fresh_phaser_f32(n: usize, depth: f64, feedback: f64) -> Phaser<f32> {
    Phaser::new(
        &PhaserLayout::new(
            ChannelCount::STEREO,
            RATE,
            stages(n),
            SweepRange::DEFAULT,
            Samples::new(240),
        )
        .unwrap()
        .with_spread(Phase::new(0.25).unwrap()),
        &controls(0.7, depth, feedback),
    )
}

fn run32(phaser: &mut Phaser<f32>, input: &[f32]) -> Vec<f32> {
    render(phaser.width(), phaser.width(), input, 64, |_, block| {
        phaser.process(block).unwrap()
    })
}

/// The frames of silence a phaser of `n` stages with its sweep on takes to reach exact rest after a burst
/// of noise, under flush-to-zero, at feedback `g`.
fn frames_to_rest(n: usize, g: f64) -> (usize, Phaser<f32>) {
    flush_denormals::with_no_denormals(|| {
        let mut phaser = fresh_phaser_f32(n, 1.0, g);
        assert!(phaser.is_at_rest(), "a new phaser");
        let burst: Vec<f32> = noise(2 * 300, 5).iter().map(|&v| v as f32).collect();
        run32(&mut phaser, &burst);
        assert!(
            !phaser.is_at_rest(),
            "a phaser that has just heard noise rings"
        );
        let mut frames = 0;
        while !phaser.is_at_rest() {
            assert!(frames < 2_000_000, "{n} stages at {g}: still ringing");
            run32(&mut phaser, &[0.0f32; 128]);
            frames += 64;
        }
        (frames, phaser)
    })
}

/// A phaser's ring ends in exact rest, with the sweep on, at every feedback up to the highest: the
/// frames it takes are within the trips that bring the peak under `negligible` (`ln 1e-19 / ln g`),
/// each at its longest, one frame of the delay and the chain's group delay at the sweep's lowest
/// break frequency, and then stays at 0 for any silence.
#[test]
fn a_phaser_ring_reaches_exact_rest_at_every_feedback() {
    // The default range's lowest break frequency, `1 / tan(pi f / fs)` frames a stage, at most.
    let lowest = SweepRange::DEFAULT.min().get();
    let per_stage = 1.0 / (core::f64::consts::PI * lowest / 48_000.0).tan();
    for n in [2usize, 4] {
        for g in [0.5, 0.9, Feedback::MAX_STABLE.get()] {
            let (frames, mut phaser) = frames_to_rest(n, g);
            let trips = (f64::from(tutti_dsp_section::negligible::<f32>()).ln() / g.ln()).ceil();
            let bound = (trips * (1.0 + 2.0 * n as f64 * per_stage)) as usize + 4_000;
            assert!(
                frames <= bound,
                "{n} stages at {g}: {frames} against {bound}"
            );
            flush_denormals::with_no_denormals(|| {
                let silence = run32(&mut phaser, &[0.0f32; 2 * 1_000]);
                assert!(silence.iter().all(|v| v.to_bits() == 0));
            });
            assert!(phaser.is_at_rest());
        }
    }
}

/// A phaser that skipped the silence it was at rest for (`advance` moves the sweep and the ramps) gives the
/// bits of one that ran the silence, once sound returns.
#[test]
fn a_skipped_phaser_gives_the_bits_of_one_that_ran_the_silence() {
    flush_denormals::with_no_denormals(|| {
        let (_, mut ran) = frames_to_rest(4, 0.9);
        let mut skipped = ran.clone();
        let gap = 7_777usize;
        let mut left = gap;
        while left > 0 {
            let n = left.min(128);
            run32(&mut ran, &vec![0.0f32; 2 * n]);
            left -= n;
        }
        skipped.advance(Samples::new(gap));
        let back: Vec<f32> = noise(2 * 2_000, 8).iter().map(|&v| v as f32).collect();
        let (a, b) = (run32(&mut ran, &back), run32(&mut skipped, &back));
        assert!(a.iter().zip(&b).all(|(a, b)| a.to_bits() == b.to_bits()));
    });
}

/// A phaser is at rest when every chain and every feedback is: a sound in one channel ends it.
#[test]
fn a_phaser_is_at_rest_only_while_every_state_is_zero() {
    let mut phaser = fresh_phaser_f32(2, 0.5, 0.5);
    assert!(phaser.is_at_rest());
    let mut x = vec![0.0f32; 2 * 64];
    x[64 + 5] = 0.25;
    run32(&mut phaser, &x);
    assert!(!phaser.is_at_rest());
    phaser.reset();
    assert!(phaser.is_at_rest());
}

/// `advance` over no frames is no call at all: a phaser whose chains ring, with a depth in flight,
/// then renders the bits of one that was not advanced.
#[test]
fn advance_over_no_frames_changes_nothing() {
    let mut phaser = fresh_phaser(
        ChannelCount::STEREO,
        4,
        SweepRange::DEFAULT,
        &controls(0.7, 1.0, 0.5),
    );
    phaser.retarget(&controls(1.3, 0.3, 0.2));
    run(&mut phaser, &noise(2 * 100, 1), 100);
    let mut advanced = phaser.clone();
    advanced.advance(Samples::ZERO);
    let next = noise(2 * 2_000, 2);
    let want = run(&mut phaser, &next, 2_000);
    let got = run(&mut advanced, &next, 2_000);
    assert!(
        got.iter()
            .zip(&want)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
}

/// `locate(x)` puts each channel's LFO where running to `x` cycles does, its spread with it, and
/// keeps the all-passes' state and the feedback. The state is made with no depth, so it does not
/// depend on the phase; then the depth comes in on a phaser located there and on one that ran
/// there.
#[test]
fn locate_puts_the_sweep_at_a_position_and_keeps_the_states_and_the_spread() {
    // 750 Hz at 48 kHz is 64 frames a cycle, so 208 frames are 3.25 cycles exactly.
    let still = controls(750.0, 0.0, 0.5);
    let swung = controls(750.0, 1.0, 0.5);
    let fresh = || fresh_phaser(ChannelCount::STEREO, 4, range(200.0, 4_000.0), &still);
    // Both channels hear the same, so only their spread can set them apart.
    let fill: Vec<f64> = noise(208, 1).repeat(2);
    let next: Vec<f64> = noise(500, 2).repeat(2);

    let mut located = fresh();
    located.locate(0.7);
    run(&mut located, &fill, 208);
    located.locate(3.25);
    let mut ran = fresh();
    run(&mut ran, &fill, 208);

    let heard = |phaser: &mut Phaser<f64>| {
        phaser.retarget(&swung);
        phaser.jump_to_target();
        run(phaser, &next, 500)
    };
    let (got, want) = (heard(&mut located), heard(&mut ran));
    let bits = |y: &[f64]| y.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&got), bits(&want));
    assert_ne!(bits(&got[..500]), bits(&got[500..]), "the channel spread");
}

/// A stereo output of `input` run a frame at a time, `before` called with each frame's number.
fn stepped(
    phaser: &mut Phaser<f64>,
    input: &[f64],
    mut before: impl FnMut(&mut Phaser<f64>, usize),
) -> Vec<u64> {
    input
        .iter()
        .enumerate()
        .flat_map(|(n, &x)| {
            before(phaser, n);
            let y = run(phaser, &[x, x], 1);
            [y[0].to_bits(), y[1].to_bits()]
        })
        .collect()
}

/// A stereo phaser of four stages over 200 Hz to 4 kHz.
fn swung(rate: f64, depth: f64, feedback: f64) -> Phaser<f64> {
    let to = controls(rate, depth, feedback);
    fresh_phaser(ChannelCount::STEREO, 4, range(200.0, 4_000.0), &to)
}

/// Following every frame, each channel's sweep reads each position given, its spread with it, to
/// the bit of a `locate` whose glide is ended.
#[test]
fn following_every_frame_reads_the_sweep_at_each_position() {
    let at = |n: usize| (n * n % 977) as f64 / 977.0;
    let x = noise(600, 1);
    let got = stepped(&mut swung(100.0, 0.8, 0.3), &x, |p, n| p.follow(at(n)));
    let want = stepped(&mut swung(100.0, 0.8, 0.3), &x, |p, n| {
        p.locate(at(n));
        p.jump_to_target();
    });
    assert_eq!(got, want);
    assert_ne!(got, stepped(&mut swung(100.0, 0.8, 0.3), &x, |_, _| {}));
}

/// Controls on their ramps go on as they do with no `follow`.
#[test]
fn following_leaves_the_controls_on_their_ramps() {
    // 750 Hz at 48 kHz is 64 frames a cycle, so each position is exact.
    let start = || {
        let mut p = swung(750.0, 0.2, 0.1);
        p.retarget(&controls(750.0, 0.9, 0.6));
        p
    };
    let x = noise(600, 1);
    let followed = stepped(&mut start(), &x, |p, n| p.follow(n as f64 / 64.0));
    assert_eq!(followed, stepped(&mut start(), &x, |_, _| {}));
}

/// A glide of a `locate` in flight ends where it would with no `follow`.
#[test]
fn following_leaves_a_glide_in_flight() {
    let start = || {
        let mut p = swung(750.0, 0.9, 0.3);
        p.locate(0.5);
        p
    };
    let x = noise(1_200, 1);
    let followed = stepped(&mut start(), &x, |p, n| p.follow(0.5 + n as f64 / 64.0));
    assert_eq!(followed, stepped(&mut start(), &x, |_, _| {}));
}

/// The largest step of a sine through a phaser of four stages sweeping the whole default range at
/// 1 Hz, located half a cycle and more away every `every` blocks, and the input's largest step.
fn largest_step(every: Option<usize>, hz: f64, feedback: f64) -> (f64, f64) {
    let mut phaser = Phaser::<f64>::new(
        &PhaserLayout::new(
            ChannelCount::MONO,
            RATE,
            core::num::NonZeroUsize::new(4).unwrap(),
            SweepRange::DEFAULT,
            Samples::new(16),
        )
        .unwrap(),
        &PhaserControls {
            rate: Hz::new(1.0),
            depth: tutti_units::Normalized::new(1.0).unwrap(),
            feedback: tutti_units::Feedback::new(feedback).unwrap(),
        },
    );
    let x = tutti_dsp_fixtures::sine(48_000, Hz::new(hz), RATE);
    let mut y = vec![0.0; x.len()];
    for (block, (x, y)) in x.chunks(48).zip(y.chunks_mut(48)).enumerate() {
        if let Some(every) = every
            && block % every == 0
            && block > 10
        {
            phaser.locate(block as f64 * 0.37 + 0.5);
        }
        let mut b = Block::new(Planes::mono(x), PlanesMut::mono(y)).unwrap();
        phaser.process(&mut b).unwrap();
    }
    let step = |y: &[f64]| y.windows(2).fold(0.0f64, |m, w| m.max((w[1] - w[0]).abs()));
    (step(&y[4_800..]), step(&x))
}

/// The sample step measured, at the points `locate`'s docs name and no others: the largest is
/// within 5% of what the sweep makes by itself. It is a measurement, not a bound.
#[test]
fn a_locate_steps_the_output_no_further_than_the_sweep_does_at_the_measured_points() {
    for hz in [100.0, 1_000.0, 5_000.0] {
        for feedback in [0.0, 0.5, 0.9] {
            let (still, _) = largest_step(None, hz, feedback);
            for every in [3, 25] {
                let (located, _) = largest_step(Some(every), hz, feedback);
                assert!(
                    located <= 1.05 * still,
                    "{hz} Hz, feedback {feedback}, every {every}: {located} over {still}"
                );
            }
        }
    }
}

/// The coefficient `c` of a one-stage phaser at the frame it runs: the chain silenced, an impulse
/// gives `c`. Returns the natural logarithm of the break frequency and the stage's angle.
fn break_of_a_frame(phaser: &mut Phaser<f64>) -> (f64, f64) {
    phaser.silence();
    let c = run(phaser, &[1.0], 1)[0];
    let g = (1.0 + c) / (1.0 - c);
    let f = g.atan() * RATE.get() / core::f64::consts::PI;
    (f.ln(), c.acos())
}

/// `locate`'s bound: from one frame to the next `ln f` moves at most `p + d + v`, `p` the LFO's
/// own step of the sweep, `d` the depth ramp's, and `v = ln(max / min) / n`; the stage's angle at
/// most `K / 2` times that. The sweep is `min + (max - min) depth (1 + sin(2 pi phase)) / 2`. The
/// jumps are trough to peak and back, again in mid-glide, twice in a frame and on the depth's ramp;
/// the sweeps still, slow, backwards, at audio rate and at half the rate; the ranges up to the
/// widest a phaser takes. With the sweep still the largest step is within 1% of the bound, so the
/// figure is not a loose one.
#[test]
fn a_locate_moves_the_break_frequency_no_further_than_the_stated_bound() {
    let top = SweepRange::ceiling(RATE).get();
    for (min, max) in [(200.0, 4_000.0), (20.0, top), (1.0, top)] {
        let x = core::f64::consts::TAU * max / RATE.get();
        let k = x / x.sin();
        let ln_s = |phase: f64, depth: f64| {
            let u = (core::f64::consts::TAU * phase.rem_euclid(1.0)).sin();
            (min + (max - min) * depth * (1.0 + u) / 2.0).ln()
        };
        for steps in [16, 4_800] {
            // 50 ms at 48 kHz, or the layout's steps where they are longer.
            let n = steps.max(2_400);
            let v = (max / min).ln() / n as f64;
            for rate in [0.0, 1.0, -7.0, 1_000.0, 24_000.0] {
                let layout = PhaserLayout::new(
                    ChannelCount::MONO,
                    RATE,
                    stages(1),
                    range(min, max),
                    Samples::new(steps),
                )
                .unwrap();
                let mut phaser = Phaser::<f64>::new(&layout, &controls(rate, 1.0, 0.0));
                let jumps = [
                    (1, 0.75),
                    (n + 10, 0.25),
                    (2 * n + 20, 0.75),
                    (2 * n + 20 + n / 3, 0.25),
                    (2 * n + 20 + n / 3, 0.75),
                    (2 * n + 21 + n / 3, 0.25),
                    (3 * n + 5, 0.1),
                ];
                // The depth goes from 1 to 0.25 over `steps` frames, from the frame `3 n`.
                let depth = |frame: usize| {
                    let k = (frame + 1).saturating_sub(3 * n).min(steps);
                    1.0 - 0.75 * k as f64 / steps as f64
                };
                // The frame the phase was last set at, and to what.
                let (mut set, mut to) = (0, 0.0);
                let phase = |set: usize, to: f64, frame: usize| {
                    to + (frame - set) as f64 * rate / RATE.get()
                };
                let mut last = break_of_a_frame(&mut phaser);
                let mut largest = 0.0f64;
                for frame in 1..5 * n {
                    let (before, was) = (depth(frame - 1), phase(set, to, frame));
                    let previous = phase(set, to, frame - 1);
                    for &(_, at) in jumps.iter().filter(|(when, _)| *when == frame) {
                        phaser.locate(at);
                        (set, to) = (frame, at);
                    }
                    if frame == 3 * n {
                        phaser.retarget(&controls(rate, 0.25, 0.0));
                    }
                    let now = break_of_a_frame(&mut phaser);
                    let at = phase(set, to, frame);
                    let own = (ln_s(was, before) - ln_s(previous, before)).abs()
                        + (ln_s(at, depth(frame)) - ln_s(at, before)).abs();
                    let moved = (now.0 - last.0).abs();
                    let turned = (now.1 - last.1).abs();
                    let case =
                        format!("{min}..{max} Hz, {steps} steps, rate {rate}, frame {frame}");
                    assert!(moved <= own + v + 1e-6, "{case}: {moved} over {own} + {v}");
                    assert!(
                        turned <= k * (own + v) / 2.0 + 1e-6,
                        "{case}: {turned} over {k} ({own} + {v}) / 2"
                    );
                    largest = largest.max(moved);
                    last = now;
                }
                if rate == 0.0 {
                    assert!(largest >= 0.99 * v, "{min}..{max}: {largest} under {v}");
                }
            }
        }
    }
}

/// The figures `locate`'s docs give for the default range at 48 kHz and for `K` at the ceiling: a
/// still sweep located from its trough to its peak turns the stage by no more than 0.00066 radians
/// a frame (and by 0.00053 at the most, its angle moving less than half as fast as `ln g` away
/// from a quarter of the rate).
#[test]
fn the_default_range_turns_a_stage_by_the_stated_figure() {
    let layout = PhaserLayout::new(
        ChannelCount::MONO,
        RATE,
        stages(1),
        SweepRange::DEFAULT,
        Samples::new(16),
    )
    .unwrap();
    let mut phaser = Phaser::<f64>::new(&layout, &controls(0.0, 1.0, 0.0));
    phaser.locate(0.75);
    phaser.jump_to_target();
    phaser.locate(0.25);
    let mut last = break_of_a_frame(&mut phaser).1;
    let mut largest = 0.0f64;
    for _ in 0..2_400 {
        let angle = break_of_a_frame(&mut phaser).1;
        largest = largest.max((angle - last).abs());
        last = angle;
    }
    assert!((0.000_53..0.000_66).contains(&largest), "{largest}");
    // `K v / 2` for a stage's angle and `4 K v` for the phase of four stages.
    let x = core::f64::consts::TAU * 4_000.0 / RATE.get();
    let kv = x / x.sin() * 20f64.ln() / 2_400.0;
    assert!(kv / 2.0 <= 0.000_66 && 4.0 * kv <= 0.005_3, "{kv}");
    let x = SweepRange::NYQUIST_FRACTION * core::f64::consts::PI;
    assert!((x / x.sin() - 9.15).abs() < 0.005);
}

/// After the 50 ms of glide the sweep is that of the new position, exactly: with the states of
/// both silenced, a phaser that glided there and one that jumped give the same bits, and during
/// the glide they do not.
#[test]
fn after_the_glide_the_sweep_is_at_the_new_position() {
    let fresh = || {
        Phaser::<f64>::new(
            &PhaserLayout::new(
                ChannelCount::STEREO,
                RATE,
                core::num::NonZeroUsize::new(4).unwrap(),
                SweepRange::DEFAULT,
                Samples::new(16),
            )
            .unwrap()
            .with_spread(Phase::new(0.25).unwrap()),
            &PhaserControls::DEFAULT,
        )
    };
    let play = |phaser: &mut Phaser<f64>, frames: usize| {
        let x = noise(frames, 4).repeat(2);
        let mut y = vec![0.0; x.len()];
        let w = ChannelCount::STEREO;
        let mut b = Block::new(
            Planes::new(&x, w).unwrap(),
            PlanesMut::new(&mut y, w).unwrap(),
        )
        .unwrap();
        phaser.process(&mut b).unwrap();
        y
    };
    let bits = |y: &[f64]| y.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let mut glided = fresh();
    play(&mut glided, 500);
    let mut jumped = glided.clone();
    glided.locate(0.6);
    jumped.locate(0.6);
    jumped.jump_to_target();
    assert_ne!(play(&mut glided, 2_400), play(&mut jumped, 2_400));
    glided.reset();
    jumped.reset();
    assert_eq!(bits(&play(&mut glided, 500)), bits(&play(&mut jumped, 500)));
}

/// A phaser over `range` whose LFO runs at `rate`, built and run again for each probe.
fn swept_phaser(n: usize, band: SweepRange, rate: f64, feedback: f64) -> Phaser<f64> {
    fresh_phaser(ChannelCount::MONO, n, band, &controls(rate, 1.0, feedback))
}

/// The figure covers the ring-out of the time-varying loop for every input of peak 1: the input
/// signed as the response of the frame past the tail to each input frame, probed one by one, over
/// sweeps at musical and audio rates, up to the highest feedback.
#[test]
fn the_tail_covers_the_worst_input_of_a_swept_chain() {
    for (n, min, max, rate, feedback) in [
        (1, 6_000.0, 20_000.0, 12_000.0, 0.99),
        (2, 2_000.0, 20_000.0, 7_000.0, 0.9),
        (4, 4_000.0, 16_000.0, 24_000.0, 0.8),
        (6, 1_000.0, 2_000.0, 5.0, 0.0),
    ] {
        let phaser = swept_phaser(n, range(min, max), rate, feedback);
        let Tail::Finite(tail) = phaser.tail(TAIL_FLOOR) else {
            panic!("finite");
        };
        let what = format!("{n} stages {min}..{max} at {rate} Hz, feedback {feedback}");
        let checked = assert_tail_covers_probed_worst_input(
            &what,
            tail.get(),
            TAIL_FLOOR,
            200.min(tail.get()),
            |x: &[f64]| vec![run(&mut phaser.clone(), x, 512)],
        );
        assert_eq!(
            checked, 1,
            "{what}: the response at the frame past the tail is all zeros"
        );
    }
}

/// Over the settings that ring longest (a low band, many stages, the highest feedback) a full-scale
/// step of either sign falls under the floor before the figure ends, and the figure is within three
/// times what a worst input needs of a still sweep at the bottom of the band, the longest ring of the
/// band, so it is not loose without bound.
#[test]
fn the_tail_covers_the_longest_rings_and_is_not_far_past_them() {
    for (n, min, feedback) in [(2, 200.0, 0.99), (4, 200.0, 0.5), (8, 1_000.0, 0.9)] {
        for floor in [TAIL_FLOOR, Db::new(-120.0)] {
            let phaser = frozen(n, min, feedback);
            let Tail::Finite(tail) = phaser.tail(floor) else {
                panic!("finite");
            };
            let tail = tail.get();
            let what = format!("{n} stages at {min} Hz, feedback {feedback}, {floor:?}");
            for level in [1.0, -1.0] {
                let mut x = vec![level; tail];
                x.resize(2 * tail, 0.0);
                let y = run(&mut phaser.clone(), &x, 512);
                assert_tail_covers(&what, &x[..tail], tail, floor, &[&y]);
            }
            // The frame a worst input needs: where the response's absolute sum past it is at the floor.
            let h = run(&mut phaser.clone(), &impulse::<f64>(tail), 512);
            let amplitude = floor.to_amplitude().get();
            let mut sum = 0.0;
            let ring = h
                .iter()
                .rposition(|y| {
                    sum += y.abs();
                    sum > amplitude
                })
                .unwrap();
            assert!(tail < 3 * ring, "{what}: {tail} against {ring}");
        }
    }
}

/// The figure follows the controls: a deeper floor and more feedback ring longer, the ceiling over
/// every control is no shorter, and `tail_at` is the figure after `retarget`, which changes nothing
/// when asked.
#[test]
fn the_tail_follows_the_controls_and_the_ceiling_is_over_them() {
    let phaser = swept_phaser(4, SweepRange::DEFAULT, 0.3, 0.5);
    let frames = |tail: Tail| match tail {
        Tail::Finite(n) => n.get(),
        other => panic!("{other:?}"),
    };
    assert!(frames(phaser.tail(Db::new(-120.0))) > frames(phaser.tail(TAIL_FLOOR)));
    let more = controls(0.3, 1.0, 0.99);
    let asked = phaser.tail_at(&more, TAIL_FLOOR);
    assert!(frames(asked) > frames(phaser.tail(TAIL_FLOOR)));
    assert!(
        frames(phaser.tail_ceiling(Feedback::MAX_STABLE, TAIL_FLOOR)) >= frames(asked),
        "the ceiling"
    );
    let mut moved = phaser.clone();
    moved.retarget(&more);
    assert_eq!(moved.tail(TAIL_FLOOR), asked);
    // Aimed back down, the figure stays the longer until the ramp is there.
    moved.jump_to_target();
    moved.retarget(&controls(0.3, 1.0, 0.1));
    assert_eq!(moved.tail(TAIL_FLOOR), asked, "the ramp is at 0.99");
    moved.jump_to_target();
    assert!(frames(moved.tail(TAIL_FLOOR)) < frames(asked));
}

/// A chain that resonated at a high feedback holds many times the input's peak; the ramp to none
/// leaves it in the stages, so the tail after it still counts from it.
#[test]
fn the_tail_counts_what_an_earlier_higher_feedback_left_in_the_chain() {
    let floor = TAIL_FLOOR.to_amplitude().get();
    for (break_frequency, stages) in [(200.0, 4), (1_000.0, 2)] {
        let mut phaser = frozen(stages, break_frequency, 0.99);
        // Four stages give DC back as it is, two turn it over at the break frequency's side: a
        // constant for the first, and for two a sine at the break frequency, half a turn there.
        let input: Vec<f64> = (0..200_000)
            .map(|n| {
                if stages == 4 {
                    1.0
                } else {
                    (std::f64::consts::TAU * break_frequency * n as f64 / RATE.get()).sin()
                }
            })
            .collect();
        run(&mut phaser, &input, 512);
        let high = phaser.tail(TAIL_FLOOR).samples().unwrap().get();
        phaser.retarget(&controls(0.0, 0.0, 0.0));
        run(&mut phaser, &input[..241], 512);
        let tail = phaser.tail(TAIL_FLOOR).samples().unwrap().get();
        // The bound is over the feedback of every frame since the input, so the figure stays.
        assert_eq!(tail, high, "{stages} stages");
        let out = run(&mut phaser, &vec![0.0; 4 * tail + 2_000], 512);
        let last = out
            .iter()
            .rposition(|y| y.abs() > floor)
            .map_or(0, |i| i + 1);
        assert!(last <= tail, "{stages} stages: {last} against {tail}");
        // A chain's states reach 0 with denormals flushed, as a render runs them.
        // Input, then one block of silence at whose end the chain is at rest; then input again.
        run(&mut phaser, &[1.0; 8], 8);
        flush_denormals::with_no_denormals(|| {
            run(&mut phaser, &vec![0.0; 1_000_000], 1_000_000);
        });
        assert!(phaser.is_at_rest(), "{stages} stages");
        let fresh = frozen(stages, break_frequency, 0.0);
        assert_eq!(phaser.tail(TAIL_FLOOR), fresh.tail(TAIL_FLOOR));
        run(&mut phaser, &[1.0; 8], 8);
        assert_eq!(phaser.tail(TAIL_FLOOR), fresh.tail(TAIL_FLOOR));
    }
}
