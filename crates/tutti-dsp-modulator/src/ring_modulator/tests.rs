use super::*;
use core::f64::consts::TAU;
use tutti_buffers::{Planes, PlanesMut};
use tutti_dsp_fixtures::{amplitude_at, channel, noise, render};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_units::Db;

const RATE: SampleRate = SampleRate::HZ_48000;

fn ring(width: ChannelCount, frequency: f64) -> RingModulator {
    RingModulator::new(
        width,
        RATE,
        &RingModulatorControls {
            frequency: Hz::new(frequency),
        },
    )
}

fn sine(frames: usize, frequency: f64) -> Vec<f64> {
    tutti_dsp_fixtures::sine(frames, Hz::new(frequency), RATE)
}

/// A sine at `f` through a carrier at `fc` has the sum and the difference frequencies, each at half
/// the input's amplitude, and nothing at the carrier, at the input or anywhere else. 4800 frames at
/// 48 kHz hold whole cycles of every multiple of 10 Hz, so the DFT at one is exact.
#[test]
fn a_sine_gives_only_the_sum_and_the_difference() {
    // The difference of the second pair is negative: a cosine's sign does not matter, so it folds.
    for (f, fc) in [(1_000.0, 3_000.0), (5_000.0, 2_000.0), (700.0, 11_300.0)] {
        let mut r = ring(ChannelCount::MONO, fc);
        let y = render(
            ChannelCount::MONO,
            ChannelCount::MONO,
            &sine(4_800, f),
            4_800,
            |_, b| r.process(b).unwrap(),
        );
        let at = |hz: f64| amplitude_at(&y, Hz::new(hz), RATE);
        assert!((at(f + fc) - 0.5).abs() < 1e-9, "sum, {f} and {fc}");
        assert!(
            (at((f - fc).abs()) - 0.5).abs() < 1e-9,
            "difference, {f} and {fc}"
        );
        assert!(at(f) < 1e-9, "the input, {f} and {fc}: {}", at(f));
        assert!(at(fc) < 1e-9, "the carrier, {f} and {fc}: {}", at(fc));
        assert!(at(f + 2.0 * fc) < 1e-9);
    }
}

/// A sine at the carrier's own frequency gives `1/2 - 1/2 cos(2 w n)`: a DC of one half, and the
/// second harmonic.
#[test]
fn a_sine_at_the_carrier_gives_a_half_of_dc() {
    let mut r = ring(ChannelCount::MONO, 2_000.0);
    let y = render(
        ChannelCount::MONO,
        ChannelCount::MONO,
        &sine(4_800, 2_000.0),
        4_800,
        |_, b| r.process(b).unwrap(),
    );
    let mean = y.iter().sum::<f64>() / y.len() as f64;
    assert!((mean - 0.5).abs() < 1e-9);
    assert!((amplitude_at(&y, Hz::new(4_000.0), RATE) - 0.5).abs() < 1e-9);
}

/// With a constant input of 1 the output is the carrier: `sin(2 pi fc n / fs)`.
#[test]
fn a_constant_input_gives_the_carrier() {
    let mut r = ring(ChannelCount::MONO, 1_234.5);
    let y = render(
        ChannelCount::MONO,
        ChannelCount::MONO,
        &[1.0f64; 2_000],
        333,
        |_, b| r.process(b).unwrap(),
    );
    for (n, &y) in y.iter().enumerate() {
        assert!(
            (y - (TAU * 1_234.5 * n as f64 / 48_000.0).sin()).abs() < 1e-12,
            "frame {n}"
        );
    }
}

/// A change of frequency bends the phase's slope and never jumps it: the carrier's step from one
/// frame to the next is at most `2 pi f / fs` of the higher frequency, across the change.
#[test]
fn a_change_of_frequency_does_not_jump_the_carrier() {
    let mut r = ring(ChannelCount::MONO, 100.0);
    let x = [1.0f64; 4_000];
    let a = render(
        ChannelCount::MONO,
        ChannelCount::MONO,
        &x[..1_000],
        1_000,
        |_, b| r.process(b).unwrap(),
    );
    r.retarget(&RingModulatorControls {
        frequency: Hz::new(3_000.0),
    });
    let b = render(
        ChannelCount::MONO,
        ChannelCount::MONO,
        &x[..3_000],
        3_000,
        |_, b| r.process(b).unwrap(),
    );
    let carrier: Vec<f64> = a.into_iter().chain(b).collect();
    let bound = TAU * 3_000.0 / 48_000.0;
    for (n, pair) in carrier.windows(2).enumerate() {
        assert!((pair[1] - pair[0]).abs() <= bound + 1e-12, "frame {n}");
    }
    // And the high carrier follows the phase the low one left: the closed form of the two legs.
    let phase = |n: usize| (100.0 * 1_000.0 + 3_000.0 * (n - 1_000) as f64) / 48_000.0;
    assert!((carrier[2_000] - (TAU * phase(2_000)).sin()).abs() < 1e-9);
}

/// Every channel is on the one carrier, in phase, and any cut of the stream renders the same bits,
/// with a retarget at a frame the cuts share (frame 100).
#[test]
fn the_channels_share_the_carrier_and_any_cut_renders_the_same_bits() {
    let w = ChannelCount::STEREO;
    let one = sine(200, 800.0);
    let x: Vec<f64> = one.iter().chain(&one).copied().collect();
    let run = |cut: usize| {
        let mut r = ring(w, 1_700.0);
        render(w, w, &x, cut, |frames, b| {
            if frames.start == 100 {
                r.retarget(&RingModulatorControls {
                    frequency: Hz::new(2_900.0),
                });
            }
            r.process(b).unwrap();
        })
    };
    // Two calls with the retarget between them.
    let whole = run(100);
    assert_eq!(channel(&whole, w, 0), channel(&whole, w, 1));
    for cut in [1, 2, 4, 5, 10, 20, 25, 50] {
        assert_eq!(run(cut), whole, "cut {cut}");
    }
}

/// Below 0 Hz, or not finite, the carrier's phase holds, so a block of ones reads the sine's value at
/// the phase it stopped at; above half the sample rate it runs at half the sample rate.
#[test]
fn a_frequency_that_is_negative_or_not_finite_holds_the_phase_and_a_high_one_is_nyquist() {
    let w = ChannelCount::MONO;
    // A quarter cycle a frame, so one frame leaves the phase at a quarter cycle, the sine's peak; a
    // frozen phase reads 1 from then on, and one that ran on would read 0, -1, 0, 1.
    for frequency in [-100.0, f64::NAN, f64::INFINITY] {
        let mut r = ring(w, 12_000.0);
        let _ = render(w, w, &[1.0f64; 1], 1, |_, b| r.process(b).unwrap());
        r.retarget(&RingModulatorControls {
            frequency: Hz::new(frequency),
        });
        let y = render(w, w, &[1.0f64; 8], 8, |_, b| r.process(b).unwrap());
        assert!(
            y.iter().all(|&y| (y - 1.0).abs() < 1e-12),
            "{frequency}: {y:?}"
        );
    }
    let x = [1.0f64; 8];
    let run = |f: f64| {
        let mut r = ring(w, f);
        render(w, w, &x, 8, |_, b| r.process(b).unwrap())
    };
    assert_eq!(run(30_000.0), run(24_000.0));
}

#[test]
fn reset_puts_the_carrier_back_at_phase_zero() {
    let mut r = ring(ChannelCount::MONO, 440.0);
    let first = render(
        ChannelCount::MONO,
        ChannelCount::MONO,
        &[1.0f64; 100],
        100,
        |_, b| r.process(b).unwrap(),
    );
    r.reset();
    assert_eq!(
        render(
            ChannelCount::MONO,
            ChannelCount::MONO,
            &[1.0f64; 100],
            100,
            |_, b| r.process(b).unwrap()
        ),
        first
    );
}

/// A reset after a retarget is a fresh modulator at the new frequency.
#[test]
fn reset_after_a_retarget_is_fresh_at_the_new_frequency() {
    let w = ChannelCount::MONO;
    let mut r = ring(w, 440.0);
    r.retarget(&RingModulatorControls {
        frequency: Hz::new(1_234.0),
    });
    let _ = render(w, w, &[1.0f64; 77], 77, |_, b| r.process(b).unwrap());
    r.reset();
    let mut fresh = ring(w, 1_234.0);
    let again = render(w, w, &[1.0f64; 100], 100, |_, b| r.process(b).unwrap());
    let want = render(w, w, &[1.0f64; 100], 100, |_, b| fresh.process(b).unwrap());
    assert_eq!(again, want);
}

#[test]
fn a_nan_does_not_latch() {
    let mut x = vec![1.0f64; 100];
    x[10] = f64::NAN;
    let mut r = ring(ChannelCount::MONO, 440.0);
    let y = render(ChannelCount::MONO, ChannelCount::MONO, &x, 100, |_, b| {
        r.process(b).unwrap()
    });
    assert!(y[10].is_nan());
    assert!(y.iter().enumerate().all(|(n, y)| n == 10 || y.is_finite()));
}

#[test]
fn a_block_of_another_width_is_refused() {
    let mut r = ring(ChannelCount::STEREO, 440.0);
    let input = [1.0f32; 8];
    let mut output = [7.0f32; 8];
    let mut block = Block::new(
        Planes::new(&input, ChannelCount::MONO).unwrap(),
        PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
    )
    .unwrap();
    assert!(r.process(&mut block).is_err());
    assert_eq!(output, [7.0; 8]);
}

#[test]
fn it_has_no_latency_and_no_tail() {
    let r = ring(ChannelCount::MONO, 440.0);
    assert_eq!(
        (r.latency(), r.tail(TAIL_FLOOR), r.tail(Db::new(-120.0))),
        (Latency::ZERO, Tail::None, Tail::None)
    );
}

/// `advance(n)` leaves the carrier where `n` frames of processing would, bit for bit, whatever the
/// input of those frames: `advance(n)` then a block renders the same bits as a block of `n` frames
/// then the block, at every `n`, after a retarget, and on every channel.
#[test]
fn advance_is_the_frames_it_stands_for() {
    let heard = noise(100, 1);
    let next = noise(2_000, 2);
    for n in [0usize, 1, 97, 1_000, 48_000, 1_000_003] {
        let make = || {
            let mut r = ring(ChannelCount::MONO, 440.0);
            r.retarget(&RingModulatorControls {
                frequency: Hz::new(1_234.5),
            });
            r
        };
        let play = |r: &mut RingModulator, x: &[f64]| {
            render(
                ChannelCount::MONO,
                ChannelCount::MONO,
                x,
                x.len().max(1),
                |_, b| r.process(b).unwrap(),
            )
        };
        let mut skipped = make();
        play(&mut skipped, &heard);
        skipped.advance(Samples::new(n));
        let got = play(&mut skipped, &next);

        let mut run = make();
        play(&mut run, &heard);
        play(&mut run, &vec![1.0; n]);
        let want = play(&mut run, &next);

        assert!(
            got.iter()
                .zip(&want)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "advance({n})"
        );
    }
}
