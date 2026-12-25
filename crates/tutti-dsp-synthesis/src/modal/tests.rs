use tutti_buffers::{Planes, PlanesMut};
use tutti_dsp_fixtures::{decay_time, dtft_magnitude, impulse, noise, render, schroeder_curve};
use tutti_dsp_interpolation::{Modulation, Offset};
use tutti_test_support::range_contract::{RangeContract, check_range_contract};
use tutti_units::Db;

/// The floor of most tail tests here.
const FLOOR: Db = Db::new(-60.0);

use super::*;

const RATE: SampleRate = SampleRate::HZ_48000;

fn mode(frequency: f64, decay: f64, gain: f64) -> Mode {
    Mode::new(Hz::new(frequency), Seconds::new(decay), Gain::new(gain))
}

fn modes(of: &[Mode]) -> Modes {
    Modes::try_from(of).unwrap()
}

fn bank<F: Float>(of: &[Mode]) -> ModalBank<F> {
    ModalBank::new(&modes(of), ChannelCount::MONO, RATE)
}

/// The response of `bank` to a unit impulse, `frames` long, in blocks of `cut`.
fn strike<F: Float>(bank: &mut ModalBank<F>, frames: usize, cut: usize) -> Vec<F> {
    render(
        ChannelCount::MONO,
        ChannelCount::MONO,
        &impulse::<F>(frames),
        cut,
        |_, block| bank.process(block).unwrap(),
    )
}

fn worst(got: &[f64], want: &[f64]) -> f64 {
    got.iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs())
        .fold(0.0, f64::max)
}

/// The sampled damped sinusoid `g r^n sin(w n)` with `r = 10^(-3 / (T60 fs))`: the figure a mode
/// is defined by (Smith, *Physical Audio Signal Processing*, "Modal Expansion"), here from the
/// frequency and the T60 alone.
fn damped_sinusoid(m: Mode, frames: usize) -> Vec<f64> {
    let w = std::f64::consts::TAU * m.frequency.get() / RATE.get();
    let r = 10f64.powf(-3.0 / (m.decay.get() * RATE.get()));
    (0..frames)
        .map(|n| m.gain.get() * r.powi(n as i32) * (w * n as f64).sin())
        .collect()
}

/// **A mode's impulse response is the sampled damped sinusoid of its frequency and T60.** A mode
/// at 1234 Hz with a T60 of 0.3 s and a gain of 0.7, over 20 000 frames, matches
/// `g 10^(-3 n / (T60 fs)) sin(2 pi f n / fs)` to the round-off of the recursion. A wrong decay
/// or a frequency off by a semitone is orders of magnitude over the tolerance.
#[test]
fn a_mode_rings_the_sampled_damped_sinusoid() {
    let m = mode(1_234.0, 0.3, 0.7);
    let got = strike(&mut bank::<f64>(&[m]), 20_000, 20_000);
    assert!(worst(&got, &damped_sinusoid(m, 20_000)) < 1e-12);
}

/// The same figure in `f32`, to the single float's precision.
#[test]
fn an_f32_mode_rings_the_same_sinusoid() {
    let m = mode(2_000.0, 0.1, 1.0);
    let got: Vec<f64> = strike(&mut bank::<f32>(&[m]), 4_800, 4_800)
        .iter()
        .map(|&y| f64::from(y))
        .collect();
    assert!(worst(&got, &damped_sinusoid(m, 4_800)) < 1e-4);
}

/// The first `frames` frames of an impulse through the one mode `m` in `f32` audio, a block at a
/// time, and the last block with the frame it starts at.
fn last_block_of_a_long_ring(m: Mode, frames: usize) -> (usize, [f32; 512]) {
    const BLOCK: usize = 512;
    let mut bank = bank::<f32>(&[m]);
    let mut input = [0.0f32; BLOCK];
    let mut output = [0.0f32; BLOCK];
    input[0] = 1.0;
    let blocks = frames / BLOCK;
    for _ in 0..blocks {
        let mut block = tutti_buffers::Block::new(
            Planes::new(&input, ChannelCount::MONO).unwrap(),
            PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
        )
        .unwrap();
        bank.process(&mut block).unwrap();
        input[0] = 0.0;
    }
    ((blocks - 1) * BLOCK, output)
}

/// **A long mode in `f32` audio is 60 dB down at its T60.** Over the 2.9 million frames of a minute
/// the radius has to be right to a part in a billion: a radius narrowed to `f32` is off by up to
/// 6e-8, which puts the ring over a tenth off its level.
#[test]
fn a_long_mode_in_f32_audio_keeps_its_decay() {
    for frequency in [100.0, 440.0, 18_395.29] {
        let m = mode(frequency, 60.0, 1.0);
        let (start, got) = last_block_of_a_long_ring(m, 2_880_000);
        let w = std::f64::consts::TAU * frequency / RATE.get();
        for (n, &y) in (start..).zip(&got) {
            let envelope = 10f64.powf(-3.0 * n as f64 / (60.0 * RATE.get()));
            let want = envelope * (w * n as f64).sin();
            assert!(
                (f64::from(y) - want).abs() < 1e-3 * envelope,
                "{frequency} Hz, frame {n}: {y} against {want}"
            );
        }
    }
}

/// **The longest decay the type takes neither grows nor dies in `f32` audio.** A mode of 1e30 s at
/// 18 395 Hz, whose pair narrowed to `f32` lies outside the unit circle, still rings at 1 after
/// four minutes.
#[test]
fn the_longest_mode_in_f32_audio_does_not_grow() {
    for frequency in [100.0, 18_395.29] {
        let (_, got) = last_block_of_a_long_ring(mode(frequency, 1e30, 1.0), 12_000_000);
        let peak = got.iter().fold(0.0f32, |most, y| most.max(y.abs()));
        assert!((0.999..=1.001).contains(&peak), "{frequency} Hz: {peak}");
    }
}

/// **The decay is the T60.** The energy of the response falls by 60 dB per T60: Schroeder's
/// backward integral of a damped sinusoid, read between -5 and -35 dB, gives back the T60 within
/// 1% for three decays.
#[test]
fn the_energy_falls_sixty_db_in_the_decay() {
    for t60 in [0.05, 0.4, 1.5] {
        let got = strike(&mut bank::<f64>(&[mode(800.0, t60, 1.0)]), 192_000, 192_000);
        let curve = schroeder_curve(&got);
        let measured = decay_time(&curve, RATE, Db::new(-5.0), Db::new(-35.0)).unwrap();
        assert!((measured / t60 - 1.0).abs() < 0.01, "{t60}: {measured}");
    }
}

/// **The frequency is the mode's.** The magnitude of the response's transform peaks at the mode's
/// frequency: it is above its value a tenth of a percent to either side, and ten times the value
/// an octave away.
#[test]
fn the_response_peaks_at_the_frequency() {
    let f = 3_000.0;
    let got = strike(&mut bank::<f64>(&[mode(f, 0.5, 1.0)]), 48_000, 48_000);
    let magnitude_of = |hz: f64| dtft_magnitude(&got, std::f64::consts::TAU * hz / RATE.get());
    let peak = magnitude_of(f);
    assert!(
        peak > magnitude_of(f * 1.001) && peak > magnitude_of(f * 0.999),
        "{peak}"
    );
    assert!(peak > 10.0 * magnitude_of(f * 2.0) && peak > 10.0 * magnitude_of(f * 0.5));
}

/// The bank is the sum of its modes: three modes ring the sum of the three single-mode banks, each
/// at its own gain (a negative one inverts).
#[test]
fn a_bank_is_the_sum_of_its_modes_at_their_own_gains() {
    let all = [
        mode(300.0, 0.4, 1.0),
        mode(777.0, 0.2, -0.5),
        mode(2_500.0, 0.1, 0.25),
    ];
    let got = strike(&mut bank::<f64>(&all), 9_600, 9_600);
    let mut want = vec![0.0; 9_600];
    for m in all {
        let single = strike(&mut bank::<f64>(&[m]), 9_600, 9_600);
        for (w, s) in want.iter_mut().zip(single) {
            *w += s;
        }
    }
    assert!(worst(&got, &want) < 1e-12);
}

/// The controls name the first mode and the others keep their ratios: asking for twice the first
/// mode's frequency and half its decay rings what a bank built with every frequency doubled and
/// every decay halved rings. A control that is not a positive number leaves the modes as
/// configured.
#[test]
fn the_controls_move_every_mode_by_the_first_ones_ratio() {
    let configured = [mode(300.0, 0.4, 1.0), mode(777.0, 0.2, 0.5)];
    let mut moved = bank::<f64>(&configured);
    moved.retarget(&ModalControls {
        frequency: Hz::new(600.0),
        decay: Seconds::new(0.2),
    });
    moved.jump_to_target();
    let got = strike(&mut moved, 9_600, 9_600);
    let twice = [mode(600.0, 0.2, 1.0), mode(1_554.0, 0.1, 0.5)];
    let want = strike(&mut bank::<f64>(&twice), 9_600, 9_600);
    assert!(worst(&got, &want) < 1e-12);

    let mut same = bank::<f64>(&configured);
    same.retarget(&ModalControls {
        frequency: Hz::new(f64::NAN),
        decay: Seconds::new(-1.0),
    });
    same.jump_to_target();
    let got = strike(&mut same, 2_000, 2_000);
    assert_eq!(got, strike(&mut bank::<f64>(&configured), 2_000, 2_000));
}

/// A mode that is at or above the Nyquist frequency, at 0 Hz, not finite, with no decay, or with a
/// gain that is not finite is silent, and the others still ring.
#[test]
fn a_mode_that_cannot_ring_is_silent() {
    let good = mode(1_000.0, 0.2, 1.0);
    let alone = strike(&mut bank::<f64>(&[good]), 4_800, 4_800);
    for bad in [
        mode(24_000.0, 0.2, 1.0),
        mode(30_000.0, 0.2, 1.0),
        mode(0.0, 0.2, 1.0),
        mode(f64::NAN, 0.2, 1.0),
        mode(500.0, 0.0, 1.0),
        mode(500.0, f64::NAN, 1.0),
        mode(500.0, 0.2, f64::INFINITY),
    ] {
        let with = strike(&mut bank::<f64>(&[good, bad]), 4_800, 4_800);
        assert_eq!(with, alone, "{bad:?}");
    }
}

/// A decay so long its radius rounds to 1 stays finite and bounded, and an infinite decay too.
#[test]
fn a_decay_of_a_million_years_does_not_blow_up() {
    for decay in [3.0e13, f64::INFINITY] {
        let got = strike(&mut bank::<f64>(&[mode(500.0, decay, 1.0)]), 48_000, 48_000);
        assert!(
            got.iter().all(|y| y.is_finite() && y.abs() < 2.0),
            "{decay}"
        );
    }
}

/// The tail covers the worst input of peak 1 (the impulse response reversed in sign) and is within
/// 1.3 times the sum of the response and 8 frames, for a bank of two modes: the floor shared between
/// the modes costs about 0.7 of a time constant, and the slow mode sets the figure, so a faster mode
/// beside it changes it by no more than that share.
#[test]
fn the_tail_covers_the_worst_input_and_the_slowest_mode_sets_it() {
    let slow = mode(700.0, 0.8, 0.6);
    let fast = mode(1_900.0, 0.05, 0.4);
    let mut both = bank::<f64>(&[slow, fast]);
    let Tail::Finite(frames) = both.tail(FLOOR) else {
        panic!("finite")
    };
    let Tail::Finite(alone) = bank::<f64>(&[slow]).tail(FLOOR) else {
        panic!("finite")
    };
    assert!(frames >= alone, "{frames:?} against {alone:?}");
    assert!(
        frames.get() as f64 <= 1.1 * alone.get() as f64,
        "{frames:?} against {alone:?}"
    );
    let length = frames.get();
    let out = strike(&mut both, 2 * length + 1, 4_800);
    tutti_dsp_fixtures::assert_tail_covers_worst_input(
        "modal",
        &[&out],
        frames.get(),
        FLOOR,
        length,
        |x| {
            let mut b = bank::<f64>(&[slow, fast]);
            vec![render(
                ChannelCount::MONO,
                ChannelCount::MONO,
                x,
                4_800,
                |_, block| b.process(block).unwrap(),
            )]
        },
    );
    let floor = FLOOR.to_amplitude().get();
    let mut sum = 0.0;
    let mut measured = 0;
    for (k, v) in out.iter().enumerate().rev() {
        sum += v.abs();
        if sum > floor {
            measured = k;
            break;
        }
    }
    assert!(
        frames.get() as f64 <= 1.3 * measured as f64 + 8.0,
        "stated {frames:?}, measured {measured}"
    );
}

/// A bank whose gains sum over 1 reports a longer tail than one of unit gain: each mode's gain is in
/// its bound, and the floor is shared.
#[test]
fn gains_over_one_lengthen_the_tail() {
    let unit = bank::<f64>(&[mode(700.0, 0.5, 1.0)]).tail(FLOOR);
    let loud = bank::<f64>(&[mode(700.0, 0.5, 1.0), mode(710.0, 0.1, 99.0)]).tail(FLOOR);
    let (Tail::Finite(unit), Tail::Finite(loud)) = (unit, loud) else {
        panic!("finite")
    };
    assert!(loud > unit, "{loud:?} {unit:?}");
}

/// The tail of a bank of sixteen modes of one sign covers the worst input: the modes' responses add
/// where one input drives all of them.
#[test]
fn the_tail_of_sixteen_modes_covers_the_worst_input() {
    let of: Vec<Mode> = (0..16)
        .map(|k| mode(200.0 + 90.0 * k as f64, 0.2 + 0.05 * k as f64, 0.5))
        .collect();
    let mut b = bank::<f64>(&of);
    let Tail::Finite(frames) = b.tail(FLOOR) else {
        panic!("finite")
    };
    let length = frames.get();
    let out = strike(&mut b, 2 * length + 1, 4_800);
    tutti_dsp_fixtures::assert_tail_covers_worst_input(
        "modal 16",
        &[&out],
        frames.get(),
        FLOOR,
        length,
        |x| {
            let mut b = bank::<f64>(&of);
            vec![render(
                ChannelCount::MONO,
                ChannelCount::MONO,
                x,
                4_800,
                |_, block| b.process(block).unwrap(),
            )]
        },
    );
}

/// Any cut of the stream into blocks renders the same bits, with a retarget in flight.
#[test]
fn the_output_does_not_depend_on_the_blocks() {
    let configured = [mode(300.0, 0.4, 1.0), mode(777.0, 0.2, 0.5)];
    let input = noise(6_000, 5);
    let run = |cut: usize| {
        let mut b = bank::<f64>(&configured);
        b.retarget(&ModalControls {
            frequency: Hz::new(450.0),
            decay: Seconds::new(0.3),
        });
        render(
            ChannelCount::MONO,
            ChannelCount::MONO,
            &input,
            cut,
            |_, block| b.process(block).unwrap(),
        )
    };
    let whole = run(6_000);
    for cut in [1, 7, 64, 1_000] {
        assert_eq!(run(cut), whole, "cut {cut}");
    }
}

/// A NaN in the input does not latch: after one at frame 100 in a block, the next block is a fresh
/// bank's.
#[test]
fn a_non_finite_input_does_not_latch() {
    let configured = [mode(300.0, 0.4, 1.0), mode(777.0, 0.2, 0.5)];
    let mut b = bank::<f32>(&configured);
    let mut input = vec![0.0f32; 256];
    input[100] = f32::NAN;
    let poisoned = render(
        ChannelCount::MONO,
        ChannelCount::MONO,
        &input,
        256,
        |_, block| b.process(block).unwrap(),
    );
    assert!(poisoned[100..].iter().any(|y| y.is_nan()));
    let after = strike(&mut b, 256, 256);
    assert_eq!(after, strike(&mut bank::<f32>(&configured), 256, 256));
}

/// `reset` silences the ring and keeps the design.
#[test]
fn reset_silences_the_ring() {
    let mut b = bank::<f64>(&[mode(500.0, 1.0, 1.0)]);
    let first = strike(&mut b, 1_000, 1_000);
    b.reset();
    assert_eq!(strike(&mut b, 1_000, 1_000), first);
}

/// Each channel is its own bank, and a block of another width is refused.
#[test]
fn the_width_is_checked_and_channels_do_not_mix() {
    let m = mode(900.0, 0.2, 1.0);
    let mut stereo = ModalBank::<f64>::new(&modes(&[m]), ChannelCount::STEREO, RATE);
    assert_eq!(stereo.width(), ChannelCount::STEREO);
    let mut input = vec![0.0; 2 * 512];
    input[0] = 1.0; // the left channel only
    let out = render(
        ChannelCount::STEREO,
        ChannelCount::STEREO,
        &input,
        512,
        |_, block| stereo.process(block).unwrap(),
    );
    let alone = strike(&mut bank::<f64>(&[m]), 512, 512);
    assert_eq!(&out[..512], &alone[..]);
    assert!(out[512..].iter().all(|&y| y == 0.0));

    let mut mono = bank::<f64>(&[m]);
    let input = vec![0.0; 2 * 8];
    let mut output = vec![0.0; 2 * 8];
    let mut block = Block::new(
        Planes::new(&input, ChannelCount::STEREO).unwrap(),
        PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
    )
    .unwrap();
    assert!(mono.process(&mut block).is_err());
}

/// A table holds 1 to 64 modes: none, or 65, is refused with the count; the count is
/// range-checked.
#[test]
fn the_table_holds_one_to_sixty_four_modes() {
    let m = mode(100.0, 0.1, 1.0);
    assert_eq!(Modes::try_from(&[][..]), Err(OutOfRange(0)));
    assert_eq!(Modes::try_from(&[m; 65][..]), Err(OutOfRange(65)));
    assert_eq!(
        Modes::try_from(&[m; 64][..]).unwrap().count(),
        ModeCount::MAX
    );
    assert_eq!(Modes::try_from(&[m; 3][..]).unwrap().count().get(), 3);
    assert_eq!(MAX_MODES, 64);
    check_range_contract(&RangeContract {
        new: ModeCount::new,
        get: ModeCount::get,
        valid: &[1, 2, 63, 64],
        invalid: &[0, 65, u8::MAX],
    });
}

/// At -60 and at -120 dB the tail covers the worst input of peak 1, for banks at the ends of what a
/// mode can be: low and long, next to the Nyquist frequency, loud and close together, and in `f32`.
#[test]
fn the_tail_covers_the_worst_input_at_sixty_and_a_hundred_and_twenty_db() {
    fn covers<F: Float>(what: &str, of: &[Mode]) {
        let mut figures = Vec::new();
        for floor in [Db::new(-60.0), Db::new(-120.0)] {
            let Tail::Finite(frames) = bank::<F>(of).tail(floor) else {
                panic!("{what}: finite")
            };
            let frames = frames.get();
            figures.push(frames);
            let length = frames.clamp(64, 20_000);
            let out = strike(&mut bank::<F>(of), frames + length + 1, 4_800);
            tutti_dsp_fixtures::assert_tail_covers_worst_input(
                what,
                &[&out],
                frames,
                floor,
                length,
                |x| {
                    let mut b = bank::<F>(of);
                    vec![render(
                        ChannelCount::MONO,
                        ChannelCount::MONO,
                        x,
                        4_800,
                        |_, block| b.process(block).unwrap(),
                    )]
                },
            );
        }
        // 60 dB further down is the slowest mode's decay time later.
        let slowest = of.iter().map(|m| m.decay.get()).fold(0.0, f64::max);
        let more = (figures[1] - figures[0]) as f64 / (slowest * RATE.get());
        assert!((0.9..1.1).contains(&more), "{what}: {figures:?}");
    }
    covers::<f64>("low and long", &[mode(31.0, 1.5, 1.0)]);
    covers::<f64>("next to Nyquist", &[mode(23_990.0, 0.3, 1.0)]);
    covers::<f64>(
        "loud and close",
        &[
            mode(700.0, 0.4, 30.0),
            mode(700.5, 0.4, -30.0),
            mode(701.0, 0.02, 9.0),
        ],
    );
    covers::<f32>("f32", &[mode(440.0, 0.5, 4.0), mode(2_500.0, 0.2, 2.0)]);
}

/// A bank is at rest before it is struck, not while it rings, and again after a reset.
#[test]
fn a_bank_is_at_rest_only_with_nothing_in_it() {
    let mut b = bank::<f32>(&[mode(440.0, 0.5, 1.0)]);
    assert!(b.is_at_rest());
    strike(&mut b, 64, 64);
    assert!(!b.is_at_rest());
    b.reset();
    assert!(b.is_at_rest());
}

/// Renders `input` through `bank` with `frequency` in octaves and `decay` in seconds, in blocks of
/// the `cuts` in turn, retargeting at the frames of `retargets`.
fn drive<F: Float>(
    bank: &mut ModalBank<F>,
    input: &[F],
    frequency: &[F],
    decay: &[F],
    cuts: &[usize],
    retargets: &[(usize, ModalControls)],
) -> Vec<F> {
    let mut out = vec![F::ZERO; input.len()];
    let (mut at, mut k) = (0, 0);
    while at < input.len() {
        for (frame, to) in retargets {
            if *frame == at {
                bank.retarget(to);
            }
        }
        let next = retargets
            .iter()
            .map(|r| r.0)
            .filter(|&frame| frame > at)
            .min()
            .unwrap_or(input.len());
        let end = next.min(input.len()).min(at + cuts[k % cuts.len()]);
        k += 1;
        let mut block = Block::new(
            Planes::mono(&input[at..end]),
            PlanesMut::mono(&mut out[at..end]),
        )
        .unwrap();
        let signals = ModalSignals {
            frequency: Modulation {
                law: Offset::Octaves,
                frames: &frequency[at..end],
            },
            decay: Modulation {
                law: Offset::Linear,
                frames: &decay[at..end],
            },
        };
        bank.process_modulated(signals, &mut block).unwrap();
        at = end;
    }
    out
}

/// With signals that move every frame, stretches of zeros and retargets between, the output is the
/// same bits however the stream is cut.
#[test]
fn a_driven_bank_does_not_depend_on_the_blocks() {
    let n = 4_000;
    let x: Vec<f32> = noise(n, 3).iter().map(|&v| v as f32).collect();
    let moving = |scale: f32| -> Vec<f32> {
        (0..n)
            .map(|i| match i {
                900..1_700 | 3_000.. => 0.0,
                _ => scale * (i as f32 / 53.0).sin(),
            })
            .collect()
    };
    let (frequency, decay) = (moving(1.5), moving(0.1));
    let to = |f, t| ModalControls {
        frequency: Hz::new(f),
        decay: Seconds::new(t),
    };
    // A retarget while the signal drives, one in the stretch of zeros and one across its end.
    let retargets = [
        (333, to(900.0, 0.4)),
        (1_205, to(300.0, 0.2)),
        (1_699, to(500.0, 0.3)),
    ];
    let of = [mode(440.0, 0.3, 1.0), mode(1_234.0, 0.2, 0.5)];
    let run = |cuts: &[usize]| {
        drive(
            &mut bank::<f32>(&of),
            &x,
            &frequency,
            &decay,
            cuts,
            &retargets,
        )
    };
    let whole = run(&[n]);
    for cuts in [&[1][..], &[7], &[64], &[3, 130, 1, 11]] {
        assert_eq!(run(cuts), whole, "{cuts:?}");
    }
}

/// Signals of zeros are `process`, bit for bit, with a ramp in flight.
#[test]
fn signals_of_zeros_are_an_unmodulated_bank() {
    let of = [mode(440.0, 0.3, 1.0), mode(1_234.0, 0.2, 0.5)];
    let x: Vec<f32> = noise(1_000, 5).iter().map(|&v| v as f32).collect();
    let zeros = vec![0.0f32; 1_000];
    let to = ModalControls {
        frequency: Hz::new(900.0),
        decay: Seconds::new(0.1),
    };
    let driven = drive(&mut bank(&of), &x, &zeros, &zeros, &[100], &[(100, to)]);
    let mut plain = bank::<f32>(&of);
    let mut want = vec![0.0f32; 1_000];
    for at in (0..1_000).step_by(100) {
        if at == 100 {
            plain.retarget(&to);
        }
        let mut block = Block::new(
            Planes::mono(&x[at..at + 100]),
            PlanesMut::mono(&mut want[at..at + 100]),
        )
        .unwrap();
        plain.process(&mut block).unwrap();
    }
    assert_eq!(driven, want);
}

/// A signal moves the controls: one octave up and 0.2 s more from the first frame is a bank built
/// there. The tail is unknown while it drives and known a stride after it.
#[test]
fn a_signal_moves_the_controls_by_its_offsets() {
    let mut driven = bank::<f64>(&[mode(440.0, 0.3, 1.0)]);
    let (x, up, longer) = (impulse::<f64>(512), vec![1.0; 512], vec![0.2; 512]);
    let got = drive(&mut driven, &x, &up, &longer, &[512], &[]);
    let want = strike(&mut bank::<f64>(&[mode(880.0, 0.5, 1.0)]), 512, 512);
    for (got, want) in got.iter().zip(&want) {
        assert!((got - want).abs() < 1e-12, "{got} {want}");
    }
    let floor = Db::new(-120.0);
    assert_eq!(driven.tail(floor), Tail::Unknown);
    let zeros = vec![0.0; 16];
    drive(&mut driven, &zeros, &zeros, &zeros, &[16], &[]);
    // The modes still ring what was struck an octave up, so the figure is no shorter than the
    // controls' own, and is theirs once the states are 0.
    let design = bank::<f64>(&[mode(440.0, 0.3, 1.0)]).tail(floor);
    let after = driven.tail(floor).samples().expect("a finite tail");
    assert!(after >= design.samples().expect("a finite tail"));
    driven.reset();
    assert_eq!(driven.tail(floor), design);
}

/// A signal that jumps a mode between the ends of the spectrum every stride, and every few, leaves
/// the output under `gain peak / (1 - r)`, which the state cannot pass under any coefficients. A
/// direct-form section run this way overflows.
#[test]
fn a_mode_thrown_about_by_its_signal_stays_bounded() {
    let (decay, n) = (2.0, 48_000);
    let radius = (-(1_000.0f64.ln()) / (decay * RATE.get())).exp();
    let x = noise(n, 7);
    let zeros = vec![0.0f64; n];
    for (low, high) in [(40.0, 20_000.0), (100.0, 23_000.0)] {
        let octaves = (high / low).log2();
        for every in [8, 16, 24] {
            let throw: Vec<f64> = (0..n)
                .map(|i| if (i / every) % 2 == 0 { 0.0 } else { octaves })
                .collect();
            let out = drive(
                &mut bank::<f64>(&[mode(low, decay, 1.0)]),
                &x,
                &throw,
                &zeros,
                &[512],
                &[],
            );
            let peak = out.iter().fold(0.0f64, |p, v| p.max(v.abs()));
            assert!(peak < 1.0 / (1.0 - radius), "{low} {every}: {peak:e}");
        }
    }
}

/// Skipping frames from rest is running them on silence, bit for bit, with a ramp in flight and
/// after a signal has driven the bank.
#[test]
fn advance_from_rest_matches_rendering_silence() {
    let of = [mode(440.0, 0.3, 1.0)];
    let x: Vec<f32> = noise(200, 9).iter().map(|&v| v as f32).collect();
    let zeros = vec![0.0f32; 1_000];
    let to = ModalControls {
        frequency: Hz::new(900.0),
        decay: Seconds::new(0.1),
    };
    for skip in [1, 3, 8, 37, 500] {
        for driven in [false, true] {
            let ready = || {
                let mut b = bank::<f32>(&of);
                if driven {
                    drive(&mut b, &zeros[..11], &[1.0; 11], &zeros[..11], &[11], &[]);
                }
                b.retarget(&to);
                b
            };
            let after = |b: &mut ModalBank<f32>| drive(b, &x, &zeros, &zeros, &[200], &[]);
            let (mut skipped, mut run) = (ready(), ready());
            skipped.advance(Samples::new(skip));
            drive(&mut run, &zeros[..skip], &zeros, &zeros, &[skip], &[]);
            assert_eq!(after(&mut skipped), after(&mut run), "{skip} {driven}");
        }
    }
}

/// A retarget inside a stride that a signal drives moves nothing until the next stride, which is
/// designed from the new controls and the offset.
#[test]
fn a_retarget_under_a_signal_waits_for_the_stride() {
    let of = [mode(440.0, 0.3, 1.0)];
    let (x, up, zeros) = (noise(64, 4), vec![1.0; 64], vec![0.0; 64]);
    let to = ModalControls {
        frequency: Hz::new(900.0),
        decay: Seconds::new(0.1),
    };
    let still = drive(&mut bank::<f64>(&of), &x, &up, &zeros, &[64], &[]);
    let moved = drive(&mut bank::<f64>(&of), &x, &up, &zeros, &[64], &[(11, to)]);
    assert_eq!(moved[..16], still[..16]);
    assert_ne!(moved[16..], still[16..]);
}

/// A bank driven at a mode and damped by a shorter decay still rings from the states the long decay
/// filled, which the figure counts.
#[test]
fn the_tail_after_damping_counts_what_the_modes_still_ring() {
    let of = [mode(440.0, 2.0, 1.0), mode(1_170.0, 1.0, 0.7)];
    for floor in [Db::new(-60.0), Db::new(-120.0)] {
        let mut struck = bank::<f64>(&of);
        let sine: Vec<f64> = (0..96_000)
            .map(|n| (core::f64::consts::TAU * 440.0 * f64::from(n) / RATE.get()).sin())
            .collect();
        render(
            ChannelCount::MONO,
            ChannelCount::MONO,
            &sine,
            512,
            |_, block| struck.process(block).unwrap(),
        );
        struck.retarget(&ModalControls {
            frequency: Hz::new(440.0),
            decay: Seconds::new(0.05),
        });
        struck.jump_to_target();
        let Tail::Finite(stated) = struck.tail(floor) else {
            panic!("{:?}", struck.tail(floor));
        };
        let out: Vec<f64> = render(
            ChannelCount::MONO,
            ChannelCount::MONO,
            &vec![0.0; 200_000],
            512,
            |_, block| struck.process(block).unwrap(),
        );
        let level = floor.to_amplitude().get();
        let rung = out
            .iter()
            .rposition(|y| y.abs() > level)
            .map_or(0, |i| i + 1);
        let damped = [mode(440.0, 0.05, 1.0), mode(1_170.0, 0.025, 0.7)];
        let design = bank::<f64>(&damped).tail(floor).samples().unwrap();
        assert!(rung > design.get(), "{floor:?}: {rung} within {design:?}");
        assert!(rung <= stated.get(), "{floor:?}: {rung} against {stated:?}");
        assert!(stated.get() <= 2 * rung, "{floor:?}: {stated:?} for {rung}");
    }
}
