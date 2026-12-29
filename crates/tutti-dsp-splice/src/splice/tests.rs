use rand_core::{Rng, SeedableRng};
use rand_xoshiro::SplitMix64;

use super::*;

/// The frames of `ChannelCount` planes, one after another.
fn planes<F: Float>(data: &[F], channels: usize) -> Planes<'_, F> {
    Planes::new(data, ChannelCount::try_from(channels).unwrap()).unwrap()
}

/// `frames` frames of a signal whose channel `c` is `signal(c, frame)`.
fn signal<F: Float>(channels: usize, frames: usize, signal: impl Fn(usize, usize) -> F) -> Vec<F> {
    (0..channels)
        .flat_map(|c| (0..frames).map(move |n| (c, n)))
        .map(|(c, n)| signal(c, n))
        .collect()
}

fn jump<F: Float>(splice: &mut Splice<F>, entry: Entry, old: impl Fn(usize, usize) -> F) {
    let channels = splice.channels().count();
    let old = signal(channels, splice.fade_length().get(), old);
    splice.jump(planes(&old, channels), entry).unwrap();
}

/// Composes `frames` frames of `new` and appends them to each channel of `out`.
fn compose<F: Float>(
    splice: &mut Splice<F>,
    frames: usize,
    new: impl Fn(usize, usize) -> F,
    out: &mut [Vec<F>],
) {
    let channels = splice.channels().count();
    let new = signal(channels, frames, new);
    let mut block = vec![F::ZERO; channels * frames];
    splice
        .compose(
            planes(&new, channels),
            &mut PlanesMut::new(&mut block, ChannelCount::try_from(channels).unwrap()).unwrap(),
        )
        .unwrap();
    for (c, channel) in out.iter_mut().enumerate() {
        channel.extend_from_slice(&block[c * frames..][..frames]);
    }
}

fn mono() -> Splice<f64> {
    Splice::new(ChannelCount::MONO)
}

/// What is left of a tail `age` frames after its jump, at the default length.
fn fade(age: usize) -> f64 {
    fade_over(64, age)
}

/// What is left of a tail of `length` frames `age` frames after its jump.
fn fade_over(length: usize, age: usize) -> f64 {
    length.saturating_sub(age) as f64 / length as f64
}

fn assert_near(got: &[f64], want: impl Fn(usize) -> f64, case: &str) {
    for (n, &y) in got.iter().enumerate() {
        let w = want(n);
        assert!((y - w).abs() <= 1e-12, "{case}: frame {n} is {y}, not {w}");
    }
}

/// Jumps at the frames `at`, each side a channel of its own at 1, so channel `j` of the output is
/// the gain of the side that plays after `j` jumps. Every gain is checked against the model: a
/// side's tail starts at what is left of 1 by the tails before it and falls by a 64th of that a
/// frame.
fn check_gains(length: usize, at: &[usize]) {
    let fade = |age| fade_over(length, age);
    let sides = at.len() + 1;
    let frames = at.last().unwrap() + length + 16;
    let channels = ChannelCount::try_from(sides).unwrap();
    let mut splice = Splice::with_fade_length(channels, Samples::new(length));
    let unit = |side: usize| move |c: usize, _| if c == side { 1.0f64 } else { 0.0 };
    let mut out = vec![Vec::new(); sides];
    let mut composed = 0;
    for (j, &t) in at.iter().enumerate() {
        compose(&mut splice, t - composed, unit(j), &mut out);
        composed = t;
        jump(&mut splice, Entry::Faded, unit(j));
    }
    compose(&mut splice, frames - composed, unit(at.len()), &mut out);

    let mut starts: Vec<f64> = Vec::new();
    for (j, &t) in at.iter().enumerate() {
        let taken: f64 = (0..j).map(|i| starts[i] * fade(t - at[i])).sum();
        starts.push(1.0 - taken);
    }
    for n in 0..frames {
        let jumped = at.iter().take_while(|&&t| t <= n).count();
        let tails: f64 = (0..jumped).map(|i| starts[i] * fade(n - at[i])).sum();
        let mut sum = 0.0;
        for (side, gains) in out.iter().enumerate() {
            let want = if side < jumped {
                starts[side] * fade(n - at[side])
            } else if side == jumped {
                1.0 - tails
            } else {
                0.0
            };
            let got = gains[n];
            assert!(
                (got - want).abs() <= 1e-12,
                "jumps at {at:?}: side {side} at frame {n} is {got}, not {want}"
            );
            if n > 0 {
                let moved = (got - gains[n - 1]).abs();
                assert!(
                    moved <= 4.0 / length as f64,
                    "jumps at {at:?}: side {side} moves {moved} at frame {n}"
                );
            }
            sum += got;
        }
        assert!(
            (sum - 1.0).abs() <= 1e-12,
            "jumps at {at:?}: the gains sum to {sum} at frame {n}"
        );
    }
}

/// One faded jump: the old side falls linearly over 64 frames and the new one takes the rest,
/// whatever the two hold.
#[test]
fn a_lone_jump_is_a_linear_crossfade() {
    let old = |n: usize| 1.0 + 0.5 * n as f64;
    let new = |n: usize| -3.0 + 0.25 * n as f64;
    let mut splice = mono();
    let mut out = [Vec::new()];
    compose(&mut splice, 7, |_, n| 9.0 + n as f64, &mut out);
    assert_near(&out[0], |n| 9.0 + n as f64, "before");
    out[0].clear();
    jump(&mut splice, Entry::Faded, |_, n| old(n));
    compose(&mut splice, 96, |_, n| new(n), &mut out);
    assert_near(
        &out[0],
        |n| fade(n) * old(n) + (1.0 - fade(n)) * new(n),
        "jump",
    );
}

/// Jumps at every spacing from 1 to 130 frames: the gains are the model's, sum to 1 and move at
/// most 4 over the fade length a frame.
#[test]
fn every_spacing_keeps_the_gains() {
    for spacing in 1..=130 {
        let at: Vec<usize> = (0..12).map(|j| 5 + j * spacing).collect();
        check_gains(64, &at);
    }
    // Long enough at the close spacings for the tails to reach their steady sum.
    for spacing in 1..=8 {
        let at: Vec<usize> = (0..200).map(|j| 5 + j * spacing).collect();
        check_gains(64, &at);
    }
}

/// The same at fade lengths other than the default: shorter than a block, not a power of two,
/// and the longest an instrument takes.
#[test]
fn other_fade_lengths_keep_the_gains() {
    for (length, spacings) in [
        (1, [1, 2, 3]),
        (7, [1, 3, 10]),
        (100, [1, 33, 130]),
        (256, [1, 90, 300]),
    ] {
        for spacing in spacings {
            let at: Vec<usize> = (0..(3 * length / spacing).clamp(12, 300))
                .map(|j| 5 + j * spacing)
                .collect();
            check_gains(length, &at);
        }
    }
}

#[test]
fn random_spacings_keep_the_gains() {
    let mut random = SplitMix64::seed_from_u64(0x5eed);
    for widest in [2, 3, 4, 8, 16, 32, 64, 70] {
        let mut t = 0;
        let at: Vec<usize> = (0..150)
            .map(|_| {
                t += 1 + (random.next_u64() % widest) as usize;
                t
            })
            .collect();
        check_gains(64, &at);
    }
}

/// Sides that are one signal come out as that signal, whatever the spacing.
#[test]
fn identical_sides_pass_unchanged() {
    let x = |n: usize| (n as f64 * 0.37).sin() + 0.01 * n as f64;
    for spacing in [1, 2, 10, 33, 63, 64, 65] {
        let mut splice = mono();
        let mut out = [Vec::new()];
        for j in 0..100 {
            compose(&mut splice, spacing, |_, n| x(j * spacing + n), &mut out);
            jump(&mut splice, Entry::Faded, |_, n| x((j + 1) * spacing + n));
        }
        assert_near(&out[0], x, "identical");
    }
}

/// Each side a ramp of its own, run on past its jump: the output is the sides at their gains.
#[test]
fn ramp_sides_are_weighed_by_their_gains() {
    let side = |j: usize, n: usize| (j as f64 - 2.0) * 10.0 + (j as f64 + 1.0) * 0.1 * n as f64;
    let at = [3, 13, 14, 40, 110, 140];
    let mut splice = mono();
    let mut out = [Vec::new()];
    let mut composed = 0;
    for (j, &t) in at.iter().enumerate() {
        compose(
            &mut splice,
            t - composed,
            |_, n| side(j, composed + n),
            &mut out,
        );
        composed = t;
        jump(&mut splice, Entry::Faded, |_, n| side(j, t + n));
    }
    compose(
        &mut splice,
        100,
        |_, n| side(at.len(), composed + n),
        &mut out,
    );

    let mut starts: Vec<f64> = Vec::new();
    for (j, &t) in at.iter().enumerate() {
        let taken: f64 = (0..j).map(|i| starts[i] * fade(t - at[i])).sum();
        starts.push(1.0 - taken);
    }
    assert_near(
        &out[0],
        |n| {
            let jumped = at.iter().take_while(|&&t| t <= n).count();
            let gain = |i: usize| starts[i] * fade(n - at[i]);
            let taken: f64 = (0..jumped).map(gain).sum();
            (0..jumped).map(|i| gain(i) * side(i, n)).sum::<f64>() + (1.0 - taken) * side(jumped, n)
        },
        "ramps",
    );
}

/// More than 64 tails inside 64 frames all sound to their ends. A full entry leaves the next
/// jump a whole gain to fade, so two full jumps a frame are two whole tails a frame.
#[test]
fn no_number_of_jumps_cuts_a_tail() {
    let level = |j: usize| 1.0 + j as f64;
    let mut splice = mono();
    let mut out = [Vec::new()];
    for t in 0..40 {
        jump(&mut splice, Entry::Full, |_, _| level(2 * t));
        jump(&mut splice, Entry::Full, |_, _| level(2 * t + 1));
        compose(&mut splice, 1, |_, _| 0.5, &mut out);
    }
    compose(&mut splice, 80, |_, _| 0.5, &mut out);
    assert_near(
        &out[0],
        |n| {
            let tails: f64 = (0..40.min(n + 1))
                .map(|t| (level(2 * t) + level(2 * t + 1)) * fade(n - t))
                .sum();
            tails + 0.5
        },
        "full",
    );

    // A second faded jump on a frame finds a current side at no gain, and takes nothing from
    // the tails that run.
    let mut splice = mono();
    let mut out = [Vec::new()];
    for t in 0..40 {
        jump(&mut splice, Entry::Faded, |_, _| level(t));
        jump(&mut splice, Entry::Faded, |_, _| 1000.0);
        compose(&mut splice, 1, |_, _| level(t + 1), &mut out);
    }
    compose(&mut splice, 80, |_, _| level(40), &mut out);
    let mut starts: Vec<f64> = Vec::new();
    for j in 0..40 {
        let taken: f64 = (0..j).map(|i| starts[i] * fade(j - i)).sum();
        starts.push(1.0 - taken);
    }
    assert_near(
        &out[0],
        |n| {
            let jumped = 40.min(n + 1);
            let gain = |i: usize| starts[i] * fade(n - i);
            let taken: f64 = (0..jumped).map(gain).sum();
            (0..jumped).map(|i| gain(i) * level(i)).sum::<f64>() + (1.0 - taken) * level(jumped)
        },
        "faded",
    );
}

/// A full entry is at full from the jump's frame, so a side whose first frame is its attack keeps
/// it, and the old side fades on top.
#[test]
fn a_full_entry_is_at_full_from_its_first_frame() {
    let new = |n: usize| 0.75 - 0.01 * n as f64;
    let mut splice = mono();
    let mut out = [Vec::new()];
    jump(&mut splice, Entry::Full, |_, _| 2.0);
    compose(&mut splice, 96, |_, n| new(n), &mut out);
    assert_near(&out[0], |n| 2.0 * fade(n) + new(n), "lone");
}

/// A full entry while a fade runs is at full too: the earlier tail keeps its audio, and the next
/// jump finds the current side at a gain of 1.
#[test]
fn a_full_entry_during_a_fade_is_at_full() {
    let mut splice = mono();
    let mut out = [Vec::new()];
    jump(&mut splice, Entry::Faded, |_, _| 2.0);
    compose(&mut splice, 20, |_, _| 3.0, &mut out);
    // The side at 3 has a gain of 20/64 here.
    jump(&mut splice, Entry::Full, |_, _| 3.0);
    compose(&mut splice, 10, |_, _| 5.0, &mut out);
    jump(&mut splice, Entry::Faded, |_, _| 5.0);
    compose(&mut splice, 80, |_, _| 7.0, &mut out);

    let first = |n: usize| 2.0 * fade(n);
    let second = |n: usize| 3.0 * (20.0 / 64.0) * fade(n - 20);
    assert_near(
        &out[0],
        |n| match n {
            0..20 => first(n) + 3.0 * (1.0 - fade(n)),
            20..30 => first(n) + second(n) + 5.0,
            _ => first(n) + second(n) + 5.0 * fade(n - 30) + 7.0 * (1.0 - fade(n - 30)),
        },
        "during",
    );
}

/// A side of zeros is silence: the other fades to it or from it.
#[test]
fn a_jump_to_and_from_silence() {
    let mut splice = mono();
    let mut out = [Vec::new()];
    jump(&mut splice, Entry::Faded, |_, _| 1.0);
    compose(&mut splice, 80, |_, _| 0.0, &mut out);
    assert_near(&out[0], fade, "to");
    out[0].clear();
    jump(&mut splice, Entry::Faded, |_, _| 0.0);
    compose(&mut splice, 80, |_, _| 1.0, &mut out);
    assert_near(&out[0], |n| 1.0 - fade(n), "from");
}

#[test]
fn clear_drops_every_tail() {
    let mut splice = mono();
    let mut out = [Vec::new()];
    jump(&mut splice, Entry::Faded, |_, _| 8.0);
    compose(&mut splice, 10, |_, _| 1.0, &mut out);
    splice.clear();
    out[0].clear();
    compose(&mut splice, 100, |_, n| n as f64, &mut out);
    assert_near(&out[0], |n| n as f64, "cleared");
}

/// Frames composed ahead and not used are a whole old side: clearing and jumping from them starts
/// on the first of them and fades to the new side, fades that were running included.
#[test]
fn a_clear_and_a_jump_from_composed_frames_is_continuous() {
    let mut splice = mono();
    let mut out = [Vec::new()];
    jump(&mut splice, Entry::Faded, |_, _| 4.0);
    compose(&mut splice, 30, |_, _| 1.0, &mut out);
    let mut ready = [Vec::new()];
    compose(&mut splice, 10, |_, _| 1.0, &mut ready);
    jump(&mut splice, Entry::Faded, |_, _| 1.0);
    compose(&mut splice, 54, |_, _| -2.0, &mut ready);
    let ready = &ready[0];

    splice.clear();
    splice.jump(Planes::mono(ready), Entry::Faded).unwrap();
    let mut again = [Vec::new()];
    compose(&mut splice, 96, |_, _| 6.0, &mut again);
    assert_near(
        &again[0],
        |n| {
            if n < 64 {
                ready[n] * fade(n) + 6.0 * (1.0 - fade(n))
            } else {
                6.0
            }
        },
        "again",
    );
}

/// The same jumps at the same frames give the same bits however the frames are cut into blocks.
#[test]
fn blocks_do_not_change_the_output() {
    let side = |j: usize, n: usize| (n as f64 * 0.11 + j as f64).sin();
    let at = [1, 9, 75, 76, 190, 200];
    let run = |block: usize| {
        let mut splice = mono();
        let mut out = [Vec::new()];
        let mut composed = 0;
        for (j, &t) in at.iter().chain([&400]).enumerate() {
            while composed < t {
                let frames = block.min(t - composed);
                compose(&mut splice, frames, |_, n| side(j, composed + n), &mut out);
                composed += frames;
            }
            if j < at.len() {
                let entry = if j == 3 { Entry::Full } else { Entry::Faded };
                jump(&mut splice, entry, |_, n| side(j, t + n));
            }
        }
        out[0].iter().map(|y| y.to_bits()).collect::<Vec<_>>()
    };
    let whole = run(1_000);
    for block in [1, 7, 63, 64, 100] {
        assert!(run(block) == whole, "blocks of {block}");
    }
}

/// Every channel is composed from its own frames, and in `f32` as in `f64`.
#[test]
fn channels_are_composed_apart() {
    let old = |c: usize, n: usize| (c * 100 + n) as f32 / 8.0;
    let new = |c: usize, n: usize| -((c * 1_000 + n) as f32) / 8.0;
    let mut splice = Splice::<f32>::new(ChannelCount::try_from(3usize).unwrap());
    let mut out = vec![Vec::new(); 3];
    compose(&mut splice, 40, new, &mut out);
    out.iter_mut().for_each(Vec::clear);
    jump(&mut splice, Entry::Faded, old);
    compose(&mut splice, 80, new, &mut out);
    for (c, channel) in out.iter().enumerate() {
        for (n, &y) in channel.iter().enumerate() {
            let g = fade(n) as f32;
            let want = g * old(c, n) + (1.0 - g) * new(c, n);
            assert!(
                (y - want).abs() <= 1e-3,
                "channel {c} frame {n}: {y} {want}"
            );
        }
    }
}

/// A view of another width or length is refused by name, and nothing is written or moved.
#[test]
fn a_refused_call_does_nothing() {
    let mut splice = mono();
    let mut out = [Vec::new()];
    jump(&mut splice, Entry::Faded, |_, _| 1.0);

    let short = [5.0; 63];
    let long = [5.0; 65];
    let pair = [5.0; 128];
    let stereo = planes(&pair, 2);
    for (old, error) in [
        (
            Planes::mono(&short),
            BlockMismatch::Frames {
                expected: FADE_LENGTH,
                found: Samples::new(63),
            },
        ),
        (
            Planes::mono(&long),
            BlockMismatch::Frames {
                expected: FADE_LENGTH,
                found: Samples::new(65),
            },
        ),
        (
            stereo,
            BlockMismatch::Input {
                expected: ChannelCount::MONO,
                found: ChannelCount::STEREO,
            },
        ),
    ] {
        assert_eq!(splice.jump(old, Entry::Full), Err(error));
    }

    let mut block = [3.0; 8];
    let new = [0.0; 8];
    assert_eq!(
        splice.compose(Planes::mono(&new[..7]), &mut PlanesMut::mono(&mut block)),
        Err(BlockMismatch::Frames {
            expected: Samples::new(7),
            found: Samples::new(8),
        })
    );
    assert_eq!(
        splice.compose(planes(&new, 2), &mut PlanesMut::mono(&mut block[..4])),
        Err(BlockMismatch::Input {
            expected: ChannelCount::MONO,
            found: ChannelCount::STEREO,
        })
    );
    assert_eq!(
        splice.compose(
            Planes::mono(&new[..4]),
            &mut PlanesMut::new(&mut block, ChannelCount::STEREO).unwrap(),
        ),
        Err(BlockMismatch::Output {
            expected: ChannelCount::MONO,
            found: ChannelCount::STEREO,
        })
    );
    assert_eq!(block, [3.0; 8]);

    compose(&mut splice, 64, |_, _| 0.0, &mut out);
    assert_near(&out[0], fade, "after");
}

/// `compose_in_place` gives the bits that `compose` gives and leaves the ring as `compose` does,
/// with both entries, jumps inside fades and blocks on both sides of the fade length.
#[test]
fn composing_in_place_gives_the_same_bits() {
    let side = |j: usize, c: usize, n: usize| (n as f32 * 0.13 + (j * 3 + c) as f32).sin();
    for length in [1, 5, 64, 100] {
        let mut beside =
            Splice::<f32>::with_fade_length(ChannelCount::STEREO, Samples::new(length));
        let mut in_place = beside.clone();
        for (j, frames) in [3, 200, 1, 64, 0, 99, 2, 300].into_iter().enumerate() {
            let entry = if j % 3 == 1 {
                Entry::Full
            } else {
                Entry::Faded
            };
            jump(&mut beside, entry, |c, n| side(j, c, n));
            jump(&mut in_place, entry, |c, n| side(j, c, n));
            let new = signal(2, frames, |c, n| side(j + 40, c, n));
            let mut out = vec![0.0; 2 * frames];
            let mut buffer = new.clone();
            beside
                .compose(
                    planes(&new, 2),
                    &mut PlanesMut::new(&mut out, ChannelCount::STEREO).unwrap(),
                )
                .unwrap();
            in_place
                .compose_in_place(&mut PlanesMut::new(&mut buffer, ChannelCount::STEREO).unwrap())
                .unwrap();
            let bits = |block: &[f32]| block.iter().map(|y| y.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&buffer), bits(&out), "length {length}, jump {j}");
            assert_eq!(in_place.is_fading(), beside.is_fading());
        }
    }
}

/// A fade is running from a jump until its length has been composed, and not after a clear.
#[test]
fn a_splice_tells_whether_it_fades() {
    let mut splice = Splice::<f64>::with_fade_length(ChannelCount::MONO, Samples::new(10));
    assert_eq!(splice.fade_length(), Samples::new(10));
    assert_eq!(mono().fade_length(), FADE_LENGTH);
    assert!(!splice.is_fading());
    jump(&mut splice, Entry::Full, |_, _| 1.0);
    let mut out = [Vec::new()];
    compose(&mut splice, 9, |_, _| 0.0, &mut out);
    assert!(splice.is_fading());
    compose(&mut splice, 1, |_, _| 0.0, &mut out);
    assert!(!splice.is_fading());
    jump(&mut splice, Entry::Faded, |_, _| 1.0);
    splice.clear();
    assert!(!splice.is_fading());
}

/// With a length of 0 a jump takes no frames and fades nothing.
#[test]
fn a_fade_of_no_length_fades_nothing() {
    let mut splice = Splice::<f64>::with_fade_length(ChannelCount::MONO, Samples::new(0));
    for entry in [Entry::Faded, Entry::Full] {
        splice.jump(Planes::mono(&[]), entry).unwrap();
        assert!(!splice.is_fading());
        let mut out = [Vec::new()];
        compose(&mut splice, 4, |_, n| n as f64, &mut out);
        assert_near(&out[0], |n| n as f64, "no length");
        let mut buffer = [5.0; 4];
        splice
            .compose_in_place(&mut PlanesMut::mono(&mut buffer))
            .unwrap();
        assert_eq!(buffer, [5.0; 4]);
    }
    assert_eq!(
        splice.jump(Planes::mono(&[1.0]), Entry::Full),
        Err(BlockMismatch::Frames {
            expected: Samples::new(0),
            found: Samples::new(1),
        })
    );
}

/// At a length of its own a jump takes exactly that many frames, and a buffer of another width is
/// refused without moving the fade.
#[test]
fn a_refused_call_at_another_length_does_nothing() {
    let mut splice = Splice::<f64>::with_fade_length(ChannelCount::MONO, Samples::new(4));
    jump(&mut splice, Entry::Full, |_, _| 1.0);
    for frames in [3, 5, 64] {
        assert_eq!(
            splice.jump(Planes::mono(&vec![9.0; frames]), Entry::Full),
            Err(BlockMismatch::Frames {
                expected: Samples::new(4),
                found: Samples::new(frames),
            })
        );
    }
    let mut pair = [3.0; 8];
    assert_eq!(
        splice.compose_in_place(&mut PlanesMut::new(&mut pair, ChannelCount::STEREO).unwrap()),
        Err(BlockMismatch::Output {
            expected: ChannelCount::MONO,
            found: ChannelCount::STEREO,
        })
    );
    assert_eq!(pair, [3.0; 8]);
    let mut out = [Vec::new()];
    compose(&mut splice, 6, |_, _| 0.0, &mut out);
    assert_near(&out[0], |n| fade_over(4, n), "after");
}
