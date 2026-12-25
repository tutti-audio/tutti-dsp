//! A click train and a tone under a click, through a detector and a vocoder.

use std::f64::consts::PI;

use tutti_buffers::{BlockMismatch, ChannelCount, Planes, PlanesMut};

use super::{HOP, LENGTH, geometry, omega, sine_at};
use crate::testing::RATE;
use crate::{HopOffset, PlacedVocoder, TransientDetector, TransientError, Transients};

/// Where the clicks are in the signal: far enough apart to be two at every speed.
const CLICKS: [usize; 3] = [8_000, 17_003, 26_101];
const FRAMES: usize = 34_000;
/// Half a window and a hop.
const MARGIN: i64 = (LENGTH / 2 + HOP) as i64;

fn click_train() -> Vec<f64> {
    let mut signal = vec![0.0; FRAMES];
    for at in CLICKS {
        signal[at] = 1.0;
    }
    signal
}

fn sine(bin: f64, level: f64) -> Vec<f64> {
    let at = sine_at(bin);
    (0..FRAMES as i64).map(|n| level * at(n)).collect()
}

/// The onsets of `channels`, read with a window of silence before them.
fn onsets(channels: &[&[f64]]) -> Vec<i64> {
    let lead = LENGTH + HOP;
    let padded: Vec<Vec<f64>> = channels
        .iter()
        .map(|c| [&vec![0.0; lead], *c].concat())
        .collect();
    let width = ChannelCount::clamped(channels.len());
    let mut detector = TransientDetector::<f64>::new(width, geometry(LENGTH, HOP));
    detector.start(-(lead as i64));
    let mut found = Vec::new();
    let mut at = 0;
    // Blocks that fall across the hops.
    while at < padded[0].len() {
        let end = (at + 100).min(padded[0].len());
        let block: Vec<f64> = padded.iter().flat_map(|c| c[at..end].to_vec()).collect();
        let scan = detector.scan(Planes::new(&block, width).unwrap()).unwrap();
        found.extend(scan.onset);
        at += scan.consumed.get();
    }
    found
}

/// Renders `frames` of `channels` at `speed` from output frame 0, telling the vocoder of `onsets`
/// no earlier than it must.
fn render(
    channels: &[&[f64]],
    speed: f64,
    onsets: &[i64],
    transients: Transients,
    frames: usize,
) -> Vec<Vec<f64>> {
    let width = ChannelCount::clamped(channels.len());
    let mut vocoder = PlacedVocoder::<f64>::new(width, geometry(LENGTH, HOP), HopOffset::spread(0));
    vocoder.set_transients(transients);
    let path = |centre: i64| (centre as f64 * speed).round() as i64;
    let mut out = vec![vec![0.0; frames]; channels.len()];
    let mut block = vec![0.0; 100 * channels.len()];
    let (mut done, mut told, mut steps) = (0, 0, 0);
    while done < frames {
        while let Some(frame) = vocoder.next_frame() {
            steps += 1;
            assert!(steps <= 2 * (frames + LENGTH) / HOP, "no output");
            let centre = frame.centre();
            let position = path(centre);
            while told < onsets.len()
                && onsets[told] <= path(centre + 2 * MARGIN).max(path(centre) + 2 * MARGIN)
            {
                let q = onsets[told];
                let output = (q as f64 / speed).round() as i64;
                frame.vocoder.transient(output, q).unwrap();
                told += 1;
            }
            let placed = frame.at(position).unwrap();
            let start = placed.position() - (LENGTH / 2) as i64;
            let window: Vec<f64> = channels
                .iter()
                .flat_map(|c| {
                    (start..start + LENGTH as i64).map(|i| {
                        usize::try_from(i)
                            .ok()
                            .and_then(|i| c.get(i).copied())
                            .unwrap_or(0.0)
                    })
                })
                .collect();
            placed
                .analyse(Planes::new(&window, width).unwrap())
                .unwrap();
        }
        let read = vocoder
            .read(PlanesMut::new(&mut block, width).unwrap())
            .unwrap()
            .get();
        let count = read.min(frames - done);
        for (out, block) in out.iter_mut().zip(block.as_chunks::<100>().0) {
            out[done..done + count].copy_from_slice(&block[..count]);
        }
        done += count;
    }
    out
}

/// The output frames where `out` is over `level`.
fn above(out: &[f64], level: f64) -> Vec<i64> {
    (0..out.len())
        .filter(|&i| out[i].abs() > level)
        .map(|i| i as i64)
        .collect()
}

fn db(ratio: f64) -> f64 {
    20.0 * ratio.log10()
}

#[test]
fn the_clicks_of_a_train_are_detected() {
    let found = onsets(&[&click_train()]);
    assert_eq!(found, CLICKS.map(|at| at as i64));
}

/// A burst of noise rises for as long as the window takes it in: that is one onset.
#[test]
fn a_burst_of_noise_is_one_onset() {
    let mut signal = vec![0.0; 20_000];
    signal[5_000..].copy_from_slice(&noise(15_000, 1.0));
    assert_eq!(onsets(&[&signal]), [5_000]);
}

#[test]
fn a_detector_started_again_forgets_what_it_read() {
    let mut detector = TransientDetector::<f64>::new(ChannelCount::MONO, geometry(LENGTH, HOP));
    let mut loud = noise(10_000, 100.0);
    loud[..9_000].fill(0.0);
    let mut at = 0;
    while at < loud.len() {
        at += detector
            .scan(Planes::mono(&loud[at..]))
            .unwrap()
            .consumed
            .get();
    }
    detector.start(0);
    let mut click = vec![0.0; 8_192];
    click[3_000] = 1.0;
    let scan = detector.scan(Planes::mono(&click)).unwrap();
    assert_eq!(scan.onset, Some(3_000));
}

#[test]
fn a_steady_sine_has_no_onset_after_it_starts() {
    // On a bin, between two, low and high.
    for bin in [3.0, 41.0, 100.5, 400.25] {
        let signal = sine(bin, 1.0);
        let found = onsets(&[&signal]);
        // It starts at position 0, over silence.
        assert_eq!(found.len(), 1, "bin {bin}: {found:?}");
        assert!((0..HOP as i64).contains(&found[0]), "bin {bin}: {found:?}");
    }
}

#[test]
fn a_click_lands_once_within_a_hop_of_the_map() {
    let signal = click_train();
    let found = onsets(&[&signal]);
    for speed in [0.25, 0.5, 2.0, 4.0] {
        let frames = (FRAMES as f64 / speed) as usize;
        let out = &render(&[&signal], speed, &found, Transients::Preserve, frames)[0];
        // Everything over -100 dB of the click.
        let loud = above(out, 1e-5);
        assert_eq!(loud.len(), CLICKS.len(), "speed {speed}: {loud:?}");
        for (&at, &click) in loud.iter().zip(&CLICKS) {
            let mapped = (click as f64 / speed).round() as i64;
            assert!(
                (at - mapped).abs() <= HOP as i64,
                "speed {speed}: {at} {mapped}"
            );
            let level = out[at as usize];
            assert!((level - 1.0).abs() < 1e-9, "speed {speed}: {level}");
        }
        let rest = (0..out.len())
            .filter(|&i| !loud.contains(&(i as i64)))
            .fold(0.0_f64, |most, i| most.max(out[i].abs()));
        assert!(rest < 1e-9, "speed {speed}: {rest}");
    }
}

/// The caller's onset may be a hop out either way: the click moves by as much and stays one.
#[test]
fn an_onset_a_hop_out_still_gives_one_click() {
    let signal = click_train();
    for speed in [0.25, 4.0] {
        for error in [-(HOP as i64), HOP as i64] {
            let told: Vec<i64> = CLICKS.iter().map(|&at| at as i64 + error).collect();
            let frames = (FRAMES as f64 / speed) as usize;
            let out = &render(&[&signal], speed, &told, Transients::Preserve, frames)[0];
            let loud = above(out, 1e-5);
            assert_eq!(loud.len(), CLICKS.len(), "speed {speed} {error}: {loud:?}");
            for (&at, &click) in loud.iter().zip(&CLICKS) {
                // The map puts the told position on its output frame, the click that far from it.
                let told = ((click as i64 + error) as f64 / speed).round() as i64;
                assert_eq!(at, told - error, "speed {speed} {error}");
            }
        }
    }
}

/// A frame has the click only when it reads within half a window of it, so only those centred
/// within N / (2 s) of the map's frame put any of it out, each within half a window of its centre.
/// A click moved and kept whole would be N |1 - s| / (2 s) out; the phases carried on from one
/// frame to the next do not keep its shape, so it can be anywhere in those frames.
#[test]
fn without_detection_a_click_is_spread() {
    let signal = click_train();
    let found = onsets(&[&signal]);
    for speed in [0.25, 0.5, 2.0, 4.0] {
        let frames = (FRAMES as f64 / speed) as usize;
        let out = &render(&[&signal], speed, &found, Transients::Off, frames)[0];
        let bound = (LENGTH as f64 / (2.0 * speed)) as i64 + (LENGTH / 2) as i64;
        let mapped = CLICKS.map(|at| (at as f64 / speed).round() as i64);
        let loud = above(out, 1e-5);
        let farthest = loud
            .iter()
            .map(|&at| mapped.iter().map(|m| (at - m).abs()).min().unwrap())
            .max()
            .unwrap();
        let peak = out.iter().fold(0.0_f64, |most, x| most.max(x.abs()));
        assert!(farthest <= bound, "speed {speed}: {farthest} {bound}");
        assert!(farthest > HOP as i64, "speed {speed}: {farthest}");
        // No click comes through whole.
        assert!(peak < 0.75, "speed {speed}: {peak}");
    }
}

/// Twelve transients, more than are kept ahead at once: those the frames are past make room.
#[test]
fn a_transient_passed_makes_room_for_another() {
    let mut signal = vec![0.0; 30_000];
    let clicks: Vec<i64> = (0..12).map(|i| 3_000 + i * 2_000).collect();
    for &at in &clicks {
        signal[usize::try_from(at).unwrap()] = 1.0;
    }
    for speed in [0.5, 2.0] {
        let frames = (30_000.0 / speed) as usize;
        let out = &render(&[&signal], speed, &clicks, Transients::Preserve, frames)[0];
        let mapped: Vec<i64> = clicks
            .iter()
            .map(|&at| (at as f64 / speed).round() as i64)
            .collect();
        assert_eq!(above(out, 1e-5), mapped, "speed {speed}");
    }
}

/// Two clicks `apart` frames apart in the signal: where each lands, its level, and the rest.
#[test]
fn close_transients_give_one_click_each() {
    for apart in [100usize, 600, 1_023, 1_024, 1_100, 1_400, 1_600, 3_000] {
        let clicks = [12_000usize, 12_000 + apart];
        let mut signal = vec![0.0; 30_000];
        for at in clicks {
            signal[at] = 1.0;
        }
        for speed in [0.25, 0.5, 2.0, 4.0] {
            let frames = (30_000.0 / speed) as usize;
            let told: Vec<i64> = clicks.map(|at| at as i64).to_vec();
            let out = &render(&[&signal], speed, &told, Transients::Preserve, frames)[0];
            let loud = above(out, 1e-5);
            assert_eq!(loud.len(), 2, "apart {apart} speed {speed}: {loud:?}");
            let first = (clicks[0] as f64 / speed).round() as i64;
            // Less than a window apart, the second keeps its distance from the first.
            let second = if apart < LENGTH {
                first + apart as i64
            } else {
                (clicks[1] as f64 / speed).round() as i64
            };
            assert_eq!(loud, [first, second], "apart {apart} speed {speed}");
            // Whole, unless the two cannot both be.
            if apart < LENGTH || (apart as f64 / speed) >= LENGTH as f64 {
                for at in loud {
                    let level = out[at as usize];
                    assert!(
                        (level - 1.0).abs() < 1e-9,
                        "apart {apart} speed {speed}: {level}"
                    );
                }
            }
        }
    }
}

/// A click of 1 over a sine of 0.25: the sine's phase and level before, over and after it, against
/// the sine that carries on from the start.
#[test]
fn a_tone_under_a_click_keeps_its_phase_and_level() {
    let bin = 40.3;
    let at = sine_at(bin);
    let mut signal: Vec<f64> = (0..60_000).map(|n| 0.25 * at(n)).collect();
    let click = 30_000;
    signal[click] += 1.0;
    for speed in [0.25, 0.5, 2.0, 4.0] {
        let mapped = (click as f64 / speed).round() as usize;
        let frames = mapped + 12_000;
        for transients in [Transients::Preserve, Transients::Off] {
            let out = &render(&[&signal], speed, &[click as i64], transients, frames)[0];
            // The sine alone, fitted over a span clear of the click: amplitude and phase against
            // the signal's own sine.
            let clear = (LENGTH as f64 * (1.0 + speed.max(1.0 / speed))) as usize;
            let before = fit(out, mapped - clear - 1_024, 1_024, bin);
            let after = fit(out, mapped + clear, 1_024, bin);
            let turn = (after.1 - before.1 + PI).rem_euclid(2.0 * PI) - PI;
            // The level in quarter windows about the click, the click's own frames aside.
            let click_level =
                out[mapped] - before.0 * (omega(bin) * mapped as f64 + before.1).sin();
            // The level a quarter window at a time, about the click and over it, the click itself
            // taken out.
            let mut tone = out.clone();
            tone[mapped] -= 1.0;
            let levels: Vec<f64> = (-24..24)
                .map(|k: i64| fit(&tone, (mapped as i64 + k * 256) as usize, 256, bin).0)
                .collect();
            let low = levels.iter().copied().fold(f64::MAX, f64::min);
            let high = levels.iter().copied().fold(0.0, f64::max);
            if transients == Transients::Preserve {
                assert!(turn.abs() < 0.02, "speed {speed}: {turn}");
                for level in [before.0, after.0, low, high] {
                    assert!(db(level / 0.25).abs() < 0.5, "speed {speed}: {level}");
                }
                // The click, the tone taken from its frame.
                assert!(
                    (click_level - 1.0).abs() < 0.05,
                    "speed {speed}: {click_level}"
                );
            } else {
                assert!(click_level.abs() < 0.5, "speed {speed}: {click_level}");
            }
        }
    }
}

/// White noise about zero, `peak` from end to end.
fn noise(frames: usize, peak: f64) -> Vec<f64> {
    let mut state = 1u64;
    (0..frames)
        .map(|_| {
            // Marsaglia's xorshift.
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            peak * ((state >> 11) as f64 / (1u64 << 53) as f64 - 0.5)
        })
        .collect()
}

/// Noise, and a sawtooth of 110 Hz with its step every 436 frames, 10 s of each: neither is a series
/// of attacks.
#[test]
fn a_steady_sound_with_steps_or_noise_is_not_a_series_of_attacks() {
    let saw: Vec<f64> = (0..480_000)
        .map(|n| (f64::from(n) * 110.0 / RATE) % 1.0 - 0.5)
        .collect();
    for (name, signal) in [("noise", noise(480_000, 1.0)), ("saw", saw)] {
        let found = onsets(&[&signal]);
        // Those of its start.
        assert!(
            found.iter().all(|&at| at < LENGTH as i64),
            "{name}: {found:?}"
        );
    }
}

/// A click over a sine as loud as it, and over a quarter of that: found where it is, not where the
/// sine is large.
#[test]
fn a_click_under_a_tone_is_found_where_it_is() {
    for level in [2.0, 0.5, 0.25, 0.1] {
        let mut signal = sine(40.3, 0.25);
        signal[20_000] += level;
        let found = onsets(&[&signal]);
        assert_eq!(found[1..], [20_000], "click {level}");
    }
}

/// Two clicks from a quarter of a window to a window apart, as the detector gives them: one of
/// each comes out, the second as far from the first as in the signal.
#[test]
fn attacks_under_a_window_apart_give_one_click_each() {
    for apart in [100usize, 200, 250, 300, 500, 700, 1_000] {
        for phase in [0usize, 64, 200] {
            let clicks = [12_000 + phase, 12_000 + phase + apart];
            let mut signal = vec![0.0; 30_000];
            for at in clicks {
                signal[at] = 1.0;
            }
            let found = onsets(&[&signal]);
            if apart >= LENGTH / 4 {
                assert_eq!(
                    found,
                    clicks.map(|at| at as i64),
                    "apart {apart} phase {phase}"
                );
            }
            for speed in [0.25, 4.0] {
                let frames = (30_000.0 / speed) as usize;
                let out = &render(&[&signal], speed, &found, Transients::Preserve, frames)[0];
                let first = (clicks[0] as f64 / speed).round() as i64;
                assert_eq!(
                    above(out, 1e-5),
                    [first, first + apart as i64],
                    "apart {apart} phase {phase} speed {speed}"
                );
            }
        }
    }
}

/// The sine of `bin` in the `count` frames of `out` from `from`, by least squares: its amplitude,
/// and its phase against `sin(omega n)`.
fn fit(out: &[f64], from: usize, count: usize, bin: f64) -> (f64, f64) {
    let (mut ss, mut cc, mut sc, mut ys, mut yc) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for (n, y) in out.iter().enumerate().skip(from).take(count) {
        let (s, c) = (omega(bin) * n as f64).sin_cos();
        ss += s * s;
        cc += c * c;
        sc += s * c;
        ys += y * s;
        yc += y * c;
    }
    let det = ss * cc - sc * sc;
    let (a, b) = ((ys * cc - yc * sc) / det, (yc * ss - ys * sc) / det);
    (a.hypot(b), b.atan2(a))
}

/// A click in one channel over nothing, a sine in the other: one is reset under the other's
/// transient, which both channels share the frames of.
#[test]
fn a_transient_in_one_channel_leaves_the_others_tone() {
    let bin = 40.3;
    let at = sine_at(bin);
    let tone: Vec<f64> = (0..60_000).map(|n| 0.25 * at(n)).collect();
    let mut click = vec![0.0; 60_000];
    click[30_000] = 1.0;
    let channels: [&[f64]; 2] = [&click, &tone];
    let found = onsets(&channels);
    assert!(found.contains(&30_000), "{found:?}");
    for speed in [0.25, 0.5, 2.0, 4.0] {
        let mapped = (30_000.0 / speed) as usize;
        let frames = mapped + 12_000;
        let with = render(&channels, speed, &[30_000], Transients::Preserve, frames);
        let without = render(&channels, speed, &[], Transients::Preserve, frames);
        let clear = (LENGTH as f64 * (1.0 + speed.max(1.0 / speed))) as usize;
        let before = fit(&with[1], mapped - clear - 1_024, 1_024, bin);
        let after = fit(&with[1], mapped + clear, 1_024, bin);
        let turn = (after.1 - before.1 + PI).rem_euclid(2.0 * PI) - PI;
        // The tone against the same tone read with no transient told.
        let moved = (mapped - clear..mapped + clear)
            .map(|n| (with[1][n] - without[1][n]).abs())
            .fold(0.0_f64, f64::max);
        let rest = (0..frames)
            .filter(|&n| n != mapped)
            .fold(0.0_f64, |most, n| most.max(with[0][n].abs()));
        assert!(turn.abs() < 0.02, "speed {speed}: {turn}");
        assert!(db(after.0 / before.0).abs() < 0.5, "speed {speed}");
        assert!(
            (with[0][mapped] - 1.0).abs() < 0.05,
            "speed {speed}: {}",
            with[0][mapped]
        );
        // What the shared reset leaves: under -30 dB of the tone in the tone, and of the click
        // about it, where the tone's bins carried the click's on.
        assert!(db(moved / 0.25) < -30.0, "speed {speed}: {moved}");
        assert!(db(rest) < -30.0, "speed {speed}: {rest}");
    }
}

/// A click in each channel at times of its own: the detector gives both, and each lands on its
/// frame with nothing else in its channel.
#[test]
fn channels_with_their_own_transients_keep_them() {
    for apart in [600usize, 1_400, 5_000] {
        let mut left = vec![0.0; 30_000];
        let mut right = vec![0.0; 30_000];
        left[12_000] = 1.0;
        right[12_000 + apart] = 1.0;
        let channels: [&[f64]; 2] = [&left, &right];
        let found = onsets(&channels);
        assert_eq!(found, [12_000, 12_000 + apart as i64]);
        for speed in [0.5, 2.0] {
            let frames = (30_000.0 / speed) as usize;
            let out = render(&channels, speed, &found, Transients::Preserve, frames);
            let first = (12_000.0 / speed) as i64;
            let second = if apart < LENGTH {
                first + apart as i64
            } else {
                ((12_000 + apart) as f64 / speed) as i64
            };
            assert_eq!(above(&out[0], 1e-5), [first], "apart {apart} speed {speed}");
            assert_eq!(
                above(&out[1], 1e-5),
                [second],
                "apart {apart} speed {speed}"
            );
        }
    }
}

#[test]
fn a_transient_that_cannot_be_kept_is_refused() {
    let mut vocoder = PlacedVocoder::<f64>::new(
        ChannelCount::MONO,
        geometry(LENGTH, HOP),
        HopOffset::spread(0),
    );
    // Frames have been read up to half a window past the start.
    place_silence(&mut vocoder, 8);
    assert_eq!(
        vocoder.transient(1_000, 1_000),
        Err(TransientError::TooLate)
    );
    for i in 0..8 {
        vocoder
            .transient(10_000 + i * 2_000, 10_000 + i * 2_000)
            .unwrap();
    }
    assert_eq!(vocoder.transient(40_000, 40_000), Err(TransientError::Full));
    // Less than a window after the last, it is one with it and takes no room.
    assert_eq!(vocoder.transient(25_000, 24_500), Ok(()));
    // Out of order.
    assert_eq!(
        vocoder.transient(9_000, 9_000),
        Err(TransientError::TooLate)
    );
    // Left, they are forgotten, and there is room again.
    vocoder.relocate();
    assert_eq!(vocoder.transient(40_000, 40_000), Ok(()));
    // Turned off, those ahead are forgotten too: one before them is taken again after.
    vocoder.set_transients(Transients::Off);
    vocoder.set_transients(Transients::Preserve);
    assert_eq!(vocoder.transient(9_000, 9_000), Ok(()));
    vocoder.set_transients(Transients::Off);
    assert_eq!(vocoder.transients(), Transients::Off);
    for i in 0..20 {
        assert_eq!(
            vocoder.transient(50_000 + i * 2_000, 50_000 + i * 2_000),
            Ok(())
        );
    }
}

/// Onsets every 600 frames for ever: they are taken as one for a window from the first, then
/// refused until one is a window past the last taken.
#[test]
fn a_long_series_of_transients_is_not_followed_to_its_end() {
    let mut vocoder = PlacedVocoder::<f64>::new(
        ChannelCount::MONO,
        geometry(LENGTH, HOP),
        HopOffset::spread(0),
    );
    let told: Vec<_> = (0..6)
        .map(|i| {
            let at = 10_000 + i * 600;
            vocoder.transient(at, at)
        })
        .collect();
    let close = Err(TransientError::TooClose);
    // The third and the sixth are over a window past the first of those before, and under one
    // past the last taken.
    assert_eq!(told, [Ok(()), Ok(()), close, Ok(()), Ok(()), close]);
}

/// Places `count` frames at unit speed over silence.
fn place_silence(vocoder: &mut PlacedVocoder<f64>, count: usize) {
    let mut block = [0.0; HOP];
    for _ in 0..count {
        while vocoder.next_frame().is_none() {
            vocoder.read(PlanesMut::mono(&mut block)).unwrap();
        }
        let frame = vocoder.next_frame().unwrap();
        let centre = frame.centre();
        let placed = frame.at(centre).unwrap();
        placed.analyse(Planes::mono(&[0.0; LENGTH])).unwrap();
    }
}

#[test]
fn a_detector_refuses_another_width() {
    let mut detector = TransientDetector::<f64>::new(ChannelCount::STEREO, geometry(LENGTH, HOP));
    assert_eq!(
        detector.scan(Planes::mono(&[0.0; 10])),
        Err(BlockMismatch::Input {
            expected: ChannelCount::STEREO,
            found: ChannelCount::MONO
        })
    );
}
