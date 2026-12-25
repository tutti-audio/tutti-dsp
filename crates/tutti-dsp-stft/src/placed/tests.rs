use std::f64::consts::TAU;

use tutti_dsp_window::CosineWindow;
use tutti_units::SampleRate;

use super::*;
use crate::testing::{RATE, measured_frequency};
use crate::{HopSize, StftGeometry, WindowLength};

mod transients;

const LENGTH: usize = 1_024;
const HOP: usize = 256;

fn geometry(length: usize, hop: usize) -> ColaGeometry {
    ColaGeometry::try_from(
        StftGeometry::new(
            SampleRate::new(RATE).unwrap(),
            WindowLength::new(Samples::new(length)).unwrap(),
            HopSize::new(Samples::new(hop)).unwrap(),
        )
        .with_window(CosineWindow::HANN),
    )
    .unwrap()
}

fn vocoder(offset: u32) -> PlacedVocoder<f64> {
    PlacedVocoder::new(
        ChannelCount::MONO,
        geometry(LENGTH, HOP),
        HopOffset::spread(offset),
    )
}

/// The frequency of bin `bin`, in radians a frame.
fn omega(bin: f64) -> f64 {
    TAU * bin / LENGTH as f64
}

/// A sine of `bin` bins at frame `n` of the signal.
fn sine_at(bin: f64) -> impl Fn(i64) -> f64 {
    move |n| (omega(bin) * n as f64 + 0.3).sin()
}

/// Places and runs one frame along `path`, reading `signal`, and returns the frame's centre and
/// the position it was read around.
fn step(
    vocoder: &mut PlacedVocoder<f64>,
    path: &impl Fn(i64) -> i64,
    signal: &impl Fn(i64) -> f64,
) -> (i64, i64) {
    let length = vocoder.length().get();
    let frame = vocoder.next_frame().expect("output is read");
    let centre = frame.centre();
    let placed = frame.at(path(centre)).expect("a path forward");
    let position = placed.position();
    let first = position - (length / 2) as i64;
    let window: Vec<f64> = (0..length as i64).map(|i| signal(first + i)).collect();
    placed.analyse(Planes::mono(&window)).unwrap();
    (centre, position)
}

/// Fills `out` in pieces of `cut` frames.
fn render(
    vocoder: &mut PlacedVocoder<f64>,
    path: &impl Fn(i64) -> i64,
    signal: &impl Fn(i64) -> f64,
    out: &mut [f64],
    cut: usize,
) {
    for piece in out.chunks_mut(cut) {
        let mut written = 0;
        // A frame a hop, and the frames of a start.
        for _ in 0..piece.len() + LENGTH {
            if written == piece.len() {
                break;
            }
            if vocoder.ready() == Samples::ZERO {
                step(vocoder, path, signal);
            }
            written += vocoder
                .read(PlanesMut::mono(&mut piece[written..]))
                .unwrap()
                .get();
        }
        assert_eq!(written, piece.len(), "frames that finish no output");
    }
}

/// A path at `speed` frames of the signal a frame of output.
fn at_speed(speed: f64) -> impl Fn(i64) -> i64 {
    move |n| (speed * n as f64).round() as i64
}

fn worst(out: &[f64], want: impl Fn(usize) -> f64) -> f64 {
    out.iter()
        .enumerate()
        .map(|(n, y)| (y - want(n)).abs())
        .fold(0.0, f64::max)
}

/// Offsets spread as van der Corput's sequence: halves, then quarters, then eighths.
#[test]
fn offsets_spread_over_a_hop() {
    let frames: Vec<usize> = (0..8)
        .map(|i| HopOffset::spread(i).frames(Samples::new(256)).get())
        .collect();
    assert_eq!(frames, [0, 128, 64, 192, 32, 160, 96, 224]);
    assert_eq!(
        HopOffset::spread(u32::MAX).frames(Samples::new(256)).get(),
        255
    );
}

/// Frames start on the grid, from the first that overlaps the first frame wanted: `length / hop`
/// of them before any output, at every offset.
#[test]
fn a_start_runs_the_frames_that_overlap_the_first() {
    for (index, offset) in [(0, 0), (1, 128), (3, 192)] {
        let mut vocoder = vocoder(index);
        for first in [0i64, 1_000, -300] {
            vocoder.start(first);
            let mut starts = Vec::new();
            while vocoder.ready() == Samples::ZERO {
                let (centre, _) = step(&mut vocoder, &|n| n, &|_| 0.0);
                starts.push(centre - (LENGTH / 2) as i64);
            }
            assert_eq!(starts.len(), LENGTH / HOP);
            assert!(
                starts
                    .iter()
                    .all(|s| (s - offset).rem_euclid(HOP as i64) == 0)
            );
            assert!(first - (LENGTH as i64) < starts[0] && starts[LENGTH / HOP - 1] <= first);
            // The hop the last of them finishes, from the first frame wanted.
            let end = starts[LENGTH / HOP - 1] + HOP as i64;
            assert_eq!(vocoder.ready().get() as i64, end - first);
            assert!(vocoder.next_frame().is_none());
        }
    }
}

/// On a path of unit slope the output is the signal, shifted as the path says, from the first
/// frame: within the `1e-10` of the transforms' rounding, for a sine between bins and for a
/// signal of no period.
#[test]
fn a_unit_path_gives_the_signal_from_the_first_frame() {
    let noise = |n: i64| {
        let x = (n as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        (x >> 40) as f64 / (1u64 << 23) as f64 - 1.0
    };
    for first in [0i64, 1_000] {
        for shift in [0i64, 4_321, -77] {
            for signal in [&sine_at(40.37) as &dyn Fn(i64) -> f64, &noise] {
                let mut vocoder = vocoder(1);
                vocoder.start(first);
                let mut out = vec![0.0; 4_000];
                render(&mut vocoder, &|n| n + shift, &signal, &mut out, 300);
                let error = worst(&out, |n| signal(first + n as i64 + shift));
                assert!(error < 1e-10, "from {first} by {shift}: {error}");
            }
        }
    }
}

/// A sine on a bin's centre is three bins of a Hann window's transform, which hold their phases
/// against each other: at any speed the output is that sine exactly, running on from the first
/// frame's phase. The first frame is read around `p` with its centre at `c`, so the output is the
/// sine `p - c` frames on, from the first frame wanted.
#[test]
fn a_primed_start_is_the_sine_at_its_analytic_phase() {
    let signal = sine_at(40.0);
    for speed in [0.25, 0.5, 1.0, 2.0, 4.0] {
        for (index, first) in [(0, 0i64), (1, 5_000)] {
            let path = at_speed(speed);
            let mut vocoder = vocoder(index);
            vocoder.start(first);
            let (centre, position) = step(&mut vocoder, &path, &signal);
            let mut out = vec![0.0; 6_000];
            render(&mut vocoder, &path, &signal, &mut out, 512);
            let error = worst(&out, |n| signal(first + n as i64 + position - centre));
            assert!(error < 1e-9, "speed {speed} from {first}: {error}");
        }
    }
}

/// A sine between bins keeps its frequency at every speed, within a hundredth of a bin as the
/// streaming vocoder does, and lasts as long as the path takes through it: a signal that ends at
/// frame `L` is full to output frame `L / speed` less a window and silent once no frame reads it.
#[test]
fn a_sine_keeps_its_frequency_for_the_duration_of_the_path() {
    let end = 8_000i64;
    let sine = sine_at(40.37);
    let signal = move |n: i64| if (0..end).contains(&n) { sine(n) } else { 0.0 };
    for speed in [0.25, 0.5, 1.5, 2.0, 4.0] {
        let lasts = (end as f64 / speed) as usize;
        let mut vocoder = vocoder(0);
        // The last frame to read any of the signal has its window's first frame before `end`, so
        // it starts before `(end + length / 2) / speed - length / 2` and writes a window on.
        let over = ((end as usize + LENGTH / 2) as f64 / speed) as usize + LENGTH / 2;
        let mut out = vec![0.0; over + LENGTH];
        render(&mut vocoder, &at_speed(speed), &signal, &mut out, 512);
        // Past the frames whose windows reach before the signal's start.
        let full = (LENGTH as f64 / speed) as usize;
        let steady = &out[full..lasts - LENGTH];
        if steady.len() > 2 * LENGTH {
            let found = measured_frequency(steady, LENGTH, 64);
            let want = 40.37 * RATE / LENGTH as f64;
            assert!(
                (found - want).abs() < 0.01 * RATE / LENGTH as f64,
                "speed {speed}: {found} Hz for {want} Hz"
            );
        }
        let rms = |x: &[f64]| (x.iter().map(|y| y * y).sum::<f64>() / x.len() as f64).sqrt();
        let body = rms(&out[lasts - LENGTH - 256..lasts - LENGTH]);
        assert!((body - 0.5f64.sqrt()).abs() < 0.02, "speed {speed}: {body}");
        let silent = rms(&out[over..]);
        assert!(silent < 1e-10, "speed {speed}: {silent}");
    }
}

/// The samples do not depend on how the output is read, nor on when the priming frames are run.
#[test]
fn however_it_is_cut_the_output_is_the_same() {
    let signal = sine_at(12.6);
    let path = at_speed(1.7);
    for index in [0, 1] {
        let whole = {
            let mut vocoder = vocoder(index);
            vocoder.start(100);
            let mut out = vec![0.0; 3_000];
            render(&mut vocoder, &path, &signal, &mut out, 3_000);
            out
        };
        for cut in [1, 64, 255, 257, 1_000] {
            let mut vocoder = vocoder(index);
            vocoder.start(100);
            let mut out = vec![0.0; 3_000];
            render(&mut vocoder, &path, &signal, &mut out, cut);
            assert_eq!(out, whole, "cut at {cut}");
        }
        // One priming frame at a time, with reads of nothing between.
        let mut vocoder = vocoder(index);
        vocoder.start(100);
        let mut out = vec![0.0; 3_000];
        for _ in 0..LENGTH / HOP {
            assert_eq!(
                vocoder.read(PlanesMut::mono(&mut out)).unwrap(),
                Samples::ZERO
            );
            step(&mut vocoder, &path, &signal);
        }
        render(&mut vocoder, &path, &signal, &mut out, 3_000);
        assert_eq!(out, whole);
    }
}

/// A step back is refused, and one of more than a window and a frame; a step of a window and a
/// frame is taken as a window; a path four times as fast as the output, a window a hop, is taken
/// as stated. A refusal changes nothing.
#[test]
fn a_position_behind_or_past_a_window_on_is_refused() {
    let mut vocoder = vocoder(0);
    let silent = [0.0; LENGTH];
    let at = |vocoder: &mut PlacedVocoder<f64>, position| {
        vocoder
            .next_frame()
            .unwrap()
            .at(position)
            .map(|placed| placed.position())
    };
    let run = |vocoder: &mut PlacedVocoder<f64>, position| {
        let placed = vocoder.next_frame().unwrap().at(position).unwrap();
        let taken = placed.position();
        placed.analyse(Planes::mono(&silent)).unwrap();
        let mut out = [0.0; HOP];
        vocoder.read(PlanesMut::mono(&mut out)).unwrap();
        taken
    };
    let window = LENGTH as i64;
    assert_eq!(run(&mut vocoder, -5_000), -5_000);
    assert_eq!(
        at(&mut vocoder, -5_001),
        Err(PlaceError::Backward {
            from: -5_000,
            to: -5_001
        })
    );
    assert_eq!(
        at(&mut vocoder, -5_000 + window + 2),
        Err(PlaceError::TooFar {
            from: -5_000,
            to: -5_000 + window + 2
        })
    );
    // Four frames of the signal a frame of output, exactly.
    for k in 1..4 {
        assert_eq!(run(&mut vocoder, -5_000 + k * window), -5_000 + k * window);
    }
    // A frame over is taken a frame short, and the next is measured from what was stated: a
    // window and a frame on from that again, which is two past what was taken.
    let from = -5_000 + 3 * window;
    assert_eq!(run(&mut vocoder, from + window + 1), from + window);
    assert_eq!(run(&mut vocoder, from + 2 * window + 2), from + 2 * window);
    // A hold takes the same position again.
    let same = from + 2 * window + 2;
    assert_eq!(run(&mut vocoder, same), same);
    // After a relocation any position is taken.
    vocoder.relocate();
    assert_eq!(run(&mut vocoder, -90_000), -90_000);
}

/// A path that stands still holds the sound: a bin-centred sine runs on at its frequency, whether
/// the path stopped after moving or never moved, where the bin's own frequency is all there is to
/// go by. Bin 41 turns a quarter of a cycle past a whole number each hop.
#[test]
fn a_path_that_stands_still_holds_the_pitch() {
    let signal = sine_at(41.0);
    for stops_at in [2_000, -(LENGTH as i64)] {
        let path = |n: i64| n.min(stops_at);
        let mut vocoder = vocoder(0);
        // What an earlier start measured is forgotten.
        let mut before = vec![0.0; 2_000];
        render(&mut vocoder, &|n| n, &sine_at(30.0), &mut before, 512);
        vocoder.start(0);
        let (centre, position) = step(&mut vocoder, &path, &signal);
        let mut out = vec![0.0; 6_000];
        render(&mut vocoder, &path, &signal, &mut out, 512);
        let error = worst(&out, |n| signal(n as i64 + position - centre));
        assert!(error < 1e-9, "stopped at {stops_at}: {error}");
    }
}

/// After a relocation the frames take the phases they are read with: on a path of unit slope the
/// output is the signal at the new place once every frame over a frame of output is from there.
#[test]
fn a_relocated_path_is_the_signal_once_the_old_frames_are_past() {
    let signal = sine_at(40.37);
    let mut vocoder = vocoder(0);
    let mut out = vec![0.0; 8_192];
    render(&mut vocoder, &|n| n, &signal, &mut out[..4_096], 256);
    vocoder.relocate();
    render(
        &mut vocoder,
        &|n| n - 1_001,
        &signal,
        &mut out[4_096..],
        256,
    );
    let after = worst(&out[4_096 + LENGTH..], |n| {
        signal(4_096 + LENGTH as i64 + n as i64 - 1_001)
    });
    assert!(after < 1e-10, "{after}");
}

/// A window of another shape is refused and changes nothing.
#[test]
fn a_window_of_another_shape_is_refused() {
    let mut vocoder = vocoder(0);
    let long = vec![0.0; LENGTH + 1];
    let placed = vocoder.next_frame().unwrap().at(7).unwrap();
    assert!(matches!(
        placed.analyse(Planes::mono(&long)),
        Err(BlockMismatch::Frames { .. })
    ));
    let stereo = vec![0.0; 2 * LENGTH];
    let placed = vocoder.next_frame().unwrap().at(7).unwrap();
    let planes = Planes::new(&stereo, ChannelCount::STEREO).unwrap();
    assert!(matches!(
        placed.analyse(planes),
        Err(BlockMismatch::Input { .. })
    ));
    let mut out = [0.0; 2];
    assert!(
        vocoder
            .read(PlanesMut::new(&mut out, ChannelCount::STEREO).unwrap())
            .is_err()
    );
    // Position 7 was never taken: any may follow.
    assert!(vocoder.next_frame().unwrap().at(-7).is_ok());
}
