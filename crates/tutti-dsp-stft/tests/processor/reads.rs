//! `PlacedReads` against what a vocoder and its detector read.

use tutti_buffers::{ChannelCount, Planes, PlanesMut};
use tutti_dsp_stft::{
    ColaGeometry, HopOffset, HopSize, PlacedReads, PlacedVocoder, StftGeometry, TransientDetector,
    Transients, WindowLength,
};
use tutti_units::{SampleRate, Samples};

/// A recording that notes which of its samples were read.
struct Noted {
    /// The samples each attack starts on, in order.
    attacks: Vec<i64>,
    read: Option<(i64, i64)>,
}

impl Noted {
    fn fill(&mut self, first: i64, out: &mut [f32]) {
        for (n, x) in (first..).zip(out.iter_mut()) {
            let tone = 0.05 * (n as f32 * 0.07).sin();
            let after = self
                .attacks
                .iter()
                .rev()
                .find(|&&at| at <= n)
                .map_or(i64::MAX, |&at| n - at);
            // A burst of noise: an attack to the detector.
            let noise = (n.wrapping_mul(0x9E37_79B9) as u32).wrapping_mul(0x85EB_CA6B);
            let burst = if after < 600 {
                (noise as f32 / u32::MAX as f32 - 0.5) * (1.0 - after as f32 / 600.0)
            } else {
                0.0
            };
            *x = tone + burst;
        }
        let last = first + out.len() as i64 - 1;
        self.read = Some(
            self.read
                .map_or((first, last), |(a, b)| (a.min(first), b.max(last))),
        );
    }
}

/// Draws from a fixed seed.
struct Draws(u64);

impl Draws {
    fn below(&mut self, most: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        (self.0 >> 33) % most
    }
}

/// What a run read, and what was said to be read.
struct Run {
    read: (i64, i64),
    said: (i64, i64),
}

/// Makes the output frames `0..frames` along a path at `speed` from the sample `from`, as the
/// vocoder's docs ask, and notes what is read.
fn run(
    draws: &mut Draws,
    window: usize,
    hop: usize,
    transients: Transients,
    speed: f64,
    frames: usize,
) -> Run {
    let geometry = ColaGeometry::try_from(StftGeometry::new(
        SampleRate::HZ_48000,
        WindowLength::new(Samples::new(window)).expect("a window"),
        HopSize::new(Samples::new(hop)).expect("a hop"),
    ))
    .expect("a quarter hop");
    let from = 100_000 + draws.below(1_000) as i64;
    let path = |n: i64| from + (n as f64 * speed).round() as i64;

    // Attacks from before the range to past it, some close enough to be one group.
    let span = (frames as f64 * speed) as i64 + 8 * window as i64;
    let mut attacks = vec![from - 4 * window as i64 + draws.below(window as u64) as i64];
    while let Some(&at) = attacks.last()
        && at < from + span
    {
        let apart = match draws.below(3) {
            0 => 70 + draws.below(window as u64),
            _ => window as u64 / 2 + draws.below(4 * window as u64),
        };
        attacks.push(at + apart as i64);
    }
    let mut signal = Noted {
        attacks,
        read: None,
    };

    let mut vocoder = PlacedVocoder::<f32>::new(
        ChannelCount::MONO,
        geometry,
        HopOffset::spread(draws.below(8) as u32),
    );
    vocoder.set_transients(transients);
    vocoder.start(0);
    let said = vocoder
        .reads()
        .range(path(0)..=path(frames as i64 - 1), speed);
    assert_eq!(
        vocoder.reads(),
        PlacedReads::new(geometry, transients),
        "the same from the geometry"
    );

    let (length, step) = (window as i64, hop as i64);
    let mut detector = TransientDetector::<f32>::new(ChannelCount::MONO, geometry);
    let mut detected_to = path(-length) - (length + step);
    detector.start(detected_to);
    let mut samples = vec![0.0; window];
    let mut block = vec![0.0; hop];
    let mut output = vec![0.0; frames];
    let mut written = 0;
    while written < frames {
        if let Some(centre) = vocoder.next_frame().map(|frame| frame.centre()) {
            if transients == Transients::Preserve {
                let margin = length + 2 * step;
                let need = path(centre + margin).max(path(centre) + margin) + 2 * step;
                while detected_to < need {
                    signal.fill(detected_to, &mut block);
                    detected_to += step;
                    let mut done = 0;
                    while done < hop {
                        let found = detector.scan(Planes::mono(&block[done..])).expect("mono");
                        done += found.consumed.get();
                        if let Some(onset) = found.onset {
                            let output = ((onset - from) as f64 / speed.max(1e-9)).round() as i64;
                            // One out of place for this path is ordinary sound.
                            if speed > 0.0 {
                                let _ = vocoder.transient(output, onset);
                            }
                        }
                    }
                }
            }
            let frame = vocoder.next_frame().expect("still next");
            let placed = frame.at(path(centre)).expect("a path in reach");
            signal.fill(placed.position() - length / 2, &mut samples);
            placed.analyse(Planes::mono(&samples)).expect("a window");
        }
        let read = vocoder
            .read(PlanesMut::mono(&mut output[written..]))
            .expect("mono");
        written += read.get();
    }
    let read = signal.read.expect("frames were read");
    Run {
        read,
        said: (said.start, said.end - 1),
    }
}

/// Nothing is read outside of the range said, at drawn speeds, geometries and attacks, and the
/// range reaches little past the furthest reads of those runs.
#[test]
fn nothing_is_read_outside_of_the_range() {
    let mut draws = Draws(7);
    // The least the range reached past the reads, in windows, over all runs of one kind.
    let mut tightest = [[f64::MAX; 2]; 2];
    for case in 0..1_500 {
        let (window, hop) =
            [(1_024, 256), (512, 128), (1_024, 128), (256, 64)][draws.below(4) as usize];
        let transients = [Transients::Off, Transients::Preserve][draws.below(2) as usize];
        let speed = match draws.below(8) {
            0 => 0.0,
            1 => 1.0,
            2 => 0.25,
            3 => 4.0,
            _ => 0.05 + draws.below(3_950) as f64 / 1_000.0,
        };
        let frames = 1 + draws.below(6_000) as usize;
        let state = draws.0;
        let run = run(&mut draws, window, hop, transients, speed, frames);
        let (before, after) = (run.read.0 - run.said.0, run.said.1 - run.read.1);
        assert!(
            before >= 0 && after >= 0,
            "case {case} (draws {state}): window {window} hop {hop} {transients:?} speed {speed} \
             {frames} frames read {:?}, said {:?}",
            run.read,
            run.said,
        );
        let kind = usize::from(transients == Transients::Preserve);
        for (side, spare) in [before, after].into_iter().enumerate() {
            tightest[kind][side] = tightest[kind][side].min(spare as f64 / window as f64);
        }
    }
    println!("tightest spare, in windows, [off, preserve][before, after]: {tightest:?}");
    for spare in tightest.as_flattened() {
        assert!(*spare < 0.6, "{tightest:?}");
    }
}
