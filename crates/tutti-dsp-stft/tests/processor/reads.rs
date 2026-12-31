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
    let said =
        PlacedReads::new(geometry, transients).range(path(0)..=path(frames as i64 - 1), speed);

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

/// A stretch of a path: its output frames from `start` on, at a speed that goes from `from` to
/// `to` over `length` of them.
struct Piece {
    start: i64,
    length: i64,
    at: f64,
    from: f64,
    to: f64,
    /// Whether the path jumps to where this piece starts.
    jumps: bool,
}

impl Piece {
    fn speed(&self, n: i64) -> f64 {
        let along = ((n - self.start) as f64 / self.length as f64).clamp(0.0, 1.0);
        self.from + (self.to - self.from) * along
    }

    /// The sample at output frame `n`, going on past the ends at the speed there.
    fn position(&self, n: i64) -> f64 {
        let x = (n - self.start) as f64;
        let length = self.length as f64;
        if x < 0.0 {
            self.at + self.from * x
        } else if x > length {
            self.at + (self.from + self.to) / 2.0 * length + self.to * (x - length)
        } else {
            self.at + self.from * x + (self.to - self.from) * x * x / (2.0 * length)
        }
    }
}

struct Path(Vec<Piece>);

impl Path {
    fn draw(draws: &mut Draws, frames: i64) -> Self {
        let speed = |draws: &mut Draws| match draws.below(8) {
            0 => 0.0,
            1 => 1.0,
            2 => 0.25,
            3 => 4.0,
            _ => 0.05 + draws.below(3_950) as f64 / 1_000.0,
        };
        let (mut pieces, mut start): (Vec<Piece>, i64) = (Vec::new(), 0);
        let mut at = 200_000.0;
        while start < frames {
            let length = 1 + draws.below(3_000) as i64;
            let jumps = start > 0 && draws.below(5) == 0;
            if jumps {
                at = (at + draws.below(40_000) as f64 - 20_000.0)
                    .max(100_000.0)
                    .round();
            }
            let from = speed(draws);
            let to = if draws.below(6) == 0 {
                speed(draws)
            } else {
                from
            };
            let piece = Piece {
                start,
                length,
                at,
                from,
                to,
                jumps,
            };
            at = piece.position(start + length);
            start += length;
            pieces.push(piece);
        }
        Self(pieces)
    }

    fn piece_at(&self, n: i64) -> usize {
        self.0.iter().rposition(|p| p.start <= n).unwrap_or(0)
    }

    /// The pieces the path can follow from the one at `index` without a jump.
    fn unbroken(&self, index: usize) -> &[Piece] {
        let first = (0..=index).rev().find(|&i| self.0[i].jumps).unwrap_or(0);
        let end = (index + 1..self.0.len())
            .find(|&i| self.0[i].jumps)
            .unwrap_or(self.0.len());
        &self.0[first..end]
    }

    /// The sample at `n` of the path that goes through the output frame `of` with no jump.
    fn position(&self, of: i64, n: i64) -> i64 {
        let pieces = self.unbroken(self.piece_at(of));
        let index = pieces.iter().rposition(|p| p.start <= n).unwrap_or(0);
        pieces[index].position(n).round() as i64
    }

    /// The first output frame of the path through `of` at or past the sample `position`.
    fn output(&self, of: i64, position: i64) -> i64 {
        let (mut low, mut high) = (of - 100_000, of + 100_000);
        while low < high {
            let middle = low + (high - low) / 2;
            if self.position(of, middle) < position {
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        low
    }

    /// What `PlacedReads` says for the output frames `first..=last`.
    fn said(&self, reads: PlacedReads, first: i64, last: i64) -> Vec<(i64, i64)> {
        let context = reads.context().get() as i64;
        let (first, last) = (first - context, last + context);
        let mut said = Vec::new();
        for (index, piece) in self.0.iter().enumerate() {
            let from = if index == 0 {
                first
            } else {
                piece.start.max(first)
            };
            let to = match self.0.get(index + 1) {
                Some(next) => (next.start - 1).min(last),
                None => last,
            };
            // A ramp is asked for 512 frames at a time, at the fastest speed of each.
            let step = if piece.from == piece.to {
                i64::MAX / 2
            } else {
                512
            };
            let mut x = from;
            while x <= to {
                let y = to.min(x + step - 1);
                let speed = piece.speed(x).max(piece.speed(y + 1));
                let range = reads.range(
                    piece.position(x).round() as i64..=piece.position(y).round() as i64,
                    speed,
                );
                said.push((range.start, range.end - 1));
                x = y + 1;
            }
        }
        said.sort_unstable();
        let mut merged: Vec<(i64, i64)> = Vec::new();
        for (a, b) in said {
            match merged.last_mut() {
                Some(last) if a <= last.1 + 1 => last.1 = last.1.max(b),
                _ => merged.push((a, b)),
            }
        }
        merged
    }
}

/// Makes a stretch of a path whose speed changes and jumps before, in and after it, and returns
/// the first read, if any, that `PlacedReads` does not say.
fn run_changing(draws: &mut Draws) -> Option<String> {
    let (window, hop) =
        [(1_024, 256), (512, 128), (1_024, 128), (256, 64)][draws.below(4) as usize];
    let transients = [Transients::Off, Transients::Preserve][draws.below(2) as usize];
    let geometry = ColaGeometry::try_from(StftGeometry::new(
        SampleRate::HZ_48000,
        WindowLength::new(Samples::new(window)).expect("a window"),
        HopSize::new(Samples::new(hop)).expect("a hop"),
    ))
    .expect("a quarter hop");
    let (length, step) = (window as i64, hop as i64);
    let margin = length + 2 * step;

    // The output frames asked about, and where the vocoder starts: there or well before.
    let first = draws.below(8_000) as i64;
    let last = first + draws.below(3_000) as i64;
    let start = if draws.below(2) == 0 { first } else { 0 };
    let path = Path::draw(draws, last + 8_000);
    let said = path.said(PlacedReads::new(geometry, transients), first, last);

    let mut attacks = vec![50_000];
    while let Some(&at) = attacks.last()
        && at < 400_000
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
    vocoder.start(start);
    let mut detector = TransientDetector::<f32>::new(ChannelCount::MONO, geometry);
    let mut detected_to = path.position(start - length, start - length) - (length + step);
    detector.start(detected_to);
    let mut samples = vec![0.0; window];
    let mut block = vec![0.0; hop];
    let mut output = vec![0.0; (last + 1 - start) as usize];
    let mut written = 0;
    let mut followed = path.piece_at(start - length);
    while written < output.len() {
        if let Some(centre) = vocoder.next_frame().map(|frame| frame.centre()) {
            // Frames that overlap none of those asked about are read for others.
            let counts = centre > first - length / 2 && centre <= last + length / 2;
            let index = path.piece_at(centre);
            if path.0[followed + 1..=index.max(followed)]
                .iter()
                .any(|p| p.jumps)
            {
                vocoder.relocate();
                detected_to = path.position(centre, centre - length) - (length + step);
                detector.start(detected_to);
            }
            followed = followed.max(index);
            let mut reads = Vec::new();
            if transients == Transients::Preserve {
                let need = path
                    .position(centre, centre + margin)
                    .max(path.position(centre, centre) + margin)
                    + 2 * step;
                while detected_to < need {
                    signal.read = None;
                    signal.fill(detected_to, &mut block);
                    reads.extend(signal.read);
                    detected_to += step;
                    let mut done = 0;
                    while done < hop {
                        let found = detector.scan(Planes::mono(&block[done..])).expect("mono");
                        done += found.consumed.get();
                        if let Some(onset) = found.onset {
                            // One out of place for this path is ordinary sound.
                            let _ = vocoder.transient(path.output(centre, onset), onset);
                        }
                    }
                }
            }
            let frame = vocoder.next_frame().expect("still next");
            let placed = frame
                .at(path.position(centre, centre))
                .expect("a path in reach");
            signal.read = None;
            signal.fill(placed.position() - length / 2, &mut samples);
            reads.extend(signal.read);
            placed.analyse(Planes::mono(&samples)).expect("a window");
            if counts {
                for (a, b) in reads {
                    if !said.iter().any(|&(x, y)| x <= a && b <= y) {
                        return Some(format!(
                            "window {window} hop {hop} {transients:?}: {a}..={b} read for frames \
                             {first}..={last}, said {said:?}"
                        ));
                    }
                }
            }
        }
        let read = vocoder
            .read(PlanesMut::mono(&mut output[written..]))
            .expect("mono");
        written += read.get();
    }
    None
}

/// Where the speed changes, ramps or jumps before, in and after the output frames asked about,
/// the ranges for the pieces within the context of them hold all that is read for them.
#[test]
fn nothing_is_read_outside_of_the_ranges_of_a_changing_path() {
    let mut draws = Draws(11);
    for case in 0..1_500 {
        let state = draws.0;
        if let Some(outside) = run_changing(&mut draws) {
            panic!("case {case} (draws {state}): {outside}");
        }
    }
}
