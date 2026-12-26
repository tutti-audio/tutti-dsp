use core::ops::{Range, RangeInclusive};

use tutti_units::{ReadPosition, Real, Samples};

use super::{Course, Cycle, FRAME, Interpolation, Key, PlaybackPosition, SampleReader};
use crate::layout::PathLoop;
use crate::{LoopType, ReadRate};

/// The most spans a [`TouchedSpans`] holds. Past it the two nearest are joined.
const CAPACITY: usize = 8;

/// The stored frames a read asks for: at most eight spans, in order.
///
/// A *span* is a run of frames. None is empty, and no two overlap or touch. It comes from
/// [`SampleReader::touched`] and [`SampleReader::upcoming`], and says what to have in memory. When
/// more than eight would be needed, the two nearest are joined, so the spans may then include
/// frames that are not asked for.
///
/// See [`SampleReader::touched`] for an example.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TouchedSpans {
    spans: [Range<Samples>; CAPACITY],
    len: usize,
}

impl TouchedSpans {
    fn new() -> Self {
        Self {
            spans: core::array::from_fn(|_| Samples::ZERO..Samples::ZERO),
            len: 0,
        }
    }

    /// Returns the spans, from the lowest frame.
    #[must_use]
    pub fn as_slice(&self) -> &[Range<Samples>] {
        &self.spans[..self.len]
    }

    /// Adds `start..end`, joining it with every span it overlaps or touches.
    fn add(&mut self, start: usize, end: usize) {
        let mut merged = [(0, 0); CAPACITY + 1];
        let mut len = 0;
        let mut new = Some((start, end));
        for span in &self.spans[..self.len] {
            let (s, e) = (span.start.get(), span.end.get());
            match new {
                Some((start, end)) if e < start => {
                    merged[len] = (s, e);
                    new = Some((start, end));
                }
                Some((start, end)) if end < s => {
                    merged[len] = (start, end);
                    len += 1;
                    merged[len] = (s, e);
                    new = None;
                }
                Some((start, end)) => {
                    new = Some((start.min(s), end.max(e)));
                    continue;
                }
                None => merged[len] = (s, e),
            }
            len += 1;
        }
        if let Some(last) = new {
            merged[len] = last;
            len += 1;
        }
        // One too many: the two with the fewest frames between them become one.
        if len > CAPACITY {
            let mut nearest = 1;
            for i in 2..len {
                if merged[i].0 - merged[i - 1].1 < merged[nearest].0 - merged[nearest - 1].1 {
                    nearest = i;
                }
            }
            merged[nearest - 1].1 = merged[nearest].1;
            merged.copy_within(nearest + 1..len, nearest);
            len -= 1;
        }
        for (span, &(s, e)) in self.spans.iter_mut().zip(&merged[..len]) {
            *span = Samples::new(s)..Samples::new(e);
        }
        self.len = len;
    }
}

/// What an interpolation asks for around positions, in counts.
#[derive(Clone, Copy)]
enum Reach {
    /// The whole frames at and around the positions, and this many more each side.
    Frames(i64),
    /// Every frame within `reach` frames of a position, but at one whole frame that frame alone
    /// where `impulse`.
    Sinc { reach: f64, impulse: bool },
}

impl Reach {
    fn new<F: Real>(interpolation: Interpolation<'_, F>, rate: ReadRate) -> Self {
        match interpolation {
            Interpolation::Linear => Self::Frames(0),
            Interpolation::CubicHermite => Self::Frames(1),
            Interpolation::Sinc(band) => Self::Sinc {
                reach: band.half_width() / band.scale(rate.get()),
                impulse: band.gives_frames(rate.get()),
            },
        }
    }

    /// The first and last path frame a read of the positions `from..=to`, in counts, asks for.
    fn taps(self, from: i128, to: i128) -> (i64, i64) {
        let split = |at: i128| {
            let whole = (at >> ReadPosition::FRACTION_BITS) as i64;
            (
                whole,
                (at - (i128::from(whole) << ReadPosition::FRACTION_BITS)) as u64,
            )
        };
        let ((first, early), (last, late)) = (split(from), split(to));
        match self {
            // At one whole frame a line and a cubic ask for that frame alone.
            Self::Frames(_) if from == to && early == 0 => (first, first),
            Self::Frames(more) => (first - more, last + i64::from(late != 0) + more),
            // As `Taps::interpolate` finds them, from the fraction.
            Self::Sinc { impulse: true, .. } if from == to && early == 0 => (first, first),
            Self::Sinc { reach, impulse } => {
                let offset = |fraction: u64| fraction as f64 / FRAME as f64;
                // Where a whole position asks for its frame alone, the positions beside it ask
                // for the furthest frames at that end: those just past it, or just before.
                let low = match early {
                    0 if impulse => <f64 as Real>::floor(-reach) as i64 + 1,
                    _ => <f64 as Real>::ceil(offset(early) - reach) as i64,
                };
                let high = match late {
                    0 if impulse => <f64 as Real>::ceil(reach) as i64 - 1,
                    _ => <f64 as Real>::floor(offset(late) + reach) as i64,
                };
                (first + low, last + high)
            }
        }
    }
}

/// Where the stored frames of path frames go.
struct Stored {
    frames: i64,
    reverse: bool,
    spans: TouchedSpans,
}

impl Stored {
    /// Adds the path frames `first..=last`, those outside the sample left out.
    fn add(&mut self, first: i64, last: i64) {
        let (first, last) = (first.max(0), last.min(self.frames - 1));
        if first > last {
            return;
        }
        let (first, last) = if self.reverse {
            (self.frames - 1 - last, self.frames - 1 - first)
        } else {
            (first, last)
        };
        self.spans.add(first as usize, last as usize + 1);
    }

    /// Adds the frames a loop plays at the path frames `first..=last`, as [`Cycle::frame`] maps
    /// them.
    fn add_looped(&mut self, cycle: Cycle, first: i64, last: i64) {
        if first > last {
            return;
        }
        let (start, length, anchor) = (cycle.start, cycle.length, cycle.anchor);
        // The frames of one pass, counted from the pass's start in the order it plays.
        let (origin, period) = match cycle.loop_type {
            LoopType::Forward => (start, length),
            LoopType::Backward | LoopType::Alternating => (anchor, cycle.period),
        };
        if last - first + 1 >= period {
            self.add(start, start + length - 1);
            return;
        }
        let turn = (first - origin).rem_euclid(period);
        let end = turn + (last - first);
        // Up to two runs of turns: to the pass's end, and on from its start.
        for (from, to) in [(turn, end.min(period - 1)), (0, end - period)] {
            if from > to {
                continue;
            }
            match cycle.loop_type {
                LoopType::Forward => self.add(start + from, start + to),
                LoopType::Backward => self.add(anchor - to, anchor - from),
                LoopType::Alternating => {
                    // Downward over the first `length` turns, and back up after them.
                    if from < length {
                        self.add(anchor - to.min(length - 1), anchor - from);
                    }
                    if to >= length {
                        let up = start - (length - 1);
                        self.add(up + from.max(length), up + to);
                    }
                }
            }
        }
    }
}

impl SampleReader {
    /// Returns the stored frames a read at positions within `positions` asks for, at steps of at
    /// most `rate`.
    ///
    /// Use it to load the frames before you read them. The positions are those
    /// [`read_along`](Self::read_along) takes, folded by the layout's loop, with this reader's key
    /// down or released. The spans are of the sample's stored frames, so for a reversed layout they
    /// count from the sample's end.
    ///
    /// # Examples
    ///
    /// A loop from frame 10 to 50, read from position 45 to 54:
    ///
    /// ```
    /// use tutti_dsp_sample::{
    ///     Interpolation, Loop, LoopMode, PlaybackPosition, ReadRate, SampleLayout, SampleReader,
    /// };
    /// use tutti_units::Samples;
    ///
    /// let looped = Loop::new(Samples::new(10)..Samples::new(50))?;
    /// let layout = SampleLayout::new(Samples::new(100))?.with_loop(LoopMode::Continuous(looped))?;
    /// let reader = SampleReader::new(layout);
    /// let at = |frame: i128| PlaybackPosition::new(frame << 32);
    ///
    /// // Frames 45 to 49 of the first pass, then 10 to 14 of the next.
    /// let rate = ReadRate::new(1.0).unwrap();
    /// let spans = reader.touched::<f32>(at(45)..=at(54), Interpolation::Linear, rate);
    /// let span = |a, b| Samples::new(a)..Samples::new(b);
    /// assert_eq!(spans.as_slice(), [span(10, 15), span(45, 50)]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # What the spans include
    ///
    /// Every frame such a read asks for by `interpolation`: the reach of a sinc at `rate` and a
    /// crossfade's lead-in among them. When the read visits the whole interval at steps of `rate`
    /// they include nothing else (unless spans were joined). Positions that read silence, those
    /// before 0 and past the region with no loop left, ask for nothing. An interval whose end is
    /// before its start is empty.
    ///
    /// A step above `rate` can ask for frames outside the spans, by a sinc only, and only while
    /// `rate` is below its [`BandLimit::max_rate`](crate::BandLimit::max_rate).
    ///
    /// The work is bounded and nothing allocates, however long the interval is.
    #[must_use]
    pub fn touched<F: Real>(
        &self,
        positions: RangeInclusive<PlaybackPosition>,
        interpolation: Interpolation<'_, F>,
        rate: ReadRate,
    ) -> TouchedSpans {
        let reach = Reach::new(interpolation, rate);
        let looped = self.path.looped.filter(|_| self.key != Key::Released);
        let looped = looped.map(|looped| (looped, Cycle::new(looped)));
        self.counted(*positions.start(), *positions.end(), reach, looped)
    }

    /// Returns the stored frames that the next reads of this reader will ask for.
    ///
    /// `ahead` is how far the position will move, in frames of the sample. So at a steady `rate` it
    /// covers the next `ahead / rate` output frames. Pass the `interpolation` and `rate` of your
    /// reads, or the highest rate where it changes. Load these frames before the next blocks of a
    /// playing voice.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_sample::{Interpolation, ReadRate, SampleLayout, SampleReader};
    /// use tutti_units::Samples;
    ///
    /// let reader = SampleReader::new(SampleLayout::new(Samples::new(100_000))?);
    /// let rate = ReadRate::new(1.0).unwrap();
    /// let spans = reader.upcoming::<f32>(Samples::new(512), Interpolation::Linear, rate);
    /// // The frame at 0 and the 512 after it.
    /// assert_eq!(spans.as_slice(), [Samples::ZERO..Samples::new(513)]);
    /// # Ok::<(), tutti_dsp_sample::LayoutError>(())
    /// ```
    ///
    /// # What it knows
    ///
    /// Unlike [`touched`](Self::touched), which counts from the start of the sample, this follows
    /// the reader: the repeats a counted loop has taken, a release, and a turn
    /// ([`reverse`](Self::reverse)). It does not know of one that has not happened yet, so ask
    /// again after it.
    ///
    /// Nothing allocates, locks or waits.
    #[must_use]
    pub fn upcoming<F: Real>(
        &self,
        ahead: Samples,
        interpolation: Interpolation<'_, F>,
        rate: ReadRate,
    ) -> TouchedSpans {
        let reach = Reach::new(interpolation, rate);
        let from = i128::from(self.position);
        let to = from + i128::from(ahead.get() as u64) * i128::from(FRAME);
        match (self.path.looped, self.course()) {
            (Some(looped), Some(Course { cycle, exit: None })) => {
                // Counted as if the sample had played straight on to here: a position that has
                // gone round is one pass on, with one wrap more to take.
                let behind = u64::from(self.wrapped);
                let left = cycle.wraps.saturating_sub(self.wraps);
                // A release inside a crossfade has this pass to finish, and no other.
                let left = match self.key {
                    Key::LastPass => left.min(1),
                    _ => left,
                };
                let shift = i128::from(behind) * i128::from(cycle.period) * i128::from(FRAME);
                let cycle = Cycle {
                    wraps: left.saturating_add(behind),
                    ..cycle
                };
                let (from, to) = (from + shift, to + shift);
                self.counted(
                    PlaybackPosition::new(from),
                    PlaybackPosition::new(to),
                    reach,
                    Some((looped, cycle)),
                )
            }
            (
                Some(looped),
                Some(Course {
                    cycle,
                    exit: Some((at, shift)),
                }),
            ) => self.leaving(looped, cycle, (at, shift), from, to, reach),
            _ => self.counted(
                PlaybackPosition::new(from),
                PlaybackPosition::new(to),
                reach,
                None,
            ),
        }
    }

    /// The spans of the positions `from..=to` of a loop that is letting go at path frame `at`:
    /// before it the loop's frames, from it on the sample's, `shift` frames back.
    fn leaving(
        &self,
        looped: PathLoop,
        cycle: Cycle,
        (at, shift): (i64, i64),
        from: i128,
        to: i128,
        reach: Reach,
    ) -> TouchedSpans {
        let mut stored = self.stored();
        let end = i128::from(self.path.end as u64 + shift as u64) * i128::from(FRAME);
        let to = to.min(end - 1).min(i128::from(u64::MAX));
        if from > to {
            return stored.spans;
        }
        let (first, mut last) = reach.taps(from, to);
        if last >= at {
            stored.add(first.max(at) - shift, last - shift);
            last = at - 1;
        }
        if self.left {
            stored.add(first, last);
            return stored.spans;
        }
        stored.add_looped(cycle, first.max(cycle.anchor), last);
        let behind = last.min(cycle.anchor - 1);
        if first <= behind {
            let gone_round = self.wrapped && from >= i128::from(cycle.anchor) * i128::from(FRAME);
            match (gone_round, looped.crossfade.is_some(), looped.loop_type) {
                (true, false, _) => stored.add_looped(cycle, first, behind),
                (true, true, LoopType::Backward) => {
                    stored.add(2 * cycle.anchor - behind, 2 * cycle.anchor - first);
                }
                _ => stored.add(first, behind),
            }
        }
        stored.spans
    }

    fn stored(&self) -> Stored {
        Stored {
            frames: self.path.frames as i64,
            reverse: self.path.reverse,
            spans: TouchedSpans::new(),
        }
    }

    /// The spans of the positions `from..=to`, counted as if the sample played straight on, with
    /// the loop and its cycle, or no loop.
    fn counted(
        &self,
        from: PlaybackPosition,
        to: PlaybackPosition,
        reach: Reach,
        looped: Option<(PathLoop, Cycle)>,
    ) -> TouchedSpans {
        let mut stored = self.stored();
        let counts = |frames: i64| i128::from(frames) * i128::from(FRAME);
        let silent = match looped {
            None => counts(self.path.end as i64),
            Some((_, cycle)) if cycle.wraps == u64::MAX => i128::MAX,
            Some((_, cycle)) => {
                counts(self.path.end as i64 + cycle.shift)
                    + i128::from(cycle.wraps) * counts(cycle.period)
            }
        };
        let most = i128::from(u64::MAX);
        let (start, stop) = (from, to);
        let from = start.get().clamp(0, most);
        let to = stop.get().min(most).min(silent - 1);
        if start > stop || stop.get() < 0 || from > to {
            return stored.spans;
        }

        let Some((looped, cycle)) = looped else {
            let (first, last) = reach.taps(from, to);
            stored.add(first, last);
            return stored.spans;
        };
        let (anchor, period, wrap) = (
            counts(cycle.anchor),
            counts(cycle.period),
            counts(cycle.wrap()),
        );
        let exit = (cycle.wrap(), cycle.shift);
        // Where the last pass begins, past which positions count on in the sample.
        let last_pass = if cycle.wraps == u64::MAX {
            i128::MAX
        } else {
            anchor + i128::from(cycle.wraps) * period
        };

        // Each run of positions that map onto the sample one way: its ends once folded, whether
        // it has gone round, and whether it has left the loop.
        let mut runs: [Option<(i128, i128, bool, bool)>; 4] = [None; 4];
        if cycle.wraps == 0 {
            runs[0] = Some((from, to, false, true));
        } else {
            if from < wrap {
                runs[0] = Some((from, to.min(wrap - 1), false, false));
            }
            let (low, high) = (from.max(wrap), to.min(last_pass - 1));
            if low <= high {
                let fold = |at: i128| anchor + (at - anchor) % period;
                if high - low >= period {
                    runs[1] = Some((anchor, wrap - 1, true, false));
                } else if fold(low) <= fold(high) {
                    runs[1] = Some((fold(low), fold(high), true, false));
                } else {
                    runs[1] = Some((fold(low), wrap - 1, true, false));
                    runs[2] = Some((anchor, fold(high), true, false));
                }
            }
            if to >= last_pass {
                let back = last_pass - anchor;
                runs[3] = Some((from.max(last_pass) - back, to - back, true, true));
            }
        }

        for (low, high, wrapped, left) in runs.into_iter().flatten() {
            let (first, mut last) = reach.taps(low, high);
            if left && last >= exit.0 {
                stored.add(first.max(exit.0) - exit.1, last - exit.1);
                last = exit.0 - 1;
            }
            stored.add_looped(cycle, first.max(cycle.anchor), last);
            let behind = last.min(cycle.anchor - 1);
            if first <= behind {
                match (wrapped, looped.crossfade.is_some(), looped.loop_type) {
                    (true, false, _) => stored.add_looped(cycle, first, behind),
                    (true, true, LoopType::Backward) => {
                        stored.add(2 * cycle.anchor - behind, 2 * cycle.anchor - first);
                    }
                    _ => stored.add(first, behind),
                }
            }

            let Some(fade) = looped.crossfade.filter(|_| !left) else {
                continue;
            };
            let blends = wrap - counts(fade.frames.get() as i64 + 1) + 1;
            if high >= blends {
                let (first, last) = reach.taps(low.max(blends), high);
                if looped.loop_type == LoopType::Backward {
                    let mirror = 2 * cycle.anchor + cycle.period;
                    stored.add(mirror - last, mirror - first);
                } else {
                    stored.add(first - cycle.period, last - cycle.period);
                }
            }
        }
        stored.spans
    }
}

#[cfg(test)]
mod tests;
