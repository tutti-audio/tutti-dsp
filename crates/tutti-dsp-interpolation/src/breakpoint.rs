use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use tutti_units::Beat;

use crate::Law;

/// The most points a forward move of the hint steps over one by one before it searches.
const FORWARD_STEPS: usize = 8;

/// The equal steps a curved law is sampled at when [`BreakpointCurve::simplify`] looks for where to
/// split a run.
const CURVE_SAMPLES: u32 = 64;

/// The most intervals of one curved segment that [`BreakpointCurve::simplify`] bounds before it
/// gives up merging it.
const PROOF_INTERVALS: u32 = 1 << 16;

/// One point of a [`BreakpointCurve`]: a value at a beat, and the shape of the move to the next.
///
/// See [`BreakpointCurve`] for an example.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Breakpoint {
    /// Where the point is on the timeline.
    pub at: Beat,
    /// The value at [`at`](Self::at), in whatever unit the reader of the curve gives it.
    pub value: f64,
    /// The shape of the move from this value to the next point's. The last point's is not read.
    pub to_next: Law,
}

/// Why a list of points is not a [`BreakpointCurve`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum BreakpointError {
    /// There are more than [`BreakpointCurve::MAX_POINTS`] points.
    #[error(
        "{points} points are more than the {} a curve takes",
        BreakpointCurve::MAX_POINTS
    )]
    TooLong {
        /// How many points the list has.
        points: usize,
    },
    /// The beat of a point is NaN or infinite.
    #[error("the beat of point {index} is not finite")]
    BeatNotFinite {
        /// The point's position in the list.
        index: usize,
    },
    /// The value of a point is NaN or infinite.
    #[error("the value of point {index} is not finite")]
    ValueNotFinite {
        /// The point's position in the list.
        index: usize,
    },
    /// A point is at an earlier beat than the point before it.
    #[error("point {index} is at an earlier beat than the point before it")]
    Unsorted {
        /// The position in the list of the point that is out of order.
        index: usize,
    },
}

/// Automation: a value that changes over musical time, drawn as points on a timeline of beats.
///
/// A *beat* is the unit of musical time, so the curve follows the tempo. Each
/// [`Breakpoint`] says the value at its beat and the [`Law`] of the move to the next one. A list of
/// points becomes a curve with [`TryFrom`].
///
/// # Examples
///
/// A straight rise over four beats, a flat stretch, then a drop:
///
/// ```
/// use tutti_dsp_interpolation::{Breakpoint, BreakpointCurve, Law};
/// use tutti_units::Beat;
///
/// let point = |at, value, to_next| Breakpoint { at: Beat::new(at), value, to_next };
/// let curve = BreakpointCurve::try_from(vec![
///     point(0.0, 0.0, Law::Linear),
///     point(4.0, 1.0, Law::Hold),
///     point(6.0, 0.5, Law::Linear),
/// ])?;
///
/// let mut hint = 0;
/// assert_eq!(curve.value_at(Beat::new(1.0), &mut hint), 0.25);
/// assert_eq!(curve.value_at(Beat::new(5.0), &mut hint), 1.0);
/// assert_eq!(curve.value_at(Beat::new(9.0), &mut hint), 0.5);
/// assert_eq!(curve.next_point_after(Beat::new(5.0)), Some(Beat::new(6.0)));
/// # Ok::<(), tutti_dsp_interpolation::BreakpointError>(())
/// ```
///
/// # What it reads
///
/// - Before the first point it reads the first value, and from the last point on the last value.
/// - Between two points it reads `value + (next.value - value) * g(progress)`, where `g` is the
///   first point's [`to_next`](Breakpoint::to_next) and `progress` runs from 0 to 1 between
///   their beats. [`Law::Hold`] is a step: the value stays until the next point.
/// - Points at the same beat are a jump. The curve arrives at the first one's value and, from that
///   beat on, reads the last one's. Those between are never read.
/// - With no points it reads 0, and at a NaN beat the first value.
///
/// # Editing
///
/// A curve is not edited in place: build a new one. [`TryFrom`] takes the points in beat order (it
/// does not sort them), with finite beats and values, at most [`MAX_POINTS`](Self::MAX_POINTS) of
/// them.
///
/// # Real-time use
///
/// Reading does not allocate, lock or wait, so it is fit for an audio callback. Building,
/// [`simplify`](Self::simplify) and dropping a curve use the allocator.
///
/// With the `serde` feature a curve is saved as its list of points, and reading one back applies
/// the same checks.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BreakpointCurve {
    points: Box<[Breakpoint]>,
}

impl BreakpointCurve {
    /// The most points a curve takes: 2^20. A read's binary search then takes at most 21
    /// comparisons.
    pub const MAX_POINTS: usize = 1 << 20;

    /// Returns the points, in beat order.
    #[must_use]
    pub fn points(&self) -> &[Breakpoint] {
        &self.points
    }

    /// Returns the value of the curve at `beat`, as [the type](Self#what-it-reads) says.
    ///
    /// `hint` speeds up reads that move forward, as playback does: keep one `usize` for each
    /// reader, starting at 0. It is left at the number of points at or before `beat`.
    ///
    /// A read at the same beat or a few points on takes a fixed number of comparisons, and a longer
    /// move, forward or back, is a binary search. Any number is a valid hint, also one left by
    /// another curve: it changes the cost of a read, never its value.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_interpolation::{Breakpoint, BreakpointCurve, Law};
    /// use tutti_units::Beat;
    ///
    /// let point = |at, value| Breakpoint { at: Beat::new(at), value, to_next: Law::Linear };
    /// let curve = BreakpointCurve::try_from(vec![point(0.0, 0.0), point(2.0, 1.0)])?;
    ///
    /// // One hint, kept from read to read.
    /// let mut hint = 0;
    /// let values: Vec<f64> = [0.0, 0.5, 1.0].map(|b| curve.value_at(Beat::new(b), &mut hint)).into();
    /// assert_eq!(values, [0.0, 0.25, 0.5]);
    /// # Ok::<(), tutti_dsp_interpolation::BreakpointError>(())
    /// ```
    #[must_use]
    pub fn value_at(&self, beat: Beat, hint: &mut usize) -> f64 {
        let after = self.locate(beat, *hint);
        *hint = after;
        let Some(from) = after.checked_sub(1).map(|i| self.points[i]) else {
            return self.points.first().map_or(0.0, |first| first.value);
        };
        match self.points.get(after) {
            Some(&to) => between(from, to, progress(from.at, to.at, beat)),
            None => from.value,
        }
    }

    /// Returns the beat of the first point after `beat`, or `None` if there is none.
    ///
    /// # Examples
    ///
    /// A point at `beat` itself is not after it:
    ///
    /// ```
    /// use tutti_dsp_interpolation::{Breakpoint, BreakpointCurve, Law};
    /// use tutti_units::Beat;
    ///
    /// let curve = BreakpointCurve::try_from(vec![Breakpoint {
    ///     at: Beat::new(4.0),
    ///     value: 1.0,
    ///     to_next: Law::Linear,
    /// }])?;
    /// assert_eq!(curve.next_point_after(Beat::new(0.0)), Some(Beat::new(4.0)));
    /// assert_eq!(curve.next_point_after(Beat::new(4.0)), None);
    /// # Ok::<(), tutti_dsp_interpolation::BreakpointError>(())
    /// ```
    #[must_use]
    pub fn next_point_after(&self, beat: Beat) -> Option<Beat> {
        let after = self.points.partition_point(|p| p.at <= beat);
        self.points.get(after).map(|p| p.at).filter(|&at| at > beat)
    }

    /// Returns a curve with fewer points that reads within `tolerance` of this one.
    ///
    /// Use it to thin a recording of a knob that has far more points than it needs. The first and
    /// last points stay, and a segment between two neighbouring points keeps its law. A `tolerance`
    /// that is NaN or below 0 counts as 0.
    ///
    /// This allocates and can take a time quadratic in the number of points, so do not call it on
    /// the audio thread.
    ///
    /// # The bound
    ///
    /// The difference is measured in value at the same beat, not at right angles to the line. At
    /// every beat, and for every [`Law`], the result differs from this curve by at most
    /// `tolerance`, plus the rounding of the two reads: a few units in the last place of the
    /// largest value.
    ///
    /// A run of points is merged only when that is proven. The proof stops after 65536 parts of a
    /// curved segment, and the points then stay. So where the difference comes close to `tolerance`
    /// beside the size of the move, or `tolerance` is 0, the result can have more points than it
    /// needs.
    ///
    /// # Algorithm
    ///
    /// Ramer-Douglas-Peucker: a run of points is replaced by one [`Law::Linear`] segment from its
    /// first to its last where the curve stays within `tolerance` of it, and is split near a place
    /// where it does not. [`Law::Linear`] and [`Law::Hold`] segments are furthest from a straight
    /// one at their ends, which are compared. A curved segment is bisected, and each part bounded
    /// from the values at its ends, as every law and the straight segment are monotone.
    ///
    /// # Examples
    ///
    /// Three points on one straight line become two:
    ///
    /// ```
    /// use tutti_dsp_interpolation::{Breakpoint, BreakpointCurve, Law};
    /// use tutti_units::Beat;
    ///
    /// let point = |at| Breakpoint { at: Beat::new(at), value: at, to_next: Law::Linear };
    /// let curve = BreakpointCurve::try_from(vec![point(0.0), point(1.0), point(2.0)])?;
    /// assert_eq!(curve.simplify(0.001).points().len(), 2);
    /// # Ok::<(), tutti_dsp_interpolation::BreakpointError>(())
    /// ```
    #[must_use]
    pub fn simplify(&self, tolerance: f64) -> BreakpointCurve {
        let tolerance = if tolerance > 0.0 { tolerance } else { 0.0 };
        let Some(last) = self.points.len().checked_sub(1) else {
            return BreakpointCurve::default();
        };
        let mut keep = vec![false; last + 1];
        keep[0] = true;
        keep[last] = true;
        // An explicit stack: a recording splits deeper than a call stack goes.
        let mut spans = vec![(0, last)];
        while let Some((first, end)) = spans.pop() {
            if end - first < 2 {
                continue;
            }
            if let Some(split) = self.split_of(first, end, tolerance) {
                keep[split] = true;
                spans.push((first, split));
                spans.push((split, end));
            }
        }
        let kept: Vec<usize> = (0..=last).filter(|&i| keep[i]).collect();
        let points = kept
            .iter()
            .enumerate()
            .map(|(n, &i)| {
                let mut point = self.points[i];
                if kept.get(n + 1).is_some_and(|&next| next > i + 1) {
                    point.to_next = Law::Linear;
                }
                point
            })
            .collect();
        BreakpointCurve { points }
    }

    /// The number of points at or before `beat`, found from `hint` where it is close.
    fn locate(&self, beat: Beat, hint: usize) -> usize {
        let points = &*self.points;
        let mut after = hint.min(points.len());
        if after == 0 || points[after - 1].at <= beat {
            for _ in 0..=FORWARD_STEPS {
                match points.get(after) {
                    Some(p) if p.at <= beat => after += 1,
                    _ => return after,
                }
            }
            after + points[after..].partition_point(|p| p.at <= beat)
        } else {
            points[..after - 1].partition_point(|p| p.at <= beat)
        }
    }

    /// Where to split the run `first..=end`, or `None` when one straight segment is within
    /// `tolerance` of all of it.
    fn split_of(&self, first: usize, end: usize, tolerance: f64) -> Option<usize> {
        let (a, b) = (self.points[first], self.points[end]);
        let mut worst = tolerance;
        let mut split = None;
        for k in first..end {
            let (from, to) = (self.points[k], self.points[k + 1]);
            // Two points at one beat span no beats: there is nothing to compare between them.
            if from.at >= to.at {
                continue;
            }
            let steps = match from.to_next {
                Law::Linear | Law::Hold => 1,
                _ => CURVE_SAMPLES,
            };
            for step in 0..=steps {
                let t = f64::from(step) / f64::from(steps);
                let beat = Beat::new(mix(from.at.get(), to.at.get(), t));
                // At `t = 1` this is what the curve arrives at, which for a step is the value it
                // left from.
                let value = between(from, to, t);
                let line = mix(a.value, b.value, progress(a.at, b.at, beat));
                let difference = (value - line).abs();
                if difference > worst {
                    worst = difference;
                    let nearest = if t > 0.5 { k + 1 } else { k };
                    split = Some(nearest.clamp(first + 1, end - 1));
                }
            }
        }
        // The samples can step over the largest difference of a curved segment.
        split.or_else(|| {
            (first..end).find_map(|k| {
                let (from, to) = (self.points[k], self.points[k + 1]);
                if from.at >= to.at || matches!(from.to_next, Law::Linear | Law::Hold) {
                    return None;
                }
                let t = beyond(from, to, a, b, tolerance)?;
                let nearest = if t > 0.5 { k + 1 } else { k };
                Some(nearest.clamp(first + 1, end - 1))
            })
        })
    }
}

/// A progress of the segment from `from` to `to` near which it is not shown to be within
/// `tolerance` of the straight segment from `a` to `b`, or `None` when all of it is.
fn beyond(
    from: Breakpoint,
    to: Breakpoint,
    a: Breakpoint,
    b: Breakpoint,
    tolerance: f64,
) -> Option<f64> {
    let (start, end) = (progress(a.at, b.at, from.at), progress(a.at, b.at, to.at));
    let line = |t| mix(a.value, b.value, mix(start, end, t));
    let mut parts = vec![(0.0_f64, 1.0_f64)];
    for _ in 0..PROOF_INTERVALS {
        let (low, high) = parts.pop()?;
        let (c0, c1) = (between(from, to, low), between(from, to, high));
        let (l0, l1) = (line(low), line(high));
        if (c0 - l0).abs() > tolerance {
            return Some(low);
        }
        if (c1 - l1).abs() > tolerance {
            return Some(high);
        }
        // Both are monotone, so on this part each stays between its values at the two ends.
        let bound = (c0.max(c1) - l0.min(l1)).max(l0.max(l1) - c0.min(c1));
        let middle = low + (high - low) / 2.0;
        // Two neighbouring floats have no progress between them.
        if bound > tolerance && low < middle && middle < high {
            parts.push((middle, high));
            parts.push((low, middle));
        }
    }
    parts.last().map(|&(low, _)| low)
}

/// How far `beat` is from `from` to `to`, 0 to 1 between them.
fn progress(from: Beat, to: Beat, beat: Beat) -> f64 {
    (beat.get() - from.get()) / (to.get() - from.get())
}

/// The value of the segment from `from` to `to` at a progress `t` below its end, and at `t = 1`
/// the value it arrives at.
fn between(from: Breakpoint, to: Breakpoint, t: f64) -> f64 {
    match from.to_next {
        // Not through `eval_in`: a progress that rounds up to 1 before the next beat must not step.
        Law::Hold => from.value,
        law => mix(from.value, to.value, law.eval_in(t)),
    }
}

/// `a + (b - a) * t`, also where `b - a` overflows.
fn mix(a: f64, b: f64, t: f64) -> f64 {
    let d = b - a;
    if d.is_finite() {
        a + d * t
    } else {
        a * (1.0 - t) + b * t
    }
}

impl TryFrom<Vec<Breakpoint>> for BreakpointCurve {
    type Error = BreakpointError;

    /// Creates the curve through `points`, which are in beat order.
    ///
    /// # Errors
    ///
    /// Returns a [`BreakpointError`] if there are more than [`BreakpointCurve::MAX_POINTS`] points,
    /// a beat or a value is not finite, or a point is at an earlier beat than the one before it.
    fn try_from(points: Vec<Breakpoint>) -> Result<Self, BreakpointError> {
        if points.len() > Self::MAX_POINTS {
            return Err(BreakpointError::TooLong {
                points: points.len(),
            });
        }
        for (index, point) in points.iter().enumerate() {
            if !point.at.get().is_finite() {
                return Err(BreakpointError::BeatNotFinite { index });
            }
            if !point.value.is_finite() {
                return Err(BreakpointError::ValueNotFinite { index });
            }
            if index > 0 && point.at < points[index - 1].at {
                return Err(BreakpointError::Unsorted { index });
            }
        }
        Ok(Self {
            points: points.into_boxed_slice(),
        })
    }
}

#[cfg(feature = "serde")]
impl serde::Serialize for BreakpointCurve {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.points.serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for BreakpointCurve {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let points = <Vec<Breakpoint>>::deserialize(deserializer)?;
        Self::try_from(points).map_err(serde::de::Error::custom)
    }
}

#[cfg(test)]
mod tests;
