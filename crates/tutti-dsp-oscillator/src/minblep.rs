use alloc::boxed::Box;
use alloc::sync::Arc;
use core::fmt;
use core::num::NonZeroUsize;

use tutti_units::{Normalized, Real};

/// How far from 1 the last entry of a table may be: the table is a step, and what it does not
/// reach is a level the wave keeps for ever.
const END_TOLERANCE: f64 = 1e-9;

/// What [`MinBlepTable::new`] refuses.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum MinBlepError {
    /// A step of fewer than two entries has no span.
    TooShort,
    /// An entry that is NaN or infinite.
    NotFinite,
    /// A step whose first entry is not 0: the step has not begun at the discontinuity.
    DoesNotStartAtZero(f64),
    /// A step whose last entry is not 1: it does not reach the level it steps to.
    DoesNotEndAtOne(f64),
}

impl fmt::Display for MinBlepError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooShort => f.write_str("a minBLEP table needs at least two entries"),
            Self::NotFinite => f.write_str("a minBLEP table entry is not finite"),
            Self::DoesNotStartAtZero(v) => write!(f, "a minBLEP table starts at {v}, not 0"),
            Self::DoesNotEndAtOne(v) => write!(f, "a minBLEP table ends at {v}, not 1"),
        }
    }
}

impl core::error::Error for MinBlepError {}

/// A minimum-phase band-limited step, sampled `oversampling` times a sample: entry `j` is the
/// step `j / oversampling` samples after the discontinuity.
///
/// A [`MinBlep`] is the runner that adds this step at each discontinuity of a waveform. The method
/// is E. Brandt, "Hard Sync Without Aliasing", ICMC 2001, section 6. The windowed-sinc table it
/// integrates is T. Stilson and J. Smith, "Alias-Free Digital Synthesis of Classic Analog
/// Waveforms", ICMC 1996, section 3.8 (the sum of windowed sincs), reapplied by Brandt to the step
/// (his sections 4.2 and 6.1).
///
/// Brandt's minBLEP (section 6.3) is the integral of a minimum-phase band-limited impulse. A
/// waveform's jump of height `h` is replaced by `h` times this step, so the sample that holds the
/// jump is `h` times the table's value there instead of `h`; the runner adds the difference,
/// `h (step - 1)` (see [`MinBlep`]). Because the impulse is minimum phase its energy is at the front: the
/// step has reached most of its way within a sample or two of the jump and nothing of it comes
/// before the jump, so the correction needs no look-ahead (section 6.2).
///
/// The table starts at 0 and ends at 1, which [`new`](Self::new) checks. It is shared by
/// [`Arc`] among every runner that uses it; a table is built once, at control time, and its
/// build allocates.
///
/// # Serde
///
/// With the `serde` feature a table saves as its `step` and `oversampling`, a design worth keeping
/// because `tutti_dsp_fir::min_blep_step` takes seconds. It is read back through [`new`](Self::new), so a
/// table that starts away from 0, ends away from 1, has a non-finite entry or is too short is
/// refused with that error.
#[derive(Clone, Debug, PartialEq)]
pub struct MinBlepTable {
    step: Box<[f64]>,
    oversampling: NonZeroUsize,
}

impl MinBlepTable {
    /// A table from `step`, a band-limited step sampled `oversampling` times a sample from the
    /// discontinuity on: any minimum-phase step will do, so long as it starts at 0 and ends at 1
    /// (within `1e-9`). `min_blep_step` of `tutti-dsp-fir` (its `fft` feature) designs the
    /// standard one.
    ///
    /// # Examples
    ///
    /// ```
    /// use core::num::NonZeroUsize;
    /// use tutti_dsp_fir::min_blep_step;
    /// use tutti_dsp_oscillator::MinBlepTable;
    ///
    /// let (oversampling, crossings) = (NonZeroUsize::new(16).unwrap(), NonZeroUsize::new(8).unwrap());
    /// let step = min_blep_step(oversampling, crossings).unwrap();
    /// let table = MinBlepTable::new(&step, oversampling).unwrap();
    /// assert_eq!(table.span(), 17);
    /// ```
    ///
    /// # Errors
    ///
    /// - [`MinBlepError::TooShort`] for fewer than two entries.
    /// - [`MinBlepError::NotFinite`] for a NaN or an infinity.
    /// - [`MinBlepError::DoesNotStartAtZero`] when the first entry is not exactly 0.
    /// - [`MinBlepError::DoesNotEndAtOne`] when the last is not within `1e-9` of 1.
    pub fn new(step: &[f64], oversampling: NonZeroUsize) -> Result<Self, MinBlepError> {
        let (Some(&first), Some(&last)) = (step.first(), step.last()) else {
            return Err(MinBlepError::TooShort);
        };
        if step.len() < 2 {
            return Err(MinBlepError::TooShort);
        }
        if step.iter().any(|v| !v.is_finite()) {
            return Err(MinBlepError::NotFinite);
        }
        if first != 0.0 {
            return Err(MinBlepError::DoesNotStartAtZero(first));
        }
        if (last - 1.0).abs() > END_TOLERANCE {
            return Err(MinBlepError::DoesNotEndAtOne(last));
        }
        Ok(Self {
            step: step.into(),
            oversampling,
        })
    }

    /// The step's entries, `oversampling` to the sample.
    #[must_use]
    pub fn step(&self) -> &[f64] {
        &self.step
    }

    /// The entries to the sample.
    #[must_use]
    pub const fn oversampling(&self) -> NonZeroUsize {
        self.oversampling
    }

    /// The number of samples the step takes to reach its end: the number of samples after a
    /// discontinuity that a [`MinBlep`] corrects.
    #[must_use]
    pub fn span(&self) -> usize {
        (self.step.len() - 1).div_ceil(self.oversampling.get())
    }

    /// The step `offset` samples after the discontinuity, by linear interpolation between entries
    /// (Brandt, section 4.2: linear interpolation is adequate when the oversampling is large
    /// enough). Past the last entry it is the last entry.
    fn value_at(&self, offset: f64) -> f64 {
        let place = offset * self.oversampling.get() as f64;
        let last = self.step.len() - 1;
        let index = Real::floor(place) as usize;
        if index >= last {
            return self.step[last];
        }
        let fraction = place - index as f64;
        self.step[index] + fraction * (self.step[index + 1] - self.step[index])
    }
}

/// The saved form of a [`MinBlepTable`].
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "MinBlepTable")]
struct MinBlepTableForm {
    step: Box<[f64]>,
    oversampling: NonZeroUsize,
}

#[cfg(feature = "serde")]
impl serde::Serialize for MinBlepTable {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        // The form owns its entries, so the clone is the price of a private owned shape.
        MinBlepTableForm {
            step: self.step.clone(),
            oversampling: self.oversampling,
        }
        .serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for MinBlepTable {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let MinBlepTableForm { step, oversampling } = MinBlepTableForm::deserialize(deserializer)?;
        Self::new(&step, oversampling).map_err(serde::de::Error::custom)
    }
}

/// The runner of a [`MinBlepTable`]: it adds the table's correction at each step of a waveform
/// to the samples that follow it (the method is described at [`MinBlepTable`]).
///
/// A waveform that jumps by `h` between two samples is computed naively, with the jump at the
/// sample it falls on, and `add_step(age, h)` records it; [`tick`](Self::tick) returns the
/// correction to add to each sample in turn. The sample `k` samples after the first that holds the jump,
/// `k + age` samples after the jump itself, gets `h (step(k + age) - 1)`: the band-limited jump
/// less the ideal one. Corrections of steps that overlap add (the runner is linear in the
/// heights), and because the table is minimum phase the first corrected sample is the one the
/// jump falls on, so the correction lags nothing.
///
/// The pending corrections are a ring of [`MinBlepTable::span`] values, allocated by
/// [`new`](Self::new); nothing after that allocates and every loop is over the span. A step whose height
/// is NaN or infinite is ignored, so the ring never holds one.
///
/// # Examples
///
/// A step of height 1 that falls exactly on the next sample, with a hand-made table whose step
/// rises linearly over two samples (entries 0, 1/2 and 1 at one entry to the sample): the
/// samples are corrected by `-1`, `-1/2` and then not at all.
///
/// ```
/// use core::num::NonZeroUsize;
/// use std::sync::Arc;
/// use tutti_dsp_oscillator::{MinBlep, MinBlepTable};
/// use tutti_units::Normalized;
///
/// let table = MinBlepTable::new(&[0.0, 0.5, 1.0], NonZeroUsize::MIN).unwrap();
/// let mut blep = MinBlep::new(Arc::new(table));
/// blep.add_step(Normalized::new(0.0).unwrap(), 1.0);
/// assert_eq!(blep.tick(), -1.0);
/// assert_eq!(blep.tick(), -0.5);
/// assert_eq!(blep.tick(), 0.0);
/// ```
#[derive(Clone, Debug)]
pub struct MinBlep {
    table: Arc<MinBlepTable>,
    ring: Box<[f64]>,
    head: usize,
}

impl MinBlep {
    /// A runner of `table` with nothing pending.
    #[must_use]
    pub fn new(table: Arc<MinBlepTable>) -> Self {
        let ring = alloc::vec![0.0; table.span()].into_boxed_slice();
        Self {
            table,
            ring,
            head: 0,
        }
    }

    /// The table the runner adds.
    #[must_use]
    pub fn table(&self) -> &Arc<MinBlepTable> {
        &self.table
    }

    /// Clears every pending correction.
    pub fn reset(&mut self) {
        self.ring.fill(0.0);
    }

    /// Records a jump of `height` that happened `age` samples before the sample the next
    /// [`tick`](Self::tick) returns: 0 when the jump falls on that sample, just under 1 when it
    /// fell just after the sample before. Allocates nothing; a height that is not finite is ignored.
    pub fn add_step(&mut self, age: Normalized, height: f64) {
        if !height.is_finite() {
            return;
        }
        let len = self.ring.len();
        let mut slot = self.head;
        for k in 0..len {
            self.ring[slot] += height * (self.table.value_at(k as f64 + age.get()) - 1.0);
            slot += 1;
            if slot == len {
                slot = 0;
            }
        }
    }

    /// The correction to add to the next sample, and moves on to the one after.
    #[inline]
    pub fn tick(&mut self) -> f64 {
        let value = core::mem::take(&mut self.ring[self.head]);
        self.head += 1;
        if self.head == self.ring.len() {
            self.head = 0;
        }
        value
    }
}

// Shared between threads through an `Arc`.
const _: () = {
    const fn send_sync<T: Send + Sync>() {}
    send_sync::<MinBlepTable>();
};

#[cfg(test)]
mod tests;
