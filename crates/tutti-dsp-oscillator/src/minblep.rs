use alloc::boxed::Box;
use alloc::sync::Arc;
use core::fmt;
use core::num::NonZeroUsize;

use tutti_units::{Normalized, Real};

/// How far from 1 the last entry of a table may be: the table is a step, and what it does not
/// reach is a level the wave keeps for ever.
const END_TOLERANCE: f64 = 1e-9;

/// Why [`MinBlepTable::new`] refused a step.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum MinBlepError {
    /// Fewer than two entries: there is nothing to step over.
    TooShort,
    /// An entry is NaN or infinite.
    NotFinite,
    /// The first entry is not 0, so the step has not begun at the jump.
    DoesNotStartAtZero(f64),
    /// The last entry is not 1, so the step does not reach its level.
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

/// A smooth step from 0 to 1, stored as a table, that rounds off a wave's jumps.
///
/// A *minBLEP* is a minimum-phase band-limited step. Put in place of a sharp jump, it leaves out
/// the frequencies that would come back as wrong pitches (aliasing). Entry `j` is the step
/// `j / oversampling` samples after the jump.
///
/// Build a table once, while setting up, and share it in an [`Arc`]. Building allocates. A
/// [`MinBlep`] adds it to a wave, and the minBLEP oscillators do that for you.
///
/// `min_blep_step` of `tutti-dsp-fir` (its `fft` feature, which needs `std`) designs the usual
/// step. It takes seconds.
///
/// # Serde
///
/// With the `serde` feature a table is saved as its `step` and `oversampling`, worth keeping since
/// the design is slow. It is read back through [`new`](Self::new), which refuses the same things.
///
/// # Background
///
/// The method is E. Brandt, "Hard Sync Without Aliasing", ICMC 2001, section 6. The windowed-sinc
/// table it integrates is T. Stilson and J. Smith, "Alias-Free Digital Synthesis of Classic Analog
/// Waveforms", ICMC 1996, section 3.8, applied by Brandt to the step (his sections 4.2 and 6.1).
///
/// A jump of height `h` becomes `h` times this step (section 6.3). Being minimum phase, the step is
/// nearly complete within a sample or two and nothing of it comes before the jump, so no look-ahead
/// is needed (section 6.2).
#[derive(Clone, Debug, PartialEq)]
pub struct MinBlepTable {
    step: Box<[f64]>,
    oversampling: NonZeroUsize,
}

impl MinBlepTable {
    /// Creates a table from `step`, sampled `oversampling` times a sample from the jump on.
    ///
    /// Any minimum-phase step that starts at 0 and ends at 1 (within `1e-9`) will do.
    ///
    /// # Errors
    ///
    /// - [`MinBlepError::TooShort`] for fewer than two entries.
    /// - [`MinBlepError::NotFinite`] for a NaN or an infinity.
    /// - [`MinBlepError::DoesNotStartAtZero`] if the first entry is not exactly 0.
    /// - [`MinBlepError::DoesNotEndAtOne`] if the last is not within `1e-9` of 1.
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

    /// Returns the entries of the step.
    #[must_use]
    pub fn step(&self) -> &[f64] {
        &self.step
    }

    /// Returns how many entries there are to each sample.
    #[must_use]
    pub const fn oversampling(&self) -> NonZeroUsize {
        self.oversampling
    }

    /// Returns how many samples after a jump the step takes to reach 1.
    ///
    /// See [`MinBlepTable::new`] for an example.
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

/// Rounds off the jumps of a wave you compute yourself, using a [`MinBlepTable`].
///
/// Compute the wave with its sharp jumps. Tell this about each jump with
/// [`add_step`](Self::add_step), then add [`tick`](Self::tick) to every sample.
///
/// # Examples
///
/// A jump of height 1 right on the next sample, with a hand-made step that rises over two samples:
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
///
/// # What it adds
///
/// For a jump of height `h` that happened `age` samples before the first sample that has it, sample
/// `k` from there gets `h (step(k + age) - 1)`: the smooth jump minus the sharp one. Corrections
/// that overlap add up. The first corrected sample is the one the jump falls on, so nothing lags.
///
/// The pending corrections are [`MinBlepTable::span`] values, allocated by [`new`](Self::new).
/// Nothing after that allocates, and every loop runs over that span.
#[derive(Clone, Debug)]
pub struct MinBlep {
    table: Arc<MinBlepTable>,
    ring: Box<[f64]>,
    head: usize,
}

impl MinBlep {
    /// Creates a corrector using `table`, with nothing pending. This allocates.
    ///
    /// See [`MinBlep`] for an example.
    #[must_use]
    pub fn new(table: Arc<MinBlepTable>) -> Self {
        let ring = alloc::vec![0.0; table.span()].into_boxed_slice();
        Self {
            table,
            ring,
            head: 0,
        }
    }

    /// Returns the table it uses.
    #[must_use]
    pub fn table(&self) -> &Arc<MinBlepTable> {
        &self.table
    }

    /// Forgets every pending correction.
    pub fn reset(&mut self) {
        self.ring.fill(0.0);
    }

    /// Records a jump of `height` that happened `age` samples before the next
    /// [`tick`](Self::tick)'s sample.
    ///
    /// `age` is 0 when the jump falls on that sample, and near 1 when it fell just after the one
    /// before. A height that is not finite is ignored. This never allocates.
    ///
    /// See [`MinBlep`] for an example.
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

    /// Returns the correction to add to the next sample, and moves on.
    ///
    /// See [`MinBlep`] for an example.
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
