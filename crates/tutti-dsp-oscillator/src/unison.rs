use tutti_units::{Cents, FrequencyRatio, Gain, Normalized, Pan, Real, Unit};

/// How many copies of an oscillator play one note in unison, from 1 to 8.
///
/// `new` returns `None` outside the range.
///
/// # Examples
///
/// ```
/// use tutti_dsp_oscillator::UnisonCopies;
///
/// assert_eq!(UnisonCopies::new(3).map(UnisonCopies::get), Some(3));
/// assert!(UnisonCopies::new(9).is_none());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Unit)]
#[unit(range(min = 1, max = 8))]
#[unit(Serde(feature = "serde"))]
pub struct UnisonCopies(u8);

/// The number of copies of the supersaw.
const SUPERSAW_COPIES: UnisonCopies = UnisonCopies::new(7).unwrap();

/// The offsets of the seven saws from the note's frequency at full detune, as parts of that
/// frequency, lowest first: table 1 of A. Szabo, "How to Emulate the Super Saw".
const SZABO_OFFSETS: [f64; 7] = [
    -0.110_023_13,
    -0.062_884_39,
    -0.019_523_56,
    0.0,
    0.019_912_21,
    0.062_165_38,
    0.107_452_42,
];

/// The offset of the highest saw at full detune, the largest of [`SZABO_OFFSETS`].
const SZABO_TOP: f64 = SZABO_OFFSETS[6];

/// How the copies of a note are spaced and balanced.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
enum Law {
    Even(UnisonCopies),
    Supersaw,
}

/// How the copies of a note in *unison* are tuned, placed and balanced.
///
/// Unison plays one note with several slightly detuned copies, for a wide, thick sound.
/// [`at`](Self::at) gives each copy its pitch, its place between left and right and its volume.
///
/// [`even`](Self::even) spaces the copies evenly. [`supersaw`](Self::supersaw) is the seven saws of
/// the Roland JP-8000. It is a plain value with no state.
///
/// # Examples
///
/// ```
/// use tutti_dsp_oscillator::{Unison, UnisonCopies};
/// use tutti_units::{Cents, Normalized, Pan};
///
/// let three = Unison::even(UnisonCopies::new(3).unwrap());
/// let full = Normalized::new(1.0).unwrap();
/// // Detune of 100 cents, one semitone, spread across the whole width.
/// let copies = three.at(Cents::new(100.0), full, full);
/// assert!((copies[2].ratio.get() - 2f64.powf(1.0 / 12.0)).abs() < 1e-12);
/// assert_eq!((copies[0].pan, copies[2].pan), (Pan::LEFT, Pan::RIGHT));
/// assert!((copies[1].gain.get() - (1.0f64 / 3.0).sqrt()).abs() < 1e-12);
/// ```
///
/// # The even spacing
///
/// Copy `i` of `n` sits at `p_i = 2 i / (n - 1) - 1`, from -1 to 1 (0 for a single copy). Its
/// frequency is the note's times `2^(p_i D / 1200)` for a detune of `D` cents. The middle copy (two
/// for an even `n`) has a gain of 1 and the others `blend`.
///
/// # The supersaw
///
/// Its figures are A. Szabo's measurements, "How to Emulate the Super Saw" (KTH, bachelor's thesis,
/// 2010). Copy `i` has the frequency ratio `1 + d o_i`, with the offsets of the thesis's table 1,
/// `o = -0.11002313, -0.06288439, -0.01952356, 0, 0.01991221, 0.06216538, 0.10745242`, and
/// `d = (2^(D / 1200) - 1) / 0.10745242`. So the highest copy is `D` cents up, as when even, and
/// [`MAX_DETUNE`](Self::MAX_DETUNE) is the thesis's full detune, `d = 1`.
///
/// For a blend `b` the centre copy has the gain `-0.55366 b + 0.99785` and the other six
/// `-0.73764 b^2 + 1.2841 b + 0.044372`, the thesis's fits to the mix control. So the side copies
/// are not quite silent at a blend of 0. The instrument's detune knob curve, its high-pass filter
/// and its aliasing saws are not part of this.
///
/// # Gains and panning
///
/// The gains are then divided so that their squares sum to 1. So copies with unrelated phases keep
/// the same power however many there are.
///
/// Copy `i` pans to `p_i` times `spread`, the lowest on the left. No pan law is applied: multiply
/// in a constant-power one yourself, such as `pan_gains` of `tutti-dsp-spatial`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(transparent)
)]
pub struct Unison(Law);

/// What a [`Unison`] gives one copy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UnisonCopy {
    /// The copy's frequency over the note's.
    pub ratio: FrequencyRatio,
    /// Where it sits between left and right.
    pub pan: Pan,
    /// Its volume, never negative. A copy not in use has 0.
    pub gain: Gain,
}

impl UnisonCopy {
    /// A copy that takes no part.
    const UNUSED: Self = Self {
        ratio: FrequencyRatio::UNISON,
        pan: Pan::new(0.0).unwrap(),
        gain: Gain::SILENT,
    };
}

impl Unison {
    /// The most copies, and the length of the array [`at`](Self::at) returns.
    pub const MAX_COPIES: usize = 8;

    /// The largest detune, `1200 log2(1.10745242)`, about 176.69 cents.
    ///
    /// That is the highest saw of the supersaw at full detune.
    pub const MAX_DETUNE: Cents = Cents::new(DETUNE_TOP);

    /// Creates copies spaced evenly over the detune.
    ///
    /// See [`Unison`] for an example.
    #[must_use]
    pub const fn even(copies: UnisonCopies) -> Self {
        Self(Law::Even(copies))
    }

    /// Creates the seven saws of the supersaw.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_oscillator::Unison;
    ///
    /// assert_eq!(Unison::supersaw().copies().get(), 7);
    /// ```
    #[must_use]
    pub const fn supersaw() -> Self {
        Self(Law::Supersaw)
    }

    /// Returns how many copies there are.
    ///
    /// See [`supersaw`](Self::supersaw) for an example.
    #[must_use]
    pub const fn copies(self) -> UnisonCopies {
        match self.0 {
            Law::Even(copies) => copies,
            Law::Supersaw => SUPERSAW_COPIES,
        }
    }

    /// Returns the pitch, place and volume of each copy, lowest pitch first.
    ///
    /// The first [`copies`](Self::copies) elements are in use; the rest have a ratio of 1, the
    /// centre and a gain of 0. `detune` is how far the highest copy is from the note, limited to 0
    /// to [`MAX_DETUNE`](Self::MAX_DETUNE). One that is NaN or infinite counts as 0.
    ///
    /// See [`Unison`] for an example.
    #[must_use]
    pub fn at(
        self,
        detune: Cents,
        spread: Normalized,
        blend: Normalized,
    ) -> [UnisonCopy; Self::MAX_COPIES] {
        let detune = Cents::finite(detune.get())
            .unwrap_or(Cents::new(0.0))
            .clamp(Cents::new(0.0), Self::MAX_DETUNE);
        let n = usize::from(self.copies().get());
        let b = blend.get();
        let mut copies = [UnisonCopy::UNUSED; Self::MAX_COPIES];
        let mut gains = [0.0f64; Self::MAX_COPIES];
        for (i, (copy, gain)) in copies.iter_mut().zip(&mut gains).take(n).enumerate() {
            let position = if n == 1 {
                0.0
            } else {
                (2 * i) as f64 / (n - 1) as f64 - 1.0
            };
            let (ratio, g) = match self.0 {
                Law::Even(_) => {
                    let ratio = Cents::new(position * detune.get()).to_pitch_ratio();
                    // `n / 2` for an odd count, `n / 2 - 1` and `n / 2` for an even one.
                    let middle = i == n / 2 || i == (n - 1) / 2;
                    (ratio, if middle { 1.0 } else { b })
                }
                Law::Supersaw => {
                    let d = (detune.to_pitch_ratio() - 1.0) / SZABO_TOP;
                    let g = if SZABO_OFFSETS[i] == 0.0 {
                        -0.55366 * b + 0.99785
                    } else {
                        -0.73764 * b * b + 1.2841 * b + 0.044_372
                    };
                    (1.0 + d * SZABO_OFFSETS[i], g)
                }
            };
            // The ratio is within `0.88..=1.11`, and the position within `-1..=1`.
            copy.ratio = FrequencyRatio::new(ratio).unwrap_or(FrequencyRatio::UNISON);
            copy.pan = Pan::clamped(position * spread.get());
            *gain = g;
        }
        // A middle copy has a gain above 0, so the sum is too.
        let norm = Real::sqrt(gains.iter().map(|g| g * g).sum::<f64>());
        for (copy, gain) in copies.iter_mut().zip(gains) {
            copy.gain = Gain::new(gain / norm);
        }
        copies
    }
}

/// [`Unison::MAX_DETUNE`] in cents.
const DETUNE_TOP: f64 = 176.693_660_310_144_4;

#[cfg(test)]
mod tests;
