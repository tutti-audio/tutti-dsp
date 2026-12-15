//! The column axes: what the columns of a spectral frame are.

use core::fmt::Debug;
use core::hash::Hash;

mod sealed {
    pub trait Sealed {}
}

/// Marks what the columns of a frame mean: frequency bins, pitch classes, cepstral coefficients or
/// filterbank bands. It is a type parameter of [`Spectrum`](crate::Spectrum) and
/// [`Grid`](crate::Grid), so values of different axes cannot be mixed. This trait is sealed: only
/// [`Bin`], [`PitchClass`], [`Coefficient`] and [`Band`] implement it.
///
/// # Mistakes the types prevent
///
/// A frame index and a column index are two types, so a transposed argument does not compile:
///
/// ```compile_fail,E0308
/// use tutti_dsp_spectrum::{Bin, ColumnCount, ColumnIndex, FrameIndex, Grid};
///
/// let grid = Grid::<f32, Bin>::new(vec![0.0; 8], ColumnCount::new(4)).unwrap();
/// // The frame and the column are the wrong way round.
/// let _ = grid[(ColumnIndex::new(0), FrameIndex::new(1))];
/// ```
///
/// A grid of pitch classes is not a grid of bins:
///
/// ```compile_fail,E0308
/// use tutti_dsp_spectrum::{Bin, ColumnCount, Grid, PitchClass};
///
/// let chroma = Grid::<f32, PitchClass>::new(vec![0.0; 12], ColumnCount::TWELVE).unwrap();
/// // A chroma grid is not a bin grid.
/// let _: Grid<f32, Bin> = chroma;
/// ```
///
/// And a pitch class count of another width cannot be written:
///
/// ```compile_fail,E0599
/// use tutti_dsp_spectrum::{ColumnCount, PitchClass};
///
/// let _ = ColumnCount::<PitchClass>::new(11);
/// ```
pub trait Axis: sealed::Sealed + Copy + Eq + Ord + Hash + Debug + Default + 'static {
    /// The name of the axis, for error text.
    const NAME: &'static str;

    /// `Some(n)` if every frame of this axis has exactly `n` columns (12 for [`PitchClass`]);
    /// `None` if the number of columns depends on the data.
    const WIDTH: Option<usize>;
}

/// An [`Axis`] with no fixed width: a frame may have any number of columns. Implemented by every
/// axis except [`PitchClass`]. Methods that cannot be offered on a fixed-width axis, such as
/// slicing a frame into a shorter one, are available only for `Dynamic` axes.
pub trait Dynamic: Axis {}

/// A bin of a discrete Fourier transform of a real signal: bin `k` of a transform of size `N` is
/// the frequency `k * rate / N`, from 0 up to Nyquist.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Bin;

/// One of the twelve pitch classes of the octave (C, C#, ... B, in twelve-tone equal temperament):
/// the columns of a chroma vector.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PitchClass;

/// A coefficient of the cepstrum, the transform of a log spectrum, as in the mel-frequency cepstral
/// coefficients (MFCC) of a frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Coefficient;

/// A band of a filterbank: a mel band, or a fraction of an octave.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Band;

impl sealed::Sealed for Bin {}

impl Axis for Bin {
    const NAME: &'static str = "bin";
    const WIDTH: Option<usize> = None;
}

impl Dynamic for Bin {}

impl sealed::Sealed for PitchClass {}

impl Axis for PitchClass {
    const NAME: &'static str = "pitch class";
    const WIDTH: Option<usize> = Some(12);
}

impl sealed::Sealed for Coefficient {}

impl Axis for Coefficient {
    const NAME: &'static str = "coefficient";
    const WIDTH: Option<usize> = None;
}

impl Dynamic for Coefficient {}

impl sealed::Sealed for Band {}

impl Axis for Band {
    const NAME: &'static str = "band";
    const WIDTH: Option<usize> = None;
}

impl Dynamic for Band {}
