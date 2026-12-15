//! The column axes: what the columns of a spectral frame are.

use core::fmt::Debug;
use core::hash::Hash;

mod sealed {
    pub trait Sealed {}
}

/// What the columns of a spectral frame are: a type, so that a grid of pitch classes and a grid
/// of frequency bins are different types and one cannot be passed where the other is expected.
///
/// The axes are [`Bin`], [`PitchClass`], [`Coefficient`] and [`Band`]. The trait is sealed.
///
/// # What the types refuse
///
/// A frame index and a column index are two types, so a transposed argument does not compile:
///
/// ```compile_fail,E0308
/// use tutti_dsp_spectrum::{Bin, ColumnCount, ColumnIndex, FrameIndex, Grid};
///
/// let grid = Grid::<f32, Bin>::new(vec![0.0; 8], ColumnCount::new(4)).unwrap();
/// // The frame and the column are the wrong way round.
/// let _ = grid.at(ColumnIndex::new(0), FrameIndex::new(1));
/// ```
///
/// A grid of pitch classes is not a grid of bins:
///
/// ```compile_fail,E0308
/// use tutti_dsp_spectrum::{Bin, ColumnCount, Grid, PitchClass};
///
/// let chroma = Grid::<f32, PitchClass>::new(vec![0.0; 12], ColumnCount::TWELVE).unwrap();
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

    /// The number of columns every frame of this axis has, if the axis fixes it: 12 for
    /// [`PitchClass`]. `None` when the width is a figure of the data.
    const WIDTH: Option<usize>;
}

/// An [`Axis`] whose width is a figure of the data, so that any number of columns is a valid
/// frame of it: every axis but [`PitchClass`].
pub trait Dynamic: Axis {}

/// A bin of a discrete Fourier transform of a real signal: bin `k` is the frequency `k` times the
/// sample rate over the transform's size, from 0 to Nyquist.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Bin;

/// One of the twelve pitch classes of the octave, from C: a chroma vector's columns.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PitchClass;

/// A cepstral coefficient, as in the mel-frequency cepstral coefficients (MFCC) of a frame.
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
