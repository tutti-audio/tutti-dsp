//! [`AnyPage`]: a page of any stored format, for a [`Window`](crate::Window) that plays one
//! sample after another.

use alloc::boxed::Box;
use alloc::vec;
use core::fmt;
use core::num::NonZeroUsize;
use core::ops::Range;

use tutti_buffers::{ChannelCount, I24, Sample, SampleFormat};
use tutti_units::Samples;

use crate::{PageShape, SampleId, ShapeError};

mod sealed {
    use alloc::boxed::Box;

    use tutti_buffers::I24;

    /// The values of a page, in its format.
    #[derive(Debug)]
    pub enum Data {
        I16(Box<[i16]>),
        I24(Box<[I24]>),
        I32(Box<[i32]>),
        F32(Box<[f32]>),
    }

    pub trait Sealed: Sized {
        fn values(data: &Data) -> Option<&[Self]>;
        fn values_mut(data: &mut Data) -> Option<&mut [Self]>;
    }
}

/// A format a [`Window`](crate::Window) page comes in: `i16`, [`I24`], `i32` or `f32`.
///
/// You do not implement this trait.
pub trait PageSample: Sample + sealed::Sealed {}

use sealed::Data;

macro_rules! page_samples {
    ($($sample:ty => $variant:ident),+) => {$(
        impl sealed::Sealed for $sample {
            #[inline]
            fn values(data: &Data) -> Option<&[Self]> {
                match data {
                    Data::$variant(values) => Some(values),
                    _ => None,
                }
            }

            fn values_mut(data: &mut Data) -> Option<&mut [Self]> {
                match data {
                    Data::$variant(values) => Some(values),
                    _ => None,
                }
            }
        }

        impl PageSample for $sample {}
    )+};
}

page_samples!(i16 => I16, I24 => I24, i32 => I32, f32 => F32);

/// The memory for one page that any sample of its format can use.
///
/// It holds [`AnyPage::BYTES`] of one stored format. A
/// [`WindowPlanner`](crate::WindowPlanner) says which frames of which sample go into it. Make pages
/// once, on the loading side, and reuse them.
///
/// # Examples
///
/// ```
/// use tutti_buffers::SampleFormat;
/// use tutti_dsp_paging::AnyPage;
///
/// let page = AnyPage::new(SampleFormat::I16).unwrap();
/// assert_eq!(page.format(), SampleFormat::I16);
/// // 8-bit samples are not a page format.
/// assert!(AnyPage::new(SampleFormat::U8).is_none());
/// ```
pub struct AnyPage {
    data: Data,
    sample: SampleId,
    /// The first frame here, and how many there are.
    start: u32,
    len: u32,
    /// A plane's room, in values.
    stride: u32,
    channels: u32,
}

impl AnyPage {
    /// The most memory a page's values take.
    pub const BYTES: usize = 64 * 1024;

    /// Creates room for one page of `format`, with no frames in it.
    ///
    /// Returns `None` for a format that is not a [`PageSample`]. This allocates.
    ///
    /// See [`AnyPage`] for an example.
    #[must_use]
    pub fn new(format: SampleFormat) -> Option<Box<Self>> {
        fn room<S: PageSample>() -> Box<[S]> {
            vec![S::SILENCE; AnyPage::BYTES / size_of::<S>()].into_boxed_slice()
        }
        let data = match format {
            SampleFormat::I16 => Data::I16(room()),
            SampleFormat::I24 => Data::I24(room()),
            SampleFormat::I32 => Data::I32(room()),
            SampleFormat::F32 => Data::F32(room()),
            _ => return None,
        };
        Some(Box::new(Self {
            data,
            sample: SampleId::default(),
            start: 0,
            len: 0,
            stride: 0,
            channels: 0,
        }))
    }

    /// Returns the format of the values.
    #[must_use]
    pub fn format(&self) -> SampleFormat {
        match self.data {
            Data::I16(_) => SampleFormat::I16,
            Data::I24(_) => SampleFormat::I24,
            Data::I32(_) => SampleFormat::I32,
            Data::F32(_) => SampleFormat::F32,
        }
    }

    /// Returns how a sample stored as `format` is cut into pages that fit an [`AnyPage`].
    ///
    /// The page size is the largest power of two of frames that fits [`BYTES`](Self::BYTES).
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::NoChannels`] for a sample of no channels. Returns
    /// [`ShapeError::TooLarge`] for a format that is not a [`PageSample`], for more channels than a
    /// page holds one frame of, or for more pages than can be counted.
    ///
    /// # Examples
    ///
    /// A mono `f32` page holds 16384 frames, and a stereo one half as many:
    ///
    /// ```
    /// use tutti_buffers::{ChannelCount, SampleFormat};
    /// use tutti_dsp_paging::AnyPage;
    /// use tutti_units::Samples;
    ///
    /// let frames = Samples::new(1_000_000);
    /// let mono = AnyPage::shape(SampleFormat::F32, frames, ChannelCount::MONO)?;
    /// let stereo = AnyPage::shape(SampleFormat::F32, frames, ChannelCount::STEREO)?;
    /// assert_eq!(mono.page_frames(), Samples::new(16_384));
    /// assert_eq!(stereo.page_frames(), Samples::new(8_192));
    /// # Ok::<(), tutti_dsp_paging::ShapeError>(())
    /// ```
    pub fn shape(
        format: SampleFormat,
        frames: Samples,
        channels: ChannelCount,
    ) -> Result<PageShape, ShapeError> {
        let bytes = match format {
            SampleFormat::I16 => size_of::<i16>(),
            SampleFormat::I24 => size_of::<I24>(),
            SampleFormat::I32 => size_of::<i32>(),
            SampleFormat::F32 => size_of::<f32>(),
            _ => return Err(ShapeError::TooLarge),
        };
        if channels.count() == 0 {
            return Err(ShapeError::NoChannels);
        }
        let most = (Self::BYTES / bytes) / channels.count();
        let page = most
            .checked_ilog2()
            .and_then(|log| NonZeroUsize::new(1 << log))
            .ok_or(ShapeError::TooLarge)?;
        PageShape::new(frames, channels, page)
    }

    /// Returns which sample the frames here are of.
    #[must_use]
    pub fn sample(&self) -> SampleId {
        self.sample
    }

    /// Returns the frames of the sample in this page: none until it has been filled.
    #[must_use]
    pub fn frames(&self) -> Range<Samples> {
        Samples::new(self.start as usize)..Samples::new(self.start as usize + self.len as usize)
    }

    pub(crate) fn start(&self) -> u32 {
        self.start
    }

    pub(crate) fn len(&self) -> u32 {
        self.len
    }

    /// Whether this page has room for a page of `shape`.
    pub(crate) fn fits(&self, shape: PageShape) -> bool {
        let values = Self::BYTES
            / match self.data {
                Data::I16(_) => size_of::<i16>(),
                Data::I24(_) => size_of::<I24>(),
                Data::I32(_) => size_of::<i32>(),
                Data::F32(_) => size_of::<f32>(),
            };
        shape.stride() * shape.channels().count() <= values
    }

    /// Makes this page the frames `frames` of `sample`, cut as `shape`, all of them silent.
    pub(crate) fn begin(&mut self, sample: SampleId, shape: PageShape, frames: Range<u32>) {
        self.sample = sample;
        self.start = frames.start;
        self.len = frames.end - frames.start;
        // A page fits, so both do.
        self.stride = shape.stride() as u32;
        self.channels = shape.channels().count() as u32;
        match &mut self.data {
            Data::I16(values) => values.fill(Sample::SILENCE),
            Data::I24(values) => values.fill(Sample::SILENCE),
            Data::I32(values) => values.fill(Sample::SILENCE),
            Data::F32(values) => values.fill(Sample::SILENCE),
        }
    }

    pub(crate) fn truncate(&mut self, frames: usize) {
        self.len = self.len.min(u32::try_from(frames).unwrap_or(u32::MAX));
    }

    pub(crate) fn plane_mut<S: PageSample>(&mut self, channel: usize) -> Option<&mut [S]> {
        if channel >= self.channels as usize {
            return None;
        }
        let from = channel * self.stride as usize;
        S::values_mut(&mut self.data)?.get_mut(from..from + self.len as usize)
    }

    /// The frames of `channel` from frame `into` of the page to its end, or `None` where there
    /// are none or the page is of another format.
    #[inline]
    pub(crate) fn frames_from<S: PageSample>(&self, channel: usize, into: u32) -> Option<&[S]> {
        if into >= self.len || channel >= self.channels as usize {
            return None;
        }
        let from = channel * self.stride as usize;
        S::values(&self.data)?.get(from + into as usize..from + self.len as usize)
    }
}

impl fmt::Debug for AnyPage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AnyPage")
            .field("format", &self.format())
            .field("sample", &self.sample)
            .field("frames", &self.frames())
            .finish_non_exhaustive()
    }
}
