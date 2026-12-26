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

/// A stored format a page of a [`Window`](crate::Window) comes in: `i16`,
/// [`I24`], `i32` or `f32`.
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

/// One page's memory, [`AnyPage::BYTES`] of one stored format, for any sample of that format: a
/// [`WindowPlanner`](crate::WindowPlanner) says which frames of which sample go into it.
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

    /// Room for one page of `format`, with no frames in it, or `None` for a format that is not a
    /// [`PageSample`]. Allocates.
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

    /// The format of the values.
    #[must_use]
    pub fn format(&self) -> SampleFormat {
        match self.data {
            Data::I16(_) => SampleFormat::I16,
            Data::I24(_) => SampleFormat::I24,
            Data::I32(_) => SampleFormat::I32,
            Data::F32(_) => SampleFormat::F32,
        }
    }

    /// The pages of a sample of `frames` frames and `channels` channels stored as `format`: of
    /// the largest power of two of frames that fits [`BYTES`](Self::BYTES).
    ///
    /// # Errors
    ///
    /// [`ShapeError::NoChannels`], and [`ShapeError::TooLarge`] for a format that is not a
    /// [`PageSample`], more channels than one frame of fits a page, or more pages than the tables
    /// count.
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

    /// The sample the frames here are of.
    #[must_use]
    pub fn sample(&self) -> SampleId {
        self.sample
    }

    /// The frames of the sample in this page: none until it has been filled.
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
