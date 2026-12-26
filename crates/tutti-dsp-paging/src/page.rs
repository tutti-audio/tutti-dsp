use alloc::boxed::Box;
use alloc::vec;
use core::fmt;
use core::num::NonZeroUsize;
use core::ops::Range;

use tutti_buffers::{ChannelCount, Sample};
use tutti_units::Samples;

/// Stands for no page and no slot in the tables of both ends.
pub(crate) const NONE: u32 = u32::MAX;

/// How a sample is cut into pages: its length, its channels and the frames of a page.
///
/// A *page* is a run of consecutive frames of a sample, one plane (a slice) for each channel. Every
/// page starts at a multiple of the page's frames, which is a power of two. The last one ends where
/// the sample does.
///
/// # Examples
///
/// ```
/// use core::num::NonZeroUsize;
/// use tutti_buffers::ChannelCount;
/// use tutti_dsp_paging::{PageShape, ShapeError};
/// use tutti_units::Samples;
///
/// let frames = Samples::new(100);
/// let page = |n| NonZeroUsize::new(n).unwrap();
/// let shape = PageShape::new(frames, ChannelCount::STEREO, page(16))?;
/// assert_eq!(shape.page_frames(), Samples::new(16));
/// assert_eq!(
///     PageShape::new(frames, ChannelCount::STEREO, page(10)),
///     Err(ShapeError::PageFrames(10))
/// );
/// # Ok::<(), ShapeError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageShape {
    frames: usize,
    channels: ChannelCount,
    /// The base-2 logarithm of a page's frames.
    shift: u32,
    pages: u32,
}

/// Why a [`PageShape`] was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ShapeError {
    /// The frames of a page are not a power of two.
    #[error("{0} frames a page is not a power of two")]
    PageFrames(usize),
    /// The sample has no channels.
    #[error("a sample of no channels has no pages")]
    NoChannels,
    /// The sample has more pages than can be counted, or a page holds more values than memory can
    /// address.
    #[error("the sample does not fit pages of this size")]
    TooLarge,
}

impl PageShape {
    /// Creates the shape of a sample of `frames` frames and `channels` channels in pages of `page`
    /// frames.
    ///
    /// # Errors
    ///
    /// Returns a [`ShapeError`] when `page` is not a power of two, there are no channels, the pages
    /// number `u32::MAX` or more, or a page's values do not fit a `usize`.
    ///
    /// See [`PageShape`] for an example.
    pub fn new(
        frames: Samples,
        channels: ChannelCount,
        page: NonZeroUsize,
    ) -> Result<Self, ShapeError> {
        if !page.is_power_of_two() {
            return Err(ShapeError::PageFrames(page.get()));
        }
        if channels.count() == 0 {
            return Err(ShapeError::NoChannels);
        }
        let frames = frames.get();
        let pages = u32::try_from(frames.div_ceil(page.get()))
            .ok()
            .filter(|&pages| pages != NONE)
            .ok_or(ShapeError::TooLarge)?;
        page.get()
            .checked_mul(channels.count())
            .ok_or(ShapeError::TooLarge)?;
        Ok(Self {
            frames,
            channels,
            shift: page.trailing_zeros(),
            pages,
        })
    }

    /// Returns the length of the sample.
    #[must_use]
    pub fn frames(&self) -> Samples {
        Samples::new(self.frames)
    }

    /// Returns the number of channels.
    #[must_use]
    pub fn channels(&self) -> ChannelCount {
        self.channels
    }

    /// Returns the frames of a page.
    #[must_use]
    pub fn page_frames(&self) -> Samples {
        Samples::new(1 << self.shift)
    }

    pub(crate) fn pages(&self) -> u32 {
        self.pages
    }

    /// The frames a page's plane has room for: a page's, or the sample's when that is shorter.
    pub(crate) fn stride(&self) -> usize {
        self.frames.min(1 << self.shift)
    }

    /// The page `frame` is in and how far into it.
    #[inline]
    pub(crate) fn place(&self, frame: usize) -> (usize, usize) {
        (frame >> self.shift, frame & ((1 << self.shift) - 1))
    }

    /// The frames of page `number`, one of [`pages`](Self::pages).
    pub(crate) fn span(&self, number: u32) -> Range<usize> {
        let start = (number as usize) << self.shift;
        start..start + (self.frames - start).min(1 << self.shift)
    }
}

/// The memory for one page of a sample, and which frames it has.
///
/// You make a page, the [`Planner`](crate::Planner) has you fill it, and it comes back to you in
/// the answer to a swap. A page belongs to one [`PageShape`].
///
/// # Examples
///
/// ```
/// # use core::num::NonZeroUsize;
/// # use tutti_buffers::ChannelCount;
/// # use tutti_dsp_paging::{Page, PageShape};
/// # use tutti_units::Samples;
/// # let shape = PageShape::new(Samples::new(100), ChannelCount::MONO, NonZeroUsize::new(16).unwrap())?;
/// let page = Page::<f32>::new(shape);
/// // Not filled yet: it has no frames.
/// assert_eq!(page.frames(), Samples::ZERO..Samples::ZERO);
/// # Ok::<(), tutti_dsp_paging::ShapeError>(())
/// ```
#[derive(Clone)]
pub struct Page<S> {
    shape: PageShape,
    number: u32,
    /// The frames from the page's start that are here.
    len: usize,
    /// One plane of the shape's stride for each channel.
    data: Box<[S]>,
}

impl<S> Page<S> {
    /// Returns the frames of the sample in this page: none until it has been filled.
    #[must_use]
    pub fn frames(&self) -> Range<Samples> {
        let start = (self.number as usize) << self.shape.shift;
        Samples::new(start)..Samples::new(start + self.len)
    }

    pub(crate) fn shape(&self) -> PageShape {
        self.shape
    }

    pub(crate) fn number(&self) -> u32 {
        self.number
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }
}

impl<S: Sample> Page<S> {
    /// Creates room for one page of `shape`, with no frames in it. This allocates.
    ///
    /// See [`Page`] for an example.
    #[must_use]
    pub fn new(shape: PageShape) -> Box<Self> {
        Box::new(Self {
            shape,
            number: 0,
            len: 0,
            data: vec![S::SILENCE; shape.stride() * shape.channels.count()].into_boxed_slice(),
        })
    }

    /// The value `into` frames into `channel`.
    #[inline]
    pub(crate) fn get(&self, channel: usize, into: usize) -> Option<S> {
        if into >= self.len || channel >= self.shape.channels.count() {
            return None;
        }
        self.data.get(channel * self.shape.stride() + into).copied()
    }

    /// The frames of `channel` from frame `into` of the page to its end: what
    /// [`get`](Self::get) gives from there on, or none where it gives none.
    #[inline]
    pub(crate) fn frames_from(&self, channel: usize, into: usize) -> Option<&[S]> {
        if into >= self.len || channel >= self.shape.channels.count() {
            return None;
        }
        let from = channel * self.shape.stride();
        self.data.get(from + into..from + self.len)
    }

    /// Makes this page number `number`, all of its frames silent.
    pub(crate) fn start(&mut self, number: u32) {
        self.number = number;
        self.len = self.shape.span(number).len();
        self.data.fill(S::SILENCE);
    }

    pub(crate) fn plane_mut(&mut self, channel: usize) -> Option<&mut [S]> {
        let from = channel.checked_mul(self.shape.stride())?;
        self.data.get_mut(from..from.checked_add(self.len)?)
    }

    pub(crate) fn truncate(&mut self, frames: usize) {
        self.len = self.len.min(frames);
    }
}

impl<S> fmt::Debug for Page<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Page")
            .field("frames", &self.frames())
            .finish_non_exhaustive()
    }
}
