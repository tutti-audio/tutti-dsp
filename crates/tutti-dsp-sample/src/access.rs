use tutti_buffers::{ChannelCount, Planes, Sample};
use tutti_units::Samples;

/// A sample that may not have all its frames in memory.
///
/// A [`SampleReader`](crate::SampleReader) reads a sample through this trait with
/// [`read_from`](crate::SampleReader::read_from) and
/// [`read_along`](crate::SampleReader::read_along). A sample that is all in memory is [`Planes`],
/// which has every frame. A sample streamed from disk answers `None` for a frame that has not
/// arrived, and the read marks every output frame that reached it.
///
/// # Examples
///
/// A sample of which only the first half is there:
///
/// ```
/// use tutti_buffers::ChannelCount;
/// use tutti_dsp_sample::FrameAccess;
/// use tutti_units::Samples;
///
/// struct Head<'a>(&'a [f32]);
///
/// impl FrameAccess for Head<'_> {
///     type Sample = f32;
///
///     fn frames(&self) -> Samples {
///         Samples::new(2 * self.0.len())
///     }
///
///     fn channels(&self) -> ChannelCount {
///         ChannelCount::MONO
///     }
///
///     fn get(&self, _channel: usize, frame: usize) -> Option<f32> {
///         self.0.get(frame).copied()
///     }
/// }
///
/// let head = Head(&[0.25, 0.5]);
/// assert_eq!(head.frames(), Samples::new(4));
/// assert_eq!((head.get(0, 1), head.get(0, 2)), (Some(0.5), None));
/// ```
pub trait FrameAccess {
    /// The stored format.
    type Sample: Sample;

    /// Returns the length of the whole sample, however much of it is absent.
    fn frames(&self) -> Samples;

    /// Returns the number of channels.
    fn channels(&self) -> ChannelCount;

    /// Returns the value of `channel` at stored frame `frame`, or `None` when it is not there.
    ///
    /// A read asks only for a channel below [`channels`](Self::channels) and a frame below
    /// [`frames`](Self::frames): outside the sample is silence, and it does not ask. The
    /// implementation for [`Planes`] panics for a channel or frame outside the sample.
    ///
    /// See [`FrameAccess`] for an example.
    fn get(&self, channel: usize, frame: usize) -> Option<Self::Sample>;

    /// Returns the frames of `channel` from `frame` on that lie in one piece of memory, or `None`.
    ///
    /// Implement this only to go faster: a read takes several frames at once from here when it can,
    /// and asks [`get`](Self::get) one by one otherwise. Its output is the same either way. Each
    /// value must equal what `get` gives. A sample in pages gives the rest of the frame's page. The
    /// default returns `None`.
    ///
    /// # Examples
    ///
    /// A sample in memory gives all the rest of the channel:
    ///
    /// ```
    /// use tutti_buffers::Planes;
    /// use tutti_dsp_sample::FrameAccess;
    ///
    /// let sample = [0.0f32, 0.25, 0.5];
    /// let planes = Planes::mono(&sample);
    /// assert_eq!(FrameAccess::frames_from(&planes, 0, 1), Some(&sample[1..]));
    /// ```
    fn frames_from(&self, _channel: usize, _frame: usize) -> Option<&[Self::Sample]> {
        None
    }
}

impl<S: Sample> FrameAccess for Planes<'_, S> {
    type Sample = S;

    #[inline]
    fn frames(&self) -> Samples {
        Planes::frames(self)
    }

    #[inline]
    fn channels(&self) -> ChannelCount {
        Planes::channels(self)
    }

    #[inline]
    fn get(&self, channel: usize, frame: usize) -> Option<S> {
        Some(self.plane(channel)[frame])
    }

    #[inline]
    fn frames_from(&self, channel: usize, frame: usize) -> Option<&[S]> {
        Some(&self.plane(channel)[frame..])
    }
}
