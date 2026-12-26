use tutti_buffers::{ChannelCount, Planes, Sample};
use tutti_units::Samples;

/// The frames of a sample as [`read_from`](crate::SampleReader::read_from) and
/// [`read_along`](crate::SampleReader::read_along) reach them: a length, a width, and one value per channel and stored frame, which may be *absent*.
///
/// A sample that is all in memory is [`Planes`], which has every frame. A sample of which only parts are in
/// memory answers `None` for a frame it does not have, and the read marks every output frame that
/// reached it.
///
/// # Examples
///
/// A sample whose second half is not there:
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
/// ```
pub trait FrameAccess {
    /// The stored format.
    type Sample: Sample;

    /// The length of the whole sample, whatever of it is absent.
    fn frames(&self) -> Samples;

    /// The width.
    fn channels(&self) -> ChannelCount;

    /// The value of `channel` at stored frame `frame`, or `None` when it is not there.
    ///
    /// A read asks only for a channel below [`channels`](Self::channels) and a frame below
    /// [`frames`](Self::frames): outside the sample is silence, and it does not ask.
    fn get(&self, channel: usize, frame: usize) -> Option<Self::Sample>;

    /// The frames of `channel` from stored frame `frame` on that lie in one piece of memory, as
    /// many as there are, each the value [`get`](Self::get) gives; or `None`, which is what a
    /// sample that does not say gives.
    ///
    /// A read that finds all the frames it needs next in line takes them from here, several at
    /// once, and asks [`get`](Self::get) for them one by one otherwise: its output is the same
    /// either way, so this is only a matter of speed. A sample in pages gives the rest of the
    /// frame's page.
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
