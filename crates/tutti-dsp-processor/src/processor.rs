use tutti_units::{Db, Latency, Samples, Tail};

/// A signal processor that keeps a past, as a runner sees it.
///
/// Two things move in a processor apart from its settings. What it has *heard* (filter states,
/// delay lines, envelopes) dies away in silence. Its *positions in time* (the phase of an LFO, a
/// count of frames) go on whether it hears anything or not. A *glide* is a setting on its way to
/// a new value over some frames.
///
/// What was heard has *died away* after [`reset`](Self::reset), while
/// [`is_at_rest`](Self::is_at_rest) says so, and after silent input for
/// [`tail`](Self::tail) frames. A runner that has counted a tail does not need to `reset`, and
/// should not: a processor that silence lifts would lose its lift.
///
/// The trait is object safe. It has no default methods, so an implementation answers each
/// question itself. With the `check` feature, `check_stateful_processor` tests the answers.
///
/// # Examples
///
/// A one-pole low-pass. It has no settings that glide and no positions in time:
///
/// ```
/// use tutti_dsp_processor::StatefulProcessor;
/// use tutti_dsp_processor::tutti_units::{Db, Latency, Samples, Tail};
///
/// struct Smoother {
///     keep: f64, // how much of the last output stays, below 1
///     last: f64,
/// }
///
/// impl StatefulProcessor for Smoother {
///     fn latency(&self) -> Latency {
///         Latency::ZERO
///     }
///     fn tail(&self, floor: Db) -> Tail {
///         let frames = floor.to_amplitude().get().ln() / self.keep.ln();
///         Tail::Finite(Samples::new(frames.ceil() as usize))
///     }
///     fn is_ramping(&self) -> bool {
///         false
///     }
///     fn jump_to_target(&mut self) {}
///     fn is_at_rest(&self) -> bool {
///         self.last == 0.0
///     }
///     fn advance(&mut self, _frames: Samples) {}
///     fn reset(&mut self) {
///         self.last = 0.0;
///     }
/// }
///
/// let mut smoother = Smoother { keep: 0.5, last: 0.8 };
/// assert!(!smoother.is_at_rest());
/// assert_eq!(smoother.tail(Db::new(-60.0)), Tail::Finite(Samples::new(10)));
/// smoother.reset();
/// assert!(smoother.is_at_rest());
/// ```
pub trait StatefulProcessor: Send {
    /// Returns the number of frames the output is behind the input.
    #[must_use]
    fn latency(&self) -> Latency;

    /// Returns how long what was heard goes on showing after the input falls silent.
    ///
    /// After that many silent frames, the processor gives what one that heard only silence gives,
    /// within `floor`, glides aside. It is for the settings in force and on their way. It may be
    /// longer than needed and must not be shorter.
    #[must_use]
    fn tail(&self, floor: Db) -> Tail;

    /// Returns `true` while a setting is gliding to a new value.
    ///
    /// A runner does not skip frames of a gliding processor if it wants the glide to be heard.
    #[must_use]
    fn is_ramping(&self) -> bool;

    /// Ends every glide at once, at the value it was heading for.
    fn jump_to_target(&mut self);

    /// Returns `true` if what was heard has died away: more silence changes only positions in time
    /// and glides.
    ///
    /// `false` is always a correct answer. A processor that cannot tell says it, and a runner
    /// counts its [`tail`](Self::tail) instead.
    #[must_use]
    fn is_at_rest(&self) -> bool;

    /// Moves on over `frames` frames of silent input without processing them.
    ///
    /// Positions in time and glides end up where processing the silence would put them.
    ///
    /// Call it only when what was heard has died away (see [`StatefulProcessor`]). Called earlier
    /// it does not panic, but the past may then resume where it stopped, or be lost.
    ///
    /// A new setting that does not glide can move where a processor rests: the gain of an upward
    /// compressor after a new threshold. What was heard has then not died away under it, so
    /// process the frames that follow. A runner that changes settings skips the frames before the
    /// change first.
    fn advance(&mut self, frames: Samples);

    /// Forgets all that was heard, as silence long enough for it to die away would, except that
    /// nothing starts louder than its input.
    ///
    /// Where silence would lift the sound, as through an upward compressor, `reset` leaves it
    /// unlifted, and [`is_at_rest`](Self::is_at_rest) is `false` until silence has brought the
    /// lift in. [`advance`](Self::advance) does not bring it in: after skipped frames it comes
    /// with the frames processed. Where silence would be taken as something heard, as by a
    /// leveller, which takes it as a measurement, `reset` leaves the processor as new.
    ///
    /// Settings stay, and glides end at the values they were heading for. Positions in time stay
    /// where they are: it does not go back to the start.
    fn reset(&mut self);
}
