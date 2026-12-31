use alloc::boxed::Box;

use tutti_units::{Db, Latency, Samples, Tail};

/// A signal processor that keeps a past, as a runner sees it.
///
/// Two things move in a processor apart from its settings. What it has *heard* (filter states,
/// delay lines, envelopes) dies away in silence. Its *positions in time* (the phase of an LFO, a
/// count of frames) go on whether it hears anything or not. A *ramp* is a setting on its way to a
/// new value over some frames.
///
/// The *input* of a processor is everything it is given to read: the signal, every side-chain and
/// every signal that moves a setting frame by frame. It is silent when all of them are zero.
///
/// A processor is *done* with its input while [`is_at_rest`](Self::is_at_rest) says so, and after
/// silent input for [`latency`](Self::latency) and [`tail`](Self::tail) frames together, counted
/// as [a change of settings](#a-change-of-settings) says. After
/// [`reset`](Self::reset) it is done too, unless `is_at_rest` is `false`: then it has something
/// left to bring in, as an upward compressor its lift, and the silence is counted from the reset.
/// Once done, more silence changes only positions in time and ramps, silent input gives silent
/// output, and [`advance`](Self::advance) may stand for it. In most processors what was heard has
/// then died away. Some keep a part of it through any silence, as a leveller keeps its gain.
///
/// # A change of settings
///
/// A tail describes the settings in force, and whoever skips by it counts the silence anew at every
/// change of settings, as `SilenceSkipper` does: from the last sound or the last change, whichever
/// is later. A processor may give a figure that also covers what earlier settings left, but need
/// not.
///
/// The trait is object safe, and a `Box` or a `&mut` of an implementation implements it. It has no
/// default methods, so an implementation answers each question itself. `SilenceSkipper` asks them
/// for a runner, and with the `check` feature `check_stateful_processor` tests them.
///
/// # Examples
///
/// A one-pole low-pass. It has no settings that ramp and no positions in time:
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
    /// A [`Tail`] does not count the latency: after [`latency`](Self::latency) and this many silent
    /// frames together, the processor gives what one that heard only silence gives,
    /// ramps aside. `floor` says how near: a level in decibels relative to full scale, under 0 dB,
    /// that the difference stays under. It is for the settings in force and on their way. It may
    /// be longer than needed and must not be shorter.
    ///
    /// It is the whole tail and not what is left of it: a runner asks again as silence goes by and
    /// compares the answer with all the silent frames it has counted, from where
    /// [a change of settings](Self#a-change-of-settings) says. This holds too for a figure given
    /// after [`Tail::Unknown`].
    ///
    /// [`Tail::Unknown`] says that no count is true now. A processor that is still following what
    /// it heard answers so until it has arrived: ask again after more silence. One that keeps a
    /// part of what it heard answers so always, and a runner goes by
    /// [`is_at_rest`](Self::is_at_rest). [`Tail::Unbounded`] says that no silence ends it: it goes
    /// on sounding.
    #[must_use]
    fn tail(&self, floor: Db) -> Tail;

    /// Returns `true` while a setting is ramping to a new value.
    ///
    /// A ramp of a level or a filter ends within a second of processed frames, at the rate the
    /// processor runs at. A delay line's length moves at a limited speed, as the time of a delay or
    /// the size of a feedback network does, and can take many seconds: the answer is `true` until
    /// it has arrived. A runner does not skip frames of a ramping processor if it wants the ramp to
    /// be heard.
    #[must_use]
    fn is_ramping(&self) -> bool;

    /// Ends every ramp at once, at the value it was heading for.
    fn jump_to_target(&mut self);

    /// Returns `true` if silent input gives silent output, and more of it changes only positions
    /// in time and ramps.
    ///
    /// `false` is always a correct answer. A processor that cannot tell says it, and a runner
    /// counts its [`tail`](Self::tail) instead.
    #[must_use]
    fn is_at_rest(&self) -> bool;

    /// Moves on over `frames` frames of silent input without processing them.
    ///
    /// A processor is skipped only once it is done with its input: at rest, or after its latency
    /// and its tail. `advance` then leaves it so that nothing it heard before the skip ever sounds
    /// again, whatever settings come after. What moves with time by itself (a modulator's phase, a
    /// ramp, a detector's release, a loudness window) stands where `frames` frames of silence
    /// leave it: a ramp still under way goes on by `frames`. What a processor done by its tail
    /// still holds of its input, in a filter or a line, is emptied. One that no tail says is done,
    /// as a leveller or a hysteresis stage, is skipped only at rest, and its filters and its
    /// magnetization hold nothing then.
    ///
    /// So for what was heard, `advance` may differ from processing the silence: after processed
    /// silence a delay that is made longer can still read old sound, and after `advance` it reads
    /// silence.
    ///
    /// Call it only when the processor is done with its input (see [`StatefulProcessor`]). Called
    /// earlier it does not panic, but the past may then resume where it stopped, or be lost.
    ///
    /// After [a change of settings](Self#a-change-of-settings) the silence is counted anew and the
    /// processor asked again. A new setting can also move where a processor rests, as the gain of
    /// an upward compressor after a new range: it is then not done, and says so.
    fn advance(&mut self, frames: Samples);

    /// Forgets all that was heard, so that nothing of before is left, only the place in time.
    ///
    /// It gives what silence long enough to die away would give, also where a setting keeps
    /// silence from doing that, as a freeze does. It differs in two cases.
    ///
    /// A gain that silence would lift starts at 0 dB or under, so that a loud sound that is
    /// playing at the reset does not meet a lift. [`is_at_rest`](Self::is_at_rest) is then `false`
    /// until silence has brought the lift in, and [`advance`](Self::advance) does not bring it in:
    /// after skipped frames it comes with the frames processed. This is about where the gain
    /// starts, not the level of the output: makeup is added to the gain, and detectors and key
    /// filters start empty, so with a short attack a lift can come in on the first cycles of a
    /// loud sound.
    ///
    /// Where silence would not bring a processor back, as with a leveller, which keeps its gain,
    /// `reset` leaves the processor as new.
    ///
    /// Settings stay, and ramps end at the values they were heading for. Positions in time stay
    /// where they are: it does not go back to the start.
    ///
    /// A runner must not `reset` a processor only because its tail has run out. It is done with
    /// its input already, and `reset` would take away what silence has brought it to: a lift, or a
    /// kept gain. [`advance`](Self::advance) keeps both.
    fn reset(&mut self);
}

macro_rules! forward {
    ($pointer:ty) => {
        impl<P: StatefulProcessor + ?Sized> StatefulProcessor for $pointer {
            fn latency(&self) -> Latency {
                (**self).latency()
            }

            fn tail(&self, floor: Db) -> Tail {
                (**self).tail(floor)
            }

            fn is_ramping(&self) -> bool {
                (**self).is_ramping()
            }

            fn jump_to_target(&mut self) {
                (**self).jump_to_target();
            }

            fn is_at_rest(&self) -> bool {
                (**self).is_at_rest()
            }

            fn advance(&mut self, frames: Samples) {
                (**self).advance(frames);
            }

            fn reset(&mut self) {
                (**self).reset();
            }
        }
    };
}

forward!(&mut P);
forward!(Box<P>);
