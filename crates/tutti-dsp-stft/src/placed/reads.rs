//! Which samples of the recording a path may be read at.

use std::ops::{Range, RangeInclusive};

use tutti_units::Samples;

use crate::{ColaGeometry, Transients};

/// Says which samples of a recording a [`PlacedVocoder`](crate::PlacedVocoder) and its
/// [`TransientDetector`](crate::TransientDetector) may read to make a stretch of output.
///
/// Use it to load a recording ahead of a vocoder, or to tell whether everything a stretch of output
/// depends on was loaded. It needs no vocoder, so the thread that loads can hold it.
///
/// The frames that are read are not known before they are run: near an attack the vocoder leaves
/// the path, and where the attacks are depends on the sound. So [`range`](Self::range) gives a
/// bound that holds for any recording.
///
/// # A path whose speed changes
///
/// [`range`](Self::range) is for a stretch of one speed. What is read for some output frames also
/// depends on the path just before and after them: a frame that overlaps the first or the last of
/// them reaches past it, and so does what the detector reads. [`context`](Self::context) says how
/// far that is.
///
/// Cut the path where its speed changes or it jumps. Ask `range` for each piece that has an output
/// frame among the ones wanted, or within `context` before or after them, and read every answer.
/// For a ramp, cut pieces of 512 output frames and give each its fastest speed.
///
/// A vocoder that goes on past a jump along its old line, for a crossfade, reads along that line:
/// ask for it as a path of its own, as far as it goes on.
///
/// # Examples
///
/// ```
/// use tutti_dsp_stft::{ColaGeometry, HopSize, PlacedReads, StftGeometry, Transients, WindowLength};
/// use tutti_units::{SampleRate, Samples};
///
/// let geometry = ColaGeometry::try_from(StftGeometry::new(
///     SampleRate::HZ_48000,
///     WindowLength::new(Samples::new(1_024)).unwrap(),
///     HopSize::new(Samples::new(256)).unwrap(),
/// ))?;
/// // Output frames that a path at full speed puts on samples 10 000 to 20 000.
/// let plain = PlacedReads::new(geometry, Transients::Off).range(10_000..=20_000, 1.0);
/// assert_eq!(plain, 8_973..21_028);
/// // The detector reads further, both ways.
/// let kept = PlacedReads::new(geometry, Transients::Preserve).range(10_000..=20_000, 1.0);
/// assert_eq!(kept, 7_693..22_820);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlacedReads {
    pub(super) length: i64,
    pub(super) hop: i64,
    pub(super) transients: Transients,
}

impl PlacedReads {
    /// Returns the reads of a vocoder of `geometry` that treats transients as `transients` says.
    ///
    /// See [`PlacedReads`] for an example.
    #[must_use]
    pub fn new(geometry: ColaGeometry, transients: Transients) -> Self {
        let geometry = geometry.geometry();
        Self {
            length: geometry.length().get() as i64,
            hop: geometry.hop().get() as i64,
            transients,
        }
    }

    /// Returns how many output frames before a stretch, and how many after it, have a path that
    /// bears on what is read for it.
    ///
    /// Ask [`range`](Self::range) for the path over those too, as under
    /// [a path whose speed changes](Self#a-path-whose-speed-changes).
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_stft::{ColaGeometry, HopSize, PlacedReads, StftGeometry, Transients, WindowLength};
    /// use tutti_units::{SampleRate, Samples};
    ///
    /// let geometry = ColaGeometry::try_from(StftGeometry::new(
    ///     SampleRate::HZ_48000,
    ///     WindowLength::new(Samples::new(1_024)).unwrap(),
    ///     HopSize::new(Samples::new(256)).unwrap(),
    /// ))?;
    /// // A path at a quarter speed for 8 192 output frames, then at speed 4.
    /// let reads = PlacedReads::new(geometry, Transients::Off);
    /// let context = reads.context().get() as i64;
    /// let slow = reads.range(10_000..=10_000 + 8_191 / 4, 0.25);
    /// // The frames after the stretch that bear on it are at speed 4.
    /// let fast = reads.range(12_048..=12_048 + 4 * (context - 1), 4.0);
    /// assert!(fast.end > slow.end);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn context(self) -> Samples {
        // A frame that overlaps the stretch is centred up to half a window outside it. A detector
        // looks a window and two hops of output past that centre. A frame near an attack is read
        // about it, which can be a window of attacks and two margins of half a window and a hop
        // off.
        let frames = match self.transients {
            Transients::Preserve => 2 * (self.length + self.hop),
            Transients::Off => self.length / 2,
        };
        Samples::new(frames as usize)
    }

    /// Returns the samples that may be read to make the output frames that a path at `speed` puts
    /// on the samples `path`, from the first of them to the last.
    ///
    /// `speed` is the samples the path moves for each output frame. A negative or `NaN` speed
    /// counts as 0. It takes the path to go on at that speed both ways: where the speed changes or
    /// the path jumps within [`context`](Self::context) of these frames, ask for that piece too.
    ///
    /// The range holds the windows of every frame that overlaps those output frames, off the path
    /// near an attack included. A start at the first of them runs no others. It may reach before
    /// sample 0 and past the recording's end, where the reads are of silence.
    ///
    /// Under [`Transients::Preserve`] it also holds what a detector reads to report those frames'
    /// attacks as [`transient`](crate::PlacedVocoder::transient) asks, if it is
    /// [started](crate::TransientDetector::start) no earlier than the range's start and fed no
    /// more than a hop past what that asks. Each attack is to be given with the output frame the
    /// path puts it on, to the nearest frame. With several ranges, "started no earlier than the
    /// range's start" means the range of the piece that the start is in.
    ///
    /// A path the vocoder refuses, over a window and a frame in a hop, has no bound here.
    ///
    /// See [`PlacedReads`] for an example.
    #[must_use]
    pub fn range(self, path: RangeInclusive<i64>, speed: f64) -> Range<i64> {
        let speed = speed.max(0.0);
        let (length, hop) = (self.length as f64, self.hop as f64);
        let (half, margin) = (length / 2.0, length / 2.0 + hop);
        // A frame that overlaps the first or last frame is centred half a window from it.
        let edge = speed * half;
        let (mut behind, mut ahead) = (edge + half, edge + half);
        if self.transients == Transients::Preserve {
            // Near attacks a frame reads about one of them: `margin` before it, and `margin` after
            // the last of a group under a window long, at unit step where the path goes at
            // `speed`.
            let (near, far) = (margin, length + margin);
            let (back, on) = if speed < 1.0 {
                (near, far)
            } else {
                (far, near)
            };
            behind += (1.0 - speed).abs() * back;
            ahead += (1.0 - speed).abs() * on;
            // The detector starts a window and a hop before the path's position a window before
            // the first frame. Ahead it reads to the later of the path's position a window and two
            // hops past a centre and as many samples past the path's position at it, two hops
            // more to find an attack, and the hop it is fed in.
            behind = behind.max(speed * length + length + hop);
            ahead = ahead.max(edge + speed.max(1.0) * (length + 2.0 * hop) + 3.0 * hop);
        }
        // The path and each attack are rounded to whole samples.
        let rounding = speed.ceil() + 2.0;
        let behind = (behind + rounding).ceil() as i64;
        let ahead = (ahead + rounding).ceil() as i64;
        path.start().saturating_sub(behind)..path.end().saturating_add(ahead).saturating_add(1)
    }
}
