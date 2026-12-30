//! Which samples of the recording a path may be read at.

use std::ops::{Range, RangeInclusive};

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

    /// Returns the samples that may be read to make the output frames that a path at `speed` puts
    /// on the samples `path`, from the first of them to the last.
    ///
    /// `speed` is the samples the path moves for each output frame. A negative or `NaN` speed
    /// counts as 0. For a path whose speed changes, ask for each stretch of one speed and read all
    /// the answers.
    ///
    /// The range holds the windows of every frame that overlaps those output frames, off the path
    /// near an attack included. A start at the first of them runs no others. It may reach before
    /// sample 0 and past the recording's end, where the reads are of silence.
    ///
    /// Under [`Transients::Preserve`] it also holds what a detector reads to report those frames'
    /// attacks as [`transient`](crate::PlacedVocoder::transient) asks, if it is
    /// [started](crate::TransientDetector::start) no earlier than the range's start and fed no
    /// more than a hop past what that asks. Each attack is to be given with the output frame the
    /// path puts it on, to the nearest frame.
    ///
    /// The bound assumes the path has had that one speed from a window before the first frame. A
    /// frame never reads before the one ahead of it, so after a faster stretch the range of that
    /// stretch counts too. A path the vocoder refuses, over a window and a frame in a hop, has
    /// no bound here.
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
