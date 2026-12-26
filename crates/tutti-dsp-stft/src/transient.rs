use std::fmt;
use std::sync::Arc;

use realfft::{RealFftPlanner, RealToComplex};
use tutti_buffers::{BlockMismatch, ChannelCount, Float, Planes};
use tutti_dsp_window::{CosineWindow, Window};
use tutti_spectrum::Complex;
use tutti_units::Samples;

use crate::vocoder::lock::RISE;
use crate::{ColaGeometry, FftFloat};

/// The share of a frame's bins that must rise at once for an attack: an attack is broadband, and a
/// tone that is changing moves few bins. The criterion of Rubber Band's percussive detector, which
/// asks 35 %; at 45 % a sawtooth and white noise are steady too.
const BINS: f64 = 0.45;

/// The power under the strongest bin's, 60 dB, below which a bin does not count: the far side
/// lobes of a steady tone rise and fall from frame to frame.
const FLOOR: f64 = 1e-6;

/// What one call of [`TransientDetector::scan`] found.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Scan {
    /// The input frames read, from the front.
    pub consumed: Samples,
    /// Where a transient starts, or `None` if all input was read without one.
    pub onset: Option<i64>,
}

/// One size of frame looked at: a window, how far apart its frames are, and their transform.
#[derive(Clone)]
struct Resolution<F: Float + FftFloat> {
    window: Vec<F>,
    hop: usize,
    forward: Arc<dyn RealToComplex<F>>,
    scratch: Vec<Complex<F>>,
    frame: Vec<F>,
    spectrum: Vec<Complex<F>>,
}

/// What a resolution keeps of one channel.
#[derive(Clone)]
struct Seen<F> {
    /// The power of each bin of the last frame.
    power: Vec<F>,
    /// Whether the last frame had an attack: an onset is told on the first that does.
    attacking: bool,
}

/// What a detector keeps of one channel.
#[derive(Clone)]
struct Channel<F> {
    /// The last window of input, a ring.
    input: Vec<F>,
    long: Seen<F>,
    short: Seen<F>,
}

impl<F: Float + FftFloat> Resolution<F> {
    fn new(length: usize, hop: usize) -> Self {
        let forward = RealFftPlanner::<F>::new().plan_fft_forward(length);
        let zero = Complex::new(F::ZERO, F::ZERO);
        Self {
            window: CosineWindow::HANN
                .coefficients(length)
                .into_iter()
                .map(F::from_design)
                .collect(),
            hop,
            scratch: vec![zero; forward.get_scratch_len()],
            frame: vec![F::ZERO; length],
            spectrum: vec![zero; length / 2 + 1],
            forward,
        }
    }

    fn seen(&self) -> Seen<F> {
        Seen {
            power: vec![F::ZERO; self.spectrum.len()],
            attacking: false,
        }
    }

    /// Whether the frame that ends at the `read` frames of the ring `input` is the first of an
    /// attack.
    fn begins(&mut self, input: &[F], read: usize, seen: &mut Seen<F>) -> bool {
        let first = read + input.len() - self.window.len();
        for (i, (x, &w)) in self.frame.iter_mut().zip(&self.window).enumerate() {
            *x = input[(first + i) % input.len()] * w;
        }
        // The lengths are fixed at `new`, so the transform cannot refuse them.
        if self
            .forward
            .process_with_scratch(&mut self.frame, &mut self.spectrum, &mut self.scratch)
            .is_err()
        {
            return false;
        }
        let strongest = self.spectrum.iter().fold(F::ZERO, |most, bin| {
            let power = bin.norm_sqr();
            if power > most { power } else { most }
        });
        let floor = strongest * F::from_design(FLOOR);
        let rise = F::from_design(RISE);
        let mut risen = 0usize;
        for (power, bin) in seen.power.iter_mut().zip(&self.spectrum) {
            let now = bin.norm_sqr();
            risen += usize::from(now > floor && now > rise * *power);
            *power = now;
        }
        let attack = risen as f64 > BINS * seen.power.len() as f64;
        let begins = attack && !seen.attacking;
        seen.attacking = attack;
        begins
    }
}

/// Finds the sharp attacks of a signal, such as drum hits.
///
/// Read a signal through it ahead of a [`PlacedVocoder`](crate::PlacedVocoder), and report each
/// onset with [`transient`](crate::PlacedVocoder::transient).
///
/// # Examples
///
/// A single click at sample 5000:
///
/// ```
/// use tutti_buffers::{ChannelCount, Planes};
/// use tutti_dsp_stft::{ColaGeometry, HopSize, StftGeometry, TransientDetector, WindowLength};
/// use tutti_units::{SampleRate, Samples};
///
/// let geometry = StftGeometry::new(
///     SampleRate::new(48_000.0).unwrap(),
///     WindowLength::new(Samples::new(1_024)).unwrap(),
///     HopSize::new(Samples::new(256)).unwrap(),
/// );
/// let mut detector = TransientDetector::<f32>::new(ChannelCount::MONO, ColaGeometry::try_from(geometry)?);
///
/// let mut signal = vec![0.0; 8_192];
/// signal[5_000] = 1.0;
/// detector.start(0);
/// let scan = detector.scan(Planes::mono(&signal))?;
/// assert_eq!(scan.onset, Some(5_000));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # When is an attack reported?
///
/// Two hops after it has been read. Nothing is reported until a window and a hop have been read, so
/// start that far before the first attack you want. Feed silence before a recording's start to find
/// a sound that begins it.
///
/// # What counts as an attack?
///
/// An attack makes many frequencies louder at once. A frame has one when over 45 % of its bins have
/// risen 3 dB or more since the last frame. Only bins within 60 dB of the loudest count. A tone
/// that is merely changing moves few bins.
///
/// The position reported is where the signal first bends sharply in the last two hops: its second
/// difference reaches a quarter of the largest there. An attack is reported for the first frame
/// that has it, not the later ones.
///
/// # Attacks close together
///
/// The first of two attacks under a window apart hides the second. So for a window after each,
/// frames a quarter the size, a quarter as far apart, are checked too: 256 and 64 samples for a
/// window of 1024. They are used only then, since a repeating wave with a jump, such as a sawtooth
/// bass, would otherwise count as an attack every cycle.
///
/// Each channel is checked on its own. An onset within one short hop of the last is not reported
/// again.
///
/// # Allocation
///
/// [`new`](Self::new) allocates everything. Nothing after that allocates, locks or waits.
///
/// # Background
///
/// The criterion is the broadband rise of an onset (Röbel, "A new approach to transient processing
/// in the phase vocoder", DAFx 2003) and Rubber Band's percussive detector.
#[derive(Clone)]
pub struct TransientDetector<F: Float + FftFloat> {
    long: Resolution<F>,
    short: Resolution<F>,
    channels: Vec<Channel<F>>,
    /// The position of the first frame read.
    from: i64,
    /// The frames read since.
    read: usize,
    /// The position of the last onset given.
    last: Option<i64>,
    /// The position up to which the short frames are looked at.
    until: Option<i64>,
}

impl<F: Float + FftFloat> fmt::Debug for TransientDetector<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TransientDetector")
            .field("channels", &self.channels.len())
            .field("read", &self.read)
            .finish_non_exhaustive()
    }
}

impl<F: Float + FftFloat> TransientDetector<F> {
    /// Creates a detector of `width` channels with the window and hop of `geometry`, at position 0.
    ///
    /// It allocates. See [`TransientDetector`] for an example.
    #[must_use]
    pub fn new(width: ChannelCount, geometry: ColaGeometry) -> Self {
        let geometry = geometry.geometry();
        let (length, hop) = (geometry.length().get(), geometry.hop().get());
        let long = Resolution::new(length, hop);
        let quarter = (length / 4).max(1);
        let short = Resolution::new(quarter, (quarter / 4).max(1));
        let channel = Channel {
            input: vec![F::ZERO; length],
            long: long.seen(),
            short: short.seen(),
        };
        Self {
            long,
            short,
            channels: vec![channel; width.count()],
            from: 0,
            read: 0,
            last: None,
            until: None,
        }
    }

    /// Returns the number of channels it reads.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        ChannelCount::clamped(self.channels.len())
    }

    /// Forgets what it has read and numbers the next frame read `position`.
    ///
    /// See [`TransientDetector`] for an example.
    pub fn start(&mut self, position: i64) {
        // The rings and the last frames are left: nothing is told until a whole window and a hop
        // have been read, which puts them out.
        self.from = position;
        self.read = 0;
        self.last = None;
        self.until = None;
    }

    /// Reads `input` up to the first onset it completes, or all of it.
    ///
    /// Call it again with the rest of the input until [`Scan::onset`] is `None`.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch::Input`] when `input` does not have [`width`](Self::width) channels.
    /// Nothing is read then.
    ///
    /// See [`TransientDetector`] for an example.
    pub fn scan(&mut self, input: Planes<'_, F>) -> Result<Scan, BlockMismatch> {
        if input.channels() != self.width() {
            return Err(BlockMismatch::Input {
                expected: self.width(),
                found: input.channels(),
            });
        }
        let length = self.long.window.len();
        let frames = input.frames().get();
        let mut consumed = 0;
        let mut onset = None;
        while consumed < frames && onset.is_none() {
            // Up to the next end of a hop of either size.
            let count = [self.long.hop, self.short.hop]
                .map(|hop| hop - self.read % hop)
                .into_iter()
                .fold(frames - consumed, usize::min);
            for (c, channel) in self.channels.iter_mut().enumerate() {
                for (i, &x) in input.plane(c)[consumed..consumed + count]
                    .iter()
                    .enumerate()
                {
                    channel.input[(self.read + i) % length] = x;
                }
            }
            self.read += count;
            consumed += count;
            if self.read.is_multiple_of(self.short.hop)
                && self
                    .until
                    .is_some_and(|until| self.from + (self.read as i64) < until)
            {
                onset = self.look_short();
            }
            if self.read.is_multiple_of(self.long.hop) {
                onset = onset.or_else(|| self.look_long());
            }
        }
        Ok(Scan {
            consumed: Samples::new(consumed),
            onset,
        })
    }

    /// The whole frame that ends at the frames read: the onset it has, if it is a new one. Looks
    /// at the short frames for a window after it.
    fn look_long(&mut self) -> Option<i64> {
        let (length, hop) = (self.long.window.len(), self.long.hop);
        let told = self.read >= length + hop;
        let mut first: Option<i64> = None;
        for channel in &mut self.channels {
            if self
                .long
                .begins(&channel.input, self.read, &mut channel.long)
                && told
            {
                let recent = (2 * hop).min(length);
                if let Some(back) = onset_back(&channel.input, self.read, recent) {
                    let onset = self.from + (self.read - back) as i64;
                    first = Some(first.map_or(onset, |other| other.min(onset)));
                }
            }
        }
        let onset = self.new_onset(first?)?;
        // From the frame that ends here, so that what it holds is not an attack again.
        if self.until.is_none_or(|until| until <= onset) {
            for channel in &mut self.channels {
                channel.short.power.fill(F::ZERO);
                self.short
                    .begins(&channel.input, self.read, &mut channel.short);
            }
        }
        self.until = Some(onset + length as i64);
        Some(onset)
    }

    /// The short frame that ends at the frames read: the onset it has, if it is a new one.
    fn look_short(&mut self) -> Option<i64> {
        let recent = (2 * self.short.hop).min(self.short.window.len());
        let mut first: Option<i64> = None;
        for channel in &mut self.channels {
            if self
                .short
                .begins(&channel.input, self.read, &mut channel.short)
                && let Some(back) = onset_back(&channel.input, self.read, recent)
            {
                let onset = self.from + (self.read - back) as i64;
                first = Some(first.map_or(onset, |other| other.min(onset)));
            }
        }
        self.new_onset(first?)
    }

    /// `onset`, unless it is the last one given again.
    fn new_onset(&mut self, onset: i64) -> Option<i64> {
        if self
            .last
            .is_some_and(|last| onset <= last + self.short.hop as i64)
        {
            return None;
        }
        self.last = Some(onset);
        Some(onset)
    }
}

/// How far back from the `read` frames of the ring `input` the onset among its last `recent` is:
/// the first of them whose second difference is at least a quarter of the largest. The difference
/// takes out most of a tone under the attack, which its samples would not.
fn onset_back<F: Float>(input: &[F], read: usize, recent: usize) -> Option<usize> {
    let size = |back: usize| {
        // The frame `behind` frames before the one `back` from the end.
        let x = |behind: usize| input[(read + input.len() - back - behind) % input.len()];
        let bend = x(0) - x(1) - (x(1) - x(2));
        if bend < F::ZERO { F::ZERO - bend } else { bend }
    };
    let largest = (1..=recent).fold(F::ZERO, |most, back| {
        let bend = size(back);
        if bend > most { bend } else { most }
    });
    // A step of one sample bends twice as sharply on the frame after it as on its own.
    let least = largest * F::from_design(0.25);
    (1..=recent)
        .rev()
        .find(|&back| largest > F::ZERO && size(back) >= least)
}
