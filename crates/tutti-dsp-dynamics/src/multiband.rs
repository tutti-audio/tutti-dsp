use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use core::iter::Copied;
use core::ops::Range;
use core::slice;
use tutti_dsp_processor::StatefulProcessor;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float, Planes, PlanesMut};
use tutti_dsp_interpolation::{Modulation, Ramp};
use tutti_dsp_recursive_design::{
    Crossover, CrossoverDesign, CrossoverError, CrossoverSignals, MAX_SPLITS,
};
use tutti_dsp_section::Section;
use tutti_units::{Amplitude, Db, Latency, Samples, Tail};

use crate::common::{CHUNK, MAX_MAKEUP, clamp_db, ramp_tail};
use crate::curve::CompressorCurve;
use crate::dynamics::{Dynamics, DynamicsControls, DynamicsSignals};
use crate::error::ControlsError;
use crate::key_filter::HALF_DB;

/// The level under which a band's curve asks nothing of it, never under [`Db::FLOOR`], under which
/// a level reads as silence. `None` for a curve that never acts.
fn asks_over(curve: &CompressorCurve) -> Option<Db> {
    curve
        .acts_over()
        .map(|over| Db::new(over.get().max(Db::FLOOR.get())))
}

/// The level each band's ring must be under for every band's curve to ask nothing of it, from each
/// band's curve and the lift of its key filter where one is on: 0 dB when no band acts. A filtered
/// key is the band through its filter, so its band is followed to the level the curve asks over,
/// less what the filter can lift it by, and half of that.
fn quiet_level<'a>(bands: impl Iterator<Item = (&'a CompressorCurve, Option<Db>)>) -> Db {
    bands.fold(Db::UNITY, |quiet, (curve, lift)| {
        let Some(over) = asks_over(curve) else {
            return quiet;
        };
        let under = lift.map_or(0.0, |lift| lift.get() + HALF_DB);
        lower(quiet, Db::new(over.get() - under))
    })
}

/// The floor a filtered key's own ring is followed to again, for what its filter still carries of a
/// band that peaked `reach` dB over the input: half the level its curve asks over, less `reach`.
/// `None` where that is not under [`Db::FLOOR`], which the compressor's own figure follows the ring
/// to, and for a curve that never acts.
fn key_floor(curve: &CompressorCurve, reach: Db) -> Option<Db> {
    asks_over(curve)
        .map(|over| Db::new(over.get() - reach.get() - HALF_DB))
        .filter(|floor| floor.get() < Db::FLOOR.get())
}

/// The most any band of `design` can peak over its input, in dB and 0 or more: the product of the
/// L1 norms of its sections, each bounded by [`Section::weight`] at 1.
fn band_reach(design: &CrossoverDesign) -> Db {
    let most = (0..design.bands())
        .filter_map(|band| design.band(band))
        .map(|sos| {
            sos.sections()
                .fold(1.0, |norm, section| norm * section.weight(1.0))
        })
        .fold(1.0, f64::max);
    Db::from_amplitude(Amplitude::clamped(most))
}

/// The lower of two levels.
fn lower(a: Db, b: Db) -> Db {
    Db::new(a.get().min(b.get()))
}

/// The settings of one band of a [`Multiband`]. The default does nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BandControls {
    /// The band's compressor.
    pub compressor: DynamicsControls<CompressorCurve>,
    /// Whether the band passes as it is, with no compression or makeup. A change glides.
    pub bypass: bool,
    /// Whether to hear this band alone. While any band is soloed, only soloed bands sound.
    pub solo: bool,
}

/// The settings of a [`Multiband`]: where the bands split, and what each does.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MultibandControls {
    /// Where the bands split.
    ///
    /// The number of bands is fixed when the [`Multiband`] is built.
    pub crossover: CrossoverDesign,
    /// The settings of each band, lowest first. Entries past the number of bands are ignored.
    pub bands: [BandControls; CrossoverDesign::MAX_BANDS],
}

impl MultibandControls {
    /// Creates settings that split at `crossover` and leave every band as it is.
    ///
    /// # Examples
    ///
    /// Compressing only the low band:
    ///
    /// ```
    /// use tutti_dsp_dynamics::{CompressorCurve, DynamicsControls, MultibandControls};
    /// use tutti_dsp_recursive_design::CrossoverDesign;
    /// use tutti_units::{CompressionRatio, Db, Hz, SampleRate};
    ///
    /// let design = CrossoverDesign::new(&[Hz::new(200.0)], SampleRate::HZ_48000).unwrap();
    /// let mut settings = MultibandControls::new(design);
    /// let ratio = Some(CompressionRatio::clamped(3.0));
    /// let curve = CompressorCurve::new(Db::new(-24.0), ratio, Db::new(6.0)).unwrap();
    /// settings.bands[0].compressor = DynamicsControls::new(curve);
    /// ```
    #[must_use]
    pub fn new(crossover: CrossoverDesign) -> Self {
        Self {
            crossover,
            bands: [BandControls::default(); CrossoverDesign::MAX_BANDS],
        }
    }
}

/// Changes to a [`Multiband`]'s splits and band settings, given per frame.
///
/// Band settings are read every frame. A split is read every
/// [`Crossover::STRIDE`](tutti_dsp_recursive_design::Crossover::STRIDE) frames.
///
/// Every entry up to the number of splits and bands is read, and must be at least as long as the
/// block. A setting that nothing moves takes a signal of zeros. Entries past the splits and bands
/// are not read and may be of any length. Bypass and solo have no signal.
///
/// See [`Multiband`] for an example.
#[derive(Clone, Copy, Debug)]
pub struct MultibandSignals<'a, F> {
    /// The change of each split frequency, lowest first, as
    /// [`CrossoverSignals::splits`](tutti_dsp_recursive_design::CrossoverSignals).
    pub splits: [Modulation<'a, F>; MAX_SPLITS],
    /// The changes to each band's compressor.
    pub bands: [DynamicsSignals<'a, F>; CrossoverDesign::MAX_BANDS],
}

/// The error returned when [`Multiband::retarget`] refuses settings.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum MultibandError {
    /// The splits make another number of bands than the multiband has.
    ///
    /// To change the number of bands, build a new [`Multiband`].
    #[error("the crossover is refused: {0}")]
    Crossover(#[from] CrossoverError),
    /// A band's compressor settings are refused.
    #[error("band {band}: {error}")]
    Band {
        /// The band, counted from the lowest.
        band: usize,
        /// What is wrong with its settings.
        error: ControlsError,
    },
}

/// The deepest cut each band reached since the last reading, for a meter.
///
/// [`Multiband::take_deepest`] returns it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BandReductions {
    deepest: [Db; CrossoverDesign::MAX_BANDS],
    bands: usize,
}

impl BandReductions {
    /// Returns the deepest cut of `band` in dB, as a positive number, or `None` if there is no such
    /// band.
    ///
    /// See [`Multiband::take_deepest`] for an example.
    #[must_use]
    pub fn band(&self, band: usize) -> Option<Db> {
        self.deepest[..self.bands].get(band).copied()
    }

    /// Returns an iterator over the bands' cuts, lowest band first.
    pub fn iter(&self) -> Copied<slice::Iter<'_, Db>> {
        self.into_iter()
    }
}

impl<'a> IntoIterator for &'a BandReductions {
    type Item = Db;
    type IntoIter = Copied<slice::Iter<'a, Db>>;

    fn into_iter(self) -> Self::IntoIter {
        self.deepest[..self.bands].iter().copied()
    }
}

/// A multiband compressor: it splits a sound into low to high bands and compresses each on its own.
///
/// A plain compressor turns everything down when a kick drum is loud. A multiband compressor turns
/// down only the low band. A *crossover* splits the sound at two to six bands (Linkwitz-Riley),
/// each band has its own [`Dynamics`] compressor, and the bands are added back together.
///
/// # Examples
///
/// With every band left alone, a steady signal comes out at the same level:
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_dynamics::{DynamicsSignals, Multiband, MultibandControls, MultibandSignals};
/// use tutti_dsp_interpolation::{Modulation, Offset};
/// use tutti_dsp_recursive_design::{CrossoverDesign, MAX_SPLITS};
/// use tutti_units::{Hz, SampleRate, Samples};
///
/// let rate = SampleRate::HZ_48000;
/// // Split at 200 Hz and 2 kHz: three bands.
/// let design = CrossoverDesign::new(&[Hz::new(200.0), Hz::new(2_000.0)], rate).unwrap();
/// let mut multiband =
///     Multiband::<f32>::new(ChannelCount::STEREO, design, Samples::new(240), Samples::new(16)).unwrap();
///
/// // 100 ms of a constant 0.25 on both channels.
/// let input = vec![0.25f32; 2 * 4_800];
/// let mut output = vec![0.0f32; 2 * 4_800];
/// let mut block = Block::new(
///     Planes::new(&input, ChannelCount::STEREO).unwrap(),
///     PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
/// )
/// .unwrap();
/// // Nothing moves the settings while this block plays.
/// let zeros = vec![0.0f32; 4_800];
/// let still = Modulation { law: Offset::Linear, frames: &zeros };
/// let band = DynamicsSignals { threshold: still, makeup: still, attack: still, release: still };
/// let signals = MultibandSignals {
///     splits: [still; MAX_SPLITS],
///     bands: [band; CrossoverDesign::MAX_BANDS],
/// };
/// multiband.process(signals, &mut block).unwrap();
/// assert!((output[4_799] - 0.25).abs() < 1e-3);
/// assert!((output[2 * 4_800 - 1] - 0.25).abs() < 1e-3);
/// ```
///
/// # What the output is
///
/// With no compression, the bands add back to the input with its level unchanged at every
/// frequency. Only the phase changes (it is *all-pass*). This is a property of the Linkwitz-Riley
/// pair of order 4.
///
/// There is no latency. A bypass or solo glides over the `steps` given to [`new`](Self::new), as
/// splits and makeups do. Only [`new`](Self::new) and cloning allocate.
///
/// # Peaks
///
/// While the splits are still or slowly moving, the output peak is bounded by the input peak times
/// the filters' and compressors' largest gains. Splits that jump are not bounded that way: see
/// [coefficient jumps](tutti_dsp_section#coefficient-jumps).
#[derive(Clone, Debug)]
pub struct Multiband<F: Float> {
    width: ChannelCount,
    bands: usize,
    /// The frames the bypasses and solos ramp over.
    steps: Samples,
    crossover: Crossover<F>,
    compressors: Vec<Dynamics<F, CompressorCurve>>,
    /// 0 compressed, 1 bypassed.
    bypass: Vec<Ramp<F>>,
    /// 1 audible, 0 silenced by another band's solo.
    audible: Vec<Ramp<F>>,
    /// Whether the last call ran a split under an offset.
    split_modulated: bool,
    deepest: [Db; CrossoverDesign::MAX_BANDS],
    /// The chunk's bands, band-major, planar.
    split: Box<[F]>,
    /// The chunk's compressed band, planar.
    squeezed: Box<[F]>,
    /// The chunk's sum, planar.
    sum: Box<[F]>,
}

fn flag<F: Float>(on: bool) -> F {
    if on { F::ONE } else { F::ZERO }
}

impl<F: Float> Multiband<F> {
    /// Creates a multiband of `width` channels, split by `crossover`, with every band doing
    /// nothing.
    ///
    /// Splits, makeups, bypasses and solos glide over `steps` frames. A moving split's filters are
    /// recomputed every `interval` frames.
    ///
    /// It allocates, so do not call it from the audio thread.
    ///
    /// # Errors
    ///
    /// Returns [`CrossoverError::Channels`] if `width` times the number of bands is more channels
    /// than a block can count, and [`CrossoverError::Interval`] if `interval` is 0 or over 64.
    ///
    /// See [`Multiband`] for an example.
    pub fn new(
        width: ChannelCount,
        crossover: CrossoverDesign,
        steps: Samples,
        interval: Samples,
    ) -> Result<Self, CrossoverError> {
        let bands = crossover.bands();
        let rate = crossover.sample_rate();
        let mut multiband = Self {
            width,
            bands,
            steps,
            crossover: Crossover::new(width, crossover, steps, interval)?,
            compressors: (0..bands)
                .map(|_| Dynamics::new(width, rate, steps, CompressorCurve::default()))
                .collect(),
            bypass: (0..bands)
                .map(|_| Ramp::new(F::ZERO).with_steps(steps))
                .collect(),
            audible: (0..bands)
                .map(|_| Ramp::new(F::ONE).with_steps(steps))
                .collect(),
            split_modulated: false,
            deepest: [Db::UNITY; CrossoverDesign::MAX_BANDS],
            split: vec![F::ZERO; bands * width.count() * CHUNK].into_boxed_slice(),
            squeezed: vec![F::ZERO; width.count() * CHUNK].into_boxed_slice(),
            sum: vec![F::ZERO; width.count() * CHUNK].into_boxed_slice(),
        };
        multiband.jump_to_target();
        Ok(multiband)
    }

    /// Returns the number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.width
    }

    /// Returns the number of bands.
    #[must_use]
    pub fn bands(&self) -> usize {
        self.bands
    }

    /// Forgets the past: filters and compressors empty, glides finished, meter cleared.
    pub fn reset(&mut self) {
        self.crossover.reset();
        for compressor in &mut self.compressors {
            compressor.reset();
        }
        self.jump_to_target();
        self.split_modulated = false;
        self.deepest = [Db::UNITY; CrossoverDesign::MAX_BANDS];
    }

    /// Moves the multiband on by `frames` of silence without processing them.
    ///
    /// Only call it on a multiband that [is at rest](Self::is_at_rest). It is also right if only
    /// the gliding settings (splits, makeups, bypasses, solos) have changed since it was, or since
    /// a [`reset`](Self::reset) with curves whose [`rest`](Self::rest) is 0 dB. A gain or a filter
    /// still on its way is not moved. It takes constant time and does not allocate.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_dynamics::{Multiband, MultibandControls};
    /// # use tutti_dsp_recursive_design::CrossoverDesign;
    /// # use tutti_units::{Db, Hz, SampleRate, Samples};
    /// # let design = CrossoverDesign::new(&[Hz::new(200.0)], SampleRate::HZ_48000).unwrap();
    /// # let mut multiband =
    /// #     Multiband::<f32>::new(ChannelCount::MONO, design, Samples::new(240), Samples::new(16)).unwrap();
    /// assert!(multiband.is_at_rest());
    /// multiband.advance(Samples::new(48_000)); // a second of silence, skipped
    /// ```
    pub fn advance(&mut self, frames: Samples) {
        if frames == Samples::ZERO {
            return;
        }
        // Filters still ringing under the floor end where the silence takes them; a bank at rest,
        // or gliding, is left to the bit.
        let is_settling = !self.is_ramping() && !self.is_at_rest();
        self.crossover.advance(frames);
        if is_settling {
            self.crossover.reset();
        }
        self.split_modulated = self.crossover.is_modulated();
        for (((compressor, bypass), audible), deepest) in self
            .compressors
            .iter_mut()
            .zip(&mut self.bypass)
            .zip(&mut self.audible)
            .zip(&mut self.deepest)
        {
            compressor.advance(frames);
            let read = compressor.take_deepest();
            let by = bypass.block(frames);
            // As a chunk's meter does: it counts a band unless every frame is bypassed.
            if by.blended().get() != 0 || by.target() < F::ONE {
                *deepest = deepest.max(read);
            }
            audible.advance(frames);
        }
    }

    /// Returns `true` if more silence would change nothing, so you may skip it.
    ///
    /// The filters have stopped ringing, nothing is gliding and every band's compressor is at rest.
    /// If you skip silence, call [`advance`](Self::advance) with the number of frames skipped. The
    /// call does not allocate.
    ///
    /// See [`advance`](Self::advance) for an example.
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        self.crossover.is_at_rest()
            && !self.is_mixing()
            && self.compressors.iter().all(Dynamics::is_at_rest)
    }

    /// Returns `true` while a split, makeup, bypass or solo is still gliding.
    ///
    /// [`reset`](Self::reset) finishes a glide at once, so do not reset while this is `true` if you
    /// mean to replay it over frames you skip with [`advance`](Self::advance).
    #[must_use]
    pub fn is_ramping(&self) -> bool {
        self.crossover.is_ramping()
            || self.compressors.iter().any(Dynamics::is_makeup_ramping)
            || self.is_mixing()
    }

    /// Whether a bypass or a solo is still ramping.
    fn is_mixing(&self) -> bool {
        self.bypass
            .iter()
            .chain(&self.audible)
            .any(|ramp| ramp.is_moving())
    }

    /// Returns the gain change, in dB, that `band`'s compressor comes to while its band is silent.
    ///
    /// It is `None` if there is no such band.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_dynamics::{Multiband, MultibandControls};
    /// # use tutti_dsp_recursive_design::CrossoverDesign;
    /// # use tutti_units::{Db, Hz, SampleRate, Samples};
    /// # let design = CrossoverDesign::new(&[Hz::new(200.0)], SampleRate::HZ_48000).unwrap();
    /// # let mut multiband =
    /// #     Multiband::<f32>::new(ChannelCount::MONO, design, Samples::new(240), Samples::new(16)).unwrap();
    /// assert_eq!(multiband.rest(0), Some(Db::new(0.0)));
    /// assert_eq!(multiband.rest(2), None); // two bands: 0 and 1
    /// ```
    #[must_use]
    pub fn rest(&self, band: usize) -> Option<Db> {
        self.compressors.get(band).map(Dynamics::rest)
    }

    /// Finishes every glide at once.
    ///
    /// Call it after the first [`retarget`](Self::retarget), so the first block does not glide from
    /// the defaults.
    pub fn jump_to_target(&mut self) {
        self.crossover.jump_to_target();
        for compressor in &mut self.compressors {
            compressor.jump_to_target();
        }
        for ramp in self.bypass.iter_mut().chain(&mut self.audible) {
            ramp.jump_to_target();
        }
    }

    /// Changes the settings. It does not allocate.
    ///
    /// # Errors
    ///
    /// Returns [`MultibandError::Crossover`] if the splits make another number of bands than the
    /// multiband has, and [`MultibandError::Band`] if a band's compressor settings are refused.
    /// Nothing changes then.
    ///
    /// # Examples
    ///
    /// The number of bands cannot change:
    ///
    /// ```
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_dynamics::{Multiband, MultibandControls};
    /// # use tutti_dsp_recursive_design::CrossoverDesign;
    /// # use tutti_units::{Db, Hz, SampleRate, Samples};
    /// # let design = CrossoverDesign::new(&[Hz::new(200.0)], SampleRate::HZ_48000).unwrap();
    /// # let mut multiband =
    /// #     Multiband::<f32>::new(ChannelCount::MONO, design, Samples::new(240), Samples::new(16)).unwrap();
    /// assert!(multiband.retarget(&MultibandControls::new(design)).is_ok());
    /// let three = CrossoverDesign::new(&[Hz::new(200.0), Hz::new(2_000.0)], SampleRate::HZ_48000).unwrap();
    /// assert!(multiband.retarget(&MultibandControls::new(three)).is_err());
    /// ```
    pub fn retarget(&mut self, controls: &MultibandControls) -> Result<(), MultibandError> {
        if controls.crossover.bands() != self.bands {
            return Err(CrossoverError::BandCount {
                built: self.bands,
                requested: controls.crossover.bands(),
            }
            .into());
        }
        let bands = &controls.bands[..self.bands];
        for (band, (compressor, settings)) in self.compressors.iter().zip(bands).enumerate() {
            compressor
                .check(&settings.compressor)
                .map_err(|error| MultibandError::Band { band, error })?;
        }
        self.crossover.retarget(controls.crossover)?;
        let any_solo = bands.iter().any(|b| b.solo);
        for (b, settings) in bands.iter().enumerate() {
            // Every band's settings passed `check` above, which is what `retarget` refuses on.
            let applied = self.compressors[b].retarget(&settings.compressor);
            debug_assert!(applied.is_ok());
            for (ramp, to) in [
                (&mut self.bypass[b], flag(settings.bypass)),
                (&mut self.audible[b], flag(!any_solo || settings.solo)),
            ] {
                ramp.retarget(to);
            }
        }
        Ok(())
    }

    /// Returns each band's deepest cut since the last call, and clears them. It does not allocate.
    ///
    /// A band that was bypassed the whole time is not counted.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_dynamics::{Multiband, MultibandControls};
    /// # use tutti_dsp_recursive_design::CrossoverDesign;
    /// # use tutti_units::{Db, Hz, SampleRate, Samples};
    /// # let design = CrossoverDesign::new(&[Hz::new(200.0)], SampleRate::HZ_48000).unwrap();
    /// # let mut multiband =
    /// #     Multiband::<f32>::new(ChannelCount::MONO, design, Samples::new(240), Samples::new(16)).unwrap();
    /// let cuts = multiband.take_deepest();
    /// assert_eq!(cuts.band(0), Some(Db::new(0.0))); // nothing processed, nothing cut
    /// assert_eq!(cuts.band(2), None);
    /// assert_eq!(cuts.iter().count(), 2);
    /// ```
    pub fn take_deepest(&mut self) -> BandReductions {
        BandReductions {
            deepest: core::mem::replace(&mut self.deepest, [Db::UNITY; CrossoverDesign::MAX_BANDS]),
            bands: self.bands,
        }
    }

    /// Returns no latency: the bands are not delayed.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// Returns how long the multiband keeps moving after the input goes silent, to within `floor`.
    ///
    /// It counts the ringing of the crossover's filters, then the gains coming to rest, or the
    /// bypass and solo glides if one is moving. `floor` is usually
    /// [`TAIL_FLOOR`](tutti_dsp_lti::TAIL_FLOOR). It runs no filter, so you may call it once per
    /// block.
    ///
    /// It returns [`Tail::Unknown`] while the splits are moving. It also does after a call in which
    /// a signal moved a setting, until a call whose signals are all zero or a
    /// [`reset`](Self::reset).
    ///
    /// # Examples
    ///
    /// ```
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_dynamics::{Multiband, MultibandControls};
    /// # use tutti_dsp_recursive_design::CrossoverDesign;
    /// # use tutti_units::{Db, Hz, SampleRate, Samples};
    /// # let design = CrossoverDesign::new(&[Hz::new(200.0)], SampleRate::HZ_48000).unwrap();
    /// # let mut multiband =
    /// #     Multiband::<f32>::new(ChannelCount::MONO, design, Samples::new(240), Samples::new(16)).unwrap();
    /// use tutti_dsp_lti::TAIL_FLOOR;
    /// use tutti_units::Tail;
    ///
    /// assert!(matches!(multiband.tail(TAIL_FLOOR), Tail::Finite(_)));
    /// ```
    // The output is the sum of the bands, and several can ring at once, so each band is followed to
    // `floor` less `20 log10(bands)` and less the most makeup of any band, in dB. At each frame the
    // output is `sum w_b y_b`, `y_b` band `b` of the crossover and `w_b` its gain at that frame:
    // the compressor's gain change, which only cuts, times its makeup, mixed toward 1 by the
    // bypass and scaled by the solo, so `0 <= w_b <= m`, `m` the greatest of 1 and the makeups.
    // Past the crossover's figure `|y_b| <= floor / (bands m)` for every input of the input's peak
    // ([`CrossoverDesign`]'s [`Lti::tail`](tutti_dsp_lti::Lti::tail)), so by the triangle
    // inequality `|sum w_b y_b| <= floor`, however the gains move. The sum at fixed equal gains
    // is an all-pass and dies sooner, but the gains need be neither.
    //
    // A band's gain starts to ease for good once its key, the band, is under the level its curve
    // asks nothing below, the lower edge of the knee. So the crossover is followed to that level
    // where it is under the floor of a band (no lower than [`Db::FLOOR`], under which a level reads
    // as silence), for every band's ring is then under every curve. A key filter lifts its input's
    // peak by at most the L1 norm of its impulse response, so a filtered band is followed that much
    // further under its knee, and the filter's own ring is followed, from the most the band can have
    // peaked, before its compressor's.
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        if self.split_modulated {
            return Tail::Unknown;
        }
        let quiet = quiet_level(self.compressors.iter().map(|c| (c.curve(), c.key_lift())));
        let reach = band_reach(&self.crossover.target());
        let gains = self.compressors.iter().fold(Tail::None, |tail, c| {
            let key = c
                .key_lift()
                .and_then(|_| key_floor(c.curve(), reach))
                .map_or(Tail::None, |floor| c.key_ring(floor));
            tail.max(key.then(c.tail(floor)))
        });
        let moving = self.is_mixing();
        let makeup = self
            .compressors
            .iter()
            .fold(0.0f64, |most, c| most.max(c.highest_makeup()));
        self.crossover
            .tail(lower(self.band_floor(floor, makeup), quiet))
            .then(gains.max(self.ramps(moving)))
    }

    /// The floor each band is followed to for the sum of the bands to be under `floor`, with
    /// `makeup` dB (0 or more) the most makeup of any band.
    fn band_floor(&self, floor: Db, makeup: f64) -> Db {
        let bands = Db::from_amplitude(Amplitude::clamped(self.bands as f64));
        Db::new(floor.get() - bands.get() - makeup)
    }

    /// Returns what [`tail`](Self::tail) would say once `controls` are applied, without applying
    /// them.
    ///
    /// A crossover with another number of bands has the tail of its own bands, though
    /// [`retarget`](Self::retarget) would refuse it.
    ///
    /// # Examples
    ///
    /// A lower split rings longer, and the answer matches after the change:
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_dynamics::{Multiband, MultibandControls};
    /// use tutti_dsp_lti::TAIL_FLOOR;
    /// use tutti_dsp_recursive_design::CrossoverDesign;
    /// use tutti_units::{Hz, SampleRate, Samples};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let design = |f: f64| CrossoverDesign::new(&[Hz::new(f)], rate).unwrap();
    /// let mut multiband =
    ///     Multiband::<f32>::new(ChannelCount::MONO, design(4_000.0), Samples::new(16), Samples::new(16))?;
    /// let low = MultibandControls::new(design(80.0));
    /// let asked = multiband.tail_at(&low, TAIL_FLOOR);
    /// assert_ne!(asked, multiband.tail(TAIL_FLOOR));
    /// multiband.retarget(&low)?;
    /// multiband.jump_to_target();
    /// assert_eq!(multiband.tail(TAIL_FLOOR), asked);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn tail_at(&self, controls: &MultibandControls, floor: Db) -> Tail {
        if self.split_modulated {
            return Tail::Unknown;
        }
        let bands = &controls.bands[..self.bands.min(controls.bands.len())];
        let quiet = quiet_level(bands.iter().zip(&self.compressors).map(|(b, c)| {
            let lift = c.key_lift_of(b.compressor.key_filter);
            (&b.compressor.curve, lift)
        }));
        let reach = band_reach(&controls.crossover);
        let any_solo = bands.iter().any(|b| b.solo);
        let mut gains = Tail::None;
        let mut moving = false;
        let mut makeup = 0.0f64;
        for (b, settings) in bands.iter().enumerate() {
            let asked = clamp_db(settings.compressor.makeup, -MAX_MAKEUP, MAX_MAKEUP).get();
            makeup = makeup.max(asked).max(self.compressors[b].highest_makeup());
            let compressor = &self.compressors[b];
            let filter = settings.compressor.key_filter;
            let key = compressor
                .key_lift_of(filter)
                .and_then(|_| key_floor(&settings.compressor.curve, reach))
                .map_or(Tail::None, |floor| compressor.key_ring_of(filter, floor));
            gains = gains.max(key.then(compressor.tail_at(&settings.compressor, floor)));
            moving |= self.bypass[b].is_moving()
                || self.bypass[b].target() != flag(settings.bypass)
                || self.audible[b].is_moving()
                || self.audible[b].target() != flag(!any_solo || settings.solo);
        }
        self.crossover
            .tail_at(
                &controls.crossover,
                lower(self.band_floor(floor, makeup), quiet),
            )
            .then(gains.max(self.ramps(moving)))
    }

    /// The tail of the bypass and solo ramps where one is `moving`.
    fn ramps(&self, moving: bool) -> Tail {
        if moving {
            ramp_tail(self.steps)
        } else {
            Tail::None
        }
    }

    /// Turns the block's input into its output through the crossover, the compressors and the sum.
    ///
    /// `signals` moves the splits and band settings frame by frame ([`MultibandSignals`]). It does
    /// not allocate.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch`] if the block's channels are not the multiband's width, or a signal
    /// that is read is shorter than the block. Nothing is processed then.
    ///
    /// See [`Multiband`] for an example.
    pub fn process(
        &mut self,
        signals: MultibandSignals<'_, F>,
        block: &mut Block<'_, F>,
    ) -> Result<(), BlockMismatch> {
        block.check_channels(self.width, self.width)?;
        for split in &signals.splits[..self.bands - 1] {
            split.check(block.frames())?;
        }
        for band in &signals.bands[..self.bands] {
            band.check(block.frames())?;
        }
        let length = block.frames();
        let frames = length.get();
        let mut start = 0;
        if frames > 0 {
            self.split_modulated = false;
        }
        while start < frames {
            let end = (start + CHUNK).min(frames);
            self.chunk(&signals, start..end, &mut block.slice_mut(start..end));
            start = end;
        }
        // A band's tail is of the whole call, not of the last chunk it ran.
        for (compressor, band) in self.compressors.iter_mut().zip(&signals.bands) {
            compressor.set_modulated(!band.is_zero(length));
        }
        Ok(())
    }

    /// One chunk of at most [`CHUNK`] frames: the frames `frames` of the whole block, which `part`
    /// is the slice of.
    fn chunk(
        &mut self,
        signals: &MultibandSignals<'_, F>,
        frames: Range<usize>,
        part: &mut Block<'_, F>,
    ) {
        let n = frames.len();
        let (input, mut output) = part.split();
        let input = &input;
        let width = self.width;
        let plane = width.count() * n;
        let split_channels = ChannelCount::clamped(width.count() * self.bands);
        {
            let split = PlanesMut::new(&mut self.split[..plane * self.bands], split_channels);
            debug_assert!(split.is_ok(), "the scratch is the crossover's output");
            if let Ok(split) = split {
                let mut crossing = Block::new(*input, split);
                debug_assert!(crossing.is_ok(), "the scratch is `n` frames long");
                if let Ok(crossing) = &mut crossing {
                    // The entries past the splits are not read, whatever their length.
                    let splits = CrossoverSignals {
                        splits: signals.splits.map(|signal| Modulation {
                            law: signal.law,
                            frames: signal.frames.get(frames.clone()).unwrap_or(&[]),
                        }),
                    };
                    let crossed = self.crossover.process(splits, crossing);
                    debug_assert!(crossed.is_ok(), "the scratch is the crossover's width");
                    self.split_modulated |= self.crossover.is_modulated();
                }
            }
        }
        self.sum[..plane].fill(F::ZERO);
        for b in 0..self.bands {
            let band = &self.split[b * plane..(b + 1) * plane];
            let heard = Planes::new(band, width);
            let squeezed = PlanesMut::new(&mut self.squeezed[..plane], width);
            debug_assert!(
                heard.is_ok() && squeezed.is_ok(),
                "the scratch is whole planes"
            );
            if let (Ok(heard), Ok(squeezed)) = (heard, squeezed) {
                let mut squeezing = Block::new(heard, squeezed);
                debug_assert!(squeezing.is_ok(), "the scratch is `n` frames long");
                if let Ok(squeezing) = &mut squeezing {
                    let squeezed = self.compressors[b].process(
                        signals.bands[b].slice(frames.clone()),
                        heard,
                        squeezing,
                    );
                    debug_assert!(squeezed.is_ok(), "the scratch is the compressor's width");
                }
            }
            let deepest = self.compressors[b].take_deepest();
            let by = self.bypass[b].block(Samples::new(n));
            let au = self.audible[b].block(Samples::new(n));
            // The meter counts a band unless the whole chunk is bypassed.
            if by.blended().get() != 0 || by.target() < F::ONE {
                self.deepest[b] = self.deepest[b].max(deepest);
            }
            for (i, (&x, (&y, s))) in band
                .iter()
                .zip(self.squeezed[..plane].iter().zip(&mut self.sum[..plane]))
                .enumerate()
            {
                let (w, a) = (by.value_at(i % n), au.value_at(i % n));
                if a == F::ZERO {
                    continue;
                }
                // The blend toward the unreduced band as the bypass takes hold; at either end it is
                // exactly one of the two.
                let v = if w == F::ZERO {
                    y
                } else if w == F::ONE {
                    x
                } else {
                    y + (x - y) * w
                };
                *s += if a == F::ONE { v } else { v * a };
            }
        }
        for c in 0..width.count() {
            output
                .plane_mut(c)
                .copy_from_slice(&self.sum[c * n..(c + 1) * n]);
        }
    }
}

impl<F: Float> StatefulProcessor for Multiband<F> {
    fn latency(&self) -> Latency {
        Self::latency(self)
    }

    fn tail(&self, floor: Db) -> Tail {
        Self::tail(self, floor)
    }

    fn is_ramping(&self) -> bool {
        Self::is_ramping(self)
    }

    fn jump_to_target(&mut self) {
        Self::jump_to_target(self);
    }

    fn is_at_rest(&self) -> bool {
        Self::is_at_rest(self)
    }

    fn advance(&mut self, frames: Samples) {
        Self::advance(self, frames);
    }

    fn reset(&mut self) {
        Self::reset(self);
    }
}

#[cfg(test)]
mod tests;
