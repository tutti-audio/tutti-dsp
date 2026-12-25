use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use core::iter::Copied;
use core::ops::Range;
use core::slice;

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

/// The level under which a band's curve asks nothing of it, never under [`Db::FLOOR`], under which a
/// level reads as silence. `None` for a curve that never acts.
fn asks_over(curve: &CompressorCurve) -> Option<Db> {
    curve
        .acts_over()
        .map(|over| Db::new(over.get().max(Db::FLOOR.get())))
}

/// The level each band's ring must be under for every band's curve to ask nothing of it, from each
/// band's curve and the lift of its key filter where one is on: 0 dB when no band acts. A filtered
/// key is the band through its filter, so its band is followed to the level the curve asks over, less
/// what the filter can lift it by, and half of that.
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

/// The controls of one band of a [`Multiband`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BandControls {
    /// The band's compressor.
    pub compressor: DynamicsControls<CompressorCurve>,
    /// The band passes as it is, with no compression and no makeup. The change ramps.
    pub bypass: bool,
    /// While any band has `solo` set, only the soloed bands are in the output. The change ramps.
    pub solo: bool,
}

/// The controls of a [`Multiband`]: where the bands split and what each does.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MultibandControls {
    /// The splits. Its band count is the multiband's, fixed when it is built.
    pub crossover: CrossoverDesign,
    /// The controls of each band, lowest first; the entries past the bands are not read.
    pub bands: [BandControls; CrossoverDesign::MAX_BANDS],
}

impl MultibandControls {
    /// The splits `crossover` with every band at [`BandControls::default`]: a compressor that does
    /// nothing, not bypassed and not soloed.
    #[must_use]
    pub fn new(crossover: CrossoverDesign) -> Self {
        Self {
            crossover,
            bands: [BandControls::default(); CrossoverDesign::MAX_BANDS],
        }
    }
}

/// The per-frame offsets a [`Multiband`] adds to its splits and its bands' controls, all required:
/// each split's is the one its [`Crossover`] takes ([`CrossoverSignals`]) and each band's are the
/// [`DynamicsSignals`] of its compressor, lowest first. The entries past the splits and past the
/// bands are not read and may be of any length. A signal that is read is at least as long as the
/// frames a call renders: [`process`](Multiband::process) refuses a shorter one and renders
/// nothing. Bypasses and solos have no signal.
#[derive(Clone, Copy, Debug)]
pub struct MultibandSignals<'a, F> {
    /// The offset of each split, lowest first, as [`CrossoverSignals::splits`].
    pub splits: [Modulation<'a, F>; MAX_SPLITS],
    /// The offsets of each band's compressor.
    pub bands: [DynamicsSignals<'a, F>; CrossoverDesign::MAX_BANDS],
}

/// What a [`Multiband`] refuses to take as controls.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum MultibandError {
    /// The splits cannot be taken: they have another band count than the multiband was built with.
    /// Build a new [`Multiband`] to change the number of bands.
    #[error("the crossover is refused: {0}")]
    Crossover(#[from] CrossoverError),
    /// A band's compressor controls cannot run.
    #[error("band {band}: {error}")]
    Band {
        /// The band, counted from the lowest.
        band: usize,
        /// What is wrong with its controls.
        error: ControlsError,
    },
}

/// The deepest reduction each band reached since the last reading: a meter.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BandReductions {
    deepest: [Db; CrossoverDesign::MAX_BANDS],
    bands: usize,
}

impl BandReductions {
    /// The deepest reduction of `band`, in dB and positive, or `None` for a band the multiband does
    /// not have.
    #[must_use]
    pub fn band(&self, band: usize) -> Option<Db> {
        self.deepest[..self.bands].get(band).copied()
    }

    /// The bands' reductions, lowest first.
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

/// A multiband compressor of any width: the signal is split into two to six bands by a Linkwitz-Riley
/// crossover ([`Crossover`], band-major: a band is `width` contiguous planes), each band goes through
/// a [`Dynamics`] compressor of its own, and the bands are summed.
///
/// The bands of a crossover sum to an all-pass of the input, so with every compressor at no
/// reduction and no makeup the output is the input with the crossover's phase and the same magnitude
/// at every frequency (the low-pass and high-pass of a Linkwitz-Riley pair of order 4 sum to the
/// all-pass `(s^2 - sqrt 2 s + 1) / (s^2 + sqrt 2 s + 1)`, a standard result for the pair).
/// Each band's compressor measures its own band, linked across the band's channels. A bypassed band
/// is mixed back from its uncompressed signal and a band that is not soloed while another is falls
/// silent, both over the ramp the multiband was built with.
///
/// The latency is 0 and the [`tail`](Self::tail) the crossover's ([`Tail::Unknown`] while a split
/// moves or an offset drives one), then the compressors' (their gains keep moving after the bands go
/// silent). The moving splits are the crossover's: safe, ramped over the same `steps`, and offset
/// frame by frame by [`MultibandSignals::splits`], a [`Crossover::STRIDE`] at a time. The scratch is sized when it is built, so
/// nothing allocates after.
///
/// With the splits still or slowly moving, the output peaks within the input's peak times the sum,
/// over the bands, of `|h|` of the band's filter times its compressor's largest gain; splits that
/// jump are not bounded by that: see
/// [coefficient jumps](tutti_dsp_section#coefficient-jumps).
///
/// # Examples
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_dynamics::{DynamicsSignals, Multiband, MultibandControls, MultibandSignals};
/// use tutti_dsp_interpolation::{Modulation, Offset};
/// use tutti_dsp_recursive_design::{CrossoverDesign, MAX_SPLITS};
/// use tutti_units::{Hz, SampleRate, Samples};
///
/// let rate = SampleRate::HZ_48000;
/// let design = CrossoverDesign::new(&[Hz::new(200.0), Hz::new(2_000.0)], rate).unwrap();
/// let mut multiband = Multiband::<f32>::new(ChannelCount::STEREO, design, Samples::new(240), Samples::new(16)).unwrap();
/// multiband.retarget(&MultibandControls::new(design)).unwrap();
///
/// // A constant 0.25 for 100 ms: the bands sum to an all-pass, which passes DC at unity, so the
/// // output reaches the input with no compression set.
/// let input = vec![0.25f32; 2 * 4_800];
/// let mut output = vec![0.0f32; 2 * 4_800];
/// let mut block = Block::new(
///     Planes::new(&input, ChannelCount::STEREO).unwrap(),
///     PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
/// )
/// .unwrap();
/// // Nothing drives the splits or the bands' controls.
/// let zeros = vec![0.0f32; 4_800];
/// let still = Modulation { law: Offset::Linear, frames: &zeros };
/// let band = DynamicsSignals { threshold: still, makeup: still, attack: still, release: still };
/// let bands = [band; CrossoverDesign::MAX_BANDS];
/// let splits = [still; MAX_SPLITS];
/// multiband.process(MultibandSignals { splits, bands }, &mut block).unwrap();
/// assert!((output[4_799] - 0.25).abs() < 1e-3);
/// assert!((output[2 * 4_800 - 1] - 0.25).abs() < 1e-3);
/// ```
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
    /// A multiband of `width` channels, the bands of `crossover`, every compressor doing nothing; the
    /// splits, makeups, bypasses and solos ramp over `steps` frames, and a moving split's
    /// coefficients are solved every `interval` frames ([`Crossover::new`]). Allocates: build it on the
    /// control side.
    ///
    /// # Errors
    ///
    /// [`CrossoverError::Channels`] when `width` times the bands is more channels than a block counts
    /// and [`CrossoverError::Interval`] for an interval of 0 or over 64 frames.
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

    /// The number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.width
    }

    /// The number of bands.
    #[must_use]
    pub fn bands(&self) -> usize {
        self.bands
    }

    /// Back to silence: the crossover's and every compressor's state empty, the ramps at rest, the
    /// meter cleared. Allocates nothing.
    pub fn reset(&mut self) {
        self.crossover.reset();
        for compressor in &mut self.compressors {
            compressor.reset();
        }
        self.jump_to_target();
        self.split_modulated = false;
        self.deepest = [Db::UNITY; CrossoverDesign::MAX_BANDS];
    }

    /// Moves the multiband on as running `frames` frames of silence with offsets of 0 would, bit for
    /// bit, in a time that does not depend on `frames`: the crossover's ramp and the count its driven
    /// splits' stride counts in ([`Crossover::advance`]), each band's makeup, bypass and solo along
    /// their ramps, and a gain change that rests off 0 dB, on a band not bypassed throughout those
    /// frames, is read by the next [`take_deepest`](Self::take_deepest).
    ///
    /// Call it for the frames a node skips, on a multiband that [is at rest](Self::is_at_rest), or
    /// on which only the ramped controls (splits, makeups, bypasses and solos) have been retargeted
    /// since it was at rest, or since a [`reset`](Self::reset) with curves whose
    /// [`rest`](Self::rest) is 0 dB. A band's gain still on its way and a band still ringing are
    /// not moved on.
    pub fn advance(&mut self, frames: Samples) {
        self.crossover.advance(frames);
        if frames == Samples::ZERO {
            return;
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

    /// Whether the multiband has come to rest on silence: the crossover is at rest
    /// ([`Crossover::is_at_rest`]), no bypass or solo ramp is moving and every band's compressor is
    /// at rest on a silent key ([`Dynamics::is_at_rest`]). One more frame of silence then changes no
    /// state, so that a stretch of silence leaves the multiband as it is, bit for bit, and a node that
    /// has run silence until this is true can report idle and skip, calling
    /// [`advance`](Self::advance) for the frames skipped: the stride of driven splits counts every
    /// frame. The bands' keys
    /// are the crossover's bands, which read as exactly silence once its ring has ended. The readings of [`take_deepest`](Self::take_deepest) are not state in this
    /// sense. Costs a pass over the states and a step for each band, and allocates nothing.
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        self.crossover.is_at_rest()
            && !self.is_mixing()
            && self.compressors.iter().all(Dynamics::is_at_rest)
    }

    /// Whether the splits or any band's makeup, bypass or solo are still ramping toward their
    /// targets, so that a frame of silence moves them.
    ///
    /// [`reset`](Self::reset) takes a ramp to its target: a caller that would replay the ramps over
    /// frames it skips ([`advance`](Self::advance)) does not reset while this is true. Costs a pass
    /// over the bands.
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

    /// The gain change, in dB, band `band`'s compressor comes to while its band is silent (its
    /// curve's value at the level of silence, [`Dynamics::rest`]), or `None` for a band the
    /// multiband does not have.
    #[must_use]
    pub fn rest(&self, band: usize) -> Option<Db> {
        self.compressors.get(band).map(Dynamics::rest)
    }

    /// Rests every ramp on its target now.
    pub fn jump_to_target(&mut self) {
        self.crossover.jump_to_target();
        for compressor in &mut self.compressors {
            compressor.jump_to_target();
        }
        for ramp in self.bypass.iter_mut().chain(&mut self.audible) {
            ramp.jump_to_target();
        }
    }

    /// Aims at `controls`: the splits and the bands' compressors, bypasses and solos. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`MultibandError::Crossover`] for splits of another band count than the multiband's and
    /// [`MultibandError::Band`] for a band whose compressor controls cannot run. Nothing changes
    /// then.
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

    /// The deepest reduction of each band since the last reading (or the reset), then clears it. A
    /// band that is bypassed throughout is not counted. Allocates nothing.
    pub fn take_deepest(&mut self) -> BandReductions {
        BandReductions {
            deepest: core::mem::replace(&mut self.deepest, [Db::UNITY; CrossoverDesign::MAX_BANDS]),
            bands: self.bands,
        }
    }

    /// No latency: the bands are not delayed.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// How long after the signal goes silent the multiband keeps moving, to `floor`: the longest
    /// ring-out of the crossover's bands (to the [floor of a band](#the-floor-of-a-band), or to
    /// under the [knee](#the-gains) of the lowest threshold), then the
    /// bands' gains coming to rest, the
    /// longest of the compressors' tails ([`Dynamics::tail`]) and of the bypass and solo ramps while
    /// one is moving. A band's key is the band's signal, so its gain starts to ease only when the
    /// crossover has stopped ringing: the two add. [`TAIL_FLOOR`] is the usual `floor`.
    ///
    /// # The floor of a band
    ///
    /// The output is the sum of the bands, and several can ring at once, so each band is followed to
    /// `floor` less `20 log10(bands)` and less the most makeup of any band, in dB. At each frame the
    /// output is `sum w_b y_b`, `y_b` band `b` of the crossover and `w_b` its gain at that frame:
    /// the compressor's gain change, which only cuts, times its makeup, mixed toward 1 by the
    /// bypass and scaled by the solo, so `0 <= w_b <= m`, `m` the greatest of 1 and the makeups.
    /// Past the crossover's figure `|y_b| <= floor / (bands m)` for every input of the input's peak
    /// ([`CrossoverDesign`]'s [`Lti::tail`](tutti_dsp_lti::Lti::tail)), so by the triangle
    /// inequality `|sum w_b y_b| <= floor`, however the gains move. The sum at fixed equal gains
    /// is an all-pass and dies sooner, but the gains need be neither.
    ///
    /// # The gains
    ///
    /// A band's gain starts to ease for good once its key, the band, is under the level its curve
    /// asks nothing below, the lower edge of the knee. So the crossover is followed to that level
    /// where it is under the floor of a band (no lower than [`Db::FLOOR`], under which a level reads
    /// as silence), for every band's ring is then under every curve. A key filter lifts its input's
    /// peak by at most the L1 norm of its impulse response, so a filtered band is followed that much
    /// further under its knee, and the filter's own ring is followed, from the most the band can have
    /// peaked, before its compressor's.
    ///
    /// While the splits are moving the answer is [`Tail::Unknown`], as [`Crossover::tail`] says, and
    /// so it is after a call in which an offset moved a split or a band's control
    /// ([`MultibandSignals`]), until a call of offsets of zero or a [`reset`](Self::reset).
    /// The crossover's ring-out is read from the poles of its sections and kept until the splits'
    /// target or the floor changes, and the compressors' from their ballistics: no filter runs, so
    /// a block may ask.
    ///
    /// [`TAIL_FLOOR`]: tutti_dsp_lti::TAIL_FLOOR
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

    /// The tail [`tail`](Self::tail) reports once `controls` are taken and the splits have
    /// arrived, without changing the multiband: the tail of `controls.crossover` and of the compressors and ramps `controls`
    /// sets. A crossover of another band count has the tail of its own bands, though
    /// [`retarget`](Self::retarget) refuses it.
    ///
    /// # Examples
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
    /// let mut multiband = Multiband::<f32>::new(ChannelCount::MONO, design(4_000.0), Samples::new(16), Samples::new(16))?;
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

    /// Runs the block's input into its output through the crossover, the compressors and the sum,
    /// the splits and each band's controls offset frame by frame by `signals`. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's channels are not the multiband's width or the signal of a
    /// split or of a band is shorter than the block. Nothing is processed then.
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

#[cfg(test)]
mod tests;
