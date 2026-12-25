use crate::since::Since;
use tutti_buffers::Float;
use tutti_dsp_fir::OversamplingFactor;
use tutti_units::{
    Amplitude, Db, Hz, Latency, Normalized, Real, SampleRate, Samples, Seconds, Tail, Unit,
};

use crate::decimator::Decimator;
use crate::stiffness::Inharmonicity;
use crate::stored::Stored;
use crate::stretch::DecayStretch;
use crate::string_loss::StringLoss;
use crate::tuning::{BowedTuning, HighestPitch, LowestPitch};
use crate::waveguide_string::{StringTaps, WaveguideControls, WaveguideString};

/// The differential velocity at which a bow stuck to the string breaks away, at full bow force, in
/// the units of the bow velocity signal: finite, from 0 to 1000.
///
/// A bow of force `f` breaks away at `f` times this: more force holds the string longer (PASP,
/// "The Bow-String Scattering Junction", Fig. 9.53: "increasing the bow force increases" the
/// capture velocity).
///
/// ```
/// use tutti_dsp_waveguide::CaptureVelocity;
///
/// assert_eq!(CaptureVelocity::new(0.2).map(CaptureVelocity::get), Some(0.2));
/// assert_eq!(CaptureVelocity::new(-0.1), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = 0.0, max = 1000.0, neutral = 0.5))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct CaptureVelocity(f64);

/// The bow table `rho(v)` of a bowed string: the reflection coefficient the bow gives a traveling
/// wave, as a function of the differential velocity `v` of the bow over the string.
///
/// PASP ("The Bow-String Scattering Junction") gives the junction exactly: with `v = vb - (in_l +
/// in_r)` the bow velocity less the two waves arriving at the bow, each wave leaves as the wave
/// that arrived from the other side plus `rho(v) v`, where `rho = r / (1 + r)` and `r = 0.25
/// Rb / Rs` is the friction coefficient `Rb` of the bow over the string's wave impedance `Rs`. The
/// page gives the shape of the friction coefficient only in words ("constant for `|v| <= vc`",
/// then "falls quickly" toward zero) and the table of its Fig. 9.54 as a figure with no formula, so
/// the closed form here is this crate's:
///
/// ```text
/// rho(v) = s                    for |v| <= vc
/// rho(v) = s (vc / |v|)^2       for |v| >  vc
/// ```
///
/// `s` is the static reflection (the table's flat centre: the bow stuck to the string) and `vc`
/// the capture velocity (its corner). The outer branches fall faster than `1 / |v|`, so the force
/// `rho(v) v` (and with it the friction the string feels) decreases with the slip beyond `vc`, which
/// is what the bow needs to feed a string energy. The table lies in `[0, 1]` and is even in `v`.
/// The injected `rho(v) v` is at most `s vc` in size, whatever the bow velocity.
///
/// # Examples
///
/// ```
/// use tutti_dsp_waveguide::{BowTable, CaptureVelocity};
/// use tutti_units::Normalized;
///
/// let table = BowTable::new(Normalized::new(0.5).unwrap(), CaptureVelocity::new(0.1).unwrap());
/// assert_eq!(table.reflection(0.05f64), 0.5);
/// assert_eq!(table.reflection(-0.2f64), 0.125);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BowTable {
    reflection: Normalized,
    capture: CaptureVelocity,
}

impl BowTable {
    /// The table with the static reflection `reflection` and the corner `capture`.
    #[must_use]
    pub const fn new(reflection: Normalized, capture: CaptureVelocity) -> Self {
        Self {
            reflection,
            capture,
        }
    }

    /// Returns the reflection coefficient at the differential velocity `v`.
    #[inline]
    #[must_use]
    pub fn reflection<F: Real>(&self, v: F) -> F {
        let s = F::from_design(self.reflection.get());
        let vc = F::from_design(self.capture.get());
        let slip = v.abs();
        if slip <= vc {
            s
        } else {
            let ratio = vc / slip;
            s * ratio * ratio
        }
    }
}

/// The controls of a [`BowedString`], taken once per block: the pitch, the decay of the string's
/// own losses, where the bow sits, where the output is read and the capture velocity at full bow
/// force.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BowedControls {
    /// The pitch, limited to the range the string was built for and to at most `fs / 8` (`fs` is
    /// the sample rate); one that is not finite and above zero is taken as the lowest.
    pub frequency: Hz,
    /// The T60 decay time of the string without the bow, as [`WaveguideControls::decay`]: `None` for
    /// no limit.
    #[cfg_attr(
        feature = "serde",
        serde(deserialize_with = "serde::Deserialize::deserialize")
    )]
    pub decay: Option<Seconds>,
    /// Where the bow touches the string, a fraction of its length from the nut (0) to the bridge
    /// (1), rounded to a whole frame of the rails and clamped inside them.
    pub bow: Normalized,
    /// Where the output is read, a fraction of the string from the nut.
    pub pickup: Normalized,
    /// The capture velocity at full bow force.
    pub capture: CaptureVelocity,
}

impl BowedControls {
    /// A string at 220 Hz with a T60 of 1 s, bowed a tenth of its length from the bridge (at 0.9
    /// from the nut) and read at half that distance from it (0.95), with a capture velocity of 0.5
    /// at full force.
    pub const DEFAULT: Self = Self {
        frequency: Hz::new(220.0),
        decay: Some(Seconds::new(1.0)),
        bow: Normalized::new(0.9).unwrap(),
        pickup: Normalized::new(0.95).unwrap(),
        capture: CaptureVelocity::new(0.5).unwrap(),
    };
}

impl Default for BowedControls {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// What the bow of the last frame did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Bow {
    /// No force: the bow is off the string.
    Lifted,
    /// A force and a velocity of 0.
    Still,
    /// A force and a velocity.
    Moving,
}

/// A bowed string over the float `F`: a [`WaveguideString`] whose excitation position is a bow
/// with a nonlinear friction junction, the scattering junction of Julius O. Smith, *Physical Audio
/// Signal Processing*, "Bowed Strings" ("The Bow-String Scattering Junction").
///
/// The two rails of the string are the delay lines either side of the bow: the wave travelling
/// from the nut to the bridge and the one travelling back each pass the bow point once, so the
/// nut side of the string is the first `b` frames of both rails and the bridge side the rest. The
/// waves are velocity waves, and the ends reflect with an inversion, as the waveguide string does.
/// Each frame the bow reads the two waves that reach it and sets the string's velocity there
/// to bring it toward the bow's: the outgoing wave on each side is the wave arrived from the other
/// side plus `rho(v) v`, `v` the bow velocity less the string's, and [`BowTable`] holds `rho`.
///
/// Per frame the caller gives the bow velocity (the signal) and the bow force; the force sets the
/// static reflection of the table and, with the [`capture`](BowedControls::capture) velocity, its
/// corner, so with no force the bow does not touch the string and the output is silent. The
/// table lies in `[0, 1]`, so the junction is passive (its scattering matrix has the eigenvalues
/// `1 - 2 rho` and `-1`), the ends only lose energy, and the bow is the string's one source: it adds
/// at most `s vc` to each wave per frame, so a bounded bow velocity gives a bounded string.
///
/// With the bow near the bridge, the force high enough and the capture velocity a few times the bow
/// velocity, the string takes Helmholtz motion: it sticks to the bow for the fraction `1 - beta` of
/// the period (`beta` the bow's distance from the bridge as a fraction of the string) and slips for
/// the rest.
///
/// # Pitch
///
/// The loop runs at `N` times the sample rate `fs`, `N` 1, 2, 4 or 8, chosen when the string is
/// built (see [Oversampling](#oversampling)); the figures of this section are the loop's at `N` 1,
/// and at `N` a pitch of `f` has the error that `f / N` has there.
///
/// The loop is `fs / f0` frames at the fundamental, the delay of every part of it counted
/// ([`BowedTuning`]). The bow locks its period to all the harmonics of the corner together, so the
/// pitch also depends on the delay the loop gives the harmonics; the fraction of a frame is a
/// linear interpolator, which gives them nearly the fundamental's. At 48 kHz, bowed with a force of
/// 0.9, a capture velocity of 0.5 and a velocity of 0.2, at 0.9 from the nut, the pitch of the
/// loop is within 3.5 cents of the tuned one from 20 Hz to where its period is 20.1 frames
/// (2.38 kHz), and 3.6 off over a narrow band where it is 20 (2.4 kHz). The same holds at
/// 44.1 and 96 kHz, up to the same period in frames.
///
/// Above that the error grows, and no tuning of the loop takes it away: the bow goes from sticking
/// to slipping on a whole frame, so a period of few frames locks near a whole number of them
/// (48 000 / 9 Hz when asked for 5.3 kHz). The largest errors of the loop over the same bowing:
///
/// | Period (frames) | Pitch at 48 kHz (Hz) | Largest error (cents) |
/// |-----------------|----------------------|-----------------------|
/// | 20.1 and longer | 20 to 2388           | 3.1                   |
/// | 16 to 19        | 2500 to 3000         | 9                     |
/// | 12 to 16        | 3000 to 4000         | 17                    |
/// | 8 to 12         | 4000 to 6000         | 40                    |
///
/// A low note sounds its pitch from the attack: the waveform repeats at the tuned period. Its
/// spectrum says so later. While the attack dies away (with a T60 of 1 s, for a second or two)
/// the output's mean moves, and a window of a few periods has that movement under the peak of the
/// fundamental, so it reads tens of cents from the period. To measure a low note's pitch, take the
/// period of the waveform, or a window of some 40 periods after the attack.
///
/// # Oversampling
///
/// [`new`](Self::new) takes the smallest factor that keeps the pitch within 3.5 cents up to the
/// highest pitch `h` of the range (at most `fs / 8`, the highest the model plays): the one whose
/// loop still has 20.1 frames a period at `h`, or 4.
///
/// | `h / fs`                | `h` at 48 kHz    | Factor | Largest error to `h` (cents) |
/// |-------------------------|------------------|--------|------------------------------|
/// | up to 1/20.1            | up to 2388 Hz    | 1      | 3.1                          |
/// | over 1/20.1, to 2/20.1  | to 4776 Hz       | 2      | 3.2                          |
/// | over 2/20.1, to 1/8     | to 6000 Hz       | 4      | 3.2                          |
///
/// The errors are of pitches from 55 Hz at 48 kHz, 6000 of them spread evenly by ratio in each
/// part of the range, bowed as in [Pitch](#pitch). The factor 8 is never needed for the bound and
/// is there to ask for, through [`with_oversampling`](Self::with_oversampling): it is within 1.3
/// cents from 2388 Hz to 6 kHz.
///
/// Above a factor of 1 the whole loop (the rails, the end filters, the tuning and the bow's
/// junction) runs at `N fs`. The bow velocity and force of a frame are read once and are the same
/// for its `N` steps of the loop, and the pickup's `N` frames come down to one through the
/// half-bands of [`tutti_dsp_fir::Oversampling`], which delay the output by
/// [`latency`](Self::latency) frames. [`tuning`](Self::tuning) and [`taps`](Self::taps) count
/// frames of the loop, at `N fs`. The cost of a frame grows somewhat faster than `N`; keeping the
/// largest excitation for the [tail](Self::tail) is some 5 % of a frame at the sample rate.
///
/// A NaN or an infinity in the bow velocity enters the rails and is carried round the string until
/// [`process`](Self::process) resets it after the block that wrote it; a caller of
/// [`tick`](Self::tick) asks [`is_finite`](Self::is_finite) at the end of its block. Only
/// [`new`](Self::new) allocates.
///
/// # Examples
///
/// A string at 110 Hz bowed at a steady velocity sounds at 110 Hz:
///
/// ```
/// use tutti_dsp_waveguide::{BowedControls, BowedString, HighestPitch, LowestPitch};
/// use tutti_units::{Hz, Normalized, SampleRate};
///
/// let highest = HighestPitch::new(Hz::new(1_000.0)).unwrap();
/// let mut string = BowedString::<f32>::new(LowestPitch::DEFAULT, highest, SampleRate::HZ_48000);
/// assert_eq!(string.oversampling(), None);
/// string.retarget(&BowedControls { frequency: Hz::new(110.0), ..BowedControls::DEFAULT });
/// let mut block = vec![0.2f32; 4_800];
/// string.process(&mut block, Normalized::new(0.9).unwrap());
/// assert!(block.iter().all(|y| y.is_finite()) && block[4_000..].iter().any(|&y| y != 0.0));
/// ```
#[derive(Clone, Debug)]
pub struct BowedString<F: Float> {
    string: WaveguideString<F>,
    capture: CaptureVelocity,
    /// What the bow of the last frame did.
    bow: Bow,
    /// The highest pitch: that of the range, at most `fs / 8`.
    highest: Hz,
    /// The way down from the loop's rate; `None` where the loop runs at the sample rate.
    decimator: Option<Decimator<F>>,
}

/// The shortest period, in frames of the loop, at which the pitch is within 3.5 cents: just over
/// the 20 frames where the error over whole-frame periods peaks at 3.6.
const SHORTEST_IN_BOUND: f64 = 20.1;

/// The factor [`BowedString::new`] takes for a range that ends at `highest` at `rate`: the smallest
/// whose loop holds [`SHORTEST_IN_BOUND`] frames a period there, or 4, which the highest pitch the
/// model plays needs no more than.
fn factor_for(highest: Hz, rate: SampleRate) -> Option<OversamplingFactor> {
    let period = rate.get() / highest.get();
    if period >= SHORTEST_IN_BOUND {
        None
    } else if 2.0 * period >= SHORTEST_IN_BOUND {
        Some(OversamplingFactor::X2)
    } else {
        Some(OversamplingFactor::X4)
    }
}

/// The highest pitch of a range ending at `highest` that the model plays at `rate`: `rate / 8`.
fn playable(highest: HighestPitch, rate: SampleRate) -> Hz {
    Hz::new(highest.get().get().min(rate.get() / 8.0))
}

impl<F: Float> BowedString<F> {
    /// Creates a silent string at [`BowedControls::DEFAULT`] whose pitch goes from `lowest` to
    /// `highest` at `rate`, oversampled as far as that range asks (see
    /// [Oversampling](#oversampling)). Allocates the rails, as [`WaveguideString::new`] does, and
    /// the half-bands, so call it when setting up and not from a real-time audio callback.
    ///
    /// # Panics
    ///
    /// When `rate` times the factor is not a finite rate.
    #[must_use]
    pub fn new(lowest: LowestPitch, highest: HighestPitch, rate: SampleRate) -> Self {
        let factor = factor_for(playable(highest, rate), rate);
        Self::with_oversampling(lowest, highest, rate, factor)
    }

    /// As [`new`](Self::new), with the loop at `factor` times `rate` whatever the range asks for
    /// (`None` is the sample rate itself). A factor under the range's own leaves its highest notes
    /// further from their pitch.
    ///
    /// # Panics
    ///
    /// When `rate` times `factor` is not a finite rate.
    #[must_use]
    pub fn with_oversampling(
        lowest: LowestPitch,
        highest: HighestPitch,
        rate: SampleRate,
        factor: Option<OversamplingFactor>,
    ) -> Self {
        let times = factor.map_or(1, OversamplingFactor::get);
        let loop_rate = SampleRate::new(rate.get() * times as f64)
            .expect("a sample rate times at most 8 is a sample rate");
        let mut bowed = Self {
            string: WaveguideString::bowed(lowest, loop_rate),
            capture: BowedControls::DEFAULT.capture,
            bow: Bow::Lifted,
            highest: playable(highest, rate),
            decimator: factor.map(Decimator::new),
        };
        bowed.retarget(&BowedControls::DEFAULT);
        bowed
    }

    /// The factor the loop runs at over the sample rate; `None` for 1.
    #[must_use]
    pub fn oversampling(&self) -> Option<OversamplingFactor> {
        self.decimator.as_ref().map(Decimator::factor)
    }

    /// How late the output is, in frames of the sample rate: the delay of the half-bands, the same
    /// at every pitch, and zero at a factor of 1.
    #[must_use]
    pub fn latency(&self) -> Latency {
        self.decimator
            .as_ref()
            .map_or(Latency::ZERO, Decimator::latency)
    }

    /// The frames of the loop in `frames` of the sample rate.
    fn loop_frames(&self, frames: Samples) -> Samples {
        let times = self.oversampling().map_or(1, OversamplingFactor::get);
        Samples::new(frames.get().saturating_mul(times))
    }

    fn waveguide(&self, controls: &BowedControls) -> WaveguideControls {
        let f = controls.frequency.get();
        let frequency = if f.is_finite() && f > self.highest.get() {
            self.highest
        } else {
            controls.frequency
        };
        WaveguideControls {
            frequency,
            decay: controls.decay,
            excitation: controls.bow,
            pickup: controls.pickup,
            inharmonicity: Inharmonicity::NONE,
            loss: StringLoss::Average(DecayStretch::AVERAGE),
        }
    }

    /// Takes `controls` at once; the waves are kept. See [`WaveguideString::retarget`].
    pub fn retarget(&mut self, controls: &BowedControls) {
        self.capture = controls.capture;
        let controls = self.waveguide(controls);
        self.string.retarget(&controls);
    }

    /// Takes `controls` with the pitch reaching its target after `frames`. See
    /// [`WaveguideString::retarget_in`].
    pub fn retarget_in(&mut self, controls: &BowedControls, frames: Samples) {
        self.capture = controls.capture;
        let controls = self.waveguide(controls);
        let frames = self.loop_frames(frames);
        self.string.retarget_in(&controls, frames);
    }

    /// Returns the loop's split at the controls last taken: see [`BowedTuning`].
    #[must_use]
    pub fn tuning(&self) -> BowedTuning {
        self.string.bowed_tuning()
    }

    /// Returns where the bow touches the string (`excitation`) and where the output is read, in
    /// whole frames from the nut, at the controls last taken.
    #[must_use]
    pub fn taps(&self) -> StringTaps {
        self.string.taps()
    }

    /// Moves the string on by `frames` frames without running them, as
    /// [`WaveguideString::advance`] does: a glide on its way is where `frames` frames of a bow that
    /// is not moving would leave it, and a bow that was moving is [still](Self::tail) after them.
    pub fn advance(&mut self, frames: Samples) {
        if frames.get() > 0 && self.bow == Bow::Moving {
            self.bow = Bow::Still;
        }
        let frames = self.loop_frames(frames);
        self.string.advance(frames);
    }

    /// Whether every state the next frame reads is exactly 0, as for
    /// [`WaveguideString::is_at_rest`]: a bow with no velocity (or no force) then injects nothing, and
    /// the string gives exactly 0 out for ever at the controls it has. The bow is not state, it is the
    /// caller's signal.
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        self.string.is_at_rest() && self.decimator.as_ref().is_none_or(Decimator::is_at_rest)
    }

    /// Silences the string and takes the bow off it. The tuning, the decay and the positions are
    /// kept.
    pub fn reset(&mut self) {
        self.string.reset();
        if let Some(decimator) = &mut self.decimator {
            decimator.reset();
        }
        self.bow = Bow::Lifted;
    }

    /// Returns whether the rails hold only finite frames; asked at the end of a block, a `false` is
    /// answered by [`reset`](Self::reset).
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.string.is_finite()
    }

    /// Processes one frame: `velocity` is the bow's velocity and `force` its force on the string.
    /// Returns the string's velocity at the pickup, [`latency`](Self::latency) frames late.
    #[inline]
    pub fn tick(&mut self, velocity: F, force: Normalized) -> F {
        let was = self.bow;
        self.bow = if force.get() <= 0.0 {
            Bow::Lifted
        } else if velocity == F::ZERO {
            Bow::Still
        } else {
            Bow::Moving
        };
        // A bow on the string is not an input the loop's figure covers, so a figure kept from the
        // string as it was is dropped where the bow comes, goes or starts or stops moving.
        if self.bow != was {
            self.string.excite();
        }
        let table = BowTable::new(
            force,
            CaptureVelocity::new(self.capture.get() * force.get()).unwrap_or(self.capture),
        );
        let string = &mut self.string;
        let mut step = || string.tick_with(|arriving| Self::injection(&table, velocity, arriving));
        match &mut self.decimator {
            None => step(),
            Some(decimator) => decimator.tick(step),
        }
    }

    /// The excitation of the junction: the bow injects `rho(v) v` into each of the two waves, `v` the
    /// bow velocity less the string's `arriving`, and the string splits what it is given in half.
    #[inline]
    fn injection(table: &BowTable, velocity: F, arriving: F) -> F {
        let slip = velocity - arriving;
        F::lit(2.0) * table.reflection(slip) * slip
    }

    /// Runs the bow velocities in `block` through the string in place at the bow force `force`, and
    /// resets the string if a NaN or an infinity reached its rails: the block that wrote it is
    /// passed on, and the next one starts from silence.
    pub fn process(&mut self, block: &mut [F], force: Normalized) {
        for v in &mut *block {
            *v = self.tick(*v, force);
        }
        if !self.is_finite() {
            self.reset();
        }
    }

    /// Returns how long the string rings once the bow stops driving it, until nothing it can still
    /// output is above `floor` of the largest excitation the bow injected, for the controls last
    /// taken. The result may be longer than the true ring-out but never shorter. It depends on the
    /// last frame's bow:
    ///
    /// - **Moving** (a force above 0 and a velocity not 0): [`Tail::Unknown`], since what the string
    ///   does next depends on the bow to come.
    /// - **Still** (a force above 0 and a velocity of 0): how long the string rings while the
    ///   velocity stays 0, at any force, which may change from frame to frame. The frames count from
    ///   the first of no velocity. A bow that does not move adds no energy (it sends each pair of
    ///   waves on no larger than it got them), but a bow stuck to the string cuts it in two, and the
    ///   longer side, with one end's loss a trip, rings up to twice as long as the free string. So
    ///   the figure is one of its own, not the free string's (the `still_bow` module has the proof),
    ///   and read at 0.9 from the nut it is some 2 to 7 times the ring a stuck bow leaves. It does
    ///   not count where the string is read, so read nearer the bridge, where the output is
    ///   quieter, it is looser.
    /// - **Lifted** (no force; also a new or [`reset`](Self::reset) string): the free string's, as
    ///   [`WaveguideString::tail`] gives it for an input of that peak.
    ///
    /// The excitation is `2 rho(v) v`, at most `2 s vc` in size (`s` the force and `vc` the capture
    /// velocity at that force), whatever the bow velocity. The bow's junction is nonlinear, but the
    /// string is not: whatever the bow did, the string is the waveguide string driven by the
    /// excitation the junction injected.
    ///
    /// Above a factor of 1 the figure is the loop's, to a floor lower by the most the half-bands
    /// can gain, in frames of the sample rate, plus the [`latency`](Self::latency) again for the
    /// second half of their response. As every [`Tail`], it does not count the latency itself.
    ///
    /// A string left by a longer decay or a lower loss can ring past the figure of the loop in
    /// force. After such a change, and until the string is silent at a later one or is
    /// [reset](Self::reset), a bow still or lifted gives the longer of the loop's figure and of
    /// [`tail_now`](Self::tail_now)'s, both at half the floor. A still bow reads every stored frame
    /// at each such ask, under 1 µs.
    ///
    /// On a glide the answer is [`Tail::Unknown`], as for [`WaveguideString::tail`].
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        let floor_of_loop = self.decimator.as_ref().map_or(floor, |d| floor - d.gain());
        // What an earlier loop left is counted through the string as it is, the half-bands'
        // frames with it.
        if self.bow == Bow::Still && self.string.since().changed() {
            let half = Since::half(floor);
            let floor = self.decimator.as_ref().map_or(half, |d| half - d.gain());
            let design = self.string.still_bow_tail(floor);
            let design = self.decimator.as_ref().map_or(design, |d| d.tail(design));
            return design.max(self.tail_now(self.string.since().level(half)));
        }
        let tail = match self.bow {
            Bow::Moving => Tail::Unknown,
            Bow::Still => self.string.still_bow_tail(floor_of_loop),
            Bow::Lifted => self.string.tail(floor_of_loop),
        };
        self.decimator.as_ref().map_or(tail, |d| d.tail(tail))
    }

    /// Returns how long the sound the string holds now rings while the bow gives it nothing, until
    /// nothing it can still output is above `level`, an absolute linear amplitude of the output (1.0 is
    /// the output value 1, whatever was put in), as
    /// [`WaveguideString::tail_now`](crate::WaveguideString::tail_now). With the bow lifted the
    /// string is that one; with a bow that presses and does not move, the bow takes energy or passes
    /// it between the two sides of the string, and each side is bounded alone. Never shorter than
    /// the true ring-out. [`Tail::Unknown`] while the bow moves or a glide is on its way.
    ///
    /// Above a factor of 1 the figure adds the frames the half-bands hold. It reads every stored
    /// frame once, so ask it once a block.
    ///
    /// `level` is not the `floor` of [`tail`](Self::tail), which is in decibels under the peak of
    /// the input: their types keep the two apart.
    #[must_use]
    pub fn tail_now(&self, level: Amplitude) -> Tail {
        let level_of_loop = self
            .decimator
            .as_ref()
            .map_or(level, |d| d.level_of_loop(level));
        if self.bow == Bow::Moving || self.string.is_gliding() {
            return Tail::Unknown;
        }
        let tail = self.stored().tail(level_of_loop);
        self.decimator
            .as_ref()
            .map_or(tail, |d| d.drained_tail(tail, level_of_loop))
    }

    /// What the string holds, for [`tail_now`](Self::tail_now), under the bow as it is.
    pub(crate) fn stored(&self) -> Stored {
        match self.bow {
            Bow::Lifted => self.string.stored(),
            Bow::Still | Bow::Moving => self.string.still_stored(),
        }
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod acoustic_tests;
