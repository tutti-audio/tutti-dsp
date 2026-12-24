use tutti_units::{Db, Hz, Normalized, Real, SampleRate, Samples, Seconds, Tail, Unit};

use crate::tuning::{BowedTuning, LowestPitch};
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
    /// The pitch, limited as [`WaveguideControls::frequency`] is.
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
    /// A string at 220 Hz with a T60 of 1 s, bowed a tenth of the way along from the bridge end
    /// (at 0.9 from the nut) and read near the bridge, with a capture velocity of 0.5 at full
    /// force.
    pub const DEFAULT: Self = Self {
        frequency: Hz::new(220.0),
        decay: Some(Seconds::new(1.0)),
        bow: Normalized::new(0.1).unwrap(),
        pickup: Normalized::new(0.9).unwrap(),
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
/// The loop is `fs / f0` frames at the fundamental, the delay of every part of it counted
/// ([`BowedTuning`]). The bow locks its period to all the harmonics of the corner together, so the
/// pitch also depends on the delay the loop gives the harmonics; the fraction of a frame is a
/// linear interpolator, which gives them nearly the fundamental's. At 48 kHz, bowed with a force of
/// 0.9, a capture velocity of 0.5 and a velocity of 0.2, at 0.9 from the nut, the pitch is within
/// 3.5 cents of the tuned one from 55 Hz to 2.5 kHz.
///
/// Above that the error grows, and no tuning of the loop takes it away: the bow goes from sticking
/// to slipping on a whole frame, so a period of few frames locks near a whole number of them
/// (48 000 / 9 Hz when asked for 5.3 kHz). The largest errors over the same bowing, of 800
/// pitches spread evenly by ratio in each band:
///
/// | Pitch (Hz at 48 kHz) | Largest error (cents) |
/// |----------------------|-----------------------|
/// | 40 to 110            | 3                     |
/// | 110 to 440           | 0.5                   |
/// | 440 to 1000          | 1.6                   |
/// | 1000 to 2500         | 3.2                   |
/// | 2500 to 3000         | 9                     |
/// | 3000 to 4000         | 17                    |
/// | 4000 to 6000         | 40                    |
///
/// The bowing itself moves a low note too: with other forces and velocities a 40 Hz string is from
/// 0 to 8 cents off.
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
/// use tutti_dsp_waveguide::{BowedControls, BowedString, LowestPitch};
/// use tutti_units::{Hz, Normalized, SampleRate};
///
/// let mut string = BowedString::<f32>::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
/// string.retarget(&BowedControls { frequency: Hz::new(110.0), ..BowedControls::DEFAULT });
/// let mut block = vec![0.2f32; 4_800];
/// string.process(&mut block, Normalized::new(0.9).unwrap());
/// assert!(block.iter().all(|y| y.is_finite()) && block[4_000..].iter().any(|&y| y != 0.0));
/// ```
#[derive(Clone, Debug)]
pub struct BowedString<F> {
    string: WaveguideString<F>,
    capture: CaptureVelocity,
    /// What the bow of the last frame did.
    bow: Bow,
}

impl<F: Real> BowedString<F> {
    /// Creates a silent string at [`BowedControls::DEFAULT`] whose pitch goes down to `lowest` at
    /// `rate`. Allocates, as [`WaveguideString::new`] does.
    #[must_use]
    pub fn new(lowest: LowestPitch, rate: SampleRate) -> Self {
        let mut bowed = Self {
            string: WaveguideString::bowed(lowest, rate),
            capture: BowedControls::DEFAULT.capture,
            bow: Bow::Lifted,
        };
        bowed.retarget(&BowedControls::DEFAULT);
        bowed
    }

    fn waveguide(controls: &BowedControls) -> WaveguideControls {
        WaveguideControls {
            frequency: controls.frequency,
            decay: controls.decay,
            excitation: controls.bow,
            pickup: controls.pickup,
        }
    }

    /// Takes `controls` at once; the waves are kept. See [`WaveguideString::retarget`].
    pub fn retarget(&mut self, controls: &BowedControls) {
        self.capture = controls.capture;
        self.string.retarget(&Self::waveguide(controls));
    }

    /// Takes `controls` with the pitch reaching its target after `frames`. See
    /// [`WaveguideString::retarget_in`].
    pub fn retarget_in(&mut self, controls: &BowedControls, frames: Samples) {
        self.capture = controls.capture;
        self.string.retarget_in(&Self::waveguide(controls), frames);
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
        self.string.advance(frames);
    }

    /// Whether every state the next frame reads is exactly 0, as for
    /// [`WaveguideString::is_at_rest`]: a bow with no velocity (or no force) then injects nothing, and
    /// the string gives exactly 0 out for ever at the controls it has. The bow is not state, it is the
    /// caller's signal.
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        self.string.is_at_rest()
    }

    /// Silences the string and takes the bow off it. The tuning, the decay and the positions are
    /// kept.
    pub fn reset(&mut self) {
        self.string.reset();
        self.bow = Bow::Lifted;
    }

    /// Returns whether the rails hold only finite frames; asked at the end of a block, a `false` is
    /// answered by [`reset`](Self::reset).
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.string.is_finite()
    }

    /// Processes one frame: `velocity` is the bow's velocity and `force` its force on the string.
    /// Returns the string's velocity at the pickup.
    #[inline]
    pub fn tick(&mut self, velocity: F, force: Normalized) -> F {
        self.bow = if force.get() <= 0.0 {
            Bow::Lifted
        } else if velocity == F::ZERO {
            Bow::Still
        } else {
            Bow::Moving
        };
        let table = BowTable::new(
            force,
            CaptureVelocity::new(self.capture.get() * force.get()).unwrap_or(self.capture),
        );
        self.string
            .tick_with(|arriving| Self::injection(&table, velocity, arriving))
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
    ///   and it is some 2 to 7 times the ring a stuck bow leaves.
    /// - **Lifted** (no force; also a new or [`reset`](Self::reset) string): the free string's, as
    ///   [`WaveguideString::tail`] gives it for an input of that peak.
    ///
    /// The excitation is `2 rho(v) v`, at most `2 s vc` in size (`s` the force and `vc` the capture
    /// velocity at that force), whatever the bow velocity. The bow's junction is nonlinear, but the
    /// string is not: whatever the bow did, the string is the waveguide string driven by the
    /// excitation the junction injected.
    ///
    /// On a glide the answer is [`Tail::Unknown`], as for [`WaveguideString::tail`].
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        match self.bow {
            Bow::Moving => Tail::Unknown,
            Bow::Still => self.string.still_bow_tail(floor),
            Bow::Lifted => self.string.tail(floor),
        }
    }
}

#[cfg(test)]
mod tests;
