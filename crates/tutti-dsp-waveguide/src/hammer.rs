use tutti_units::{Real, SampleRate, Seconds, Unit};

/// The speed a hammer meets the string at, in m/s: from 0 to 10.
///
/// ```
/// use tutti_dsp_waveguide::StrikeSpeed;
///
/// assert_eq!(StrikeSpeed::new(2.0).map(StrikeSpeed::get), Some(2.0));
/// assert_eq!(StrikeSpeed::new(-1.0), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = 0.0, max = 10.0, neutral = 2.0))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct StrikeSpeed(f64);

/// The mass of a hammer in kg: from half a gram to 100 g.
///
/// ```
/// use tutti_dsp_waveguide::HammerMass;
///
/// assert_eq!(HammerMass::new(8.9e-3).map(HammerMass::get), Some(8.9e-3));
/// assert_eq!(HammerMass::new(0.0), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = 5e-4, max = 0.1, neutral = 8.9e-3))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct HammerMass(f64);

/// The stiffness `K` of a hammer's felt in `N / m^p`, `p` its [`FeltExponent`], from 100 to
/// `1e16`: the range is wide because the unit changes with `p`. It is the instantaneous stiffness:
/// a felt with [`FeltHysteresis`] `eps` has the static stiffness `K (1 - eps)`.
///
/// ```
/// use tutti_dsp_waveguide::FeltStiffness;
///
/// assert_eq!(FeltStiffness::new(1.35e10).map(FeltStiffness::get), Some(1.35e10));
/// assert_eq!(FeltStiffness::new(0.0), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = 1e2, max = 1e16, neutral = 1.35e10))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct FeltStiffness(f64);

/// The exponent `p` of a felt's force law `F = K xi^p`, from 1 (a linear spring) to 5. The higher
/// it is, the more a hard blow stiffens the felt, shortens the contact and brightens the note.
///
/// ```
/// use tutti_dsp_waveguide::FeltExponent;
///
/// assert_eq!(FeltExponent::new(2.5).map(FeltExponent::get), Some(2.5));
/// assert_eq!(FeltExponent::new(0.5), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = 1.0, max = 5.0, neutral = 2.5))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct FeltExponent(f64);

/// The part `eps` of a felt's force that relaxes away, from 0 (an elastic felt) to 0.999.
///
/// ```
/// use tutti_dsp_waveguide::FeltHysteresis;
///
/// assert_eq!(FeltHysteresis::new(0.9).map(FeltHysteresis::get), Some(0.9));
/// assert_eq!(FeltHysteresis::new(1.0), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = 0.0, max = 0.999, neutral = 0.0))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct FeltHysteresis(f64);

/// The time constant of a felt's relaxation, from 0 to 10 ms.
///
/// ```
/// use tutti_dsp_waveguide::FeltRelaxation;
/// use tutti_units::Seconds;
///
/// assert!(FeltRelaxation::new(Seconds::new(1e-5)).is_some());
/// assert_eq!(FeltRelaxation::new(Seconds::new(-1.0)), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(
    what = "from 0 to 10 ms",
    valid = |raw| raw.get() >= 0.0 && raw.get() <= 0.01
))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct FeltRelaxation(Seconds);

/// The wave impedance `sqrt(T mu)` of a string in kg/s (`T` its tension, `mu` its mass per metre),
/// or of several side by side: the force that moves a point of it at a velocity `v` is `2 Z v`.
/// From 0.1 to `1e5`.
///
/// ```
/// use tutti_dsp_waveguide::StringImpedance;
///
/// assert_eq!(StringImpedance::new(2.06).map(StringImpedance::get), Some(2.06));
/// assert_eq!(StringImpedance::new(0.0), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = 0.1, max = 1e5, neutral = 2.06))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct StringImpedance(f64);

/// Each of a hammer's controls is a param in its own number: a write outside the range, or a NaN,
/// is refused.
#[cfg(feature = "param")]
mod param {
    use super::{
        FeltExponent, FeltHysteresis, FeltStiffness, HammerMass, StrikeSpeed, StringImpedance,
    };

    macro_rules! by_unit {
        ($($unit:ty),*) => {
            $(impl tutti_param::ParamValue for $unit {
                type Encoding = tutti_param::ByUnit;
            })*
        };
    }

    by_unit!(
        StrikeSpeed,
        HammerMass,
        FeltStiffness,
        FeltExponent,
        FeltHysteresis,
        StringImpedance
    );
}

/// The felt of a hammer: a power law with Stulov's hysteresis. See [`Hammer`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Felt {
    /// `K`, the instantaneous stiffness.
    pub stiffness: FeltStiffness,
    /// `p`, the exponent of the force law.
    pub exponent: FeltExponent,
    /// `eps`, the part of the force that relaxes away.
    pub hysteresis: FeltHysteresis,
    /// `tau`, the time it takes to.
    pub relaxation: FeltRelaxation,
}

impl Felt {
    /// An elastic felt of a middle C: `K = 1.35e10`, `p = 2.5`, `eps = 0`, `tau = 10 us`.
    pub const DEFAULT: Self = Self {
        stiffness: FeltStiffness::NEUTRAL,
        exponent: FeltExponent::NEUTRAL,
        hysteresis: FeltHysteresis::NEUTRAL,
        relaxation: FeltRelaxation::new(Seconds::new(1e-5)).unwrap(),
    };
}

impl Default for Felt {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// A hammer: its mass and its felt, taken at a [strike](Hammer::strike).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HammerControls {
    /// The mass that moves.
    pub mass: HammerMass,
    /// The felt that meets the string.
    pub felt: Felt,
}

impl HammerControls {
    /// The hammer of a middle C: 8.9 g with [`Felt::DEFAULT`].
    pub const DEFAULT: Self = Self {
        mass: HammerMass::NEUTRAL,
        felt: Felt::DEFAULT,
    };
}

impl Default for HammerControls {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The Newton steps of one frame's solve. Fewer add no energy either; they are less accurate.
const NEWTON: usize = 4;

/// A change of the compression under this much of it takes the force at the middle of the change
/// and not the quotient of two potentials, which would cancel.
const CANCELS: f64 = 1e-7;

/// The felt as one frame's solve reads it: the force law and the relaxed force, both fixed over the
/// frame.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Law {
    stiffness: f64,
    exponent: f64,
    /// The part of the force law that has relaxed away, `eps w`, in N.
    relaxed: f64,
    /// The compression at which the force law is at `relaxed`, under which the felt is off the
    /// string, and the law's potential there.
    off: f64,
    off_potential: f64,
}

impl Law {
    const NONE: Self = Self {
        stiffness: 0.0,
        exponent: 1.0,
        relaxed: 0.0,
        off: 0.0,
        off_potential: 0.0,
    };

    /// `K z^p` for `z` above 0.
    fn elastic(&self, z: f64) -> f64 {
        if z > 0.0 {
            self.stiffness * <f64 as Real>::powf(z, self.exponent)
        } else {
            0.0
        }
    }

    fn set_relaxed(&mut self, relaxed: f64) {
        self.relaxed = relaxed;
        self.off = if relaxed > 0.0 {
            <f64 as Real>::powf(relaxed / self.stiffness, 1.0 / self.exponent)
        } else {
            0.0
        };
        self.off_potential = relaxed * self.off / (self.exponent + 1.0);
    }

    /// The force at the compression `z`: `max(0, K z^p - eps w)`.
    fn force(&self, z: f64) -> f64 {
        if z > self.off {
            (self.elastic(z) - self.relaxed).max(0.0)
        } else {
            0.0
        }
    }

    /// The slope of [`force`](Self::force).
    fn slope(&self, z: f64) -> f64 {
        if z > self.off && z > 0.0 {
            self.exponent * self.elastic(z) / z
        } else {
            0.0
        }
    }

    /// The integral of [`force`](Self::force) from 0 to `z`.
    fn potential(&self, z: f64) -> f64 {
        if z > self.off {
            self.elastic(z) * z / (self.exponent + 1.0)
                - self.off_potential
                - self.relaxed * (z - self.off)
        } else {
            0.0
        }
    }

    /// The mean force over a change `x` of the compression from `z`, the discrete gradient of the
    /// potential, and its slope in `x`.
    fn mean_force(&self, z: f64, x: f64) -> (f64, f64) {
        if x.abs() <= CANCELS * z.abs() {
            let middle = z + 0.5 * x;
            (self.force(middle), 0.5 * self.slope(middle))
        } else {
            let mean = (self.potential(z + x) - self.potential(z)) / x;
            (mean, (self.force(z + x) - mean) / x)
        }
    }
}

/// A felt hammer: a mass thrown at a string, which it pushes through its felt and leaves on its
/// own. It is an excitation, as [`PickComb`](crate::PickComb) is, but one that meets the string:
/// each frame it takes the wave that reaches the point it strikes and gives the force on it.
///
/// # The model
///
/// The felt compressed by `xi` pushes with `F = K xi^p` (A. Chaigne and A. Askenfelt, "Numerical
/// simulations of piano strings. I", JASA 95, 1994), with the hysteresis of A. Stulov
/// ("Hysteretic model of the grand piano hammer felt", JASA 97, 1995), in the form of J. O. Smith,
/// *Physical Audio Signal Processing*, "Including Hysteresis":
///
/// ```text
/// F(t) = K [ xi^p(t) - (eps / tau) int_0^t xi^p(s) exp((s - t) / tau) ds ]
/// ```
///
/// With `g = K xi^p` and the relaxed force `w` (`tau w' = g - w`, `w(0) = 0`) it is
/// `F = g - eps w`. Late in a release the integral gives a force under 0, and felt cannot pull: the
/// reading taken is `F = max(0, g - eps w)`, so the felt leaves the string while a part of its
/// compression has not yet recovered.
///
/// The mass obeys `m y'' = -F`. A string of wave impedance `Z` takes a force at a point as the
/// velocity wave `F / (2 Z)` added to each direction, so with `a` the sum of the two waves that
/// reach the point, the string's velocity there is `a + F / (2 Z)` and `xi' = y' - a - F / (2 Z)`.
///
/// # The solve
///
/// The force and the string act on each other within a frame. An explicit step, the force of the
/// last compression, adds energy and at a high note and a hard blow blows up. The hammer takes the
/// force as the discrete gradient of the felt's potential `V` over the frame,
/// `F = (V(xi + x) - V(xi)) / x`, `x` the change of the compression (S. Bilbao, *Numerical Sound
/// Synthesis*, 2009; V. Chatziioannou and M. van Walstijn, "Energy conserving schemes for the
/// simulation of musical instrument contact dynamics", JSV 339, 2015). With `T` a frame,
/// `v` the hammer's speed, `c = T (T / (2 m) + 1 / (2 Z))` and `d = T (v - a)`, the unknown is one
/// number, the root of `r(x) = x + c F(x) - d`. For `p >= 1` the force of the potential is convex
/// and never under 0, so `r` is convex with a slope of at least 1: one root, of the sign of `-r(0)`.
/// Four Newton steps go toward it, from a side that keeps the last iterate between 0 and the root
/// (where the root is positive, by a last step along the chord from 0).
///
/// **The energy.** The force does the work `T F (a + F / (2 Z))` on the string, exactly what the
/// waves it adds carry, and the hammer loses `T F (v + v') / 2`. So the strings' energy, the
/// hammer's `m v^2 / 2` and the felt's potential together change by `x (F(x) - F) = x r(x) / c`,
/// with `F` the force applied. `x` lies between 0 and the root, where `x r(x) <= 0`: **no frame adds
/// energy, whatever the number of Newton steps.** The relaxation is a step of its own that moves
/// `w` part of the way to `K xi^p`, which only lowers the felt's stored energy,
/// `V + eps (1 - eps^(1/p)) p / (p + 1) w (w / K)^(1/p)`. So from a strike at a speed `v0`, the
/// strings never have more than what they had before it plus `m v0^2 / 2`.
///
/// The relaxation takes `w` toward `K xi^p` by `lambda = max(0, (q - 1/2) / (q + 1/2))` of what is
/// left, `q = tau / T`: the lag of `w` is then `tau` for `tau` of half a frame or more, and half a
/// frame for one under it.
///
/// # Why `f64`
///
/// [`tick`](Self::tick) takes and gives `f64`, and the felt's state is `f64`, whatever float the
/// strings run in. The force of a frame is the difference of two potentials over the change of the
/// compression, and that change is small beside the compression, most of all where the compression
/// turns: in `f32` the two potentials would agree in most of their digits, and the force, and with
/// it the energy argument above, would be lost to rounding.
///
/// # Accuracy
///
/// The solve needs no oversampling: at 48 kHz an elastic felt's contact time is within a frame of
/// that of a far higher rate. A hysteresis near 1 with a `tau` under a frame is the hard case: at
/// `eps = 0.99` and `tau = 10 us` the peak force is within 1.2 % at 48 kHz, and the time to a
/// hundredth of the peak is 20 % long (5 % at 96 kHz, 2 % at 192 kHz).
///
/// # Examples
///
/// A hammer against a string so long that nothing comes back: it compresses, rebounds and leaves.
///
/// ```
/// use tutti_dsp_waveguide::{Hammer, HammerControls, StrikeSpeed, StringImpedance};
/// use tutti_units::SampleRate;
///
/// let mut hammer = Hammer::new(SampleRate::HZ_48000);
/// let string = StringImpedance::new(6.0).unwrap();
/// hammer.strike(&HammerControls::DEFAULT, StrikeSpeed::new(2.0).unwrap());
/// let force: Vec<f64> = (0..480).map(|_| hammer.tick(0.0, string)).collect();
/// assert!(force.iter().all(|&f| f >= 0.0) && force.iter().any(|&f| f > 1.0));
/// assert!(hammer.is_leaving());
/// hammer.catch();
/// assert!(hammer.is_free());
/// ```
#[derive(Clone, Debug)]
pub struct Hammer {
    /// A frame, in seconds.
    frame: f64,
    mass: f64,
    hysteresis: f64,
    /// The part of `w`'s distance from the force law a frame keeps.
    keep: f64,
    law: Law,
    /// The compression of the felt, the hammer's speed toward the string and the relaxed force law.
    compression: f64,
    speed: f64,
    relaxed: f64,
    /// The force of the last frame.
    force: f64,
    striking: bool,
}

impl Hammer {
    /// A free hammer for a string run at `rate`.
    #[must_use]
    pub fn new(rate: SampleRate) -> Self {
        Self {
            frame: 1.0 / rate.get(),
            mass: HammerMass::NEUTRAL.get(),
            hysteresis: 0.0,
            keep: 0.0,
            law: Law::NONE,
            compression: 0.0,
            speed: 0.0,
            relaxed: 0.0,
            force: 0.0,
            striking: false,
        }
    }

    /// Throws a hammer of `controls` at `speed` from where the string is: the next
    /// [`tick`](Self::tick) is its first frame of contact. A hammer on its way is replaced, and its
    /// energy goes with it. A speed of 0 is no strike: it leaves the hammer free.
    pub fn strike(&mut self, controls: &HammerControls, speed: StrikeSpeed) {
        self.catch();
        if speed.get() <= 0.0 {
            return;
        }
        let felt = controls.felt;
        self.mass = controls.mass.get();
        self.hysteresis = felt.hysteresis.get();
        let q = felt.relaxation.get().get() / self.frame;
        self.keep = ((q - 0.5) / (q + 0.5)).max(0.0);
        self.law = Law {
            stiffness: felt.stiffness.get(),
            exponent: felt.exponent.get(),
            ..Law::NONE
        };
        self.speed = speed.get();
        self.striking = true;
    }

    /// One frame: `arriving` is the sum of the velocity waves that reach the point the hammer
    /// strikes, in m/s, and `load` the wave impedance there. Returns the force on the string, in N,
    /// never under 0; the caller adds `force / (2 load)` to each of the two waves. A free hammer
    /// gives 0, and so does a frame whose `arriving` is not finite, which the hammer does not
    /// take.
    #[inline]
    pub fn tick(&mut self, arriving: f64, load: StringImpedance) -> f64 {
        if !self.striking || !arriving.is_finite() {
            return 0.0;
        }
        let t = self.frame;
        let c = t * (t / (2.0 * self.mass) + 1.0 / (2.0 * load.get()));
        let change = self.solve(c, t * (self.speed - arriving));
        let force = ((t * (self.speed - arriving) - change) / c).max(0.0);
        self.compression += change;
        self.speed -= t * force / self.mass;
        self.relax();
        self.force = force;
        force
    }

    /// The change `x` of the compression over a frame: the root of `x + c F(x) - free`, `free` the
    /// change with no force, approached so that `x` lies between 0 and it.
    fn solve(&self, c: f64, free: f64) -> f64 {
        let z = self.compression;
        // `-r(0)`, the sign of the root.
        let ahead = free - c * self.law.force(z);
        let mut x = if ahead > 0.0 { free } else { free.min(0.0) };
        for _ in 0..NEWTON {
            let (force, slope) = self.law.mean_force(z, x);
            x -= (x + c * force - free) / (1.0 + c * slope);
        }
        if ahead > 0.0 {
            // Newton stays at or past the root: the chord from `(0, -ahead)` to here crosses at or
            // short of it.
            let past = x + c * self.law.mean_force(z, x).0 - free;
            if past > 0.0 {
                x *= ahead / (past + ahead);
            }
        }
        x
    }

    /// Moves the relaxed force law toward the force law.
    fn relax(&mut self) {
        if self.hysteresis <= 0.0 {
            return;
        }
        let target = self.law.elastic(self.compression);
        self.relaxed = target + self.keep * (self.relaxed - target);
        self.law.set_relaxed(self.hysteresis * self.relaxed);
    }

    /// Whether the hammer is on its way from the string with no force on it: it is not moving
    /// toward the string and its last frame pushed with nothing. The string's returning waves can
    /// still bring it back.
    #[must_use]
    pub fn is_leaving(&self) -> bool {
        self.striking && self.speed <= 0.0 && self.force == 0.0
    }

    /// Takes the hammer off the string, as the back check of a piano's action does: it is free
    /// until the next strike, and what energy it had goes with it.
    pub fn catch(&mut self) {
        self.striking = false;
        self.compression = 0.0;
        self.speed = 0.0;
        self.relaxed = 0.0;
        self.force = 0.0;
        self.law = Law::NONE;
    }

    /// Whether no hammer is on the string or on its way.
    #[must_use]
    pub fn is_free(&self) -> bool {
        !self.striking
    }
}

#[cfg(test)]
pub(crate) mod tests;
