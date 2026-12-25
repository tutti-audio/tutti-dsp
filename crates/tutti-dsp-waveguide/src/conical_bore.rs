use crate::since::Since;
use core::cell::Cell;
use core::f64::consts::{PI, TAU};

use tutti_dsp_delay_line::{DelayLine, InterpolationMode};
use tutti_dsp_section::{FirstOrder, FirstOrderState, negligible};
use tutti_units::{Amplitude, Db, Hz, ReadPosition, Real, SampleRate, Samples, Tail, Unit};

use crate::clarinet::pole_phase_delay;
use crate::loop_bound::{largest_circle, shortest_tail};
use crate::stored::Stored;
use crate::tuning::{HighestPitch, Interpolator, LowestPitch, linear_weight};

/// The apex ratio `b = x0 / (x0 + L)` of a truncated cone: the length `x0` of the missing apex over
/// the length of the whole cone, `L` being the length of the bore. It is the narrow end's width over
/// the wide end's. From 0.2 to 0.45. Near 0.2 a hard blow takes a
/// [`DoubleReed`](crate::DoubleReed) to the octave; a wider apex takes a harder blow or a lower
/// [`RadiationLoss`] to do it.
///
/// ```
/// use tutti_dsp_waveguide::ApexRatio;
///
/// assert_eq!(ApexRatio::new(0.25).map(ApexRatio::get), Some(0.25));
/// assert_eq!(ApexRatio::new(0.0), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = 0.2, max = 0.45, neutral = 0.3))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct ApexRatio(f64);

/// An apex ratio is a param in its own number: a write outside the range, or a NaN, is refused.
#[cfg(feature = "param")]
impl tutti_param::ParamValue for ApexRatio {
    type Encoding = tutti_param::ByUnit;
}

/// The fraction of the pitch's amplitude the open end of a [`ConicalBore`] takes on each trip: from
/// 0.01 to 0.1. More of it is a darker, rounder tone that needs more pressure to speak.
///
/// ```
/// use tutti_dsp_waveguide::RadiationLoss;
///
/// assert_eq!(RadiationLoss::new(0.02).map(RadiationLoss::get), Some(0.02));
/// assert_eq!(RadiationLoss::new(0.0), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = 0.01, max = 0.1, neutral = 0.03))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct RadiationLoss(f64);

/// A radiation loss is a param in its own number: a write outside the range, or a NaN, is refused.
#[cfg(feature = "param")]
impl tutti_param::ParamValue for RadiationLoss {
    type Encoding = tutti_param::ByUnit;
}

/// The controls of a [`ConicalBore`], taken once per block: its length, its shape and its loss.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ConeControls {
    /// The pitch of the bore's first resonance, which sets its length. A pitch outside the bore's
    /// range or above `fs / 8` moves to the nearest limit, and one that is not finite and above zero
    /// is taken as the lowest.
    pub frequency: Hz,
    /// The missing apex as a fraction of the whole cone: the cone's taper.
    pub apex: ApexRatio,
    /// What the open end radiates.
    pub loss: RadiationLoss,
}

impl ConeControls {
    /// A bore at 220 Hz with an apex ratio of 0.3 and a radiation loss of 0.03.
    pub const DEFAULT: Self = Self {
        frequency: Hz::new(220.0),
        apex: ApexRatio::NEUTRAL,
        loss: RadiationLoss::NEUTRAL,
    };
}

impl Default for ConeControls {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The gain a trip down the bore and back keeps: what its walls keep.
const BORE_GAIN: f64 = 0.98;
/// The corner of the leak of the apex's inertance as a fraction of the fundamental: its period
/// over this.
const LEAK_UNDER: f64 = 200.0;
/// The passes of the fit of the apex's two elements. The second resonance's target takes the delay
/// the first one leaves, which moves it little, so a few passes are at the root.
const FITS: usize = 4;

/// The narrow end's two elements, the inertance with its leak and the compliance, and the loop's
/// delay in frames, fitted so that the bore's first two resonances are at a pitch and its octave.
#[derive(Clone, Copy, Debug, PartialEq)]
struct NarrowEnd {
    inertance: f64,
    leak: f64,
    compliance: f64,
    delay: f64,
}

impl NarrowEnd {
    /// Fits the elements for a pitch of `w` radians a frame, on a cone of apex ratio `apex` behind
    /// an open end whose low-pass has the pole `-a`.
    ///
    /// With the whole cone half a wavelength long, the missing apex is `k x0 = n pi b` radians long
    /// at harmonic `n`, and the complete cone would take the susceptance `-cot(k x0)` at the narrow
    /// end there. The two elements give the two first harmonics that susceptance, less what the
    /// phase delay of the loop at the octave differs from that at the pitch.
    fn fit(w: f64, apex: f64, a: f64) -> Self {
        let leak = <f64 as Real>::exp(-w / LEAK_UNDER);
        let cot = |x: f64| 1.0 / <f64 as Real>::tan(x);
        // The inertance's `Im k (1 + l u) / (2 (1 - l u))`, per `k`.
        let inertia = |w: f64| {
            let (re, im) = (
                1.0 - leak * <f64 as Real>::cos(w),
                leak * <f64 as Real>::sin(w),
            );
            -leak * <f64 as Real>::sin(w) / (re * re + im * im)
        };
        let [i1, i2] = [inertia(w), inertia(2.0 * w)];
        let [s1, s2] = [<f64 as Real>::sin(w), <f64 as Real>::sin(2.0 * w)];
        let det = i1 * s2 - i2 * s1;
        let [t1, mut t2] = [-cot(PI * apex), -cot(TAU * apex)];
        let mut end = Self {
            inertance: 0.0,
            leak,
            compliance: 0.0,
            delay: 0.0,
        };
        for _ in 0..FITS {
            end.inertance = ((t1 * s2 - t2 * s1) / det).max(0.0);
            end.compliance = ((t2 * i1 - t1 * i2) / det).max(0.0);
            // The loop is a whole turn at the pitch.
            end.delay = (TAU + end.phase(w)) / w - pole_phase_delay(a, w);
            // And two at the octave: the phase the narrow end would need there, as a susceptance,
            // against the phase it has.
            let octave = 2.0 * w * (end.delay + pole_phase_delay(a, 2.0 * w)) - 2.0 * TAU;
            t2 += cot(-0.5 * end.phase(2.0 * w)) - cot(-0.5 * octave);
        }
        end
    }

    /// The admittance `Y` of the two elements at `u = e^-jw`, its real and imaginary parts.
    fn admittance(&self, w: f64) -> (f64, f64) {
        let (sin, cos) = (<f64 as Real>::sin(w), <f64 as Real>::cos(w));
        let (re, im) = (1.0 - self.leak * cos, self.leak * sin);
        let square = re * re + im * im;
        (
            0.5 * self.inertance * (1.0 - self.leak * self.leak) / square
                + self.compliance * (1.0 - cos),
            -self.inertance * self.leak * sin / square + self.compliance * sin,
        )
    }

    /// The phase of `(Y - 1) / (Y + 1)`, what the narrow end gives back of the wave that reaches it,
    /// the open end's inversion taken with it; from `-pi` to `pi`.
    fn phase(&self, w: f64) -> f64 {
        let (re, im) = self.admittance(w);
        let phase = <f64 as Real>::atan2(im, re - 1.0) - <f64 as Real>::atan2(im, re + 1.0);
        phase - TAU * <f64 as Real>::floor((phase + PI) / TAU)
    }
}

/// The bore as the tail bound reads it.
#[derive(Clone, Copy, Debug, PartialEq)]
struct ConeBound {
    whole: usize,
    weight: f64,
    /// The pole `a` of the open end's low-pass, from 0 to 1.
    pole: f64,
    /// The inertance's admittance `k` and leak `l`.
    inertance: f64,
    leak: f64,
    /// The compliance's admittance `c`.
    compliance: f64,
}

impl ConeBound {
    /// The share `d` of the line's stored pressure the compliance takes to decay by `1 / s` a
    /// frame.
    fn share(&self, s: f64) -> f64 {
        self.compliance * (s - 1.0) * (s + 1.0)
    }

    /// The natural log of the stored pressure `X` that the low-pass asks of the line for each
    /// `x^2` it takes, and of the factor the line's cells then grow by to their first.
    fn ln_line(&self, s: f64) -> (f64, f64) {
        let (a, d) = (self.pole, self.share(s));
        let asked = (1.0 + d) * BORE_GAIN * BORE_GAIN * (1.0 - a) / (1.0 - a * s * s);
        let cells = 2.0 * self.whole as f64 * <f64 as Real>::ln(s)
            + <f64 as Real>::ln((1.0 - self.weight) + self.weight * s * s);
        (<f64 as Real>::ln(asked), cells)
    }

    /// Whether every part of the bore decays by `1 / s` a frame.
    fn decays_by(&self, s: f64) -> bool {
        let d = self.share(s);
        if !(d < 1.0 && self.leak * s <= 1.0 && self.pole * s * s < 1.0) {
            return false;
        }
        let (asked, cells) = self.ln_line(s);
        asked + cells <= <f64 as Real>::ln(1.0 - d)
    }

    /// The circle the figure of a bore's state is taken at, near the largest the bore decays on.
    fn state_circle(&self) -> f64 {
        let nearest = (1.0 / self.leak).min(1.0 / <f64 as Real>::sqrt(self.pole));
        let reach = largest_circle(nearest, |s| self.decays_by(s));
        1.0 + 0.999 * (reach - 1.0)
    }

    /// The tail to `floor`, a ratio of the largest mouth pressure. The bound is this.
    ///
    /// **The state.** Write `h_j` for the wave that went into the line `j` frames ago, `y` for the
    /// low-pass's last output, `z = q + k p' / 2` for the inertance's state (`q` its flow, `p'`
    /// the last pressure at the narrow end) and `a` for the low-pass's pole. Take `s > 1`,
    /// `r = 1 / s`, and the norm
    ///
    /// ```text
    /// V = sum_j w_j h_j^2 + X a y^2 / ((1 - a) r^2) + z^2 / (2 k) + c p'^2 / (2 r^2)
    /// ```
    ///
    /// **The narrow end.** With `p-` the wave that arrives, `p+ = p - p-` the one that leaves, `f`
    /// the reed's flow and no mouth pressure, `p f <= 0`. The elements' equations give
    /// `p-^2 - p+^2 = p (q_new + c (p - p') - f)`, `p q_new = (z_new^2 - l^2 z^2) / (2 k)` and
    /// `c p (p - p') >= c (p^2 - p'^2) / 2`, so
    ///
    /// ```text
    /// p+^2 + z_new^2 / (2 k) + c p^2 / 2 <= p-^2 + l^2 z^2 / (2 k) + c p'^2 / 2
    /// ```
    ///
    /// and, with `d = c (r^-2 - 1)` and `p^2 <= 2 p+^2 + 2 p-^2`, for `l <= r`:
    /// `(1 - d) p+^2 + z_new^2 / (2 k) + c p^2 / (2 r^2) <= (1 + d) p-^2` plus `r^2` times the
    /// old `z` and `p'` terms of `V`.
    ///
    /// **The low-pass.** `p- = -g y_new` with `y_new = (1 - a) x + a y`, `x` the wave from the
    /// line. Since a square is convex, `y_new^2 (1 - a r^-2) / (1 - a) + a y_new^2 / ((1 - a)
    /// r^2) <= x^2 + a y^2 / (1 - a)`, for `a < r^2`. So `X = (1 + d) g^2 (1 - a) / (1 - a
    /// r^-2)` of `x^2` pays for `(1 + d) p-^2` and the low-pass's new term.
    ///
    /// **The line.** `x` is `(1 - f) h_N + f h_(N+1)`, `f` the interpolator's weight, so `x^2 <=
    /// (1 - f) h_N^2 + f h_(N+1)^2`. Each cell must weigh `r^-2` times the next, and pay its
    /// part of `X x^2`: `w_(N+1) = X f r^-2`, `w_N = X ((1 - f) r^-2 + f r^-4)` and `w_j = w_N
    /// r^(-2 (N - j))` below. The new first cell is paid by the narrow end if `w_1 <= 1 - d`,
    /// which is `X r^(-2 N) ((1 - f) + f r^-2) <= 1 - d`.
    ///
    /// Then `V_new <= r^2 V` with no mouth pressure, for every passive reed. With `|pm| <= P` the
    /// reed puts `p = (1 - t) open + t pm`, `t` from 0 to 1, and the state is linear in `p`: the
    /// new state is that of the passive reed `open (1 - t)` plus `t pm` times the state that
    /// `p = 1` alone makes, whose norm `e` has `e^2 <= 1 - d + k / 2 + c r^-2 / 2`. So
    /// `sqrt(V) <= P e / (1 - r)` while the reed is blown.
    ///
    /// **The output** is `x - y_new = a (x - y)`, and `V` holds `X x^2` and `X a y^2 / ((1 - a)
    /// r^2)` apart, so the output is at most `sqrt(a V / X)`. After `n` frames of no pressure it
    /// is at most `sqrt(a / X) r^n P e / (1 - r)`, and the tail is the `n` where that is at the
    /// floor of `P`; the shortest over the `s` for which the bore decays is searched as
    /// `loop_bound`'s is.
    fn tail(&self, floor: Db) -> Tail {
        let level = floor.to_amplitude().get();
        let nearest = (1.0 / self.leak).min(1.0 / <f64 as Real>::sqrt(self.pole));
        let reach = largest_circle(nearest, |s| self.decays_by(s));
        let ln_floor = <f64 as Real>::ln(level);
        shortest_tail(reach, |s| {
            if !(s > 1.0 && self.decays_by(s)) {
                return f64::INFINITY;
            }
            let ln_x = self.ln_line(s).0;
            let unit = 1.0 - self.share(s) + 0.5 * self.inertance + 0.5 * self.compliance * s * s;
            let ln_norm = 0.5 * (<f64 as Real>::ln(self.pole) - ln_x + <f64 as Real>::ln(unit))
                + <f64 as Real>::ln(s / (s - 1.0));
            (ln_norm - ln_floor) / <f64 as Real>::ln(s)
        })
    }
}

/// A conical bore over the float `F`: a truncated cone, open at its wide end, with a reed at its
/// narrow end. It is the bore of an oboe, a bassoon or a saxophone, where the clarinet's is a
/// cylinder: it has all the harmonics of its pitch, and its second register is the octave.
///
/// # The model
///
/// In the spherical waves of a cone the pressure times the distance from the apex travels as a wave
/// in a cylinder does, so the bore is one delay line. What the truncation leaves over at the narrow
/// end is a lumped element in parallel with the reed: the inertance of the missing apex's air (A. H.
/// Benade, "Equivalent circuits for conical waveguides", 1988). In frames, with `t` the time sound
/// takes from the apex to the narrow end, its admittance is `1 / (s t)` against the cylinder's 1.
/// In parallel with it is the compliance of the reed and its staple, which in a conical instrument
/// makes up the volume of the missing apex and brings the resonances near the harmonics of the whole
/// cone (Nederveen, "Acoustical aspects of woodwind instruments", 1969): `s t / 3` for the same
/// volume. The open end reflects through a low-pass `-g (1 - r) / (1 - r u)`, `u` one frame of
/// delay and `g` 0.98 what the walls keep.
///
/// Scavone ("An acoustic analysis of single-reed woodwind instruments", 1997) and Välimäki and
/// Karjalainen ("Digital waveguide modeling of wind instrument bores constructed of truncated
/// cones", 1994) model the apex as a reflection filter at the narrow end, `(s t - 1) / (s t + 1)`,
/// and warn that conical sections can give filters that grow without bound, where a junction's
/// inertance is negative. One truncated cone that widens has a positive inertance and no junction,
/// and this model is that filter in the form of its element, which is passive and so stable with any
/// passive reed (see [`tail`](Self::tail)). The inertance is discretized by the trapezoidal rule
/// with a leak whose corner is a two-hundredth of the fundamental, so no steady flow is kept, and
/// the compliance by the backward Euler rule, so neither has a pole on the unit circle. Cook's
/// approximation, a reed partway along a cylinder, is not needed.
///
/// # Tuning
///
/// A truncated cone alone does not have harmonic resonances, and the elements discretized are not
/// quite those of the air. So the values of the two elements are not taken from the lengths but
/// fitted at each [`retarget`](Self::retarget), with the delay, so that the first resonance is at
/// [`frequency`](ConeControls::frequency) and the second at its octave: the susceptance of the two
/// at those is `-cot(k x0)`, that of the complete cone, `x0` the missing apex's length and `k` the
/// wavenumber. Up to `fs / 60` both are within 3.5 cents. The third and fourth resonances are
/// within a semitone of their harmonics.
///
/// # What the open end takes
///
/// The pole `r` is set from the pitch so that the low-pass takes the [`RadiationLoss`] `d` of the
/// fundamental each trip, `|H| = 1 - d` there. A small `d` of a low pitch is near four times as large
/// at the octave, as radiation from an open end rises with the square of the frequency. Setting it from the
/// pitch and not from the size of the bore is this crate's voicing: a truncated cone's narrow end
/// couples a reed weakly to its lowest resonance, and with a loss that does not rise from that
/// resonance up, a reed takes a higher one.
///
/// # The reed
///
/// The bore meets its reed through [`tick`](Self::tick): the pressure the narrow end would have with
/// no flow from the reed, and the impedance a flow meets there. A reed is any function from those
/// to the pressure at the narrow end.
///
/// ```
/// use tutti_dsp_waveguide::{ConicalBore, HighestPitch, LowestPitch};
/// use tutti_units::{Hz, SampleRate};
///
/// let highest = HighestPitch::new(Hz::new(1_000.0)).unwrap();
/// let mut bore = ConicalBore::<f64>::new(LowestPitch::DEFAULT, highest, SampleRate::HZ_48000);
/// // A shut reed, struck once: the flow of the first frame is 1.
/// let mut first = true;
/// let ring: Vec<f64> = (0..4_800)
///     .map(|_| bore.tick(|open, z| if core::mem::take(&mut first) { open + z } else { open }))
///     .collect();
/// assert!(ring.iter().any(|&y| y != 0.0));
/// ```
#[derive(Clone, Debug)]
pub struct ConicalBore<F: Real> {
    rate: SampleRate,
    lowest: LowestPitch,
    highest: Hz,
    line: DelayLine<F>,
    interpolator: Interpolator<F>,
    reflect: FirstOrder<F>,
    reflect_state: FirstOrderState<F>,
    tap: ReadPosition,
    /// The inertance's admittance and leak, and the compliance's admittance.
    k: F,
    leak: F,
    c: F,
    /// The impedance a flow of the reed meets in one frame, `1 / (1 + k + c)`.
    impedance: F,
    /// The inertance's flow and the pressure at the narrow end, of the last frame.
    flow: F,
    pressure: F,
    bound: ConeBound,
    /// The floor and the answer of the last [`tail`](Self::tail), for the bore as it is.
    tail: Cell<Option<(Db, Tail)>>,
    since: Since,
    /// The circle of the figure from the state.
    circle: Cell<Option<f64>>,
}

impl<F: Real> ConicalBore<F> {
    /// Creates a silent bore at [`ConeControls::DEFAULT`] whose pitch goes from `lowest` to
    /// `highest` at `rate`. Allocates the line of the lowest pitch, so call it when setting up and
    /// not from a real-time audio callback.
    #[must_use]
    pub fn new(lowest: LowestPitch, highest: HighestPitch, rate: SampleRate) -> Self {
        let longest = lowest.longest_period(rate).get();
        // `longest` is at most `MAX_CAPACITY`, so the cast cannot wrap; a period is at least 8. The
        // loop is under a period and the leak's lead long.
        let capacity = <f64 as Real>::ceil(longest.max(8.0) * 1.1) as usize + 2;
        let mut bore = Self {
            rate,
            lowest,
            highest: Hz::new(highest.get().get().min(rate.get() / 8.0)),
            line: DelayLine::new(Samples::new(capacity)),
            interpolator: Interpolator::SILENT,
            reflect: FirstOrder::IDENTITY,
            reflect_state: FirstOrderState::default(),
            tap: ReadPosition::from_samples(Samples::new(1)),
            k: F::ZERO,
            leak: F::ZERO,
            c: F::ZERO,
            impedance: F::ONE,
            flow: F::ZERO,
            pressure: F::ZERO,
            bound: ConeBound {
                whole: 1,
                weight: 0.0,
                pole: 0.0,
                inertance: 0.0,
                leak: 0.0,
                compliance: 0.0,
            },
            tail: Cell::new(None),
            since: Since::default(),
            circle: Cell::new(None),
        };
        bore.retarget(&ConeControls::DEFAULT);
        bore
    }

    /// The loop's period in frames at `frequency`, clamped to the bore's range.
    fn period(&self, frequency: Hz) -> f64 {
        let longest = self.lowest.longest_period(self.rate).get().max(8.0);
        let shortest = (self.rate.get() / self.highest.get()).clamp(8.0, longest);
        let f = frequency.get();
        if f.is_finite() && f > 0.0 {
            (self.rate.get() / f).clamp(shortest, longest)
        } else {
            longest
        }
    }

    /// Takes `controls` at once; the bore's contents are kept, so a change that moves the pitch by
    /// more than a fraction of a semitone at once is not click-free.
    pub fn retarget(&mut self, controls: &ConeControls) {
        let period = self.period(controls.frequency);
        let w = TAU / period;
        // The pole that takes the loss at the pitch: `|H(e^jw)| = 1 - d` for `H = (1 - r) / (1 - r u)`.
        let kept = (1.0 - controls.loss.get()) * (1.0 - controls.loss.get());
        let ratio = (1.0 - kept * <f64 as Real>::cos(w)) / (1.0 - kept);
        let a = -(ratio - <f64 as Real>::sqrt((ratio - 1.0) * (ratio + 1.0)));
        let end = NarrowEnd::fit(w, controls.apex.get(), a);
        let (k, leak, c) = (end.inertance, end.leak, end.compliance);
        // At least a quarter of the period is left of the delay, and a period is at least 8 frames.
        let delay = end.delay.max(2.0);
        let whole = <f64 as Real>::floor(delay);
        let weight = linear_weight(delay - whole, w);
        let whole = whole as usize;
        self.tap = ReadPosition::from_samples(Samples::new(whole));
        self.interpolator.weight = F::from_design(weight);
        self.reflect = FirstOrder {
            b0: F::from_design(1.0 + a),
            b1: F::ZERO,
            a1: F::from_design(a),
        };
        self.k = F::from_design(k);
        self.leak = F::from_design(leak);
        self.c = F::from_design(c);
        self.impedance = F::from_design(1.0 / (1.0 + 0.5 * k + c));
        let bound = ConeBound {
            whole,
            weight,
            pole: -a,
            inertance: k,
            leak,
            compliance: c,
        };
        let at_rest = self.is_at_rest();
        self.since.design(at_rest, bound != self.bound);
        self.bound = bound;
        self.tail.set(None);
        self.circle.set(None);
    }

    /// Returns how long the bore rings once the mouth pressure of its reed is 0, until nothing it
    /// can still output is above `floor` of the largest mouth pressure, for the controls last taken
    /// and a reed that is passive about the mouth pressure (its flow into the bore is never against
    /// the pressure drop `pm - p`). The result may be longer than the true ring-out but never
    /// shorter. A tail asked again of the same bore and floor is kept, not worked out.
    ///
    /// The frames count from the first of no pressure. The bound holds for every passive reed,
    /// which may hold back the inertance's flow and release it later, so it takes the walls' loss
    /// as the bore's one sure loss: it is far longer than the ring a reed leaves, since the open
    /// end and the reed take much more. [`is_at_rest`](Self::is_at_rest) tells when the bore has
    /// in fact rung out.
    ///
    /// A state made before the loop last changed, under a lower loss or another reflection, can ring
    /// past that figure. After such a change, and until the bore is silent at a later one or is
    /// [reset](Self::reset), the figure is the longer of the loop's and of
    /// [`tail_now`](Self::tail_now)'s, both at half the floor. That figure reads every stored
    /// frame at the first ask after a change, 0.1 to 2 µs, which for a loop changed every block is
    /// as much as a short block costs; it is then kept, and does not shorten as the state rings out.
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        self.since.tail(
            floor,
            |floor| self.design_tail(floor),
            |level| self.tail_now(level),
        )
    }

    /// The loop as the tail bound reads it.
    pub(crate) fn bound(&self) -> impl PartialEq + Copy + use<F> {
        self.bound
    }

    /// The figure of the loop in force to `floor`, kept for the next ask.
    pub(crate) fn design_tail(&self, floor: Db) -> Tail {
        if let Some((at, tail)) = self.tail.get()
            && at == floor
        {
            return tail;
        }
        let tail = self.bound.tail(floor);
        self.tail.set(Some((floor, tail)));
        tail
    }

    /// Returns how long the sound the bore holds now rings with no mouth pressure and a passive
    /// reed, until nothing it can still output is above `level`, an absolute linear amplitude of the output (1.0 is
    /// the output value 1, whatever was put in). [`tail`](Self::tail) is the longest ring after any blow of a mouth pressure of 1; this is
    /// the one of the bore as it is, [`Tail::None`] once it can no longer reach `level`. Never
    /// shorter than the true ring-out, for any passive reed from now.
    ///
    /// The figure is `sqrt(a V / X)` of [`tail`](Self::tail)'s proof with `V` read from the state:
    /// the output is at most that now, and `V` falls by `r^2` a frame. It reads every stored frame
    /// once, a period, so ask it once a block. It takes no account of whether the reed is still
    /// blown: that is the caller's, as [`DoubleReed`](crate::DoubleReed) does.
    ///
    /// `level` is not the `floor` of [`tail`](Self::tail), which is in decibels under the peak of
    /// the input: their types keep the two apart.
    #[must_use]
    pub fn tail_now(&self, level: Amplitude) -> Tail {
        self.stored().tail(level)
    }

    /// What the bore holds, for [`tail_now`](Self::tail_now): the norm `V` of the proof, with the
    /// line's `h_(N+1)` the interpolator's last input and `y` the low-pass's state over its pole.
    pub(crate) fn stored(&self) -> Stored {
        let bound = &self.bound;
        let s = self.circle.get().unwrap_or_else(|| {
            let s = bound.state_circle();
            self.circle.set(Some(s));
            s
        });
        // Under the unit circle no weight is right; at it they still tell silence.
        let s = s.max(1.0);
        let square = s * s;
        let x = <f64 as Real>::exp(bound.ln_line(s).0);
        let (a, f) = (bound.pole, bound.weight);
        let last: f64 = self.interpolator.past(0).into();
        let mut v = x * f * square * last * last;
        let mut weight = x * ((1.0 - f) * square + f * square * square);
        for age in (0..bound.whole).rev() {
            let h: f64 = self.line.read_whole(Samples::new(age)).into();
            v += weight * h * h;
            weight *= square;
        }
        let state: f64 = self.reflect_state.get().into();
        if state != 0.0 {
            v += x * square * state * state / (a * (1.0 - a));
        }
        let (flow, pressure): (f64, f64) = (self.flow.into(), self.pressure.into());
        let z = flow + 0.5 * bound.inertance * pressure;
        if z != 0.0 {
            v += z * z / (2.0 * bound.inertance);
        }
        v += 0.5 * bound.compliance * square * pressure * pressure;
        let most = <f64 as Real>::sqrt(a * v / x);
        Stored {
            most,
            circle: s,
            ever: most,
        }
    }

    /// Whether every state the next frame reads is exactly 0: the line, the interpolator, the open
    /// end's filter and the apex. A shut reed then gives exactly 0 out for ever.
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        self.line.is_at_rest()
            && self.interpolator.is_at_rest()
            && self.reflect_state == FirstOrderState::default()
            && self.flow == F::ZERO
            && self.pressure == F::ZERO
    }

    /// Silences the bore. The controls are kept.
    pub fn reset(&mut self) {
        self.since.forget();
        self.line.reset();
        self.interpolator.reset();
        self.reflect_state = FirstOrderState::default();
        self.flow = F::ZERO;
        self.pressure = F::ZERO;
    }

    /// Returns whether the bore holds only finite values; asked at the end of a block, a `false` is
    /// answered by [`reset`](Self::reset).
    #[must_use]
    pub fn is_finite(&self) -> bool {
        // A pressure or a flow that is not finite puts such a wave into the line the same frame.
        self.line.is_finite()
    }

    /// Processes one frame: `reed` takes the pressure `open` the narrow end would have with no flow
    /// from the reed and the impedance `z`, in units of the cylinder's, that such a flow meets, and
    /// returns the pressure at the narrow end, `open + z f` for a flow `f` into the bore. The return
    /// value is the pressure radiated from the open end.
    #[inline]
    pub fn tick(&mut self, reed: impl FnOnce(F, F) -> F) -> F {
        // The bore does not see the mouth: the figure is that of a mouth pressure of 1.
        self.since.input(1.0);
        // The reed may be blowing, so no figure from the state is kept past a frame.
        self.since.excite();
        let arriving = self
            .interpolator
            .tick(self.line.loop_tap(self.tap, InterpolationMode::Nearest));
        let reflected = self.reflect.tick(&mut self.reflect_state, arriving);
        let back = -F::from_design(BORE_GAIN) * reflected;
        // The last frame's part of the inertance's flow, less the leak.
        let kept = self.leak * (self.flow + F::lit(0.5) * self.k * self.pressure);
        let open = (back + back - kept + self.c * self.pressure) * self.impedance;
        let pressure = reed(open, self.impedance);
        // Under the level a ring has ended.
        let still = |x: F| {
            if x.abs() < negligible::<F>() {
                F::ZERO
            } else {
                x
            }
        };
        self.flow = still(kept + F::lit(0.5) * self.k * pressure);
        self.pressure = still(pressure);
        self.line.push(pressure - back);
        arriving - reflected
    }
}

#[cfg(test)]
mod tests;
