use core::cell::Cell;
use core::f64::consts::{PI, TAU};

use tutti_dsp_delay_line::{DelayLine, InterpolationMode};
use tutti_dsp_noise::{Noise, NoiseColour};
use tutti_dsp_section::{FirstOrder, FirstOrderState};
use tutti_units::{
    Amplitude, Db, Hz, Normalized, ReadPosition, Real, SampleRate, SampleSpan, Samples, Tail, Unit,
};

use crate::clarinet::pole_phase_delay;
use crate::stored::{self, Chain, Read, Section, Stage, Stored};
use crate::tuning::{Interpolator, LowestPitch, linear_weight, period};

/// The delay of the air jet, at a mouth pressure of 1, as a fraction of the period of the pitch:
/// from 0.05 to 1.
///
/// The jet takes time to cross the mouth hole, and that time against the period chooses the
/// register. A quarter of a period is the jet of a note in tune (J. Woodhouse, *Euphonics* 11.8.1,
/// equation 21). A player's lips set this distance; the breath shortens the delay further.
///
/// ```
/// use tutti_dsp_waveguide::JetRatio;
///
/// assert_eq!(JetRatio::new(0.25).map(JetRatio::get), Some(0.25));
/// assert_eq!(JetRatio::new(0.0), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = 0.05, max = 1.0, neutral = 0.25))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct JetRatio(f64);

/// A jet ratio is a param in its own number: a write outside the range, or a NaN, is refused.
#[cfg(feature = "param")]
impl tutti_param::ParamValue for JetRatio {
    type Encoding = tutti_param::ByUnit;
}

/// How far the edge of the mouth hole stands from the middle of the jet, in half-widths of the jet:
/// `y0 / b` of *Euphonics* 11.8.1, from 0.05 to 1.
///
/// It sets the even harmonics: with the edge in the middle of the jet there are none, and they grow
/// with the offset (N. H. Fletcher and L. M. Douglas, "Harmonic generation in organ pipes,
/// recorders, and flutes", JASA 68, 1980). A player changes it by the direction of the lips. 0 is
/// refused: a jet split evenly starts no note.
///
/// ```
/// use tutti_dsp_waveguide::JetOffset;
///
/// assert_eq!(JetOffset::new(0.25).map(JetOffset::get), Some(0.25));
/// assert_eq!(JetOffset::new(0.0), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = 0.05, max = 1.0, neutral = 0.25))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct JetOffset(f64);

/// A jet offset is a param in its own number: a write outside the range, or a NaN, is refused.
#[cfg(feature = "param")]
impl tutti_param::ParamValue for JetOffset {
    type Encoding = tutti_param::ByUnit;
}

/// The controls of a [`Flute`], taken once per block: the pitch, the jet and the noise of the
/// breath.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FluteControls {
    /// The pitch: the fundamental the bore resonates at. A pitch outside the bore's lowest and
    /// `fs / 8` moves to the nearest limit, and one that is not finite and above zero is taken as
    /// the lowest.
    pub frequency: Hz,
    /// The jet's delay at a mouth pressure of 1, a fraction of the period.
    pub jet: JetRatio,
    /// Where the edge stands in the jet.
    pub offset: JetOffset,
    /// The turbulence of the breath: seeded white noise added to the jet's source, as a fraction
    /// of the source's scale times the jet's speed.
    pub noise: Normalized,
}

impl FluteControls {
    /// A flute at 440 Hz with the jet at a quarter of a period, the edge a quarter of the jet's
    /// half-width off its middle and no noise.
    pub const DEFAULT: Self = Self {
        frequency: Hz::new(440.0),
        jet: JetRatio::NEUTRAL,
        offset: JetOffset::NEUTRAL,
        noise: Normalized::new(0.0).unwrap(),
    };
}

impl Default for FluteControls {
    fn default() -> Self {
        Self::DEFAULT
    }
}

// The geometry, from *Euphonics* 11.8.1 and 11.8.2 (after R. Auvray, A. Ernoult, B. Fabre and
// P.-Y. Lagree, JASA 136, 2014, for the jet).

/// The radius of the bore, m (11.8.2).
const BORE_RADIUS: f64 = 10e-3;
/// The radius of the embouchure hole, m (11.8.2).
const HOLE_RADIUS: f64 = 5e-3;
/// The effective length of the air in the embouchure hole with its end corrections, m (11.8.2).
const HOLE_LENGTH: f64 = 12e-3;
/// The width of the mouth, from the lips to the edge, m (11.8.1).
const MOUTH: f64 = 9e-3;
/// The height of the slot the jet leaves, m (11.8.1).
const SLOT: f64 = 1e-3;
/// The jet's velocity ratio at the vena contracta of the edge (11.8.1, equation 9).
const CONTRACTION: f64 = 0.6;
/// The density of air, kg/m^3, and the speed of sound in it, m/s.
const DENSITY: f64 = 1.2;
const SOUND: f64 = 343.0;

/// The mouth pressure that is 1 to [`Flute::tick`], Pa.
const REFERENCE_PRESSURE: f64 = 330.0;
/// The pitch the embouchure's figures are taken at, C4, Hz.
const EMBOUCHURE_PITCH: f64 = 261.625_565;
/// The corner of the bore's loss low-pass, in periods of the pitch: this crate's choice.
const CORNER: f64 = 4.75;
/// The gain a trip round the bore keeps at DC: what the two open ends and the walls leave.
const BORE_GAIN: f64 = 0.95;
/// The output's scale: an arbitrary level.
const OUTPUT: f64 = 0.1;
/// The seed of the breath's noise.
const SEED: u64 = 1;

/// The mouth and the jet with pressures in units of the one that deflects the jet by its
/// half-width, at a period of the pitch.
#[derive(Clone, Copy, Debug)]
struct Embouchure {
    /// The reactance of the air in the hole over the bore's wave impedance, at the pitch.
    reactance: f64,
    /// The source a unit of the jet's flow gives, at one radian of the pitch.
    source: f64,
    /// The loss at the edge, `K` of `K w |w|`.
    loss: f64,
}

impl Embouchure {
    fn new() -> Self {
        let bore = PI * BORE_RADIUS * BORE_RADIUS;
        let hole = PI * HOLE_RADIUS * HOLE_RADIUS;
        let impedance = DENSITY * SOUND / bore;
        let pitch = TAU * EMBOUCHURE_PITCH;
        let speed = <f64 as Real>::sqrt(2.0 * REFERENCE_PRESSURE / DENSITY);
        // `b = 2 h / 5` and `delta_d = (4 / pi) sqrt(2 h w)`, equations 7 and 8.
        let half_width = 0.4 * SLOT;
        let dipole = 4.0 / PI * <f64 as Real>::sqrt(2.0 * SLOT * MOUTH);
        // The jet's deflection at the edge over its half-width, for a wave of 1 Pa of the flow
        // through the hole: the growth `e^(0.3 w / h)` of equations 1 and 2 and `h / U` of 4.
        let deflection =
            <f64 as Real>::exp(0.3 * MOUTH / SLOT) * SLOT / (speed * half_width * impedance * hole);
        Self {
            reactance: pitch * HOLE_LENGTH * bore / (hole * SOUND),
            source: deflection * DENSITY * dipole * speed * half_width / MOUTH * pitch,
            loss: DENSITY
                / (2.0 * CONTRACTION * CONTRACTION * hole * hole)
                / (impedance * impedance)
                / deflection,
        }
    }
}

/// A flute over the float `F`: an open bore driven by an air jet, the jet-drive model of
/// *Euphonics* 11.8.1 as a waveguide.
///
/// The bore is one delay loop of about a period: whole frames of delay, a linear interpolator for
/// the fraction, a one-pole low-pass and a gain of 0.95, inverting at its far end. At the near end
/// is the embouchure hole, whose air is a mass in series. The flow `w` through the hole bends the
/// jet where it leaves the lips; the bend grows as it crosses the mouth, taking `tau`, and at the
/// edge the jet splits into the bore or out of it. The changing flow into the bore is a jump of
/// pressure across the hole, and the air pushed past the edge loses some as vortices:
///
/// ```text
/// f(n) = sqrt(p) tanh(w(n - tau) / sqrt(p) - y0 / b)
/// s(n) = k (f(n) - f(n - 1))
/// s = m (dw/dt) + (w + 2 r) + K w |w|
/// ```
///
/// with `p` the mouth pressure, `r` the wave coming back up the bore, `m` the hole's mass, `y0 / b`
/// the [`JetOffset`] and pressures in units of the one that bends the jet by its half-width. The
/// jet's speed goes with `sqrt(p)`, so `tau = jet T / sqrt(p)` for a period `T` and the
/// [`JetRatio`]: **blowing harder sharpens the note and then overblows it**. The output is the rate
/// of change of `w`, what a small hole radiates.
///
/// # Figures and choices
///
/// The geometry and the laws are published: the jet's, the source and the loss after Auvray,
/// Ernoult, Fabre and Lagree (2014) as *Euphonics* 11.8.1 gives them, the offset's 0.25 of that
/// section's example, and the bore, the hole and its effective length of 12 mm after 11.8.2. These
/// are choices of this crate:
///
/// - **A pressure of 1 is 330 Pa**, at which the jet's delay is the [`JetRatio`].
/// - **The embouchure's figures are C4's at every note**: the hole's mass keeps the same
///   proportion to the note's period, and the delay, the low-pass and the source scale with it, so
///   every note behaves as the C4 flute does in its own time. A real flute corrects the hole's mass
///   with its cork and finger holes, which are not modelled; with a mass that stays the same in
///   metres the registers go out of tune and the second harmonic is lost above C5.
/// - **The bore's low-pass has its corner 4.75 times the pitch.** It stands for what keeps a flute
///   from sounding at kilohertz: a jet-drive model without it plays its bore's high modes, as
///   11.8 reports of its own C4, and 11.8 takes four modes to stop it. A tube's published wall and
///   radiation losses (they give a gain a trip of 0.94 at 262 Hz and 0.7 at 3 kHz) leave C4 on its
///   fourth to sixth mode. With a corner at 3.5 or 6 times the pitch the same notes sound, the
///   second harmonic moves by under 1 dB and the third by 2.
///
/// # Limits
///
/// - **It speaks from a pressure of about 0.55.** Under that it sounds a higher mode in place of
///   its note: the third, at C4 and at a pressure of 0.5.
/// - **A hard attack starts on the octave**: blown at once at 2 or more, C4 and C5 do, C6 does
///   from 2.5, and C7 has no clean octave from there. Raise the pressure over some time to blow
///   harder and keep the note.
///
/// # Pitch and register
///
/// At a pressure of 1 and a ratio of 0.25 every note from C4 to C7 sounds its own pitch, within 2
/// cents; at 0.55 it is 14 to 16 cents flat. After a slow crescendo C4 keeps its note to a pressure
/// of 4, 28 cents sharp, and goes to the octave past 5.
///
/// The tone grows richer with the breath up to the jump: at C4 the second harmonic goes from 19 dB
/// under the first at 0.6 to 9 under at 4.5, the third from 10 under to 5 to 6 under, levelling off
/// past 3 as the jet's delay leaves the quarter period. **A flute brightens far more than that**: in
/// Wolfe's recordings the two go from 21 and 25 under, pianissimo, to 1 and 7 over, forte. After
/// the jump the octave is plainer.
///
/// While it is blown the flute has no tail: what it gives depends on the pressure to come. Once the
/// pressure is 0 the jet and its losses are gone and the bore is linear, and
/// [`tail`](Self::tail) says how long it rings.
///
/// A NaN or an infinity in the pressure enters the bore and is carried round it until
/// [`process`](Self::process) resets it after the block that wrote it; a caller of
/// [`tick`](Self::tick) asks [`is_finite`](Self::is_finite) at the end of its block. A finite
/// pressure under 0 is taken as 0. Only [`new`](Self::new) allocates.
///
/// # Cost
///
/// A frame of [`tick`](Self::tick) takes about 34 ns over `f64` and 30 ns over `f32`, at 48 kHz
/// on one core of an AMD Ryzen 9 9950X.
///
/// # Examples
///
/// A flute at 440 Hz blown at a steady pressure:
///
/// ```
/// use tutti_dsp_waveguide::{Flute, FluteControls, LowestPitch};
/// use tutti_units::SampleRate;
///
/// let mut flute = Flute::<f32>::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
/// flute.retarget(&FluteControls::DEFAULT);
/// let mut block = vec![1.0f32; 4_800];
/// flute.process(&mut block);
/// assert!(block.iter().all(|y| y.is_finite()) && block[4_000..].iter().any(|&y| y != 0.0));
/// ```
#[derive(Clone, Debug)]
pub struct Flute<F: Real> {
    rate: SampleRate,
    lowest: LowestPitch,
    /// The bore, holding the wave sent into it, and the flow through the hole, which the jet
    /// carries to the edge.
    bore: DelayLine<F>,
    jet: DelayLine<F>,
    interpolator: Interpolator<F>,
    lowpass: FirstOrder<F>,
    lowpass_state: FirstOrderState<F>,
    breath: Noise<F>,
    embouchure: Embouchure,
    /// The frames of the bore's line, and of the jet's delay at a pressure of 1.
    whole: usize,
    jet_frames: f64,
    longest_jet: f64,
    offset: F,
    noise: F,
    /// The scale of the source, the hole's `R = m / (Z dt)`, the edge's loss and the output's
    /// scale, for the period in force.
    source: F,
    resistance: F,
    loss: F,
    output: F,
    /// The mouth: its state `m / (R + 1)`, the flow of the last frame and the jet's flow into the
    /// bore of the last frame.
    mouth: F,
    flow: F,
    jet_flow: F,
    /// Whether the mouth pressure of the last frame was not 0.
    blowing: bool,
    /// The largest mouth pressure since the flute was last silent.
    peak: f64,
    /// The floor and the answer of the last [`tail`](Self::tail), for the state as it is.
    tail: Cell<Option<(Db, Tail)>>,
    /// The circle of the stored-energy figure.
    circle: Cell<Option<f64>>,
}

impl<F: Real> Flute<F> {
    /// Creates a silent flute at [`FluteControls::DEFAULT`] whose pitch goes down to `lowest` at
    /// `rate`. Allocates the bore and the jet, each a line of the loop of the lowest pitch, so call
    /// it when setting up and not from a real-time audio callback.
    #[must_use]
    pub fn new(lowest: LowestPitch, rate: SampleRate) -> Self {
        let longest = lowest.longest_period(rate).get();
        // `longest` is at most `MAX_CAPACITY`, so the cast cannot wrap; a period is at least 8.
        let capacity = <f64 as Real>::ceil(longest.max(8.0)) as usize + 2;
        let mut flute = Self {
            rate,
            lowest,
            bore: DelayLine::new(Samples::new(capacity)),
            jet: DelayLine::new(Samples::new(capacity)),
            interpolator: Interpolator::SILENT,
            lowpass: FirstOrder::IDENTITY,
            lowpass_state: FirstOrderState::default(),
            breath: Noise::new(NoiseColour::White, SEED),
            embouchure: Embouchure::new(),
            whole: 1,
            jet_frames: 1.0,
            longest_jet: 1.0,
            offset: F::ZERO,
            noise: F::ZERO,
            source: F::ZERO,
            resistance: F::ONE,
            loss: F::ZERO,
            output: F::ZERO,
            mouth: F::ZERO,
            flow: F::ZERO,
            jet_flow: F::ZERO,
            blowing: false,
            peak: 0.0,
            tail: Cell::new(None),
            circle: Cell::new(None),
        };
        flute.retarget(&FluteControls::DEFAULT);
        flute
    }

    /// Takes `controls` at once; the bore's and the jet's contents are kept, so a retune that moves
    /// the pitch by more than a fraction of a semitone is not click-free.
    pub fn retarget(&mut self, controls: &FluteControls) {
        let period = period(controls.frequency, self.lowest, self.rate, 2);
        let w = TAU / period;
        let pole = <f64 as Real>::exp(-CORNER * w);
        // The gain round the bore at the pitch, and the reactance of the hole's mass there: the
        // loop's phase is 0 where the bore's lag `2 pi - delta` has
        // `2 G sin(delta - atan X) = X (1 + G^2) cos(atan X)`.
        let through = <f64 as Real>::sqrt(1.0 - 2.0 * pole * <f64 as Real>::cos(w) + pole * pole);
        let g = BORE_GAIN * (1.0 - pole) / through;
        let x = self.embouchure.reactance;
        let turn = <f64 as Real>::atan(x);
        let delta = turn
            + <f64 as Real>::asin(
                (x * (1.0 + g * g) / (2.0 * g * <f64 as Real>::sqrt(1.0 + x * x))).min(1.0),
            );
        // Over 4 frames for any period of 8 or more.
        let rest = (TAU - delta) / w - pole_phase_delay(-pole, w);
        let whole = <f64 as Real>::floor(rest);
        self.interpolator.weight = F::from_design(linear_weight(rest - whole, w));
        self.whole = whole as usize;
        self.lowpass = FirstOrder {
            b0: F::from_design(1.0 - pole),
            b1: F::ZERO,
            a1: F::from_design(-pole),
        };
        self.jet_frames = controls.jet.get() * period;
        self.longest_jet = period;
        self.offset = F::from_design(controls.offset.get());
        self.noise = F::from_design(controls.noise.get());
        self.source = F::from_design(self.embouchure.source / w);
        // The trapezoidal mass, exact at the pitch.
        self.resistance = F::from_design(x / <f64 as Real>::tan(0.5 * w));
        self.loss = F::from_design(self.embouchure.loss);
        self.output = F::from_design(OUTPUT / (2.0 * <f64 as Real>::sin(0.5 * w)));
        if self.is_at_rest() {
            self.peak = 0.0;
        }
        self.tail.set(None);
        self.circle.set(None);
    }

    /// Returns [`Tail::Unknown`] while the flute is blown (the last frame's mouth pressure was not
    /// 0), and otherwise how long the sound it holds now rings, until nothing it can still output
    /// is above `floor` of the largest mouth pressure it took. Never shorter than the true
    /// ring-out.
    ///
    /// The figure reads every stored frame, 0.1 to 2 µs, so ask it once a block.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_waveguide::{Flute, LowestPitch};
    /// use tutti_units::{Db, SampleRate, Tail};
    ///
    /// let mut flute = Flute::<f32>::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
    /// flute.tick(0.8);
    /// assert_eq!(flute.tail(Db::new(-60.0)), Tail::Unknown);
    /// flute.tick(0.0);
    /// assert!(matches!(flute.tail(Db::new(-60.0)), Tail::Finite(_)));
    /// ```
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        if let Some((at, tail)) = self.tail.get()
            && at == floor
        {
            return tail;
        }
        let level = Amplitude::clamped(floor.to_amplitude().get() * self.peak);
        let tail = self.tail_now(level);
        if tail != Tail::Unknown {
            self.tail.set(Some((floor, tail)));
        }
        tail
    }

    /// Returns how long the sound the flute holds now rings while it is not blown, until nothing it
    /// can still output is above `level`, an absolute linear amplitude of the output (1.0 is
    /// the output value 1, whatever was put in). [`Tail::None`] once it can no longer reach
    /// `level`. Never shorter than the true ring-out. [`Tail::Unknown`] while blown.
    ///
    /// With no breath the loop is linear. The figure takes the frames in the bore, the
    /// interpolator, the low-pass and the mass in the hole, with the weighted energy of the
    /// `stored` module's proof; the jet's line is written and not read. It reads every stored frame
    /// once, a period, so ask it once a block.
    ///
    /// `level` is not the `floor` of [`tail`](Self::tail), which is in decibels under the largest
    /// pressure: their types keep the two apart.
    #[must_use]
    pub fn tail_now(&self, level: Amplitude) -> Tail {
        if self.blowing {
            return Tail::Unknown;
        }
        self.stored().tail(level)
    }

    /// What the loop holds, for [`tail_now`](Self::tail_now).
    pub(crate) fn stored(&self) -> Stored {
        let r: f64 = self.resistance.into();
        let mut chain = Chain::new();
        let bore = chain.push(Stage::Line {
            line: &self.bore,
            from: 0,
            len: self.whole,
        });
        let interpolator = self.interpolator.stages(&mut chain);
        let lowpass = chain.push(Stage::One(
            Section::of(&self.lowpass),
            self.lowpass_state.get().into(),
        ));
        chain.push(Stage::Gain(BORE_GAIN));
        // The hole with its mass gives the wave back through an all-pass.
        let c = (r - 1.0) / (r + 1.0);
        let mouth = chain.push(Stage::One(
            Section {
                a: c,
                b: (c - 1.0) * (c + 1.0),
                d: c,
            },
            self.mouth.into(),
        ));
        // The flow `w` through the hole is the mouth's state less `2 / (R + 1)` of the wave back.
        let back = 2.0 * BORE_GAIN / (r + 1.0);
        let through: f64 = self.lowpass.b0.into();
        let a: f64 = self.interpolator.weight.into();
        chain.read(
            0,
            Read::Word {
                stage: bore,
                age: self.whole - 1,
            },
            back * through * (1.0 - a),
        );
        chain.read(
            1,
            Read::State {
                stage: interpolator,
            },
            back * through,
        );
        chain.read(2, Read::State { stage: lowpass }, back);
        chain.read(3, Read::State { stage: mouth }, 1.0);
        let chains = [chain];
        let s = self.circle.get().unwrap_or_else(|| {
            let s = stored::circle(&chains, 0.0);
            self.circle.set(Some(s));
            s
        });
        let flow = stored::bound(&chains, s, 0.0, 1.0).most;
        // The output is the change of the flow: of two frames from now on, and of the last one
        // and the next on the first.
        let last: f64 = self.flow.into();
        let most = Into::<f64>::into(self.output) * ((1.0 + s) * flow).max(flow + last.abs());
        Stored {
            most,
            circle: s,
            ever: most,
        }
    }

    /// Whether every state the next frame reads is exactly 0: the bore, the jet, the filters and
    /// the hole. No pressure then gives exactly 0 out for ever at the controls the flute has, and
    /// [`advance`](Self::advance) is the same as running it, bit for bit (no noise is drawn while
    /// the pressure is 0). The lines store a word under
    /// [`negligible()`](tutti_dsp_section::negligible) as 0, so under flush-to-zero (the renderer's)
    /// a ring comes to rest.
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        self.bore.is_at_rest()
            && self.jet.is_at_rest()
            && self.interpolator.is_at_rest()
            && self.lowpass_state == FirstOrderState::default()
            && self.mouth == F::ZERO
            && self.flow == F::ZERO
            && self.jet_flow == F::ZERO
    }

    /// Moves the flute on by `frames` frames of no pressure without running them. Call it for a
    /// stretch that is skipped while the flute [is at rest](Self::is_at_rest): there is then
    /// nothing to move, and the work is none.
    pub fn advance(&mut self, frames: Samples) {
        if frames.get() > 0 {
            self.blowing = false;
            self.tail.set(None);
        }
    }

    /// Silences the bore, the jet and the hole. The controls are kept, and so is the breath's place
    /// in its noise ([`restart`](Self::restart) goes back to its start). Frames of no pressure draw
    /// no noise, so a flute reset while [at rest](Self::is_at_rest) gives, bit for bit, what it
    /// would have given without the reset.
    pub fn reset(&mut self) {
        self.blowing = false;
        self.peak = 0.0;
        self.tail.set(None);
        self.bore.reset();
        self.jet.reset();
        self.interpolator.reset();
        self.lowpass_state = FirstOrderState::default();
        self.mouth = F::ZERO;
        self.flow = F::ZERO;
        self.jet_flow = F::ZERO;
    }

    /// Starts the breath's noise again from its first sample. The bore and the jet keep their
    /// contents: [`reset`](Self::reset) silences them, and a flute that has had both gives what a
    /// new one at these controls gives.
    pub fn restart(&mut self) {
        self.breath.restart();
    }

    /// Returns whether the bore, the jet and the hole hold only finite values; asked at the end of
    /// a block, a `false` is answered by [`reset`](Self::reset).
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.bore.is_finite()
            && self.jet.is_finite()
            && self.mouth.is_finite()
            && self.flow.is_finite()
    }

    /// Processes one frame: `pressure` is the mouth pressure, in units of 330 Pa (1 is the blow
    /// the note is in tune at), and the return value is what the embouchure hole radiates.
    #[inline]
    pub fn tick(&mut self, pressure: F) -> F {
        // A finite pressure under 0 is no blow; a NaN or an infinity goes on into the bore.
        let pressure = if pressure < F::ZERO && pressure.is_finite() {
            F::ZERO
        } else {
            pressure
        };
        let magnitude = Into::<f64>::into(pressure).abs();
        if magnitude > self.peak {
            self.peak = magnitude;
        }
        self.blowing = pressure != F::ZERO;
        self.tail.set(None);
        let arriving = self.interpolator.tick(self.bore.loop_tap(
            ReadPosition::from_samples(Samples::new(self.whole)),
            InterpolationMode::Nearest,
        ));
        // The far end is open: the wave comes back inverted.
        let back =
            F::from_design(-BORE_GAIN) * self.lowpass.tick(&mut self.lowpass_state, arriving);
        let r = self.resistance;
        let two = F::ONE + F::ONE;
        let (source, loss) = if self.blowing {
            let speed = pressure.sqrt();
            // Half a frame for the difference below.
            let tau = (self.jet_frames / Into::<f64>::into(speed) - 0.5)
                .max(1.0)
                .min(self.longest_jet);
            let bent = self.jet.read(
                ReadPosition::from_span(SampleSpan::clamped(tau - 1.0)),
                InterpolationMode::Linear,
            );
            let jet_flow = speed * (bent / speed - self.offset).tanh();
            let change = jet_flow - self.jet_flow;
            self.jet_flow = jet_flow;
            let turbulence = self.noise * speed * self.breath.tick();
            (
                self.source * change + F::from_design(self.embouchure.source) * turbulence,
                self.loss,
            )
        } else {
            self.jet_flow = F::ZERO;
            (F::ZERO, F::ZERO)
        };
        // `(R + 1) w + K w |w| = c`.
        let c = source + (r + F::ONE) * self.mouth - two * back;
        let a = r + F::ONE;
        let four = two + two;
        let flow = two * c / (a + (a * a + four * loss * c.abs()).sqrt());
        self.mouth = two * r * flow / a - self.mouth;
        let out = self.output * (flow - self.flow);
        self.flow = flow;
        self.jet.push(flow);
        self.bore.push(flow + back);
        out
    }

    /// Runs the mouth pressures in `block` through the flute in place, and resets and restarts it
    /// if a NaN or an infinity reached the bore: the block that wrote it is passed on, and the next
    /// one starts from silence with the noise of a first breath.
    pub fn process(&mut self, block: &mut [F]) {
        for p in &mut *block {
            *p = self.tick(*p);
        }
        if !self.is_finite() {
            self.reset();
            self.restart();
        }
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod acoustic_tests;
