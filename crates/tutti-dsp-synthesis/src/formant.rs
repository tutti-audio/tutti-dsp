use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_interpolation::{Lerp, Modulation, Offset, lerp, lerp_step, step_distance};
use tutti_dsp_section::{Parallel, Svf, SvfCoefficients};

use crate::driven::{Body, Driven};
use tutti_units::{Db, Hz, Latency, Mix, Q, Real, SampleRate, Samples, Seconds, Tail};

/// The formants of a [`Formants`] set and the sections of a [`FormantFilter`]: five.
pub const FORMANTS: usize = 5;

/// The kind of voice a vowel table is for, the five of the Csound manual's formant values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum Voice {
    /// A bass voice.
    Bass,
    /// A tenor voice.
    Tenor,
    /// A countertenor voice.
    Countertenor,
    /// An alto voice.
    Alto,
    /// A soprano voice.
    Soprano,
}

/// The five vowels of the Csound manual's formant values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum Vowel {
    /// "a" as in father.
    A,
    /// "e" as in bed.
    E,
    /// "i" as in see.
    I,
    /// "o" as in saw.
    O,
    /// "u" as in boot.
    U,
}

/// One formant: a resonance of the vocal tract.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Formant {
    /// The centre frequency. One that is not above 0 Hz, is not finite or is at or above the Nyquist
    /// frequency is a formant that is not played.
    pub frequency: Hz,
    /// The width of the resonance, the distance between its two half-power points (-3 dB), so its
    /// `Q` is `frequency / bandwidth`. One that is not finite and above 0 Hz is a formant that is not
    /// played.
    pub bandwidth: Hz,
    /// The level of its peak relative to the others'. One above +200 dB plays at +200 dB.
    pub gain: Db,
}

impl Formant {
    /// A formant at `frequency` of width `bandwidth` and peak level `gain`.
    #[must_use]
    pub const fn new(frequency: Hz, bandwidth: Hz, gain: Db) -> Self {
        Self {
            frequency,
            bandwidth,
            gain,
        }
    }
}

/// The formants of one vowel: [`FORMANTS`] of them, lowest first.
///
/// [`csound`](Self::csound) is the table of the Csound manual, Appendix D, "Formant Values": for
/// each of five voices and five vowels the frequency, the amplitude in decibels (the first formant
/// at 0 dB) and the bandwidth of five formants. The page gives no source for the values. It was
/// fetched and every number copied from it by a program. [`between`](Self::between) is the vowel part of the way from one table to
/// another, which is how a vowel morphs.
///
/// # Examples
///
/// ```
/// use tutti_dsp_synthesis::{Formants, Voice, Vowel};
///
/// let a = Formants::csound(Voice::Tenor, Vowel::A);
/// // The tenor "a" has its first formant at 650 Hz and its second at 1080 Hz.
/// assert_eq!(a.as_slice()[0].frequency.get(), 650.0);
/// assert_eq!(a.as_slice()[1].frequency.get(), 1_080.0);
/// ```
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Formants([Formant; FORMANTS]);

/// The Csound table, `(frequency Hz, bandwidth Hz, amplitude dB)` of five formants, for the voices
/// in the order of [`Voice`] as listed there and the vowels `a e i o u`.
const CSOUND: [[(f64, f64, f64); FORMANTS]; 25] = [
    // bass a
    [
        (600.0, 60.0, 0.0),
        (1040.0, 70.0, -7.0),
        (2250.0, 110.0, -9.0),
        (2450.0, 120.0, -9.0),
        (2750.0, 130.0, -20.0),
    ],
    // bass e
    [
        (400.0, 40.0, 0.0),
        (1620.0, 80.0, -12.0),
        (2400.0, 100.0, -9.0),
        (2800.0, 120.0, -12.0),
        (3100.0, 120.0, -18.0),
    ],
    // bass i
    [
        (250.0, 60.0, 0.0),
        (1750.0, 90.0, -30.0),
        (2600.0, 100.0, -16.0),
        (3050.0, 120.0, -22.0),
        (3340.0, 120.0, -28.0),
    ],
    // bass o
    [
        (400.0, 40.0, 0.0),
        (750.0, 80.0, -11.0),
        (2400.0, 100.0, -21.0),
        (2600.0, 120.0, -20.0),
        (2900.0, 120.0, -40.0),
    ],
    // bass u
    [
        (350.0, 40.0, 0.0),
        (600.0, 80.0, -20.0),
        (2400.0, 100.0, -32.0),
        (2675.0, 120.0, -28.0),
        (2950.0, 120.0, -36.0),
    ],
    // tenor a
    [
        (650.0, 80.0, 0.0),
        (1080.0, 90.0, -6.0),
        (2650.0, 120.0, -7.0),
        (2900.0, 130.0, -8.0),
        (3250.0, 140.0, -22.0),
    ],
    // tenor e
    [
        (400.0, 70.0, 0.0),
        (1700.0, 80.0, -14.0),
        (2600.0, 100.0, -12.0),
        (3200.0, 120.0, -14.0),
        (3580.0, 120.0, -20.0),
    ],
    // tenor i
    [
        (290.0, 40.0, 0.0),
        (1870.0, 90.0, -15.0),
        (2800.0, 100.0, -18.0),
        (3250.0, 120.0, -20.0),
        (3540.0, 120.0, -30.0),
    ],
    // tenor o
    [
        (400.0, 70.0, 0.0),
        (800.0, 80.0, -10.0),
        (2600.0, 100.0, -12.0),
        (2800.0, 130.0, -12.0),
        (3000.0, 135.0, -26.0),
    ],
    // tenor u
    [
        (350.0, 40.0, 0.0),
        (600.0, 60.0, -20.0),
        (2700.0, 100.0, -17.0),
        (2900.0, 120.0, -14.0),
        (3300.0, 120.0, -26.0),
    ],
    // countertenor a
    [
        (660.0, 80.0, 0.0),
        (1120.0, 90.0, -6.0),
        (2750.0, 120.0, -23.0),
        (3000.0, 130.0, -24.0),
        (3350.0, 140.0, -38.0),
    ],
    // countertenor e
    [
        (440.0, 70.0, 0.0),
        (1800.0, 80.0, -14.0),
        (2700.0, 100.0, -18.0),
        (3000.0, 120.0, -20.0),
        (3300.0, 120.0, -20.0),
    ],
    // countertenor i
    [
        (270.0, 40.0, 0.0),
        (1850.0, 90.0, -24.0),
        (2900.0, 100.0, -24.0),
        (3350.0, 120.0, -36.0),
        (3590.0, 120.0, -36.0),
    ],
    // countertenor o
    [
        (430.0, 40.0, 0.0),
        (820.0, 80.0, -10.0),
        (2700.0, 100.0, -26.0),
        (3000.0, 120.0, -22.0),
        (3300.0, 120.0, -34.0),
    ],
    // countertenor u
    [
        (370.0, 40.0, 0.0),
        (630.0, 60.0, -20.0),
        (2750.0, 100.0, -23.0),
        (3000.0, 120.0, -30.0),
        (3400.0, 120.0, -34.0),
    ],
    // alto a
    [
        (800.0, 80.0, 0.0),
        (1150.0, 90.0, -4.0),
        (2800.0, 120.0, -20.0),
        (3500.0, 130.0, -36.0),
        (4950.0, 140.0, -60.0),
    ],
    // alto e
    [
        (400.0, 60.0, 0.0),
        (1600.0, 80.0, -24.0),
        (2700.0, 120.0, -30.0),
        (3300.0, 150.0, -35.0),
        (4950.0, 200.0, -60.0),
    ],
    // alto i
    [
        (350.0, 50.0, 0.0),
        (1700.0, 100.0, -20.0),
        (2700.0, 120.0, -30.0),
        (3700.0, 150.0, -36.0),
        (4950.0, 200.0, -60.0),
    ],
    // alto o
    [
        (450.0, 70.0, 0.0),
        (800.0, 80.0, -9.0),
        (2830.0, 100.0, -16.0),
        (3500.0, 130.0, -28.0),
        (4950.0, 135.0, -55.0),
    ],
    // alto u
    [
        (325.0, 50.0, 0.0),
        (700.0, 60.0, -12.0),
        (2530.0, 170.0, -30.0),
        (3500.0, 180.0, -40.0),
        (4950.0, 200.0, -64.0),
    ],
    // soprano a
    [
        (800.0, 80.0, 0.0),
        (1150.0, 90.0, -6.0),
        (2900.0, 120.0, -32.0),
        (3900.0, 130.0, -20.0),
        (4950.0, 140.0, -50.0),
    ],
    // soprano e
    [
        (350.0, 60.0, 0.0),
        (2000.0, 100.0, -20.0),
        (2800.0, 120.0, -15.0),
        (3600.0, 150.0, -40.0),
        (4950.0, 200.0, -56.0),
    ],
    // soprano i
    [
        (270.0, 60.0, 0.0),
        (2140.0, 90.0, -12.0),
        (2950.0, 100.0, -26.0),
        (3900.0, 120.0, -26.0),
        (4950.0, 120.0, -44.0),
    ],
    // soprano o
    [
        (450.0, 40.0, 0.0),
        (800.0, 80.0, -11.0),
        (2830.0, 100.0, -22.0),
        (3800.0, 120.0, -22.0),
        (4950.0, 120.0, -50.0),
    ],
    // soprano u
    [
        (325.0, 50.0, 0.0),
        (700.0, 60.0, -16.0),
        (2700.0, 170.0, -35.0),
        (3800.0, 180.0, -40.0),
        (4950.0, 200.0, -60.0),
    ],
];

impl Formants {
    /// The formants of `vowel` as a `voice` sings it, from the Csound manual's table.
    #[must_use]
    pub fn csound(voice: Voice, vowel: Vowel) -> Self {
        let voice = match voice {
            Voice::Bass => 0,
            Voice::Tenor => 1,
            Voice::Countertenor => 2,
            Voice::Alto => 3,
            Voice::Soprano => 4,
        };
        let vowel = match vowel {
            Vowel::A => 0,
            Vowel::E => 1,
            Vowel::I => 2,
            Vowel::O => 3,
            Vowel::U => 4,
        };
        Self(
            CSOUND[5 * voice + vowel]
                .map(|(f, bw, db)| Formant::new(Hz::new(f), Hz::new(bw), Db::new(db))),
        )
    }

    /// Formants from the five of `formants`.
    #[must_use]
    pub const fn new(formants: [Formant; FORMANTS]) -> Self {
        Self(formants)
    }

    /// The formants, lowest first.
    #[must_use]
    pub const fn as_slice(&self) -> &[Formant; FORMANTS] {
        &self.0
    }

    /// The formants a fraction `mix` of the way from `self` (at 0) to `to` (at 1): each frequency,
    /// bandwidth and level moves in a straight line.
    #[must_use]
    pub fn between(&self, to: &Self, mix: Mix) -> Self {
        let t = mix.get();
        let line = |a: f64, b: f64| lerp(a, b, t);
        let mut out = self.0;
        for (o, (a, b)) in out.iter_mut().zip(self.0.iter().zip(&to.0)) {
            *o = Formant::new(
                Hz::new(line(a.frequency.get(), b.frequency.get())),
                Hz::new(line(a.bandwidth.get(), b.bandwidth.get())),
                Db::new(line(a.gain.get(), b.gain.get())),
            );
        }
        Self(out)
    }
}

impl AsRef<[Formant]> for Formants {
    fn as_ref(&self) -> &[Formant] {
        &self.0
    }
}

impl<'a> IntoIterator for &'a Formants {
    type Item = &'a Formant;
    type IntoIter = core::slice::Iter<'a, Formant>;

    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

/// The controls of a [`FormantFilter`]: a vowel, a second one and how far the way there the
/// filter is.
///
/// ```
/// use tutti_dsp_synthesis::{FormantControls, Formants, Voice, Vowel};
///
/// let a = Formants::csound(Voice::Tenor, Vowel::A);
/// assert_eq!(FormantControls::from(a).toward, a);
/// ```
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FormantControls {
    /// The vowel at a mix of 0.
    pub formants: Formants,
    /// The vowel at a mix of 1.
    pub toward: Formants,
    /// How far from the first to the second, as [`Formants::between`] reads it.
    pub mix: Mix,
}

/// One vowel, with nowhere to move to.
impl From<Formants> for FormantControls {
    fn from(formants: Formants) -> Self {
        Self {
            formants,
            toward: formants,
            mix: Mix::clamped(0.0),
        }
    }
}

/// `formants` with every value finite: a formant with one that is not is not played.
fn finite(formants: &Formants) -> Formants {
    Formants(formants.0.map(|formant| {
        let played = formant.frequency.get().is_finite()
            && formant.bandwidth.get().is_finite()
            && formant.gain.get().is_finite();
        if played {
            formant
        } else {
            Formant::new(Hz::new(0.0), Hz::new(0.0), Db::new(0.0))
        }
    }))
}

impl Lerp for FormantControls {
    fn lerp(&self, to: &Self, k: u32, n: u32) -> Self {
        let step = |a: f64, b: f64| lerp_step(a, b, k, n);
        let formants = |a: &Formants, b: &Formants| {
            let mut out = *a;
            for (o, b) in out.0.iter_mut().zip(&b.0) {
                *o = Formant::new(
                    Hz::new(step(o.frequency.get(), b.frequency.get())),
                    Hz::new(step(o.bandwidth.get(), b.bandwidth.get())),
                    Db::new(step(o.gain.get(), b.gain.get())),
                );
            }
            out
        };
        Self {
            formants: formants(&self.formants, &to.formants),
            toward: formants(&self.toward, &to.toward),
            mix: Mix::clamped(step(self.mix.get(), to.mix.get())),
        }
    }

    fn distance(&self, to: &Self) -> f64 {
        let formants = |a: &Formants, b: &Formants| -> f64 {
            a.0.iter()
                .zip(&b.0)
                .map(|(a, b)| {
                    step_distance(a.frequency.get(), b.frequency.get())
                        + step_distance(a.bandwidth.get(), b.bandwidth.get())
                        + step_distance(a.gain.get(), b.gain.get())
                })
                .sum()
        };
        formants(&self.formants, &to.formants)
            + formants(&self.toward, &to.toward)
            + step_distance(self.mix.get(), to.mix.get())
    }
}

/// The frames over which the coefficients move to a new vowel.
const RETARGET_SECONDS: Seconds = Seconds::new(0.005);

/// The formants of a filter as the sections of a parallel sum.
type Sections<F> = Parallel<SvfCoefficients<F>, FORMANTS>;

/// The loudest peak a formant plays at, in decibels: far past any use, and its amplitude, `1e10`,
/// keeps the sections finite in `f32`.
const MAX_GAIN: f64 = 200.0;

/// The section of `formant`: a band-pass of `Q = frequency / bandwidth`, of peak gain the formant's
/// level, or a silent section when the formant is not played.
fn section<F: Real>(formant: &Formant, rate: SampleRate) -> SvfCoefficients<F> {
    // No output, and a state that is gone after a frame: `d` and `a3` of a half make the step 0.
    let half = F::from_design(0.5);
    let silent = SvfCoefficients {
        d: half,
        a2: F::ZERO,
        a3: half,
        m0: F::ZERO,
        m1: F::ZERO,
        m2: F::ZERO,
    };
    let (f, bw) = (formant.frequency.get(), formant.bandwidth.get());
    if !(f > 0.0 && f < rate.get() / 2.0 && bw.is_finite() && bw > 0.0) {
        return silent;
    }
    let gain = Db::new(formant.gain.get().min(MAX_GAIN));
    let gain = F::from_design(gain.to_amplitude().get());
    let Some(q) = Q::new(f / bw) else {
        return silent;
    };
    // A frequency that is not above 0 Hz and below the Nyquist frequency has no design.
    Svf::<F>::bandpass(formant.frequency, q, rate).map_or(silent, |svf| {
        let band = SvfCoefficients::from(svf);
        SvfCoefficients {
            m0: band.m0 * gain,
            m1: band.m1 * gain,
            m2: band.m2 * gain,
            ..band
        }
    })
}

/// What the sections of a filter are designed from.
#[derive(Clone, Debug)]
struct Tract<F> {
    rate: SampleRate,
    float: core::marker::PhantomData<F>,
}

impl<F: Float> Body for Tract<F> {
    type Sections = Sections<F>;
    type Controls = FormantControls;
    /// The offset of the mix, with its law.
    type Offset = (Offset, f64);

    fn design(&self, controls: &FormantControls, offset: Option<(Offset, f64)>) -> Sections<F> {
        let mix = offset.map_or(controls.mix.get(), |(law, by)| {
            law.apply(controls.mix.get(), by)
        });
        let formants = controls
            .formants
            .between(&controls.toward, Mix::clamped(mix));
        let mut sections = Sections::new();
        for formant in formants.as_slice() {
            // There is room: the count is `FORMANTS`.
            let _ = sections.push(section(formant, self.rate));
        }
        sections
    }
}

/// A vowel filter: [`FORMANTS`] resonant band-passes in parallel, on every channel, each at a
/// [`Formant`]'s frequency, bandwidth and level.
///
/// The parallel formant filter of speech and singing synthesis: the vocal tract's resonances are a
/// parallel sum of two-pole band-passes, each of constant 0 dB peak gain with
/// `Q = frequency / bandwidth`, scaled by the formant's level, so the sum is the vowel's spectral
/// envelope; the input is the source (a pulse train, a sawtooth or noise). The peaks of the sum are
/// near the formants but not at them exactly, since the skirts of one band-pass add to its
/// neighbours'.
///
/// # Controls that move
///
/// A [`retarget`](Self::retarget) moves the coefficients in a straight line over 5 ms and the state
/// is kept. [`process_modulated`](Self::process_modulated) moves the mix between two vowels by a
/// signal, read every [`STRIDE`](Self::STRIDE) frames. Each band-pass is a trapezoidal
/// state-variable section ([`SvfCoefficients`]), whose step on silence never lengthens the state,
/// for a design and for every blend of two, so neither makes a ring grow. A still or slowly moving
/// filter peaks within its resonances' gain times the input's; a mix that jumps from one vowel to
/// another is not bounded by that: see
/// [coefficient jumps](tutti_dsp_section#coefficient-jumps).
///
/// A channel whose state is not finite after a block (a NaN or an infinity in the input) is reset
/// after it. Built on the control side, where it allocates; nothing after that does.
///
/// # Examples
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_synthesis::{FormantFilter, Formants, Voice, Vowel};
/// use tutti_units::SampleRate;
///
/// let rate = SampleRate::HZ_48000;
/// let vowel = Formants::csound(Voice::Alto, Vowel::A);
/// let mut filter = FormantFilter::<f32>::new(&vowel, ChannelCount::MONO, rate);
/// let mut input = [0.0f32; 64];
/// input[0] = 1.0;
/// let mut output = [0.0f32; 64];
/// let mut block = Block::new(
///     Planes::new(&input, ChannelCount::MONO).unwrap(),
///     PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
/// )
/// .unwrap();
/// filter.process(&mut block).unwrap();
/// assert!(output.iter().any(|&y| y != 0.0));
/// ```
#[derive(Clone, Debug)]
pub struct FormantFilter<F: Float> {
    bank: Driven<Tract<F>>,
}

impl<F: Float> FormantFilter<F> {
    /// The frames between two designs of a filter a signal drives.
    pub const STRIDE: Samples = Samples::new(crate::driven::STRIDE as usize);

    /// A silent filter of `formants` on `width` channels at `rate`. Allocates; call it on the control
    /// side.
    #[must_use]
    pub fn new(formants: &Formants, width: ChannelCount, rate: SampleRate) -> Self {
        let steps = RETARGET_SECONDS.to_samples(rate).max(Samples::new(1));
        let body = Tract {
            rate,
            float: core::marker::PhantomData,
        };
        let controls = FormantControls::from(finite(formants));
        Self {
            bank: Driven::new(body, width, controls, steps),
        }
    }

    /// The number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.bank.width()
    }

    /// Aims the filter at `controls`: the coefficients move there over 5 ms and the state is kept.
    /// A formant with a value that is not finite is not played. Allocates nothing.
    pub fn retarget(&mut self, controls: &FormantControls) {
        self.bank.retarget(FormantControls {
            formants: finite(&controls.formants),
            toward: finite(&controls.toward),
            mix: controls.mix,
        });
    }

    /// Moves the coefficients to the target at once, skipping the ramp. Allocates nothing.
    pub fn jump_to_target(&mut self) {
        self.bank.jump_to_target();
    }

    /// Back to silence: every section's state is zero, the coefficients keep their target. No
    /// allocation.
    pub fn reset(&mut self) {
        self.bank.reset();
    }

    /// Moves the ramp and the count of frames of the stride on as `frames` frames of silence with a
    /// signal of zeros would, without touching the state. Call it for the frames a node skips,
    /// while the filter [is at rest](Self::is_at_rest) or has just been reset. Allocates nothing.
    pub fn advance(&mut self, frames: Samples) {
        self.bank.advance(frames);
    }

    /// The processing latency: none, the filter answers from its first frame.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// How long the filter rings after its input stops: the frame past which the output stays under
    /// `floor` of the input's peak for every input of that peak, one of a single sign included, for
    /// the controls it is aimed at. [`Tail::Unknown`] while they move, and after a signal has moved
    /// them, up to the end of its stride.
    ///
    /// The frames past `T` of the output are at most the peak times `sum_(k > T) |h[k]|`, `h` the
    /// filter's impulse response, which is at most the sum of the formants' own remainders. Each is
    /// bounded in closed form from its poles (the residue and secant forms of
    /// [`Decay`](tutti_dsp_section::Decay)) and taken to a fifth of `floor` ([`Parallel`]). The last
    /// answer is kept, so asking once a block with the same floor is a comparison.
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        self.bank.tail(floor)
    }

    /// Whether the coefficients are still and every formant's state is exactly 0, so silent input
    /// gives exactly 0 out and changes nothing.
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        self.bank.is_at_rest()
    }

    /// Runs the block's input through the formants into its output, channel by channel; the output
    /// replaces what was in it. A channel whose state is not finite after the block is reset after it
    /// (the block that wrote the NaN is passed on). Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's input or output is not the filter's width in channels.
    pub fn process(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        self.bank.process(true, |_| None, block)
    }

    /// [`process`](Self::process) with the mix moved by `mix`, frame `i` of the signal at frame `i`
    /// of the block; the sum is clamped to 0 to 1. The offset is added to the mix as it ramps and
    /// is not ramped itself. It is read at the frames that are a multiple of
    /// [`STRIDE`](Self::STRIDE), counted from [`new`](Self::new) over every frame processed and
    /// [skipped](Self::advance), and holds up to the next, so the output does not depend on where
    /// the stream is cut into blocks. With a signal of zeros it is `process`, bit for bit.
    /// Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] as `process`, and when the signal is shorter than the block. Nothing is
    /// processed then.
    pub fn process_modulated(
        &mut self,
        mix: Modulation<'_, F>,
        block: &mut Block<'_, F>,
    ) -> Result<(), BlockMismatch> {
        let frames = block.frames();
        mix.check(frames)?;
        let read = |i| {
            let by = mix.offset(i);
            (by != 0.0).then_some((mix.law, by))
        };
        self.bank.process(mix.is_zero(frames), read, block)
    }
}

#[cfg(test)]
mod tests;
