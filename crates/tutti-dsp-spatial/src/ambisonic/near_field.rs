use core::marker::PhantomData;
use tutti_dsp_processor::StatefulProcessor;

use num_complex::Complex64;
use tutti_buffers::{AmbisonicOrder, Block, BlockMismatch, Float, MAX_CHANNELS};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_dsp_recursive_design::{AnalogFilter, Bessel, BesselOrder, FilterType, NormalizedBy};
use tutti_dsp_section::{SecondOrder, cascade_tail};
use tutti_units::{Db, Hz, Latency, Real, SampleRate, Samples, Speed, Tail, Unit};

use super::degree_of;

/// The most poles of a filter: those of the highest degree, the order cap.
const MAX_POLES: usize = AmbisonicOrder::MAX.get() as usize;

/// The most second-order sections of a filter: a pair of roots each, and a real one.
const MAX_SECTIONS: usize = MAX_POLES.div_ceil(2);

/// The filters of a field: one a degree, degree 0 included.
const DEGREES: usize = MAX_POLES + 1;

/// The distance of a source or of the loudspeakers from the listener, from 1 cm to 1 km.
///
/// # Examples
///
/// ```
/// use tutti_dsp_spatial::NearFieldRadius;
///
/// assert_eq!(NearFieldRadius::new(2.0).map(NearFieldRadius::get), Some(2.0));
/// assert_eq!(NearFieldRadius::new(0.0), None); // a source at the centre has no near field
/// assert_eq!(NearFieldRadius::new(2_000.0), None);
/// ```
///
/// Past a kilometre the filter's poles would sit within a few billionths of `z = 1`, where `f64` no
/// longer places them.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Unit)]
#[unit(range(
    what = "a finite radius from 1 cm to 1 km, in metres",
    valid = |raw| raw.is_finite() && raw >= 0.01 && raw <= 1000.0
))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct NearFieldRadius(f64);

/// The filter that corrects one ambisonic degree for how close the source and speakers are.
///
/// Sound from a close source arrives as a curved wave, which boosts the bass in the directional
/// channels, and close speakers do the same. This filter adds the first and takes out the second.
/// [`NearFieldCompensator`] runs one on every channel of a field.
///
/// # Examples
///
/// A source at 1 m and speakers at 2 m, first degree. The gain is 2 for low frequencies and 1 for
/// high ones:
///
/// ```
/// use tutti_buffers::AmbisonicOrder;
/// use tutti_dsp_spatial::{NearFieldFilter, NearFieldRadius};
/// use tutti_units::{Hz, SampleRate, Speed};
///
/// let filter = NearFieldFilter::new(
///     AmbisonicOrder::new(1).unwrap(),
///     NearFieldRadius::new(1.0).unwrap(),
///     NearFieldRadius::new(2.0).unwrap(),
///     Speed::SOUND_IN_AIR_20C,
///     SampleRate::HZ_48000,
/// );
/// // `response` gives the gain at one frequency: at 0 Hz and at the highest (24 kHz).
/// assert!((filter.response(Hz::new(0.0)).re - 2.0).abs() < 1e-12);
/// assert!((filter.response(Hz::new(24_000.0)).re - 1.0).abs() < 1e-9);
/// ```
///
/// # The filter
///
/// A source at distance `r` makes a degree-`m` part that is the plane wave's times the spherical
/// Hankel function `h_m(kr)`, with `k = ω/c`. This filter is the pair
///
/// `H_m(s) = F_m(c / (r s)) / F_m(c / (R s)) = Π (s - ρ c/r) / (s - ρ c/R)`
///
/// for a source radius `r` and speaker radius `R`, over the roots `ρ` of the reverse Bessel
/// polynomial `θ_m`. Here `F_m(s) = Σ_{i=0..m} (m + i)! / ((m - i)! i! 2^i) X^i`, with
/// `X = c / (s r)`.
///
/// Its gain is 1 at high frequencies and `(R/r)^m` at 0 Hz. Its poles are all in the left half
/// plane, so it is stable for every finite `R`. A source at the speakers' radius needs no
/// correction: `H_m = 1`. Degree 0 has no filter.
///
/// Without a speaker radius (`R → ∞`), the gain from `c/R` to `c/r` is `(2m - 1)!! (c / (ω r))^m`,
/// falling `6m` dB an octave.
///
/// # The digital filter
///
/// It is the bilinear transform `s = 2 fs (1 - z^-1) / (1 + z^-1)` without prewarping. So the gains
/// at 0 Hz and at half the sample rate are exact, and elsewhere the response is the analog one at
/// the warped frequency `2 fs tan(π f / fs)`.
///
/// # Background
///
/// Daniel, "Spatial sound encoding including near field effect", AES 23rd International Conference,
/// 2003, equation 5 (as Adriaensen prints it in "Near Field filters for Higher Order Ambisonics",
/// equations 1 to 3); the same polynomial is DLMF 10.49.7 for `h_m^(2)`, with the coefficients of
/// DLMF 10.49.1.
///
/// # Saving
///
/// With the `serde` feature a filter saves as the arguments of [`new`](Self::new) and is designed
/// again when read.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(into = "NearFieldFilterForm", from = "NearFieldFilterForm")
)]
pub struct NearFieldFilter {
    degree: AmbisonicOrder,
    source: NearFieldRadius,
    speaker: NearFieldRadius,
    speed: Speed,
    rate: SampleRate,
    sections: [Section; MAX_SECTIONS],
    len: usize,
}

// The numerator and denominator of a section are almost equal: the roots differ by the ratio of two
// radii and the action sits far below the rate. So a section keeps the small difference `E` of
// `1 + E(z) / A(z)` as its coefficients, computed from the analog roots, and does not rebuild it from
// the difference of two coefficients near 2.
/// One section, `1 + (e0 + e1 z^-1 + e2 z^-2) / (1 + a1 z^-1 + a2 z^-2)`; a first-order section has
/// `e2 = a2 = 0`.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Section {
    e: [f64; 3],
    a: [f64; 2],
}

impl Section {
    /// The section as a direct-form second-order section: the numerator is `1 + e / a` over `a`.
    fn second_order(&self) -> SecondOrder {
        SecondOrder {
            b0: 1.0 + self.e[0],
            b1: self.a[0] + self.e[1],
            b2: self.a[1] + self.e[2],
            a1: self.a[0],
            a2: self.a[1],
        }
    }

    const IDENTITY: Self = Self {
        e: [0.0; 3],
        a: [0.0; 2],
    };

    /// The section of a real root `rho`: `(s - rho zs) / (s - rho ps)` at `k = 2 fs`.
    fn from_real_root(rho: f64, zero_scale: f64, pole_scale: f64, k: f64) -> Self {
        let pole = -rho * pole_scale;
        let (denominator, difference) = (k + pole, -rho * (zero_scale - pole_scale));
        let e = difference / denominator;
        Self {
            e: [e, e, 0.0],
            a: [(pole - k) / denominator, 0.0],
        }
    }

    /// The section of the pair `rho`, `conj(rho)`: `(s^2 + u zs s + v zs^2) / (s^2 + u ps s + v
    /// ps^2)` with `u = -2 Re rho` and `v = |rho|^2`.
    fn from_pole_pair(rho: Complex64, zero_scale: f64, pole_scale: f64, k: f64) -> Self {
        let u = -2.0 * rho.re;
        let v = rho.re * rho.re + rho.im * rho.im;
        let (d1, d0) = (u * pole_scale, v * pole_scale * pole_scale);
        let denominator = k * k + d1 * k + d0;
        let spread = zero_scale - pole_scale;
        let (delta1, delta0) = (u * spread, v * spread * (zero_scale + pole_scale));
        Self {
            e: [
                (delta1 * k + delta0) / denominator,
                2.0 * delta0 / denominator,
                (delta0 - delta1 * k) / denominator,
            ],
            a: [
                2.0 * (d0 - k * k) / denominator,
                (k * k - d1 * k + d0) / denominator,
            ],
        }
    }

    /// `y = x + w` with `w` the recursive part, in transposed direct form II.
    #[inline]
    fn step(&self, state: &mut State, x: f64) -> f64 {
        let w = self.e[0] * x + state.s1;
        state.s1 = self.e[1] * x - self.a[0] * w + state.s2;
        state.s2 = self.e[2] * x - self.a[1] * w;
        x + w
    }

    /// `H(z^-1)` at the unit `zinv`.
    fn response(&self, zinv: Complex64) -> Complex64 {
        let zinv2 = zinv * zinv;
        let e = self.e[0] + zinv * self.e[1] + zinv2 * self.e[2];
        let a = Complex64::new(1.0, 0.0) + zinv * self.a[0] + zinv2 * self.a[1];
        Complex64::new(1.0, 0.0) + e / a
    }
}

impl NearFieldFilter {
    /// Creates the filter of ambisonic degree `degree` for a source at `source` and loudspeakers at
    /// `speaker`, for sound of speed `speed`, at `rate`.
    ///
    /// See [`NearFieldFilter`] for an example.
    #[must_use]
    pub fn new(
        degree: AmbisonicOrder,
        source: NearFieldRadius,
        speaker: NearFieldRadius,
        speed: Speed,
        rate: SampleRate,
    ) -> Self {
        let zero_scale = speed.get() / source.get();
        let pole_scale = speed.get() / speaker.get();
        let k = 2.0 * rate.get();
        let mut sections = [Section::IDENTITY; MAX_SECTIONS];
        let mut len = 0;
        for rho in prototype(degree).poles() {
            // The real root and the root of each pair with a positive imaginary part.
            let section = if rho.im == 0.0 {
                Section::from_real_root(rho.re, zero_scale, pole_scale, k)
            } else if rho.im > 0.0 {
                Section::from_pole_pair(rho, zero_scale, pole_scale, k)
            } else {
                continue;
            };
            sections[len] = section;
            len += 1;
        }
        Self {
            degree,
            source,
            speaker,
            speed,
            rate,
            sections,
            len,
        }
    }

    /// Returns the ambisonic degree.
    #[must_use]
    pub const fn degree(&self) -> AmbisonicOrder {
        self.degree
    }

    /// Returns the source's radius.
    #[must_use]
    pub const fn source(&self) -> NearFieldRadius {
        self.source
    }

    /// Returns the loudspeakers' radius.
    #[must_use]
    pub const fn speaker(&self) -> NearFieldRadius {
        self.speaker
    }

    /// Returns the analog filter `H_m(s)`, as zeros, poles and gain, with `s` in radians a second.
    ///
    /// The zeros are the roots of the reverse Bessel polynomial times `c / r`, the poles the same
    /// times `c / R`, and the gain is 1. Degree 0 is the empty filter.
    #[must_use]
    pub fn analog(&self) -> AnalogFilter {
        let (zero_scale, pole_scale) = (
            self.speed.get() / self.source.get(),
            self.speed.get() / self.speaker.get(),
        );
        let roots = prototype(self.degree);
        let mut zeros = [Complex64::new(0.0, 0.0); MAX_POLES];
        let mut poles = zeros;
        let mut count = 0;
        for rho in roots.poles() {
            zeros[count] = rho * zero_scale;
            poles[count] = rho * pole_scale;
            count += 1;
        }
        AnalogFilter::new(&poles[..count], &zeros[..count], 1.0)
            .unwrap_or_else(|_| unreachable!("scaled roots of a Bessel filter are stable"))
    }

    /// Returns the gain and phase of the digital filter at `frequency`.
    ///
    /// See [`NearFieldFilter`] for an example.
    #[must_use]
    pub fn response(&self, frequency: Hz) -> Complex64 {
        let omega = 2.0 * core::f64::consts::PI * frequency.get() / self.rate.get();
        let zinv = Complex64::new(Real::cos(omega), -Real::sin(omega));
        self.sections[..self.len]
            .iter()
            .fold(Complex64::new(1.0, 0.0), |h, section| {
                h * section.response(zinv)
            })
    }

    /// Returns the `m` poles of the digital filter, all inside the unit circle.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::AmbisonicOrder;
    /// use tutti_dsp_spatial::{NearFieldFilter, NearFieldRadius};
    /// use tutti_units::{SampleRate, Speed, Tail};
    ///
    /// let radius = |m| NearFieldRadius::new(m).unwrap();
    /// let filter = |order, source| {
    ///     let order = AmbisonicOrder::new(order).unwrap();
    ///     NearFieldFilter::new(order, source, radius(2.0), Speed::SOUND_IN_AIR_20C, SampleRate::HZ_48000)
    /// };
    /// // One pole for each degree, all inside the unit circle: the filter is stable.
    /// let third = filter(3, radius(1.0));
    /// assert_eq!(third.poles().count(), 3);
    /// assert!(third.poles().all(|pole| pole.norm() < 1.0));
    /// assert!(matches!(third.tail(), Tail::Finite(_)));
    /// // Degree 0 has no filter.
    /// assert_eq!(filter(0, radius(1.0)).poles().count(), 0);
    /// ```
    pub fn poles(&self) -> impl Iterator<Item = Complex64> {
        let mut poles = [Complex64::new(0.0, 0.0); MAX_POLES];
        let mut count = 0;
        for section in &self.sections[..self.len] {
            let [a1, a2] = section.a;
            if a2 == 0.0 {
                poles[count] = Complex64::new(-a1, 0.0);
                count += 1;
                continue;
            }
            let discriminant = a1 * a1 - 4.0 * a2;
            let root = <f64 as Real>::sqrt(discriminant.abs()) / 2.0;
            let (upper, lower) = if discriminant < 0.0 {
                (
                    Complex64::new(-a1 / 2.0, root),
                    Complex64::new(-a1 / 2.0, -root),
                )
            } else {
                (
                    Complex64::new(-a1 / 2.0 + root, 0.0),
                    Complex64::new(-a1 / 2.0 - root, 0.0),
                )
            };
            poles[count] = upper;
            poles[count + 1] = lower;
            count += 2;
        }
        poles.into_iter().take(count)
    }

    /// Returns the processing delay, which is none.
    #[must_use]
    pub const fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// Returns how long the output keeps sounding after the input stops.
    ///
    /// It is the frame after which the output stays under [`TAIL_FLOOR`] of the input's peak, for
    /// any input, even one of a single sign. It is computed from the filter's poles, without
    /// running it or allocating.
    #[must_use]
    pub fn tail(&self) -> Tail {
        let mut sections = [SecondOrder::IDENTITY; MAX_SECTIONS];
        for (place, section) in sections.iter_mut().zip(&self.sections[..self.len]) {
            *place = section.second_order();
        }
        cascade_tail(&sections[..self.len], TAIL_FLOOR)
    }
}

/// The delay-normalised Bessel prototype of `degree`, whose poles are the roots of `theta_degree`.
fn prototype(degree: AmbisonicOrder) -> AnalogFilter {
    match BesselOrder::new(degree.get()) {
        Some(order) => Bessel::new(FilterType::LowPass, order, NormalizedBy::Delay).analog(),
        // Degree 0: no roots.
        None => AnalogFilter::new(&[], &[], 1.0)
            .unwrap_or_else(|_| unreachable!("the empty filter is stable")),
    }
}

/// The state of one section: the two delays of its transposed direct form II.
///
/// The state and the coefficients are `f64` whatever the audio is: a near field's poles are within
/// `speed / (radius rate)` of `z = 1`, and in `f32` a second-order denominator there rounds to a
/// wrong DC gain or to a pole outside the unit circle.
#[derive(Clone, Copy, Debug, PartialEq)]
struct State {
    s1: f64,
    s2: f64,
}

impl State {
    const ZERO: Self = Self { s1: 0.0, s2: 0.0 };

    fn is_finite(&self) -> bool {
        self.s1.is_finite() && self.s2.is_finite()
    }
}

/// A tail measured to [`TAIL_FLOOR`], counted on to a deeper `floor` as an exponential decay is.
fn tail_extended_to(tail: Tail, floor: Db) -> Tail {
    let times = f64::max(floor.get() / TAIL_FLOOR.get(), 1.0);
    match tail {
        Tail::Finite(frames) => Tail::Finite(Samples::new(<f64 as Real>::ceil(
            frames.get() as f64 * times,
        ) as usize)),
        other => other,
    }
}

/// Corrects a whole ambisonic field for the distance of its source and of the loudspeakers.
///
/// Each channel of degree `m` runs through the [`NearFieldFilter`] of its degree. The degree-0
/// channel (`w`) passes unchanged. It turns a field encoded for a source at radius `r` into what a
/// decoder for loudspeakers at radius `R` expects.
///
/// # Examples
///
/// ```
/// use tutti_buffers::{AmbisonicOrder, Block, Planes, PlanesMut};
/// use tutti_dsp_spatial::{NearFieldCompensator, NearFieldRadius};
/// use tutti_units::{SampleRate, Speed};
///
/// let order = AmbisonicOrder::new(1).unwrap();
/// let mut compensator = NearFieldCompensator::<f32>::new(
///     order,
///     NearFieldRadius::new(1.0).unwrap(), // the source
///     NearFieldRadius::new(2.0).unwrap(), // the speakers
///     Speed::SOUND_IN_AIR_20C,
///     SampleRate::HZ_48000,
/// );
/// assert_eq!(compensator.filter(order).unwrap().degree(), order);
///
/// let input = [1.0f32; 4 * 8]; // w, y, z, x, 8 frames each
/// let mut output = [0.0f32; 4 * 8];
/// let mut block = Block::new(
///     Planes::new(&input, order.channels()).unwrap(),
///     PlanesMut::new(&mut output, order.channels()).unwrap(),
/// )
/// .unwrap();
/// compensator.process(&mut block).unwrap();
/// assert_eq!(&output[..8], &input[..8]); // `w` is as it was
/// assert!(output[8] > 1.0); // the others are boosted
/// ```
///
/// # Bad input and tiny numbers
///
/// A NaN or an infinity passes on for the rest of its block, and the channel's state is cleared at
/// the end. All memory is allocated in [`new`](Self::new).
///
/// The state is `f64` whatever the audio is, and can stay at *subnormal* values long after the
/// input stops. Run it under `flush_denormals::with_no_denormals`.
///
/// SN3D and N3D filter alike, since a channel's filter depends on its degree only.
#[derive(Clone, Debug)]
pub struct NearFieldCompensator<F> {
    order: AmbisonicOrder,
    filters: [NearFieldFilter; DEGREES],
    state: [[State; MAX_SECTIONS]; MAX_CHANNELS],
    float: PhantomData<F>,
}

impl<F: Float> NearFieldCompensator<F> {
    /// Creates the compensation of a field of `order` for a source at `source` and loudspeakers at
    /// `speaker`, for sound of speed `speed`, at `rate`.
    ///
    /// See [`NearFieldCompensator`] for an example.
    #[must_use]
    pub fn new(
        order: AmbisonicOrder,
        source: NearFieldRadius,
        speaker: NearFieldRadius,
        speed: Speed,
        rate: SampleRate,
    ) -> Self {
        let filters = core::array::from_fn(|m| {
            let degree = AmbisonicOrder::new(m as u8).unwrap_or(AmbisonicOrder::MAX);
            NearFieldFilter::new(degree, source, speaker, speed, rate)
        });
        Self {
            order,
            filters,
            state: [[State::ZERO; MAX_SECTIONS]; MAX_CHANNELS],
            float: PhantomData,
        }
    }

    /// Returns the order of the field.
    #[must_use]
    pub const fn order(&self) -> AmbisonicOrder {
        self.order
    }

    /// Returns the filter of the channels of degree `degree`, or `None` above the order.
    ///
    /// See [`NearFieldCompensator`] for an example.
    #[must_use]
    pub fn filter(&self, degree: AmbisonicOrder) -> Option<&NearFieldFilter> {
        (degree.get() <= self.order.get()).then(|| &self.filters[usize::from(degree.get())])
    }

    /// Clears the state of every channel.
    pub fn reset(&mut self) {
        self.state = [[State::ZERO; MAX_SECTIONS]; MAX_CHANNELS];
    }

    /// Returns the processing delay, which is none.
    #[must_use]
    pub const fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// Returns how long the output keeps sounding after the input stops: the longest tail of the
    /// order's filters.
    ///
    /// Each is as [`NearFieldFilter::tail`] gives it, which is measured to [`TAIL_FLOOR`], -60 dB.
    /// A deeper `floor` counts for longer, by as many times as it is deeper in decibels. A
    /// shallower one gets the figure for -60 dB.
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        let measured = self.filters[..=usize::from(self.order.get())]
            .iter()
            .map(NearFieldFilter::tail)
            .fold(Tail::None, Tail::max);
        tail_extended_to(measured, floor)
    }

    /// Filters each channel of the input of `block` into the same channel of its output.
    ///
    /// This does not allocate. See [`NearFieldCompensator`] for an example.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch`] if the input or output is not the channels of the order. Nothing
    /// is processed then.
    pub fn process(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        let channels = self.order.channels();
        block.check_channels(channels, channels)?;
        let (input, mut output) = block.split();
        for c in 0..channels.count() {
            let degree = usize::from(degree_of(c));
            let (x, y) = (input.plane(c), output.plane_mut(c));
            if degree == 0 {
                y.copy_from_slice(x);
                continue;
            }
            let filter = &self.filters[degree];
            let sections = &filter.sections[..filter.len];
            let states = &mut self.state[c];
            for (y, &x) in y.iter_mut().zip(x) {
                let v = sections
                    .iter()
                    .zip(states.iter_mut())
                    .fold(x.into(), |v, (section, state)| section.step(state, v));
                *y = F::from_f64(v);
            }
            if !states.iter().all(State::is_finite) {
                *states = [State::ZERO; MAX_SECTIONS];
            }
        }
        Ok(())
    }
}

/// The saved form of [`NearFieldFilter`]: the arguments of [`NearFieldFilter::new`].
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "NearFieldFilter")]
struct NearFieldFilterForm {
    degree: AmbisonicOrder,
    source: NearFieldRadius,
    speaker: NearFieldRadius,
    speed: Speed,
    rate: SampleRate,
}

#[cfg(feature = "serde")]
impl From<NearFieldFilter> for NearFieldFilterForm {
    fn from(filter: NearFieldFilter) -> Self {
        Self {
            degree: filter.degree,
            source: filter.source,
            speaker: filter.speaker,
            speed: filter.speed,
            rate: filter.rate,
        }
    }
}

#[cfg(feature = "serde")]
impl From<NearFieldFilterForm> for NearFieldFilter {
    fn from(form: NearFieldFilterForm) -> Self {
        Self::new(
            form.degree,
            form.source,
            form.speaker,
            form.speed,
            form.rate,
        )
    }
}

impl<F: Float> StatefulProcessor for NearFieldCompensator<F> {
    fn latency(&self) -> Latency {
        Self::latency(self)
    }

    fn tail(&self, floor: Db) -> Tail {
        Self::tail(self, floor)
    }

    fn is_ramping(&self) -> bool {
        false
    }

    fn jump_to_target(&mut self) {}

    fn is_at_rest(&self) -> bool {
        self.state
            .iter()
            .flatten()
            .all(|&state| state == State::ZERO)
    }

    fn advance(&mut self, _frames: Samples) {
        // Done with its input, what is left in the filters is under the floor.
        Self::reset(self);
    }

    fn reset(&mut self) {
        Self::reset(self);
    }
}

#[cfg(test)]
mod tests;
