use num_complex::Complex64;
use tutti_buffers::{AmbisonicOrder, Block, BlockMismatch, Float, MAX_CHANNELS};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_dsp_recursive_design::{AnalogFilter, Bessel, BesselOrder, FilterType, NormalizedBy};
use tutti_dsp_section::{SecondOrder, cascade_tail};
use tutti_units::{Hz, Latency, Real, SampleRate, Speed, Tail, Unit};

use super::degree_of;

/// The most poles of a filter: those of the highest degree, the order cap.
const MAX_POLES: usize = AmbisonicOrder::MAX.get() as usize;

/// The most second-order sections of a filter: a pair of roots each, and a real one.
const MAX_SECTIONS: usize = MAX_POLES.div_ceil(2);

/// The filters of a field: one a degree, degree 0 included.
const DEGREES: usize = MAX_POLES + 1;

/// A radius from 1 cm to 1 km, in metres: the distance of a source or of the loudspeakers from the
/// centre of the listening area. A source at the origin has no near field to code, and a radius
/// past a kilometre puts the poles of the digital filter within a few billionths of `z = 1`, where
/// the `f64` coefficients no longer place them.
///
/// # Examples
///
/// ```
/// use tutti_dsp_spatial::NearFieldRadius;
///
/// assert_eq!(NearFieldRadius::new(0.0), None);
/// assert_eq!(NearFieldRadius::new(2_000.0), None);
/// assert_eq!(NearFieldRadius::new(2.0).map(NearFieldRadius::get), Some(2.0));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Unit)]
#[unit(range(
    what = "a finite radius from 1 cm to 1 km, in metres",
    valid = |raw| raw.is_finite() && raw >= 0.01 && raw <= 1000.0
))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct NearFieldRadius(f64);

/// The distance coding filter of one ambisonic degree, `F_m(c / (r s)) / F_m(c / (R s))` for a source
/// at the radius `r` and loudspeakers at the radius `R`, as digital sections.
///
/// **The filter.** A point source at the distance `r` makes a field whose degree-`m` part is the
/// plane-wave one times the spherical Hankel function `h_m(k r)`, with `k = omega / c`. Daniel
/// (*Spatial sound encoding including near field effect*, AES 23rd International Conference, 2003,
/// equation 5, as Adriaensen prints it in *Near Field filters for Higher Order Ambisonics*,
/// equations 1 to 3) writes that function's `x e^{jx} / j^(m+1)` (`x = k r`) as the polynomial in
/// `X = c / (s r)` (the same polynomial is the sum of DLMF 10.49.7 for `h_m^(2)`, whose coefficients
/// are DLMF 10.49.1)
///
/// `F_m(s) = sum over i in 0..=m of (m + i)! / ((m - i)! i! 2^i) X^i`,
///
/// whose coefficients are those of the reverse Bessel polynomial: its zeros are the roots of
/// `theta_m` times `c / r` ([`Bessel`] of [`NormalizedBy::Delay`] has them as poles), and its `m`
/// poles are all at `s = 0`. Encoding a source at `r` multiplies degree `m` by `F_m` at `r`; decoding
/// to loudspeakers at `R` divides it by `F_m` at `R`. This filter is the pair as one,
///
/// `H_m(s) = prod over the roots rho of theta_m of (s - rho c / r) / (s - rho c / R)`:
///
/// `m` zeros at `rho c / r` and `m` poles at `rho c / R`, all in the left half plane, with gain 1 at
/// high frequencies and `(R / r)^m` at DC. The poles are the stable ones of the decoder, so the
/// filter is stable for every finite `R`. Alone, `F_m` has `m` poles at DC and no stable image; a
/// source at `r` with no loudspeaker radius is the limit `R -> infinity`, where the gain at the
/// frequencies between `c / R` and `c / r` is `(2m - 1)!! (c / (omega r))^m`, `6 m` dB an octave
/// falling. A source at the radius of the loudspeakers needs no correction: `H_m = 1` exactly.
/// Degree 0 has no filter.
///
/// **The digital image** is the bilinear transform `s = 2 fs (1 - z^-1) / (1 + z^-1)` without
/// prewarping, so the gain at DC, `(R / r)^m`, and at Nyquist, 1, are exact and the response is the
/// analog one at the warped frequency `2 fs tan(pi f / fs)`. The sections are in the form
/// `1 + E(z) / A(z)`: the numerator and denominator of a section are almost equal (the
/// roots differ by the ratio of two radii and the action sits far below the rate), so the section
/// keeps the small difference `E` as its coefficients, computed from the analog roots, and does not
/// rebuild it from the difference of two coefficients near 2.
///
/// # Examples
///
/// A first-order filter for a source at 1 m and loudspeakers at 2 m: `(s + c) / (s + c / 2)`, a gain
/// of 2 at DC and 1 at high frequencies.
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
/// assert!((filter.response(Hz::new(0.0)).re - 2.0).abs() < 1e-12);
/// assert!((filter.response(Hz::new(24_000.0)).re - 1.0).abs() < 1e-9);
/// ```
///
/// With the `serde` feature a filter saves as the arguments of [`new`](Self::new): its degree, the two
/// radii, the speed of sound and the sample rate. Its sections are designed again on read, so a
/// filter read back is the one `new` makes of them.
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

/// One section, `1 + (e0 + e1 z^-1 + e2 z^-2) / (1 + a1 z^-1 + a2 z^-2)`; a first-order section has
/// `e2 = a2 = 0`.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Section {
    e: [f64; 3],
    a: [f64; 2],
}

impl Section {
    /// The section as a direct-form second-order section: the numerator is `1 + e / a` over `a`.
    fn second_order(&self) -> SecondOrder<f64> {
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

    /// `H(z^-1)` at the unit `zinv`.
    fn response(&self, zinv: Complex64) -> Complex64 {
        let zinv2 = zinv * zinv;
        let e = self.e[0] + zinv * self.e[1] + zinv2 * self.e[2];
        let a = Complex64::new(1.0, 0.0) + zinv * self.a[0] + zinv2 * self.a[1];
        Complex64::new(1.0, 0.0) + e / a
    }
}

impl NearFieldFilter {
    /// The filter of ambisonic degree `degree` for a source at `source` and loudspeakers at `speaker`,
    /// for waves of `speed`, at `rate`.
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

    /// The ambisonic degree.
    #[must_use]
    pub const fn degree(&self) -> AmbisonicOrder {
        self.degree
    }

    /// The source's radius.
    #[must_use]
    pub const fn source(&self) -> NearFieldRadius {
        self.source
    }

    /// The loudspeakers' radius.
    #[must_use]
    pub const fn speaker(&self) -> NearFieldRadius {
        self.speaker
    }

    /// The analog filter `H_m(s)`, in zero-pole-gain form with `s` in radians a second: the zeros
    /// and poles are the roots of the reverse Bessel polynomial times `c / r` and `c / R`, and the
    /// gain is 1. Degree 0 is the empty filter.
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

    /// The digital response `H(e^{j 2 pi f / fs})` at `frequency`.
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

    /// The poles of the digital filter, `m` of them, all inside the unit circle.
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

    /// The processing latency: none.
    #[must_use]
    pub const fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// How long the output rings after the input stops: the frame past which it stays under
    /// [`TAIL_FLOOR`] of the input's peak for every input, one of a single sign included. The sum of
    /// the impulse response past it is bounded in closed form from the poles and residues of the
    /// sections ([`cascade_tail`]), with no run of the filter and no allocation: about a microsecond
    /// a section in a release build.
    #[must_use]
    pub fn tail(&self) -> Tail {
        let mut sections = [SecondOrder::<f64>::IDENTITY; MAX_SECTIONS];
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
#[derive(Clone, Copy, Debug)]
struct State<F> {
    s1: F,
    s2: F,
}

impl<F: Float> State<F> {
    const ZERO: Self = Self {
        s1: F::ZERO,
        s2: F::ZERO,
    };

    fn is_finite(&self) -> bool {
        self.s1.is_finite() && self.s2.is_finite()
    }
}

/// A section's coefficients narrowed to `F`.
#[derive(Clone, Copy, Debug)]
struct Narrowed<F> {
    e: [F; 3],
    a: [F; 2],
}

impl<F: Float> Narrowed<F> {
    const IDENTITY: Self = Self {
        e: [F::ZERO; 3],
        a: [F::ZERO; 2],
    };

    fn from_section(section: &Section) -> Self {
        Self {
            e: section.e.map(F::from_design),
            a: section.a.map(F::from_design),
        }
    }

    /// `y = x + w` with `w` the recursive part, in transposed direct form II.
    #[inline]
    fn step(&self, state: &mut State<F>, x: F) -> F {
        let w = self.e[0] * x + state.s1;
        state.s1 = self.e[1] * x - self.a[0] * w + state.s2;
        state.s2 = self.e[2] * x - self.a[1] * w;
        x + w
    }
}

/// Near-field compensation of an ambisonic signal: each channel of degree `m` runs through the
/// [`NearFieldFilter`] of its degree, and the channel of degree 0 passes unchanged.
///
/// Built for a source radius `r` and a loudspeaker radius `R`, it turns a field encoded for a
/// source at `r` (with the near field of that distance) into the field a decoder to loudspeakers at
/// `R` expects, as Daniel's distance coding filters do. Channels are ACN, and the filter of a
/// channel depends on its degree only, so SN3D and N3D agree.
///
/// A NaN or an infinity in a channel is passed on for the rest of that block, and the channel's
/// state is cleared at its end, so the damage is limited to that block. Everything is allocated in
/// [`new`](Self::new): [`process`](Self::process) allocates nothing.
///
/// # Denormals
///
/// In `f32` the state can stay in the subnormal range long after the input stops: run the render under
/// `flush_denormals::with_no_denormals`, as the filters of `tutti-dsp-section` ask.
///
/// # Examples
///
/// ```
/// use tutti_buffers::{AmbisonicOrder, Block, Planes, PlanesMut};
/// use tutti_dsp_spatial::{NearFieldCompensator, NearFieldRadius};
/// use tutti_units::{SampleRate, Speed};
///
/// let order = AmbisonicOrder::new(1).unwrap();
/// let mut filter = NearFieldCompensator::<f32>::new(
///     order,
///     NearFieldRadius::new(1.0).unwrap(),
///     NearFieldRadius::new(2.0).unwrap(),
///     Speed::SOUND_IN_AIR_20C,
///     SampleRate::HZ_48000,
/// );
/// let input = [1.0f32; 4 * 8]; // channels w y z x, 8 frames each
/// let mut output = [0.0f32; 4 * 8];
/// let mut block = Block::new(
///     Planes::new(&input, order.channels()).unwrap(),
///     PlanesMut::new(&mut output, order.channels()).unwrap(),
/// )
/// .unwrap();
/// filter.process(&mut block).unwrap();
/// // The channel of degree 0 is as it was.
/// assert_eq!(&output[..8], &input[..8]);
/// ```
#[derive(Clone, Debug)]
pub struct NearFieldCompensator<F> {
    order: AmbisonicOrder,
    filters: [NearFieldFilter; DEGREES],
    coefficients: [[Narrowed<F>; MAX_SECTIONS]; DEGREES],
    state: [[State<F>; MAX_SECTIONS]; MAX_CHANNELS],
}

impl<F: Float> NearFieldCompensator<F> {
    /// The compensation of a field of `order` for a source at `source` and loudspeakers at
    /// `speaker`, for waves of `speed`, at `rate`. The state is silent.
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
        let coefficients = filters.map(|filter| {
            let mut narrowed = [Narrowed::IDENTITY; MAX_SECTIONS];
            for (n, section) in narrowed.iter_mut().zip(&filter.sections[..filter.len]) {
                *n = Narrowed::from_section(section);
            }
            narrowed
        });
        Self {
            order,
            filters,
            coefficients,
            state: [[State::ZERO; MAX_SECTIONS]; MAX_CHANNELS],
        }
    }

    /// The order of the field.
    #[must_use]
    pub const fn order(&self) -> AmbisonicOrder {
        self.order
    }

    /// The filter of the channels of degree `degree`, or `None` above the order.
    #[must_use]
    pub fn filter(&self, degree: AmbisonicOrder) -> Option<&NearFieldFilter> {
        (degree.get() <= self.order.get()).then(|| &self.filters[usize::from(degree.get())])
    }

    /// Clears the state of every channel.
    pub fn reset(&mut self) {
        self.state = [[State::ZERO; MAX_SECTIONS]; MAX_CHANNELS];
    }

    /// The processing latency: none.
    #[must_use]
    pub const fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// How long the output rings after the input stops: the longest of the filters of the order,
    /// each as [`NearFieldFilter::tail`] states it. Every channel has its own filter, so the figure
    /// covers each channel's worst input.
    #[must_use]
    pub fn tail(&self) -> Tail {
        self.filters[..=usize::from(self.order.get())]
            .iter()
            .map(NearFieldFilter::tail)
            .fold(Tail::None, Tail::max)
    }

    /// Runs each channel of the block's input through the filter of its degree into the same
    /// channel of its output. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's input or output is not the channels of the order. Nothing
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
            let sections = &self.coefficients[degree][..self.filters[degree].len];
            let states = &mut self.state[c];
            for (y, &x) in y.iter_mut().zip(x) {
                *y = sections
                    .iter()
                    .zip(states.iter_mut())
                    .fold(x, |v, (section, state)| section.step(state, v));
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
#[cfg(test)]
mod tests;
