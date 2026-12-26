use alloc::boxed::Box;
use alloc::vec;

use tutti_buffers::{BlockMismatch, ChannelCount, ChannelIndex, Float, Planes};
use tutti_units::Db;

/// The taps of each phase of BS.1770-5 Annex 2's 4-phase, order 48 interpolating FIR, one row a
/// tap of the phase and the first the newest input frame: each of the four 12-tap filters makes
/// one of the four oversampled frames between an input frame and the next.
const PHASES: [[f64; TAPS]; 4] = [
    [
        0.001_708_984_375_0,
        0.010_986_328_125_0,
        -0.019_653_320_312_5,
        0.033_203_125_0,
        -0.059_448_242_187_5,
        0.137_329_101_562_5,
        0.972_167_968_75,
        -0.102_294_921_875,
        0.047_607_421_875,
        -0.026_611_328_125,
        0.014_892_578_125,
        -0.008_300_781_25,
    ],
    [
        -0.029_174_804_687_5,
        0.029_296_875,
        -0.051_757_812_5,
        0.089_111_328_125,
        -0.166_503_906_25,
        0.465_087_890_625,
        0.779_785_156_25,
        -0.200_317_382_812_5,
        0.101_562_5,
        -0.058_227_539_062_5,
        0.033_081_054_687_5,
        -0.018_920_898_437_5,
    ],
    [
        -0.018_920_898_437_5,
        0.033_081_054_687_5,
        -0.058_227_539_062_5,
        0.101_562_5,
        -0.200_317_382_812_5,
        0.779_785_156_25,
        0.465_087_890_625,
        -0.166_503_906_25,
        0.089_111_328_125,
        -0.051_757_812_5,
        0.029_296_875,
        -0.029_174_804_687_5,
    ],
    [
        -0.008_300_781_25,
        0.014_892_578_125,
        -0.026_611_328_125,
        0.047_607_421_875,
        -0.102_294_921_875,
        0.972_167_968_75,
        0.137_329_101_562_5,
        -0.059_448_242_187_5,
        0.033_203_125_0,
        -0.019_653_320_312_5,
        0.010_986_328_125_0,
        0.001_708_984_375_0,
    ],
];

/// The taps of a phase.
const TAPS: usize = 12;

/// A meter for the *true peak*: the highest point of the wave, including between the samples.
///
/// A sound can rise higher between two samples than at either, and then clip when played. A sample
/// meter misses this. This meter computes four times as many points and takes the largest, as
/// ITU-R BS.1770-5 Annex 2 says. The reading is in dB TP, decibels relative to full scale.
///
/// # Examples
///
/// A tone at a quarter of the sample rate whose samples all miss its peaks:
///
/// ```
/// use tutti_buffers::{ChannelCount, Planes};
/// use tutti_dsp_dynamics::TruePeakMeter;
///
/// let tone: Vec<f32> = (0..4_800)
///     .map(|n| (core::f64::consts::FRAC_PI_2 * f64::from(n) + core::f64::consts::FRAC_PI_4).sin() as f32)
///     .collect();
/// let mut meter = TruePeakMeter::<f32>::new(ChannelCount::MONO);
/// meter.process(&Planes::mono(&tone)).unwrap();
/// // The samples peak at -3.01 dB; the true peak is 0 dB TP.
/// assert!(meter.peak().get().abs() < 0.1);
/// ```
///
/// # Accuracy
///
/// A reading is low by at most `20 log10 cos(pi f / 4)` for a tone at `f` times the sample rate:
/// 0.69 dB at half the rate. It uses the standard's example filter at every sample rate.
///
/// The meter keeps the largest value since the last [`reset`](Self::reset). A NaN is ignored. An
/// infinity reads about 6165 dB TP until the next reset.
// The standard's 12.04 dB of attenuation is for integer arithmetic and is not needed in floating
// point. The standard's coefficients assume 48 kHz, and it says a meter at 96 kHz would be met by
// two times oversampling and one at 192 kHz or more by an oversampled rate of at least 192 kHz; this
// crate's reading is that four times is on the safe side at every rate, so the meter takes no rate.
#[derive(Clone, Debug)]
pub struct TruePeakMeter<F: Float> {
    width: ChannelCount,
    /// The last `TAPS - 1` input frames of each channel, newest first.
    history: Box<[[F; TAPS - 1]]>,
    peaks: Box<[F]>,
}

impl<F: Float> TruePeakMeter<F> {
    /// Creates a meter of `width` channels that has read nothing.
    ///
    /// It allocates, so do not call it from the audio thread.
    ///
    /// See [`TruePeakMeter`] for an example.
    #[must_use]
    pub fn new(width: ChannelCount) -> Self {
        Self {
            width,
            history: vec![[F::ZERO; TAPS - 1]; width.count()].into_boxed_slice(),
            peaks: vec![F::ZERO; width.count()].into_boxed_slice(),
        }
    }

    /// Returns the number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.width
    }

    /// Forgets the peak and the filters' history. It does not allocate.
    pub fn reset(&mut self) {
        self.peaks.fill(F::ZERO);
        self.history.fill([F::ZERO; TAPS - 1]);
    }

    /// Returns the largest true peak of any channel since the last reset, in dB TP.
    ///
    /// Silence reads `-inf`.
    ///
    /// See [`TruePeakMeter`] for an example.
    #[must_use]
    pub fn peak(&self) -> Db {
        decibels(self.peaks.iter().fold(F::ZERO, |max, &p| max.max(p)))
    }

    /// Returns the largest true peak of `channel`, or `None` if there is no such channel.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::{ChannelCount, ChannelIndex};
    /// use tutti_dsp_dynamics::TruePeakMeter;
    ///
    /// let meter = TruePeakMeter::<f32>::new(ChannelCount::MONO);
    /// assert!(meter.channel_peak(ChannelIndex::new(0).unwrap()).is_some());
    /// assert!(meter.channel_peak(ChannelIndex::new(1).unwrap()).is_none());
    /// ```
    #[must_use]
    pub fn channel_peak(&self, channel: ChannelIndex) -> Option<Db> {
        self.peaks.get(channel.get()).map(|&p| decibels(p))
    }

    /// Measures `input`. It does not allocate.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch::Input`] if `input` does not have the meter's channels. Nothing is
    /// measured then.
    ///
    /// See [`TruePeakMeter`] for an example.
    pub fn process(&mut self, input: &Planes<'_, F>) -> Result<(), BlockMismatch> {
        if input.channels() != self.width {
            return Err(BlockMismatch::Input {
                expected: self.width,
                found: input.channels(),
            });
        }
        let taps: [[F; TAPS]; 4] = PHASES.map(|phase| phase.map(F::from_design));
        let channels = self.history.iter_mut().zip(&mut self.peaks);
        for (c, (history, peak)) in channels.enumerate() {
            for &x in input.plane(c) {
                // The newest frame first: the frame `k` back is the filter's tap `k`.
                let mut line = [F::ZERO; TAPS];
                line[0] = x;
                line[1..].copy_from_slice(history);
                history.copy_within(..TAPS - 2, 1);
                history[0] = x;
                for phase in &taps {
                    let y: F = phase
                        .iter()
                        .zip(&line)
                        .fold(F::ZERO, |sum, (&t, &v)| sum + t * v);
                    *peak = peak.max(y.abs());
                }
            }
        }
        Ok(())
    }
}

/// The amplitude `peak` in dB TP.
fn decibels<F: Float>(peak: F) -> Db {
    Db::from_amplitude(tutti_units::Amplitude::clamped(peak.into()))
}

#[cfg(test)]
mod tests;
