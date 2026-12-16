//! The helpers the tests of this crate share that name its types.

/// The amplitude of the sinusoid at `frequency` in `signal`'s frames from `from` on, by the DFT at
/// that frequency: exact when the frames hold whole cycles of it, and the sinusoid is the only
/// component that does (every other component then sums to nothing).
pub(crate) fn amplitude_at(
    signal: &[f64],
    from: usize,
    frequency: f64,
    rate: tutti_units::SampleRate,
) -> f64 {
    let window = &signal[from..];
    let w = core::f64::consts::TAU * frequency / rate.get();
    // `dtft` counts from the first frame it is given, which is a phase and not a magnitude.
    2.0 * tutti_dsp_fixtures::dtft_magnitude(window, w) / window.len() as f64
}
