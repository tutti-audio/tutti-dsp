use super::*;
use tutti_units::SampleRate;

/// The grid is 16 frames, 1/3 ms at 48 kHz: the delay the docs of a swept control promise.
#[test]
fn the_grid_is_sixteen_frames_a_third_of_a_millisecond_at_48_khz() {
    assert_eq!(COEFF_INTERVAL, Samples::new(16));
    let seconds = COEFF_INTERVAL.to_seconds(SampleRate::HZ_48000).get();
    assert!((seconds - 1.0 / 3000.0).abs() < 1e-12, "{seconds}");
}

/// A gain ramp is 5 ms: 240 frames at 48 kHz, 960 at 192 kHz, rounded up to a whole frame at a
/// rate it does not divide.
#[test]
fn a_gain_ramp_is_five_milliseconds_rounded_up_to_a_frame() {
    assert_eq!(
        GAIN_RAMP.to_samples_ceil(SampleRate::HZ_48000),
        Samples::new(240)
    );
    assert_eq!(
        GAIN_RAMP.to_samples_ceil(SampleRate::HZ_192000),
        Samples::new(960)
    );
    assert_eq!(
        GAIN_RAMP.to_samples_ceil(SampleRate::HZ_44100),
        Samples::new(221)
    );
}
