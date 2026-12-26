use tutti_units::Drive;

// The legal ranges of the inputs the clamped designs of the analog filters move into.

/// The lowest drive: 0, which mutes the input.
pub const MIN_DRIVE: Drive = Drive::new(0.0);

/// The highest drive: 1000, which is 60 dB.
///
/// Past that a saturator only clips, and an infinite drive would put an infinity into the filter's
/// state.
pub const MAX_DRIVE: Drive = Drive::new(1000.0);

/// Returns `drive` moved into [`MIN_DRIVE`] to [`MAX_DRIVE`]. NaN gives [`Drive::UNITY`].
///
/// # Examples
///
/// ```
/// use tutti_dsp_analog_filter::{MAX_DRIVE, MIN_DRIVE, clamp_drive};
/// use tutti_units::Drive;
///
/// assert_eq!(clamp_drive(Drive::new(2.5)), Drive::new(2.5));
/// assert_eq!(clamp_drive(Drive::new(1e9)), MAX_DRIVE);
/// assert_eq!(clamp_drive(Drive::new(-2.0)), MIN_DRIVE);
/// assert_eq!(clamp_drive(Drive::new(f64::NAN)), Drive::UNITY);
/// ```
#[must_use]
pub fn clamp_drive(drive: Drive) -> Drive {
    if drive.get().is_nan() {
        Drive::UNITY
    } else {
        drive.clamp(MIN_DRIVE, MAX_DRIVE)
    }
}
