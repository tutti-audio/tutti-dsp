use tutti_units::Drive;

// The legal ranges of the inputs the clamped designs of the analog filters move into.

/// The lowest drive the clamped designs reach: 0, a drive that mutes the input. A drive is never
/// negative.
pub const MIN_DRIVE: Drive = Drive::new(0.0);

/// The highest drive the clamped designs reach: 1000, 60 dB into the loop. An engineering choice:
/// past it a saturator is a hard clip, and a drive the float cannot take (infinite, or beyond
/// `f32`) would put an infinity into the filter's state on the first frame.
pub const MAX_DRIVE: Drive = Drive::new(1000.0);

/// `drive` moved into [`MIN_DRIVE`] up to [`MAX_DRIVE`]; NaN reads as [`Drive::UNITY`].
///
/// # Examples
///
/// ```
/// use tutti_dsp_analog_filter::{MAX_DRIVE, MIN_DRIVE, clamp_drive};
/// use tutti_units::Drive;
///
/// assert_eq!(clamp_drive(Drive::new(1e9)), MAX_DRIVE);
/// assert_eq!(clamp_drive(Drive::new(-2.0)), MIN_DRIVE);
/// assert_eq!(clamp_drive(Drive::new(f64::NAN)), Drive::UNITY);
/// assert_eq!(clamp_drive(Drive::new(2.5)), Drive::new(2.5));
/// ```
#[must_use]
pub fn clamp_drive(drive: Drive) -> Drive {
    if drive.get().is_nan() {
        Drive::UNITY
    } else {
        drive.clamp(MIN_DRIVE, MAX_DRIVE)
    }
}
