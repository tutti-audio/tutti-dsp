/// Whether a filter keeps what is below its cutoff or what is above it.
///
/// A low-pass takes the top off a sound, and a high-pass takes the bottom off. The *cutoff* is the
/// frequency where one turns into the other.
///
/// The gain at the far ends depends on the design, not on this type.
///
/// # Examples
///
/// ```
/// use tutti_dsp_lti::Lti;
/// use tutti_dsp_recursive_design::{Butterworth, FilterType, Order};
/// use tutti_units::{Hz, SampleRate};
///
/// let low = Butterworth::new(FilterType::LowPass, Order::new(2).unwrap());
/// let high = Butterworth::new(FilterType::HighPass, Order::new(2).unwrap());
/// assert_eq!(low.filter_type(), FilterType::LowPass);
/// assert_ne!(low, high);
/// assert!(high.design(Hz::new(1_000.0), SampleRate::HZ_48000).unwrap().is_stable());
/// ```
///
/// A high-pass is the low-pass with `s` replaced by `1 / s` (Zavalishin, *The Art of VA Filter
/// Design*, section 2.10).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum FilterType {
    /// Keeps the frequencies below the cutoff.
    LowPass,
    /// Keeps the frequencies above the cutoff.
    HighPass,
}
