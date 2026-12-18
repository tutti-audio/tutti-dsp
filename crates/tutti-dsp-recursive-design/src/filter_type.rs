/// Whether a filter passes the frequencies below its cutoff or those above it.
///
/// The high-pass is the low-pass under the substitution `s -> 1 / s` (after Zavalishin, *The Art
/// of VA Filter Design*, section 2.10, "LP to HP substitution"). The gain at DC and at Nyquist
/// belongs to each design, not to the type: a Butterworth or Chebyshev II low-pass has gain 1 at DC
/// at every order, and a Chebyshev I or elliptic one has `-ripple` dB there for an even order.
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
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum FilterType {
    /// Passes frequencies below the cutoff.
    LowPass,
    /// Passes frequencies above the cutoff.
    HighPass,
}
