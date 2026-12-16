/// What a prototype filter passes: the lowpass or the highpass of Smith, *Introduction to Digital
/// Filters* ("Recursive Digital Filter Design"). The highpass is the lowpass under `s -> 1 / s`
/// (Zavalishin, *The Art of VA Filter Design*, "Lowpass to highpass").
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Response {
    /// Passes below the cutoff: a gain of 1 at DC for an odd order.
    LowPass,
    /// Passes above the cutoff: a gain of 1 at Nyquist for an odd order.
    HighPass,
}
