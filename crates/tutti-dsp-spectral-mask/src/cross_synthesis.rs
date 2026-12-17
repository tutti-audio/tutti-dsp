//! Spectral cross-synthesis: the spectral envelope of a modulator imposed on a carrier, frame by
//! frame.
//!
//! The method is the one J. O. Smith, *Spectral Audio Signal Processing* ("Cross-Synthesis")
//! prints. Take the STFT of the carrier and the modulator, find the spectral envelope of each
//! frame, divide the carrier's frame by its own envelope (which flattens it) and multiply the
//! flattened frame by the modulator's envelope. The envelope is the one of "Spectral Envelope by
//! the Cepstral Windowing Method": the real cepstrum of the log magnitude, truncated to the
//! quefrencies under a cutoff (the [`Lifter`]) and transformed back, so the log envelope is the
//! low-quefrency part of the log magnitude. A frame's bins are scaled by
//! `E_m[k] / E_c[k]`, the ratio of the two envelopes ([`EnvelopeTransfer`]), and
//! [`CrossSynthesizer`] runs that on audio inside an [`Stft`](tutti_dsp_stft::Stft).
//!
//! The envelope of the output frame is the modulator's: the liftering is linear and keeps what it
//! kept, so the log envelope of `C E_m / E_c` is `ln E_m`.

mod synthesizer;
#[cfg(test)]
mod tests;
mod transfer;

pub use synthesizer::CrossSynthesizer;
pub use transfer::{CrossSynthesisError, EnvelopeTransfer, Lifter};
