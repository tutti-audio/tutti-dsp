//! Acoustic measurements of a recorded or rendered note, and published figures of real
//! instruments to set them against. The physical models on the branch `instruments` are tested with
//! it; it is never published.
//!
//! - [`partials()`](fn@partials) tracks a note's partials through a short-time Fourier transform (Julius O.
//!   Smith, *Spectral Audio Signal Processing*, "Sinusoidal Peak Interpolation") and fits each
//!   one's decay with one straight line in dB, or two that meet at a knee.
//! - [`inharmonicity`] fits `B` of a stiff string to their frequencies.
//! - [`spectral_centroid`], [`attack_time`], [`t20`] and [`contact_time`] are the other figures of
//!   a note.
//! - [`reference`](mod@reference) holds measured figures of pianos, each with its source.
//!
//! A signal begins at its note's onset: what comes before the onset is cut off by the caller.

#![forbid(unsafe_code)]

mod fit;
mod measures;
mod partials;
pub mod reference;

pub use fit::{DecayFit, Line, line, two_lines};
pub use measures::{attack_time, contact_time, spectral_centroid, t20};
pub use partials::{Inharmonicity, Level, Partial, inharmonicity, partials};
