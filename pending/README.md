# pending

Code of the earlier builds that has not landed in a crate of this workspace. Nothing here is
compiled. Each item has its destination in `design/DESIGN.md` (the coordinator's design reference);
the level that takes one starts from it.

| Path | Items | Destination (DESIGN.md) | Tests |
|---|---|---|---|
| `section/` | `OnePole`, `OnePoleState`, `ring_frames` (the finished one-pole code, with its bench, its allocation test and its README) | `tutti-dsp-section`, level 2: `OnePole`, `OnePoleState`, `OnePole::ring` (section 4, 8.1) | 20 unit (17 `OnePole` and `OnePoleState`, 3 `ring_frames`), 1 allocation test (shared with `Follower`), the doc examples of its files |
| `dynamics/` | `Follower` | `tutti-dsp-dynamics`, level 4: `Follower` over `OnePole` (section 8.1) | 10 unit, 1 doc |
| `block.rs` | `expect_key` | `tutti-dsp-dynamics` (calls `Block::check_frames` only for a key with channels) | 9 (one file for the five items) |
| `block.rs` | `tick_channels` | `tutti-dsp-delay-line`, or a zip of the input and output planes there | (shared) |
| `block.rs` | `BlockMismatch`, `expect_widths`, `expect_output`, `all_finite` | dropped: `Block::check_channels`, `check_output`, `check_frames` and `BlockMismatch` are in tutti-buffers; `all_finite` is inlined per runner (DESIGN.md 3.4). Delete the file when `expect_key` and `tick_channels` have left. | (shared) |
| `newton.rs` | `NEWTON_CAP`, `newton`, `newton_warm` | `tutti-dsp-nonlinear` (Zavalishin 6.5) | 6 |
| `key_levels.rs` | `key_levels` | `tutti-dsp-dynamics`, into `Detector` | 3 |
| `bs1770_loudness.rs` | `ChannelWeight`, `ChannelWeights`, `ChannelWeightError`, `channel_weights` | `tutti-dsp-dynamics`, module `loudness` | 7 |
| `control_rate.rs` | `COEFF_INTERVAL`, `GAIN_RAMP` | dropped by DESIGN.md 8.2: they become `Runner` arguments (10.5); kept until `tutti-dsp-section` writes `Runner` | 2 |

The doc examples of `section/` and `dynamics/` name `tutti_dsp_section` and `tutti_dsp_dynamics`;
those of the other files name `tutti_dsp_core`, which no longer exists: rename to the destination
crate when moved. `newton.rs`, `key_levels.rs` and `bs1770_loudness.rs` need `tutti-buffers`;
`bs1770_loudness.rs` also `thiserror`.

Not yet built from the monolith: `tutti-dsp-analysis` has the spectral features, novelty, bands,
sequence, `rms` and `parabolic_peak`; `mel`, `dct`, `mfcc`, `viterbi`, `beat` and the correlator
are left for its next round.
