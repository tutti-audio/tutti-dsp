# pending

Modules of the first level-0 build that belong to a crate of a later level. They are not in the
workspace and are not compiled here. Each is the redone code with its tests as they were at
`tutti-dsp-core`; the level that takes one starts from it.

| File | Items | Destination | Tests |
|---|---|---|---|
| `block.rs` | `BlockMismatch`, `expect_widths`, `expect_output` | superseded: tutti-buffers 894eb1a has `Block::check_channels`, `check_output`, `check_frames` and `BlockMismatch`; delete these when a family adopts them | 9 (one file for the five items) |
| `block.rs` | `expect_key` | the dynamics crate, its only users | (shared) |
| `block.rs` | `tick_channels` | the delay crate (comb, Karplus-Strong, waveguide use it), or replaced there by a zip of the input and output planes | (shared) |
| `block.rs` | `all_finite` | candidate to drop: a runner can inline `iter().all(|v| v.is_finite())` | (shared) |
| `lti.rs` | `Lti`, `TAIL_FLOOR` | the filter crate | 4 |
| `newton.rs` | `NEWTON_CAP`, `newton`, `newton_warm` | the filter crate | 6 |
| `key_levels.rs` | `key_levels` | the dynamics crate | 3 |
| `bs1770_loudness.rs` | `ChannelWeight`, `ChannelWeights`, `ChannelWeightError`, `channel_weights` | the dynamics crate | 7 |
| `rms.rs` | `rms` | the analysis crate | 5 |
| `parabolic_peak.rs` | `ParabolicPeak`, `parabolic_peak` | the analysis crate | 3 |
| `control_rate.rs` | `COEFF_INTERVAL`, `GAIN_RAMP` | candidate to drop: decide with the level-1 code | 2 |

`block.rs` needs `tutti-buffers`, `tutti-units` and `thiserror`; its tests are one file of 9 tests for the five items together. `lti.rs` needs `num-complex` and `tutti-buffers`; `newton.rs` `tutti-buffers`; `key_levels.rs`
`tutti-buffers`; `bs1770_loudness.rs` `tutti-buffers`, `tutti-units` and `thiserror`; `rms.rs`
`tutti-buffers`, `tutti-units` and `libm`; `parabolic_peak.rs` `tutti-buffers`;
`control_rate.rs` `tutti-units`. The tests of `key_levels.rs` and `rms.rs` use only those crates.
Their doc examples name `tutti_dsp_core`, which no longer exists: rename it to the destination crate.
