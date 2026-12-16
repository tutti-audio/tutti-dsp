# pending

Code of the earlier builds that has not landed in a crate of this workspace. Nothing here is
compiled. Each item has its destination in `design/DESIGN.md` (the coordinator's design reference);
the level that takes one starts from it.

| Path | Items | Destination (DESIGN.md) | Tests |
|---|---|---|---|
| `dynamics/` | `Follower` | `tutti-dsp-dynamics`, level 4: `Follower` over `OnePole` (section 8.1) | 10 unit, 1 doc |
| `block.rs` | `expect_key` | `tutti-dsp-dynamics` (calls `Block::check_frames` only for a key with channels) | 6 (one file for the four items) |
| `block.rs` | `BlockMismatch`, `expect_widths`, `expect_output`, `all_finite` | dropped: `Block::check_channels`, `check_output`, `check_frames` and `BlockMismatch` are in tutti-buffers; `all_finite` is inlined per filter (DESIGN.md 3.4). `tick_channels` is dropped too: `Filter`, `Comb` and `Delay` each loop over the planes of `Block::split` themselves (the loop is two lines, and a runner that resets a channel after the block, ramps its coefficient or couples its channels cannot use a shared closure). Delete the file when `expect_key` has left. | (shared) |
| `newton.rs` | `NEWTON_CAP`, `newton`, `newton_warm` | `tutti-dsp-nonlinear` (Zavalishin 6.5) | 6 |
| `key_levels.rs` | `key_levels` | `tutti-dsp-dynamics`, into `Detector` | 3 |
| `bs1770_loudness.rs` | `ChannelWeight`, `ChannelWeights`, `ChannelWeightError`, `channel_weights` | `tutti-dsp-dynamics`, module `loudness` | 7 |

`DelayLine::add` (the waveguide's injection into a frame already in the line) is left out of
`tutti-dsp-delay-line` until `tutti-dsp-waveguide` is built; it is additive then, and it must feed
`x - x` into the line's non-finite accumulator as `push` does, or an injected NaN is missed by
`is_finite`.

The doc examples of `dynamics/` name `tutti_dsp_section` and `tutti_dsp_dynamics`;
those of the other files name `tutti_dsp_core`, which no longer exists: rename to the destination
crate when moved. `newton.rs`, `key_levels.rs` and `bs1770_loudness.rs` need `tutti-buffers`;
`bs1770_loudness.rs` also `thiserror`.

Not yet built from the monolith: `tutti-dsp-analysis` has the spectral features, novelty, bands,
sequence, `rms` and `parabolic_peak`; `mel`, `dct`, `mfcc`, `viterbi`, `beat` and the correlator
are left for its next round.
