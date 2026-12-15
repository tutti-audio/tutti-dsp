# tutti-dsp-spectrum

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](../../Cargo.toml)

Types for spectrograms: a table of values with one row per time frame and one column per frequency bin (or pitch class, cepstral coefficient or filterbank band). The kind of column is part of the type, so a table of pitch classes cannot be passed where a table of frequency bins is expected, and a frame index cannot be used as a column index. A row is one frame.

A `Spectrum` is one frame, a borrowed run of columns; a `GridView` or an owned `Grid` is frames by columns, row-major in one slice, with a concrete `Rows` iterator over its frames. `FrameIndex` and `FrameCount`, `ColumnIndex` and `ColumnCount` are separate types, so `grid[(column, frame)]` does not compile. The axes are `Bin`, `PitchClass` (twelve columns by construction), `Coefficient` and `Band`. `magnitude` and `phase` read a `Complex` bin with `libm`, and `ColumnCount::<Bin>::of_real_dft` is the number of bins of a transform of a real signal.

```rust
use tutti_dsp_spectrum::{Bin, ColumnCount, ColumnIndex, FrameCount, FrameIndex, Grid};

let mut grid = Grid::<f32, Bin>::filled(0.0, FrameCount::new(2), ColumnCount::new(4));
*grid.get_mut(FrameIndex::new(1), ColumnIndex::new(3)).unwrap() = 1.0;
let peaks: Vec<f32> = grid.rows().map(|row| row.iter().copied().fold(0.0, f32::max)).collect();
assert_eq!(peaks, [0.0, 1.0]);
```

The crate is `no_std` (with `alloc` for the owned grid), has no `unsafe`, builds for `wasm32-unknown-unknown`, and depends on [`tutti-units`](https://github.com/tutti-audio/tutti-units), `libm`, `thiserror` and `num-complex`. `tutti-units` is a git dependency pinned by revision until it is on crates.io.

## Minimum Rust version

Requires Rust 1.100 or later. The minimum is raised only in a minor release.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
