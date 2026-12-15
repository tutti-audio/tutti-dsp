# Releasing

The crates of this repository depend on `tutti-units` and `tutti-buffers`, which are git dependencies until they are published, and crates.io refuses a crate with a git dependency. Release order: `tutti-units` (and the crates it names), then `tutti-buffers`, then the crates here in dependency order (release-plz does the last step: `tutti-dsp-core` first, then each level above it).
