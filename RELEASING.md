# Releasing

The crates of this repository depend on `tutti-units`, a git dependency until it is published, and crates.io refuses a crate with a git dependency. Release order: `tutti-units` (and the crates it names), then the crates here in dependency order (release-plz does the last step: the level-0 crates, then each level above them).
