# pending

Code of the earlier builds that has not landed in a crate of this workspace. Nothing here is
compiled. Each item has its destination in `design/DESIGN.md` (the coordinator's design reference);
the level that takes one starts from it.

Every parked item has moved into its crate; nothing is parked now.

Not yet built from the monolith: `tutti-dsp-analysis` has the spectral features, novelty, bands,
sequence, `rms` and `parabolic_peak`; `mel`, `dct`, `mfcc`, `viterbi`, `beat` and the correlator
are left for its next round.
