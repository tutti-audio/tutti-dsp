# pending

Code of the earlier builds that has not landed in a crate of this workspace. Nothing here is
compiled. Each item has its destination in `design/DESIGN.md` (the coordinator's design reference);
the level that takes one starts from it.

Every parked item has moved into its crate; nothing is parked now. The monolith's `mel`, `dct`,
`mfcc`, `viterbi`, `beat` and correlator are in `tutti-dsp-analysis` (the correlator behind its `fft`
feature); nothing of the monolith's analysis code is left to build.
