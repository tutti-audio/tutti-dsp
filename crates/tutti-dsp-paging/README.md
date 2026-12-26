# tutti-dsp-paging

Playing samples too long to keep in memory: pages of their frames kept in a fixed number of slots, and a planner that says which page to load into which slot.

`paging` makes the two ends for one sample, cut as a `PageShape` says. `Slots`, for the side that reads, takes a `Swap` that puts a page into a slot or empties it, answers with what the slot had, and is the `FrameAccess` that `tutti-dsp-sample`'s reader reads; a frame in no slot is absent. `Planner`, for the side that loads, is told the spans of frames wanted, those about to sound first and then each target to keep loaded, and gives one step at a time: a page to fill and send, or a slot to empty. A slot has at most one unanswered swap.

For a voice that plays one sample after another, `Window` is 32 slots made once that take pages of any sample, and `WindowPlanner` plans them. A page (`AnyPage`) is up to 64 KiB of `i16`, `I24`, `i32` or `f32`, and says which sample and which frames it has. `Window::view` reads one sample through the window, over the part of it that stays in memory, so that `SampleReader::read_from` reads the whole.

An instrument says with `StreamSettings` how much of each sample stays in memory (its `Lead`) and how many files stay open, and a voice gives a late frame by `LateFade`: a slide to silence over 64 frames and a fade back over 64. Behind the `serde` feature the settings are saved and read.

Nothing is shared between threads: swaps and answers are moved by any queue that keeps their order. The crate does no I/O, starts no thread and knows no transport. Only `paging`, `Page::new` and `AnyPage::new` allocate. It is `no_std` with `alloc`.
