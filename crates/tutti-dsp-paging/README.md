# tutti-dsp-paging

Playing a sample too long to keep in memory: pages of its frames kept in a fixed number of slots, and a planner that says which page to load into which slot.

`paging` makes the two ends for one sample, cut as a `PageShape` says. `Slots`, for the side that reads, takes a `Swap` that puts a page into a slot or empties it, answers with what the slot had, and is the `FrameAccess` that `tutti-dsp-sample`'s `read_along` reads; a frame in no slot is absent. `Planner`, for the side that loads, is told the spans of frames wanted, those about to sound first and then each target to keep loaded, and gives one step at a time: a page to fill and send, or a slot to empty. A slot has at most one unanswered swap.

Nothing is shared between threads: swaps and answers are moved by any queue that keeps their order. The crate does no I/O, starts no thread and knows no transport. Only `paging` and `Page::new` allocate. It is `no_std` with `alloc`.
