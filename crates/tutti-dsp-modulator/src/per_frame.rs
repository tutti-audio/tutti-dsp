// What the per-frame paths share: the chunk a signal of the channels is computed into, and the
// check of whether a frame's offset moved.

/// The frames computed at a time. The carrier or the gain of a chunk is computed once, in frame
/// order, and each channel then takes it: what a frame reads depends on the frames before it alone,
/// so the order over channels and chunks does not change a bit.
pub(crate) const CHUNK: usize = 64;

/// The offset of the last frame, so that a frame that repeats it designs nothing. It starts at 0,
/// the offset of the control as it stands.
pub(crate) struct LastOffset(u64);

impl LastOffset {
    pub(crate) fn new() -> Self {
        Self(0.0f64.to_bits())
    }

    /// Whether `offset` differs in its bits from the last one, which it becomes.
    #[inline]
    pub(crate) fn moved_to(&mut self, offset: f64) -> bool {
        let bits = offset.to_bits();
        let moved = bits != self.0;
        self.0 = bits;
        moved
    }
}
