use core::num::NonZeroUsize;

use super::*;
use crate::{ShapeError, paging};

fn page(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).unwrap()
}

/// A page is a power of two of frames, a sample has a channel, and its pages are counted.
#[test]
fn a_shape_refuses_what_has_no_pages() {
    let shape = |frames, channels, frames_a_page| {
        PageShape::new(Samples::new(frames), channels, page(frames_a_page)).err()
    };
    assert_eq!(
        shape(10, ChannelCount::MONO, 12),
        Some(ShapeError::PageFrames(12))
    );
    assert_eq!(
        shape(10, ChannelCount::EMPTY, 16),
        Some(ShapeError::NoChannels)
    );
    assert_eq!(
        shape(usize::MAX, ChannelCount::MONO, 1),
        Some(ShapeError::TooLarge)
    );
    assert_eq!(shape(0, ChannelCount::MONO, 16), None);
}

/// The swap that puts page `number`, filled with `value`, into `slot`.
fn swap(shape: PageShape, slot: u32, number: u32, value: i16) -> Swap<i16> {
    let mut page = Page::new(shape);
    page.start(number);
    page.plane_mut(0).unwrap().fill(value);
    Swap {
        slot,
        page: Some(page),
    }
}

/// A page sent to a second slot is still found once the first is emptied, and a swap that is not
/// of these slots comes back as it went.
#[test]
fn a_page_in_a_second_slot_is_still_found() {
    let shape = PageShape::new(Samples::new(64), ChannelCount::MONO, page(16)).unwrap();
    let (_, mut slots) = paging::<i16>(shape, page(2), 0);
    let answer = slots.install(swap(shape, 0, 0, 1));
    assert!(answer.page().is_none());
    drop(slots.install(swap(shape, 1, 0, 3)));
    let answer = slots.install(Swap {
        slot: 0,
        page: None,
    });
    assert_eq!(
        answer.page().map(Page::frames),
        Some(Samples::new(0)..Samples::new(16))
    );
    assert_eq!(slots.get(0, 5), Some(3));

    // A slot there is not, and a page of another shape.
    let stray = slots.install(swap(shape, 2, 1, 4));
    assert_eq!((stray.slot(), stray.page().is_some()), (2, true));
    let other = PageShape::new(Samples::new(64), ChannelCount::MONO, page(8)).unwrap();
    let stray = slots.install(swap(other, 1, 0, 5));
    assert_eq!((stray.slot(), stray.page().is_some()), (1, true));
    assert_eq!(slots.get(0, 5), Some(3));
    assert_eq!(slots.get(0, 20), None);
}
