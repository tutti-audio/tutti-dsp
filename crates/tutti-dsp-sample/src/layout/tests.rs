use super::*;

fn frames(n: usize) -> Samples {
    Samples::new(n)
}

fn span(start: usize, end: usize) -> Range<Samples> {
    frames(start)..frames(end)
}

fn fade(n: usize) -> Crossfade {
    Crossfade {
        frames: NonZeroUsize::new(n).unwrap(),
        law: FadeLaw::EqualPower,
    }
}

fn looped(start: usize, end: usize) -> Loop {
    Loop::new(span(start, end)).unwrap()
}

/// A loop has at least one frame, and its crossfade is no longer than it.
#[test]
fn a_loop_without_a_frame_or_with_a_longer_fade_is_refused() {
    for (start, end) in [(5, 5), (6, 5)] {
        assert_eq!(
            Loop::new(span(start, end)),
            Err(LoopError::Empty {
                start: frames(start),
                end: frames(end)
            })
        );
    }
    assert!(looped(10, 14).with_crossfade(fade(4)).is_ok());
    assert_eq!(
        looped(10, 14).with_crossfade(fade(5)),
        Err(LoopError::CrossfadeLongerThanLoop {
            crossfade: frames(5),
            length: frames(4)
        })
    );
}

/// The region lies in the sample, the loop ends in the region, and a sample is below `2^32`
/// frames.
#[test]
fn a_region_or_a_loop_outside_is_refused() {
    let whole = SampleLayout::new(frames(20)).unwrap();
    assert_eq!(
        SampleLayout::new(frames(0)),
        Err(LayoutError::EmptyRegion {
            start: frames(0),
            end: frames(0)
        })
    );
    assert!(SampleLayout::new(frames(u32::MAX as usize)).is_ok());
    let long = frames(u32::MAX as usize + 1);
    assert_eq!(
        SampleLayout::new(long),
        Err(LayoutError::TooLong { frames: long })
    );
    assert_eq!(
        whole.with_region(span(4, 4)),
        Err(LayoutError::EmptyRegion {
            start: frames(4),
            end: frames(4)
        })
    );
    assert!(whole.with_region(span(19, 20)).is_ok());
    assert_eq!(
        whole.with_region(span(0, 21)),
        Err(LayoutError::RegionPastSample {
            end: frames(21),
            frames: frames(20)
        })
    );
    let region = whole.with_region(span(8, 16)).unwrap();
    let mode = |start, end| LoopMode::Continuous(looped(start, end));
    assert!(region.with_loop(mode(0, 16)).is_ok());
    assert!(region.with_loop(mode(0, 9)).is_ok());
    assert_eq!(
        region.with_loop(mode(0, 17)),
        Err(LayoutError::LoopPastRegion {
            loop_end: frames(17),
            end: frames(16)
        })
    );
    assert_eq!(
        region.with_loop(mode(0, 8)),
        Err(LayoutError::LoopBeforeRegion {
            loop_end: frames(8),
            start: frames(8)
        })
    );
    // A region shrunk under a loop is refused too.
    let looping = whole.with_loop(mode(4, 12)).unwrap();
    assert!(looping.with_region(span(0, 11)).is_err());
}

/// A crossfade has as many frames before its loop, in the direction of play, as it is long:
/// before the loop's stored start forward, after its stored end in reverse.
#[test]
fn a_crossfade_without_a_lead_in_is_refused() {
    let faded =
        |start, end, n| LoopMode::UntilRelease(looped(start, end).with_crossfade(fade(n)).unwrap());
    let whole = SampleLayout::new(frames(20)).unwrap();
    assert!(whole.with_loop(faded(4, 12, 4)).is_ok());
    assert_eq!(
        whole.with_loop(faded(4, 12, 5)),
        Err(LayoutError::NoLeadIn {
            crossfade: frames(5),
            available: frames(4)
        })
    );
    let reverse = whole.with_direction(Direction::Reverse).unwrap();
    assert!(reverse.with_loop(faded(0, 12, 8)).is_ok());
    assert_eq!(
        reverse.with_loop(faded(0, 12, 9)),
        Err(LayoutError::NoLeadIn {
            crossfade: frames(9),
            available: frames(8)
        })
    );
    let forward = whole.with_loop(faded(8, 20, 8)).unwrap();
    assert_eq!(
        forward.with_direction(Direction::Reverse),
        Err(LayoutError::NoLeadIn {
            crossfade: frames(8),
            available: frames(0)
        })
    );
}
