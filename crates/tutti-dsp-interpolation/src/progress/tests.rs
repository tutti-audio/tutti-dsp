use super::*;

#[test]
fn a_fractional_length_arrives_on_the_frame_that_passes_it() {
    let mut p = FrameProgress::new(SampleSpan::clamped(2.5));
    assert_eq!(p.advance(Samples::new(2)), Samples::new(2));
    assert!(!p.has_arrived());
    assert_eq!(p.advance(Samples::new(5)), Samples::new(1));
    assert!(p.has_arrived());
    assert_eq!(p.get().get(), 1.0);
}

#[test]
fn progress_is_the_share_of_the_length_stepped() {
    let mut p = FrameProgress::new(SampleSpan::clamped(8.0));
    assert_eq!(p.get().get(), 0.0);
    p.advance(Samples::new(2));
    assert_eq!(p.get().get(), 0.25);
}

#[test]
fn a_length_of_no_frames_is_one_frame() {
    let mut p = FrameProgress::new(SampleSpan::NEUTRAL);
    assert_eq!(p.advance(Samples::new(3)), Samples::new(1));
    assert!(p.has_arrived());
}
