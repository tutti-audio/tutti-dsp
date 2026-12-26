use super::*;
use crate::{ChannelTimesError, NoteTimesError};
use tutti_buffers::MAX_CHANNELS;
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_music::NoteValue;
use tutti_units::Samples;
use tutti_units::{Amplitude, Gain};

fn max_delay(seconds: f64) -> DelayTime {
    DelayTime::new(Seconds::new(seconds)).unwrap()
}

fn width(n: usize) -> ChannelCount {
    ChannelCount::clamped(n)
}

/// `v` as signed gains.
fn gains(v: &[f64]) -> Vec<Gain> {
    v.iter().map(|&w| Gain::new(w)).collect()
}

/// `DelayTime` keeps the range-checked shape: `new` refuses what is not a longest delay (not finite,
/// not above zero, past the cap: a finite 1e30 s among them) and never clamps; `Seconds` round-trips.
#[test]
fn a_delay_time_keeps_the_range_checked_shape() {
    tutti_test_support::range_contract::check_range_contract(
        &tutti_test_support::range_contract::RangeContract {
            new: DelayTime::new,
            get: DelayTime::get,
            valid: &[
                Seconds::new(1e-9),
                Seconds::new(0.004),
                Seconds::new(2.0),
                DelayTime::CAP,
            ],
            invalid: &[
                Seconds::ZERO,
                Seconds::new(-0.004),
                Seconds::new(f64::NAN),
                Seconds::new(f64::INFINITY),
                Seconds::new(f64::NEG_INFINITY),
                Seconds::new(10.000_001),
                Seconds::new(1e30),
            ],
        },
    );
    assert_eq!(DelayTime::default().get(), Seconds::new(2.0));
}

/// A line holds `ceil(time * rate)` frames, from the exact product (0.1 s at 48 kHz is 4800, where
/// the `f32` nearest 0.1 would make 4801), at least one, and never more than the guard against an
/// absurd rate.
#[test]
fn a_delay_time_is_a_line_of_the_exact_ceiling_of_its_frames() {
    let rate = |hz| SampleRate::new(hz).unwrap();
    let frames = |s: f64, hz: f64| max_delay(s).frames(rate(hz)).get();
    assert_eq!(frames(0.1, 48_000.0), 4_800);
    assert_eq!(
        (
            frames(0.004, 1_000.0),
            frames(0.004_1, 1_000.0),
            frames(1e-9, 1_000.0)
        ),
        (4, 5, 1)
    );
    assert_eq!(frames(10.0, 192_000.0), 1_920_000);
    assert_eq!(frames(10.0, 1e12), 1 << 24, "an absurd rate saturates");
}

/// A routing refuses what it cannot hold: a matrix of the wrong length, a weight that is not finite
/// (it would survive the scaling, `inf / inf` being NaN, and poison the loop for good) and a row that
/// sums past 1; and it keeps what it is given.
#[test]
fn a_routing_refuses_what_it_cannot_hold() {
    let w2 = ChannelCount::STEREO;
    assert_eq!(
        FeedbackRouting::new(w2, &gains(&[0.0, 1.0, 1.0])),
        Err(FeedbackRoutingError::Length {
            width: 2,
            expected: 4,
            got: 3
        })
    );
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let error = FeedbackRouting::new(w2, &gains(&[0.0, 0.5, bad, 0.0])).unwrap_err();
        assert!(
            matches!(
                error,
                FeedbackRoutingError::NotFinite {
                    row: 1,
                    column: 0,
                    ..
                }
            ),
            "{bad}: {error:?}"
        );
    }
    assert_eq!(
        FeedbackRouting::new(w2, &gains(&[0.0, 0.7, 0.9, 0.3])),
        Err(FeedbackRoutingError::Row {
            row: 1,
            sum: Amplitude::new(1.2).unwrap()
        })
    );
    let kept = FeedbackRouting::new(w2, &gains(&[0.25, -0.75, 0.5, 0.5])).unwrap();
    assert_eq!(kept.weight(0, 0), Gain::new(0.25));
    assert_eq!(kept.weight(0, 1), Gain::new(-0.75));
    assert_eq!(kept.weight(1, 0), Gain::new(0.5));
    assert_eq!(kept.width(), w2);
    assert_eq!(
        kept.weight(2, 0),
        Gain::SILENT,
        "a channel the routing does not have"
    );
    assert_eq!(kept.weight(0, MAX_CHANNELS), Gain::SILENT);
}

/// `normalized` is the one saturation: a row past 1 is scaled down to sum to 1 with its weights'
/// ratios kept, and a row within 1 is left alone.
#[test]
fn a_normalized_routing_scales_a_row_past_one_and_no_other() {
    let r = FeedbackRouting::normalized(ChannelCount::STEREO, &gains(&[1.5, -0.5, 0.25, 0.25]))
        .unwrap();
    assert!((r.weight(0, 0).get() - 0.75).abs() < 1e-15);
    assert!((r.weight(0, 1).get() + 0.25).abs() < 1e-15);
    assert_eq!(
        (r.weight(1, 0), r.weight(1, 1)),
        (Gain::new(0.25), Gain::new(0.25))
    );
    assert!(FeedbackRouting::normalized(ChannelCount::STEREO, &gains(&[1.0])).is_err());
}

/// The presets are what their names say: the swap crosses left and right, a ring feeds each channel
/// from the one before it (the first from the last), none is silent, and a mono ring has nobody to
/// feed from.
#[test]
fn the_routing_presets_are_what_their_names_say() {
    let swap = FeedbackRouting::swap();
    assert_eq!(swap.width(), ChannelCount::STEREO);
    assert_eq!(
        [(0, 0), (0, 1), (1, 0), (1, 1)].map(|(to, from)| swap.weight(to, from)),
        [Gain::SILENT, Gain::UNITY, Gain::UNITY, Gain::SILENT]
    );
    let ring = FeedbackRouting::ring(width(4));
    for to in 0..4 {
        for from in 0..4 {
            let want = if from == (to + 3) % 4 {
                Gain::UNITY
            } else {
                Gain::SILENT
            };
            assert_eq!(ring.weight(to, from), want, "to {to}, from {from}");
        }
    }
    assert!(FeedbackRouting::none(width(6)).is_none());
    assert!(!swap.is_none());
    assert!(FeedbackRouting::ring(ChannelCount::MONO).is_none());
}

/// A routing is for one width, and the layout says so: a routing for another width is refused, and a
/// layout's default is the swap at width 2 and none at any other.
#[test]
fn a_layout_takes_a_routing_for_its_own_width_and_defaults_by_its_width() {
    let stereo = DelayLayout::new(ChannelCount::STEREO, max_delay(1.0)).unwrap();
    assert_eq!(*stereo.routing(), FeedbackRouting::swap());
    for n in [1, 3, 6] {
        let layout = DelayLayout::new(width(n), max_delay(1.0)).unwrap();
        assert!(layout.routing().is_none(), "{n} channels");
    }
    assert_eq!(
        stereo.with_routing(FeedbackRouting::ring(width(3))),
        Err(FeedbackRoutingError::Width {
            routing: 3,
            delay: 2
        }
        .into())
    );
    let ring = DelayLayout::new(width(3), max_delay(1.0))
        .unwrap()
        .with_routing(FeedbackRouting::ring(width(3)))
        .unwrap();
    assert!(!ring.routing().is_none());
}

/// Channel times refuse a time that is not one, and the layout refuses a set that does not fit it: a
/// count that is not one for each channel past the first, and a time past the longest delay.
#[test]
fn channel_times_refuse_what_is_not_a_time_and_what_does_not_fit() {
    let s = Seconds::new;
    for bad in [-0.1, f64::NAN, f64::INFINITY] {
        let error = ChannelTimes::try_from(&[s(0.1), s(bad)][..]).unwrap_err();
        assert!(
            matches!(error, ChannelTimesError::NotATime { channel: 2, .. }),
            "{bad}"
        );
    }
    assert_eq!(
        ChannelTimes::try_from(&vec![s(0.1); MAX_CHANNELS][..]),
        Err(ChannelTimesError::TooMany {
            count: MAX_CHANNELS,
            max: MAX_CHANNELS - 1
        })
    );
    let times = ChannelTimes::try_from(&[s(0.0), s(0.5)][..]).unwrap();
    assert_eq!(times.fixed(), &[s(0.0), s(0.5)]);
    assert!(!times.is_linked());
    assert!(ChannelTimes::default().is_linked());

    let layout = |n| DelayLayout::new(width(n), max_delay(1.0)).unwrap();
    assert_eq!(
        layout(2).with_times(times),
        Err(DelayLayoutError::TimesLength {
            width: 2,
            expected: 1,
            got: 2
        })
    );
    assert_eq!(layout(3).with_times(times).unwrap().times(), &times);
    let past = ChannelTimes::try_from(&[s(1.5)][..]).unwrap();
    assert_eq!(
        layout(2).with_times(past),
        Err(DelayLayoutError::TimePast {
            channel: 1,
            time: s(1.5),
            max: s(1.0)
        })
    );
    // A time exactly the longest is a time.
    assert!(
        layout(2)
            .with_times(ChannelTimes::try_from(&[s(1.0)][..]).unwrap())
            .is_ok()
    );
    assert!(layout(5).with_times(ChannelTimes::linked()).is_ok());
}

/// Notes are for every channel or one for each: a different count is refused at the width it misses,
/// and no notes at all, or more than a bus, never make a `NoteTimes`.
#[test]
fn note_times_fit_the_width_they_are_built_for() {
    let quarter = NoteDuration::QUARTER;
    let half = NoteDuration::new(NoteValue::HALF);
    assert_eq!(NoteTimes::try_from(&[][..]), Err(NoteTimesError::Empty));
    assert_eq!(
        NoteTimes::try_from(&[quarter; MAX_CHANNELS + 1][..]),
        Err(NoteTimesError::TooMany {
            count: MAX_CHANNELS + 1,
            max: MAX_CHANNELS
        })
    );
    let both = NoteTimes::try_from(&[quarter, half][..]).unwrap();
    assert_eq!(both.notes(), &[quarter, half]);
    assert_eq!(
        (both.channel_note(0), both.channel_note(1)),
        (quarter, half)
    );
    let all = NoteTimes::linked(half);
    assert_eq!((all.channel_note(0), all.channel_note(7)), (half, half));
    let layout = |n| DelayLayout::new(width(n), max_delay(1.0)).unwrap();
    assert_eq!(
        layout(3).with_notes(both),
        Err(DelayLayoutError::NotesLength { width: 3, got: 2 })
    );
    assert_eq!(layout(2).with_notes(both).unwrap().notes(), &both);
    assert!(layout(6).with_notes(all).is_ok());
}

/// A layout holds its seconds and its notes together, in whichever order they are set: a running
/// delay reads the one its sync says.
#[test]
fn a_layout_holds_its_seconds_and_its_notes_together() {
    let times = ChannelTimes::try_from(&[Seconds::new(0.25)][..]).unwrap();
    let notes =
        NoteTimes::try_from(&[NoteDuration::QUARTER, NoteDuration::new(NoteValue::HALF)][..])
            .unwrap();
    let base = DelayLayout::new(ChannelCount::STEREO, max_delay(1.0)).unwrap();
    let a = base.with_times(times).unwrap().with_notes(notes).unwrap();
    let b = base.with_notes(notes).unwrap().with_times(times).unwrap();
    assert_eq!(a, b);
    assert_eq!((a.times(), a.notes()), (&times, &notes));
    assert_eq!(a.max_delay(), max_delay(1.0));
    assert_eq!(a.interpolation(), InterpolationMode::Linear);
    assert_eq!(
        a.with_interpolation(InterpolationMode::CubicHermite)
            .interpolation(),
        InterpolationMode::CubicHermite
    );
}

/// The delay controls' default is no delay and no recirculation, free of the tempo.
#[test]
fn the_default_controls_are_no_delay_and_no_feedback() {
    let c = DelayControls::default();
    assert_eq!(c.sync, DelaySync::Free);
    assert_eq!(c.time, Seconds::ZERO);
    assert_eq!((c.feedback.get(), c.cross_feedback.get()), (0.0, 0.0));
    assert_eq!(DELAY_SLEW, 0.125);
}

/// The layout's ceiling is the loop at the stable gain through the longest line, to the trips after
/// which an input of one sign adds under the floor, whatever the controls and signals do. A cubic
/// layout's is its limit's: a pass keeps at most 0.9975 and reads 1288 frames past the line.
#[test]
fn the_layout_tail_is_the_ceiling_over_every_control() {
    let rate = SampleRate::new(8_000.0).unwrap();
    let tail = |mode| {
        DelayLayout::new(ChannelCount::MONO, max_delay(1.0))
            .unwrap()
            .with_interpolation(mode)
            .tail(rate, TAIL_FLOOR)
    };
    // ceil(ln(1e-3 (1 - 0.99)) / ln 0.99) = 1146 trips and the first echo, each the line and its spread.
    let want = Tail::Finite(Samples::new(1_147 * 8_002));
    assert_eq!(tail(InterpolationMode::Linear), want);
    assert_eq!(tail(InterpolationMode::Nearest), want);
    // p = (3 + 0.99) / 4: 1.25 * 0.9975^5243 / 0.0025 is the first at 0.001. The line, the cubic
    // read's frame, the two of a read and the window.
    assert_eq!(
        tail(InterpolationMode::CubicHermite),
        Tail::Finite(Samples::new(5_244 * (8_000 + 1 + 2 + 1_288)))
    );
}

/// A delay holds [`MAX_CHANNELS`] channels and no more: the widest is made and takes settings, and
/// one channel past it is refused where the layout is made.
#[test]
fn a_layout_past_the_widest_delay_is_refused() {
    let rate = tutti_units::SampleRate::HZ_48000;
    let widest = DelayLayout::new(width(MAX_CHANNELS), max_delay(0.01)).unwrap();
    let mut delay = crate::Delay::<f32>::new(&widest, rate, Samples::new(16));
    delay.retarget(&crate::DelayControls::DEFAULT, None);
    delay.jump_to_target();
    assert_eq!(delay.width(), width(MAX_CHANNELS));
    assert_eq!(
        DelayLayout::new(width(MAX_CHANNELS + 1), max_delay(0.01)),
        Err(DelayLayoutError::Width {
            width: MAX_CHANNELS + 1
        })
    );
}
