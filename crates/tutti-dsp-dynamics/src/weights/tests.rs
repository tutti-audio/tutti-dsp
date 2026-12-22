use tutti_buffers::{AmbisonicFormat, AmbisonicOrder, ChannelCount, Speaker, SpeakerArrangement};
use tutti_units::{Azimuth, Elevation};

use super::*;

/// Table 4's edges: 1.41 needs |elevation| < 30 (open) and 60 <= |azimuth| <= 120 (closed), on
/// either side. A `<=` on the elevation or an open azimuth range moves one of these rows.
#[test]
fn table_4_edges_are_closed_on_azimuth_and_open_on_elevation() {
    let weight_of = |azimuth: f64, elevation: f64| {
        ChannelWeight::from(Direction::new(
            Azimuth::new(azimuth),
            Elevation::new(elevation).unwrap(),
        )) == ChannelWeight::Surround
    };
    for sign in [1.0f64, -1.0] {
        assert!(weight_of(sign * 60.0, 0.0), "60 is inside");
        assert!(weight_of(sign * 120.0, 0.0), "120 is inside");
        assert!(!weight_of(sign * 59.9, 0.0), "59.9 is outside");
        assert!(!weight_of(sign * 120.1, 0.0), "120.1 is outside");
        assert!(weight_of(sign * 90.0, 29.9), "elevation 29.9 is inside");
        assert!(!weight_of(sign * 90.0, 30.0), "elevation 30 is outside");
        assert!(weight_of(sign * 90.0, -29.9), "elevation -29.9 is inside");
        assert!(!weight_of(sign * 90.0, -30.0), "elevation -30 is outside");
    }
}

/// A set of weights reads as a slice and iterates by reference, in channel order.
#[test]
fn the_weights_are_a_slice_in_channel_order() {
    let weights = ChannelWeights::new([
        ChannelWeight::Unity,
        ChannelWeight::Silent,
        ChannelWeight::Surround,
    ])
    .unwrap();
    let as_ref: &[ChannelWeight] = weights.as_ref();
    assert_eq!(as_ref, weights.as_slice());
    let mut powers = Vec::new();
    for weight in &weights {
        powers.push(weight.power());
    }
    assert_eq!(powers, [1.0, 0.0, 1.41]);
}

/// A quad given as VST3 spells it (`FL FR SL SR`) is the system's M+-135 backs, which weigh 1.0.
#[test]
fn a_quads_side_speakers_stand_for_its_backs_and_weigh_one() {
    let vst3_quad = SpeakerArrangement::new([
        Speaker::FrontLeft,
        Speaker::FrontRight,
        Speaker::SideLeft,
        Speaker::SideRight,
    ])
    .unwrap();
    let weights = channel_weights(&ChannelMap::from(vst3_quad)).unwrap();
    assert!(
        weights
            .as_slice()
            .iter()
            .all(|&w| w == ChannelWeight::Unity),
        "{weights:?}"
    );
}

/// Table 5: a 5.1's side speakers (M+-110) weigh 1.41, its front three 1.0 and its LFE nothing.
#[test]
fn a_51_weighs_its_sides_141_and_its_lfe_nothing() {
    let weights = channel_weights(&SoundSystem::Surround51.into()).unwrap();
    use ChannelWeight::{Silent, Surround, Unity};
    // FL FR FC LFE SL SR
    assert_eq!(
        weights.as_slice(),
        &[Unity, Unity, Unity, Silent, Surround, Surround]
    );
    assert_eq!(Surround.power(), 1.41);
}

/// A 7.1's rear speakers (M+-135) and a 7.1.4's upper speakers weigh 1.0, as Table 5 lists.
#[test]
fn a_714s_backs_and_uppers_weigh_one() {
    let weights = channel_weights(&SoundSystem::Surround714.into()).unwrap();
    let surround = weights
        .as_slice()
        .iter()
        .filter(|&&w| w == ChannelWeight::Surround)
        .count();
    assert_eq!(surround, 2, "only the two side speakers: {weights:?}");
}

/// Every standard system has a weight for every channel: its set of speakers is the set that
/// `channel_weights` weighs, so none is refused.
#[test]
fn every_sound_system_is_weighed_channel_for_channel() {
    for system in SoundSystem::ALL {
        let weights = channel_weights(&system.into()).unwrap_or_else(|e| panic!("{system:?}: {e}"));
        assert_eq!(
            weights.as_slice().len(),
            system.channels().count(),
            "{system:?}"
        );
    }
}

/// Ambisonics, numbered channels, an unnamed speaker and no channel have no angle to weigh.
#[test]
fn ambisonic_and_unplaced_maps_are_refused() {
    let discrete = ChannelMap::Discrete(ChannelCount::from(3));
    assert_eq!(
        channel_weights(&discrete),
        Err(ChannelWeightError::Unplaced {
            channels: ChannelCount::from(3)
        })
    );
    let ambisonic = ChannelMap::from(AmbisonicFormat::ambix(AmbisonicOrder::new(1).unwrap()));
    assert_eq!(
        channel_weights(&ambisonic),
        Err(ChannelWeightError::Ambisonic)
    );
    let unnamed = SpeakerArrangement::new([Speaker::FrontLeft, Speaker::Unassigned]).unwrap();
    assert_eq!(
        channel_weights(&unnamed.into()),
        Err(ChannelWeightError::Unplaced {
            channels: ChannelCount::STEREO
        })
    );
    assert_eq!(
        channel_weights(&ChannelMap::EMPTY),
        Err(ChannelWeightError::Unplaced {
            channels: ChannelCount::EMPTY
        })
    );
}

/// A set of weights has at least one channel.
#[test]
fn no_channel_is_no_set_of_weights() {
    assert!(ChannelWeights::new([]).is_none());
    assert_eq!(
        ChannelWeights::new([ChannelWeight::Surround])
            .unwrap()
            .as_slice(),
        &[ChannelWeight::Surround]
    );
}
