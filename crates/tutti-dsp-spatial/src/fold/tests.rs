use tutti_buffers::{
    AmbisonicFormat, AmbisonicNormalization, AmbisonicOrder, AmbisonicOrdering, ChannelIndex,
    Planes, PlanesMut, SoundSystem, SpeakerArrangement,
};
use tutti_dsp_fixtures::noise;
use tutti_units::{Azimuth, Direction, Elevation};

use super::*;
use crate::Harmonics;
use Speaker::*;
use tutti_dsp_fixtures::render;

/// `-3 dB` as BS.775 writes it, `1/√2`.
const M: f64 = core::f64::consts::FRAC_1_SQRT_2;

fn system(system: SoundSystem) -> ChannelMap {
    ChannelMap::from(system)
}

fn speakers(list: &[Speaker]) -> ChannelMap {
    ChannelMap::Speakers(SpeakerArrangement::new(list.iter().copied()).unwrap())
}

fn fold(src: &ChannelMap, dst: &ChannelMap) -> Fold<f64> {
    Fold::between(src, dst).expect("a fold")
}

fn channel(n: usize) -> ChannelIndex {
    ChannelIndex::new(n).unwrap()
}

/// The coefficients of output `o`: `(source, gain)` pairs.
fn row(f: &Fold<f64>, o: usize) -> Vec<(usize, f64)> {
    f.contributions(channel(o))
        .unwrap()
        .map(|(c, g)| (c.get(), g))
        .collect()
}

/// One frame folded by the definition: output `o` is the sum of its row's gains times the source
/// samples, from the row's first term on, a row of no term being silence.
fn fold_frame<F: Float>(fold: &Fold<F>, src: &[F], dst: &mut [F]) {
    for (o, out) in dst.iter_mut().enumerate() {
        let mut terms = fold.contributions(channel(o)).unwrap();
        *out = match terms.next() {
            None => F::ZERO,
            Some((c, g)) => terms.fold(g * src[c.get()], |acc, (c, g)| acc + g * src[c.get()]),
        };
    }
}

/// The response of output `o` to a unit impulse on each source channel: one gain a source channel.
fn response(f: &Fold<f64>, o: usize) -> Vec<f64> {
    let (s, d) = (f.inputs().count(), f.outputs().count());
    (0..s)
        .map(|k| {
            let mut frame = vec![0.0; s];
            frame[k] = 1.0;
            let mut out = vec![f64::NAN; d];
            fold_frame(f, &frame, &mut out);
            out[o]
        })
        .collect()
}

fn near(got: f64, want: f64, what: &str) {
    assert!((got - want).abs() < 1e-15, "{what}: {got}, want {want}");
}

/// The standard systems of more than one channel.
const SYSTEMS: [SoundSystem; 10] = [
    SoundSystem::Stereo,
    SoundSystem::Quad,
    SoundSystem::Surround50,
    SoundSystem::Surround51,
    SoundSystem::Surround70,
    SoundSystem::Surround71,
    SoundSystem::Surround512,
    SoundSystem::Surround514,
    SoundSystem::Surround712,
    SoundSystem::Surround714,
];

/// The gain of `speaker` into the left (`side` 0) or right (`side` 1) channel of an ITU-R BS.775
/// downmix, Annex 4, Table 2 of BS.775-2 (read in the Recommendation's 2006 text): `L = FL + 0.707 C + 0.707 Ls`, `R = FR + 0.707 C + 0.707 Rs`, the LFE left out;
/// carried on to the other speakers by the rule that every other speaker goes to the front on its
/// side, and one on the centre line to both, at `0.707` (-3 dB).
fn bs775_stereo(speaker: Speaker, side: usize) -> f64 {
    match (speaker, side) {
        (LowFrequency, _) => 0.0,
        (FrontLeft, 0) | (FrontRight, 1) => 1.0,
        (FrontLeft | FrontRight, _) => 0.0,
        (s, 0) if s.is_right() => 0.0,
        (s, 1) if s.is_left() => 0.0,
        _ => M,
    }
}

/// Every system of more than one channel folds into stereo by BS.775's table, to the bit: each source
/// speaker's coefficient is the table's, and a speaker with none is absent.
#[test]
fn the_stereo_downmix_is_the_bs775_table() {
    for sys in SYSTEMS.into_iter().filter(|&s| s != SoundSystem::Stereo) {
        let list = sys.arrangement();
        let f = fold(&system(sys), &ChannelMap::STEREO);
        for side in 0..2 {
            let want: Vec<(usize, f64)> = list
                .as_slice()
                .iter()
                .enumerate()
                .map(|(c, &s)| (c, bs775_stereo(s, side)))
                .filter(|&(_, g)| g != 0.0)
                .collect();
            assert_eq!(row(&f, side), want, "{sys:?}, side {side}");
        }
        // Full scale on every channel: `1 + 2 M` on a 5.1, as the docs say, up to the wider layouts.
        assert!(sys.channels().count() > 2);
    }
    let five_one = fold(&system(SoundSystem::Surround51), &ChannelMap::STEREO);
    let mut out = [0.0; 2];
    fold_frame(&five_one, &[1.0; 6], &mut out);
    near(out[0], 1.0 + 2.0 * M, "full-scale 5.1");
}

/// Mono: one channel copies, a stereo pair averages, anything wider is the stereo fold times -3 dB (the
/// centre then lands at `2 M² = 1`), and the two rules do not meet. For a 5.1 it is BS.775-2's Table 2
/// mono row, `0.7071 L + 0.7071 R + 1.0 C + 0.5 LS + 0.5 RS`.
#[test]
fn the_mono_downmix_is_the_bs775_table() {
    let mono = ChannelMap::MONO;
    assert_eq!(response(&fold(&mono, &mono), 0), [1.0]);
    assert_eq!(response(&fold(&ChannelMap::STEREO, &mono), 0), [0.5, 0.5]);
    // 5.1 is FL FR C LFE SL SR: the front pair at M, the centre at 2 M^2, the LFE out, each surround
    // at M^2 (one side of the stereo fold, then the mono scale).
    let five_one = response(&fold(&system(SoundSystem::Surround51), &mono), 0);
    for (got, want, what) in [
        (five_one[0], M, "FL"),
        (five_one[1], M, "FR"),
        (five_one[2], 1.0, "C"),
        (five_one[3], 0.0, "LFE"),
        (five_one[4], 0.5, "SL"),
        (five_one[5], 0.5, "SR"),
    ] {
        near(got, want, what);
    }
    let quad = response(&fold(&system(SoundSystem::Quad), &mono), 0);
    for (got, want) in quad.iter().zip([M, M, 0.5, 0.5]) {
        near(*got, want, "quad");
    }
    let mut out = [0.0];
    fold_frame(&fold(&ChannelMap::STEREO, &mono), &[0.1, 0.2], &mut out);
    near(out[0], 0.15, "[0.1, 0.2]");
    let three = speakers(&[FrontLeft, FrontRight, FrontCenter]);
    fold_frame(&fold(&three, &mono), &[0.1, 0.2, 0.0], &mut out);
    near(out[0], M * 0.3, "[0.1, 0.2, 0.0]");
}

/// A destination of one channel takes the LFE at its level, and a lone LFE is copied, whatever the
/// level (it is the one channel, not a second path to it).
#[test]
fn the_lfe_joins_a_mono_mix_once_at_its_level() {
    let levels = FoldLevels {
        lfe: Some(Amplitude::new(0.5).unwrap()),
        ..FoldLevels::default()
    };
    let lone = speakers(&[LowFrequency]);
    let f = Fold::<f64>::with_levels(&lone, &ChannelMap::MONO, levels).unwrap();
    assert_eq!(row(&f, 0), [(0, 1.0)]);
    let f = Fold::<f64>::with_levels(&system(SoundSystem::Surround51), &ChannelMap::MONO, levels)
        .unwrap();
    assert_eq!(row(&f, 0)[3], (3, 0.5));
    // ... and to a stereo pair, to the front left and right each at that level.
    let f = Fold::<f64>::with_levels(
        &system(SoundSystem::Surround51),
        &ChannelMap::STEREO,
        levels,
    )
    .unwrap();
    for side in 0..2 {
        assert_eq!(row(&f, side)[2], (3, 0.5), "side {side}");
    }
}

/// The same speakers in another order is a permutation: every output a plain copy at gain exactly 1,
/// bit for bit, NaN with a payload, both zeros and the infinities included; and a map against itself is
/// the identity.
#[test]
fn the_same_speakers_in_another_order_is_a_bit_exact_permutation() {
    let (fl_fr, fr_fl) = (
        speakers(&[FrontLeft, FrontRight, FrontCenter]),
        speakers(&[FrontCenter, FrontLeft, FrontRight]),
    );
    let f = fold(&fl_fr, &fr_fl);
    assert_eq!(row(&f, 0), [(2, 1.0)]);
    assert_eq!(row(&f, 1), [(0, 1.0)]);
    assert_eq!(row(&f, 2), [(1, 1.0)]);
    assert!(!f.is_identity());
    let specials = [
        f64::from_bits(0x7ff8_0000_0000_1234),
        -0.0,
        f64::INFINITY,
        f64::from_bits(1),
        f64::MAX,
    ];
    let mut out = [0.0; 3];
    fold_frame(&f, &[specials[0], specials[1], specials[2]], &mut out);
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&out), bits(&[specials[2], specials[0], specials[1]]));

    let same = fold(&fl_fr, &fl_fr);
    assert!(same.is_identity());
    for sys in SYSTEMS {
        assert!(fold(&system(sys), &system(sys)).is_identity(), "{sys:?}");
    }
    assert!(
        Fold::<f64>::between(
            &ChannelMap::Discrete(ChannelCount::from_count(3)),
            &ChannelMap::Discrete(ChannelCount::from_count(3))
        )
        .unwrap()
        .is_identity()
    );
}

/// The rules of a speaker the destination lacks, each written out from the module docs: the speaker, the
/// destination's speakers, and the `(destination speaker, gain)` it folds to. `M` is the level of its
/// class (centre, surround, height), and a reposition is 1.
#[test]
fn every_fallback_rule_is_as_the_docs_state_it() {
    // (the missing speaker, a source of that speaker and a speaker the destination has everywhere, the
    // destination, where it goes)
    type Case = (Speaker, &'static [Speaker], &'static [(Speaker, f64)]);
    let cases: [Case; 15] = [
        // The centre into the front pair.
        (
            FrontCenter,
            &[FrontLeft, FrontRight],
            &[(FrontLeft, M), (FrontRight, M)],
        ),
        // A side surround into its counterpart the destination has, else the front on its side.
        (
            SideLeft,
            &[FrontLeft, FrontRight, BackLeft, BackRight],
            &[(BackLeft, 1.0)],
        ),
        (SideRight, &[FrontLeft, FrontRight], &[(FrontRight, M)]),
        (
            BackLeft,
            &[FrontLeft, FrontRight, SideLeft, SideRight],
            &[(SideLeft, 1.0)],
        ),
        (BackRight, &[FrontLeft, FrontRight], &[(FrontRight, M)]),
        // The back centre into the back pair, else the side pair, else the front pair.
        (
            BackCenter,
            &[FrontLeft, FrontRight, BackLeft, BackRight],
            &[(BackLeft, M), (BackRight, M)],
        ),
        (
            BackCenter,
            &[FrontLeft, FrontRight, SideLeft, SideRight],
            &[(SideLeft, M), (SideRight, M)],
        ),
        (
            BackCenter,
            &[FrontLeft, FrontRight],
            &[(FrontLeft, M), (FrontRight, M)],
        ),
        // A top-back speaker into the back, else the side, else the front on its side.
        (
            TopBackLeft,
            &[FrontLeft, FrontRight, BackLeft, BackRight],
            &[(BackLeft, M)],
        ),
        (
            TopBackLeft,
            &[FrontLeft, FrontRight, SideLeft, SideRight],
            &[(SideLeft, M)],
        ),
        (
            TopBackLeft,
            &[
                FrontLeft, FrontRight, SideLeft, SideRight, BackLeft, BackRight,
            ],
            &[(BackLeft, M)],
        ),
        (TopBackRight, &[FrontLeft, FrontRight], &[(FrontRight, M)]),
        // The top-front centre into the centre if the destination has one, else the front pair.
        (
            TopFrontCenter,
            &[FrontLeft, FrontRight, FrontCenter],
            &[(FrontCenter, M)],
        ),
        (
            TopFrontCenter,
            &[FrontLeft, FrontRight],
            &[(FrontLeft, M), (FrontRight, M)],
        ),
        // A top-front speaker into the front on its side.
        (
            TopFrontLeft,
            &[FrontLeft, FrontRight, FrontCenter],
            &[(FrontLeft, M)],
        ),
    ];
    for (missing, dst, goes) in cases {
        // The source is the missing speaker and the front pair, so no other rule applies; a front pair
        // the source has is a direct feed.
        let src = if missing == FrontCenter {
            speakers(&[FrontLeft, FrontRight, FrontCenter])
        } else {
            speakers(&[FrontLeft, FrontRight, missing])
        };
        let f = Fold::<f64>::between(&src, &speakers(dst)).unwrap();
        let destination_of = |s: Speaker| dst.iter().position(|&d| d == s).unwrap();
        for (j, &d) in dst.iter().enumerate() {
            let from_missing: Vec<(usize, f64)> =
                row(&f, j).into_iter().filter(|&(c, _)| c == 2).collect();
            let want: Vec<(usize, f64)> = goes
                .iter()
                .filter(|&&(s, _)| destination_of(s) == j)
                .map(|&(_, g)| (2, g))
                .collect();
            assert_eq!(from_missing, want, "{missing:?} into {d:?} of {dst:?}");
        }
    }
}

/// A side or rear surround whose counterpart the source lacks and the destination has is repositioned
/// at full level (5.1 to quad); the centre goes to the front pair at -3 dB and the LFE is dropped.
#[test]
fn five_one_to_quad_places_by_speaker() {
    let f = fold(&system(SoundSystem::Surround51), &system(SoundSystem::Quad));
    // 5.1: FL FR C LFE SL SR. Quad: FL FR BL BR.
    assert_eq!(row(&f, 0), [(0, 1.0), (2, M)]);
    assert_eq!(row(&f, 1), [(1, 1.0), (2, M)]);
    assert_eq!(row(&f, 2), [(4, 1.0)]);
    assert_eq!(row(&f, 3), [(5, 1.0)]);
}

/// A bare count placed through `default_for` and the ITU table agree: stereo to 5.1 is an upmix that
/// zero-fills what nothing feeds, and a mono source feeds the centre of a layout that has one and the
/// front pair of one that has not.
#[test]
fn an_upmix_zero_fills_and_a_lone_centre_feeds_the_centre() {
    let up = fold(&ChannelMap::STEREO, &system(SoundSystem::Surround51));
    assert_eq!(row(&up, 0), [(0, 1.0)]);
    assert_eq!(row(&up, 1), [(1, 1.0)]);
    for silent in 2..6 {
        assert_eq!(row(&up, silent), [], "channel {silent}");
    }
    let mut out = [9.0; 6];
    fold_frame(&up, &[0.25, 0.5], &mut out);
    assert_eq!(out, [0.25, 0.5, 0.0, 0.0, 0.0, 0.0]);

    let centre = fold(&ChannelMap::MONO, &system(SoundSystem::Surround51));
    assert_eq!(row(&centre, 2), [(0, 1.0)]);
    assert_eq!(row(&centre, 0), []);
    for dst in [ChannelMap::STEREO, system(SoundSystem::Quad)] {
        let f = fold(&ChannelMap::MONO, &dst);
        assert_eq!((row(&f, 0), row(&f, 1)), (vec![(0, 1.0)], vec![(0, 1.0)]));
    }
}

/// Numbered channels never pass through a matrix: at equal width they relabel, at another they are
/// refused, whichever end is unassigned.
#[test]
fn unassigned_channels_relabel_at_equal_width_and_are_refused_otherwise() {
    let discrete = |n| ChannelMap::Discrete(ChannelCount::from_count(n));
    let f = fold(&discrete(6), &system(SoundSystem::Surround51));
    assert!(f.is_identity());
    assert!(fold(&system(SoundSystem::Surround51), &discrete(6)).is_identity());
    assert!(fold(&discrete(5), &discrete(5)).is_identity());
    for (src, dst) in [
        (discrete(3), discrete(5)),
        (discrete(2), system(SoundSystem::Surround51)),
        (system(SoundSystem::Quad), discrete(2)),
    ] {
        assert_eq!(
            Fold::<f64>::between(&src, &dst),
            Err(FoldError::Unassigned {
                input: src.channels(),
                output: dst.channels()
            })
        );
    }
    // A speaker without a name is unassigned too.
    let partly = speakers(&[FrontLeft, FrontRight, Unassigned]);
    assert_eq!(
        Fold::<f64>::between(&partly, &ChannelMap::STEREO),
        Err(FoldError::Unassigned {
            input: ChannelCount::from_count(3),
            output: ChannelCount::STEREO
        })
    );
}

/// What cannot be placed is refused by name, never dropped: a speaker with no place, an unknown
/// position, an end of no channels, an ambisonic set against speakers.
#[test]
fn what_cannot_be_placed_is_an_error() {
    // A lone left surround into a lone centre has no place by any rule... it is one channel, a copy; a
    // pair that lacks a front has none.
    let no_front = speakers(&[SideLeft]);
    assert_eq!(
        Fold::<f64>::between(&no_front, &speakers(&[FrontCenter, FrontRight])),
        Err(FoldError::Unplaced {
            channel: channel(0),
            speaker: SideLeft
        })
    );
    let unknown = speakers(&[FrontLeft, Unknown(7), FrontRight]);
    assert_eq!(
        Fold::<f64>::between(&unknown, &ChannelMap::STEREO),
        Err(FoldError::UnknownSpeaker {
            end: FoldEnd::From,
            channel: channel(1)
        })
    );
    assert_eq!(
        Fold::<f64>::between(&ChannelMap::STEREO, &unknown),
        Err(FoldError::UnknownSpeaker {
            end: FoldEnd::To,
            channel: channel(1)
        })
    );
    assert!(fold(&unknown, &unknown).is_identity());
    assert_eq!(
        Fold::<f64>::between(&ChannelMap::EMPTY, &ChannelMap::STEREO),
        Err(FoldError::NoChannels { end: FoldEnd::From })
    );
    assert_eq!(
        Fold::<f64>::between(&ChannelMap::STEREO, &ChannelMap::EMPTY),
        Err(FoldError::NoChannels { end: FoldEnd::To })
    );
    let ambix = ChannelMap::Ambisonic(AmbisonicFormat::ambix(AmbisonicOrder::new(1).unwrap()));
    for (src, dst) in [
        (ambix, system(SoundSystem::Quad)),
        (system(SoundSystem::Quad), ambix),
        (ambix, ChannelMap::Discrete(ChannelCount::QUAD)),
    ] {
        assert_eq!(
            Fold::<f64>::between(&src, &dst),
            Err(FoldError::AmbisonicMismatch)
        );
    }
}

/// No source channel is silently dropped: every channel of every system that folds into every other
/// either feeds some output or is the LFE (omitted by rule), or the fold is refused.
#[test]
fn no_source_channel_is_silently_dropped() {
    let mut folds = 0;
    for src in SYSTEMS {
        for dst in SYSTEMS {
            let Ok(f) = Fold::<f64>::between(&system(src), &system(dst)) else {
                continue;
            };
            folds += 1;
            let fed: Vec<usize> = (0..f.outputs().count())
                .flat_map(|o| row(&f, o).into_iter().map(|(c, _)| c))
                .collect();
            for (c, speaker) in src.arrangement().as_slice().iter().enumerate() {
                let dropped = !fed.contains(&c);
                let lfe_the_destination_lacks =
                    speaker.is_lfe() && dst.arrangement().lfe_index().is_none();
                assert_eq!(
                    dropped, lfe_the_destination_lacks,
                    "{src:?} to {dst:?}: {c}"
                );
            }
        }
    }
    assert!(folds >= 90, "{folds}");
}

/// The block applier writes what the frame applier writes, to the bit, on every cut of the stream,
/// and a width it was not built for is refused with nothing written.
#[test]
fn a_block_is_the_frame_fold_on_any_cut_and_a_wrong_width_is_refused() {
    let src = system(SoundSystem::Surround714);
    let f32_fold = Fold::<f32>::between(&src, &ChannelMap::STEREO).unwrap();
    let frames = 150;
    let width = src.channels().count();
    let planar: Vec<f32> = noise(width * frames, 5).iter().map(|&v| v as f32).collect();
    let mut want = vec![0.0f32; 2 * frames];
    for n in 0..frames {
        let frame: Vec<f32> = (0..width).map(|c| planar[c * frames + n]).collect();
        let mut out = [0.0f32; 2];
        fold_frame(&f32_fold, &frame, &mut out);
        want[n] = out[0];
        want[frames + n] = out[1];
    }
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for cut in [1, 7, 64, 150] {
        let got = render(
            src.channels(),
            ChannelCount::STEREO,
            &planar,
            cut,
            |_, b| f32_fold.process(b).unwrap(),
        );
        assert_eq!(bits(&got), bits(&want), "cut {cut}");
    }

    let input = [0.0f32; 12 * 4];
    let mut output = [7.0f32; 6 * 4];
    let mut block = Block::new(
        tutti_buffers::Planes::new(&input, src.channels()).unwrap(),
        tutti_buffers::PlanesMut::new(&mut output, ChannelCount::from_count(6)).unwrap(),
    )
    .unwrap();
    assert!(f32_fold.process(&mut block).is_err());
    assert!(output.iter().all(|&v| v == 7.0));
    let mut output = [7.0f32; 2 * 4];
    let mut block = Block::new(
        tutti_buffers::Planes::new(&input[..2 * 4], ChannelCount::STEREO).unwrap(),
        tutti_buffers::PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
    )
    .unwrap();
    assert!(f32_fold.process(&mut block).is_err());
    assert!(output.iter().all(|&v| v == 7.0));
}

/// A gain is rounded once to the float of the fold: an `f32` fold's coefficient is the `f32` nearest
/// the real one, and its sums are in `f32`.
#[test]
fn the_gains_are_rounded_once_to_the_float_of_the_fold() {
    let f = Fold::<f32>::between(&system(SoundSystem::Surround51), &ChannelMap::STEREO).unwrap();
    let want = core::f32::consts::FRAC_1_SQRT_2;
    assert_eq!(
        f.contributions(channel(0)).unwrap().nth(1),
        Some((channel(2), want))
    );
    let mut out = [0.0f32; 2];
    fold_frame(&f, &[0.0, 0.0, 1.0, 0.0, 0.0, 0.0], &mut out);
    assert_eq!(out, [want; 2]);
}

/// The levels state the gain of the centre, the surround and the height, each only where its class of
/// speaker folds.
#[test]
fn levels_state_the_centre_the_surround_and_the_height_gains() {
    let levels = FoldLevels {
        centre: Amplitude::new(0.5).unwrap(),
        surround: Amplitude::new(0.25).unwrap(),
        height: Amplitude::new(0.125).unwrap(),
        lfe: None,
    };
    let f = Fold::<f64>::with_levels(
        &system(SoundSystem::Surround714),
        &ChannelMap::STEREO,
        levels,
    )
    .unwrap();
    let list = SoundSystem::Surround714.arrangement();
    for side in 0..2 {
        for (c, g) in row(&f, side) {
            let speaker = list.as_slice()[c];
            let want = match speaker {
                FrontLeft | FrontRight => 1.0,
                FrontCenter => 0.5,
                BackLeft | BackRight | SideLeft | SideRight => 0.25,
                _ => 0.125,
            };
            assert_eq!(g, want, "{speaker:?}");
        }
    }
    // A level applies only where the speaker folds: 5.1 to quad repositions the surround at unity.
    let f = Fold::<f64>::with_levels(
        &system(SoundSystem::Surround51),
        &system(SoundSystem::Quad),
        levels,
    )
    .unwrap();
    assert_eq!(row(&f, 2), [(4, 1.0)]);
    assert_eq!(row(&f, 0), [(0, 1.0), (2, 0.5)]);
}

/// `then` is the matrix product of the coefficients; an identity on either side is the other fold, and
/// widths must meet.
#[test]
fn then_is_the_matrix_product() {
    let a = fold(
        &system(SoundSystem::Surround714),
        &system(SoundSystem::Surround51),
    );
    let b = fold(&system(SoundSystem::Surround51), &ChannelMap::STEREO);
    let both = a.then(&b).unwrap();
    assert_eq!(both.inputs(), a.inputs());
    assert_eq!(both.outputs(), ChannelCount::STEREO);
    for o in 0..2 {
        for i in 0..12 {
            let want: f64 = (0..6)
                .map(|m| {
                    let get = |f: &Fold<f64>, o: usize, i: usize| {
                        f.contributions(channel(o))
                            .unwrap()
                            .find(|&(s, _)| s == channel(i))
                            .map_or(0.0, |(_, g)| g)
                    };
                    get(&b, o, m) * get(&a, m, i)
                })
                .sum();
            let got = both
                .contributions(channel(o))
                .unwrap()
                .find(|&(s, _)| s == channel(i))
                .map_or(0.0, |(_, g)| g);
            near(got, want, &format!("[{o}][{i}]"));
        }
    }
    let identity = fold(&ChannelMap::STEREO, &ChannelMap::STEREO);
    assert_eq!(b.then(&identity).unwrap(), b);
    let identity_six = fold(
        &system(SoundSystem::Surround51),
        &system(SoundSystem::Surround51),
    );
    assert_eq!(identity_six.then(&b).unwrap(), b);
    assert_eq!(
        b.then(&a),
        Err(FoldError::NotChained {
            written: ChannelCount::STEREO,
            read: ChannelCount::from_count(12)
        })
    );
}

/// A route list is the matrix: a selection, a routing, a sum and a zero-filling widening, each a few
/// routes; a route past an end, a gain that is not a number and an end of no channel are refused.
#[test]
fn a_route_list_is_the_matrix_it_names() {
    let count = ChannelCount::from_count;
    let route = |from, to, gain| Route {
        input: channel(from),
        output: channel(to),
        gain,
    };
    // The pair out of the middle of an eight-channel run.
    let select =
        Fold::<f64>::from_routes(count(8), count(2), &[route(3, 0, 1.0), route(4, 1, 1.0)])
            .unwrap();
    let mut out = [0.0; 2];
    fold_frame(&select, &[0., 1., 2., 3., 4., 5., 6., 7.], &mut out);
    assert_eq!(out, [3.0, 4.0]);
    // Two sources to one destination sum, in ascending source.
    let sum = Fold::<f64>::from_routes(
        count(3),
        count(2),
        &[route(2, 0, 0.5), route(0, 0, 2.0), route(1, 1, -1.0)],
    )
    .unwrap();
    assert_eq!(row(&sum, 0), [(0, 2.0), (2, 0.5)]);
    assert_eq!(row(&sum, 1), [(1, -1.0)]);
    // The same pair twice adds.
    let twice =
        Fold::<f64>::from_routes(count(1), count(1), &[route(0, 0, 0.25), route(0, 0, 0.5)])
            .unwrap();
    assert_eq!(row(&twice, 0), [(0, 0.75)]);
    // A widening by index zero-fills what no route reaches.
    let widen = Fold::<f64>::from_routes(
        count(3),
        count(5),
        &[route(0, 0, 1.0), route(1, 1, 1.0), route(2, 2, 1.0)],
    )
    .unwrap();
    let mut out = [9.0; 5];
    fold_frame(&widen, &[1.0, 2.0, 3.0], &mut out);
    assert_eq!(out, [1.0, 2.0, 3.0, 0.0, 0.0]);
    assert!(
        Fold::<f64>::from_routes(count(2), count(2), &[route(0, 0, 1.0), route(1, 1, 1.0)])
            .unwrap()
            .is_identity()
    );

    assert_eq!(
        Fold::<f64>::from_routes(count(2), count(2), &[route(2, 0, 1.0)]),
        Err(FoldError::NoSuchChannel {
            channel: channel(2),
            width: count(2),
            end: FoldEnd::From
        })
    );
    assert_eq!(
        Fold::<f64>::from_routes(count(2), count(2), &[route(0, 5, 1.0)]),
        Err(FoldError::NoSuchChannel {
            channel: channel(5),
            width: count(2),
            end: FoldEnd::To
        })
    );
    assert_eq!(
        Fold::<f64>::from_routes(
            count(2),
            count(2),
            &[route(0, 0, 1.0), route(1, 1, f64::NAN)]
        ),
        Err(FoldError::NotFinite { route: 1 })
    );
    assert_eq!(
        Fold::<f64>::from_routes(ChannelCount::EMPTY, count(2), &[]),
        Err(FoldError::NoChannels { end: FoldEnd::From })
    );
    // A channel of the widest a count holds is an index, not a panic.
    let wide = ChannelCount::from_count(u16::MAX);
    let far = Fold::<f32>::from_routes(wide, count(1), &[route(usize::from(u16::MAX) - 1, 0, 1.0)])
        .unwrap();
    assert_eq!(
        far.contributions(channel(0)).unwrap().next(),
        Some((channel(usize::from(u16::MAX) - 1), 1.0))
    );
}

fn format(
    order: u8,
    ordering: AmbisonicOrdering,
    normalization: AmbisonicNormalization,
) -> ChannelMap {
    ChannelMap::Ambisonic(
        AmbisonicFormat::new(AmbisonicOrder::new(order).unwrap(), ordering, normalization).unwrap(),
    )
}

fn acn(order: u8, normalization: AmbisonicNormalization) -> ChannelMap {
    format(order, AmbisonicOrdering::Acn, normalization)
}

/// The scale over SN3D of ACN harmonic `n` in `normalization`, from the harmonics themselves: N3D by its
/// definition, MaxN by the peak of the harmonic over a one-degree grid of the sphere (which is at most
/// the true peak), FuMa MaxN with W at -3 dB.
fn measured_scale(normalization: AmbisonicNormalization, n: usize) -> f64 {
    use AmbisonicNormalization::*;
    static PEAKS: std::sync::OnceLock<[f64; 16]> = std::sync::OnceLock::new();
    let degree = n.isqrt();
    match normalization {
        Sn3d => 1.0,
        N3d => ((2 * degree + 1) as f64).sqrt(),
        MaxN | FuMa => {
            let peaks = PEAKS.get_or_init(|| {
                let sn3d = AmbisonicFormat::ambix(AmbisonicOrder::new(3).unwrap());
                let mut peaks = [0.0f64; 16];
                for az in -180..180 {
                    for el in -90..=90 {
                        let d = Direction::new(
                            Azimuth::new(f64::from(az)),
                            Elevation::new(f64::from(el)).unwrap(),
                        );
                        let h = Harmonics::new(sn3d, d).unwrap();
                        for (peak, y) in peaks.iter_mut().zip(h.as_slice()) {
                            *peak = peak.max(y.abs());
                        }
                    }
                }
                peaks
            });
            let maxn = 1.0 / peaks[n];
            if normalization == FuMa && n == 0 {
                maxn * M
            } else {
                maxn
            }
        }
        Sn2d | N2d => unreachable!("no full-sphere scale"),
    }
}

/// A conversion between full-sphere normalizations multiplies each harmonic by the ratio of the two
/// scales measured from the harmonics, in any order of the pair, at every order.
#[test]
fn each_normalization_pair_converts_by_the_ratio_of_the_measured_scales() {
    use AmbisonicNormalization::*;
    for from in [Sn3d, N3d, MaxN, FuMa] {
        for to in [Sn3d, N3d, MaxN, FuMa] {
            let f = fold(&acn(3, from), &acn(3, to));
            for n in 0..16 {
                let want = measured_scale(to, n) / measured_scale(from, n);
                let got = row(&f, n);
                assert_eq!(got.len(), 1);
                assert_eq!(got[0].0, n);
                assert!(
                    (got[0].1 - want).abs() < 1.5e-3 * want,
                    "{from:?} to {to:?} harmonic {n}: {} against {want}",
                    got[0].1
                );
            }
        }
    }
    // SN3D to N3D is exactly sqrt(2 l + 1) by degree: 1, 3, 5, 7 under the root.
    let f = fold(&acn(3, Sn3d), &acn(3, N3d));
    for (n, degree) in (0..16).zip([0, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3]) {
        near(
            row(&f, n)[0].1,
            f64::from(2 * degree + 1).sqrt(),
            "SN3D to N3D",
        );
    }
}

/// Furse-Malham's channels are `W X Y Z R S T U V K L M N O P Q`; each is the ACN harmonic of its name
/// (degree and index: X is (1, 1), Y (1, -1), Z (1, 0), R (2, 0), S (2, 1), T (2, -1), U (2, 2), V (2,
/// -2), K (3, 0), L (3, 1), M (3, -1), N (3, 2), O (3, -2), P (3, 3), Q (3, -3), ACN `l² + l + m`), and
/// the conversion to AmbiX reorders to them and undoes the FuMa scale.
#[test]
fn fuma_channels_are_the_acn_harmonics_of_their_names() {
    use AmbisonicNormalization::*;
    let named: [(i32, i32); 16] = [
        (0, 0),
        (1, 1),
        (1, -1),
        (1, 0),
        (2, 0),
        (2, 1),
        (2, -1),
        (2, 2),
        (2, -2),
        (3, 0),
        (3, 1),
        (3, -1),
        (3, 2),
        (3, -2),
        (3, 3),
        (3, -3),
    ];
    let to_ambix = fold(&format(3, AmbisonicOrdering::FuMa, FuMa), &acn(3, Sn3d));
    let to_fuma = fold(&acn(3, Sn3d), &format(3, AmbisonicOrdering::FuMa, FuMa));
    for (k, &(l, m)) in named.iter().enumerate() {
        let harmonic = usize::try_from(l * l + l + m).unwrap();
        let r = row(&to_ambix, harmonic);
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].0, k, "{harmonic}");
        // The gain is the inverse of the FuMa scale of that harmonic.
        assert!((r[0].1 * measured_scale(FuMa, harmonic) - 1.0).abs() < 1.5e-3);
        let back = row(&to_fuma, k);
        assert_eq!(back[0].0, harmonic);
        near(back[0].1 * r[0].1, 1.0, "round trip");
    }
    // First order, the one everybody knows: W X Y Z is ACN 0 3 1 2.
    let first = fold(&format(1, AmbisonicOrdering::FuMa, Sn3d), &acn(1, Sn3d));
    assert_eq!(
        (0..4).map(|j| row(&first, j)[0].0).collect::<Vec<_>>(),
        [0, 2, 3, 1]
    );
}

/// An order above the destination's is dropped and an order it has beyond the source's is silent; a
/// format against itself is the identity; a 2D normalization converts only to itself.
#[test]
fn ambisonic_orders_narrow_widen_and_the_2d_scales_convert_only_to_themselves() {
    use AmbisonicNormalization::*;
    let narrow = fold(&acn(3, Sn3d), &acn(1, Sn3d));
    assert_eq!(narrow.outputs(), ChannelCount::QUAD);
    for j in 0..4 {
        assert_eq!(row(&narrow, j), [(j, 1.0)]);
    }
    let widen = fold(&acn(1, Sn3d), &acn(2, Sn3d));
    for j in 0..9 {
        assert_eq!(row(&widen, j), if j < 4 { vec![(j, 1.0)] } else { vec![] });
    }
    assert!(fold(&acn(2, N3d), &acn(2, N3d)).is_identity());
    assert!(fold(&acn(2, Sn2d), &acn(2, Sn2d)).is_identity());
    // A 2D to 2D conversion of another order only narrows or widens.
    assert_eq!(row(&fold(&acn(2, Sn2d), &acn(1, Sn2d)), 3), [(3, 1.0)]);
    for (a, b) in [(Sn2d, Sn3d), (Sn3d, N2d), (Sn2d, N2d), (N2d, MaxN)] {
        assert_eq!(
            Fold::<f64>::between(&acn(1, a), &acn(1, b)),
            Err(FoldError::PlanarNormalization {
                input: a,
                output: b
            }),
            "{a:?} to {b:?}"
        );
    }
}

/// One format under test and the harmonics of its channels, as `(degree, index)` in channel order.
struct Listed {
    name: String,
    map: ChannelMap,
    fuma: bool,
    channels: Vec<(i32, i32)>,
}

/// The harmonic of a Furse-Malham channel letter.
fn lettered(letter: char) -> (i32, i32) {
    match letter {
        'W' => (0, 0),
        'X' => (1, 1),
        'Y' => (1, -1),
        'Z' => (1, 0),
        'R' => (2, 0),
        'S' => (2, 1),
        'T' => (2, -1),
        'U' => (2, 2),
        'V' => (2, -2),
        'K' => (3, 0),
        'L' => (3, 1),
        'M' => (3, -1),
        'N' => (3, 2),
        'O' => (3, -2),
        'P' => (3, 3),
        'Q' => (3, -3),
        _ => unreachable!("no such channel"),
    }
}

/// Furse-Malham's gain over SN3D: MaxN with `W` at -3 dB (D. Malham, "Higher order Ambisonic
/// systems").
fn fuma_over_sn3d(harmonic: (i32, i32)) -> f64 {
    match (harmonic.0, harmonic.1.abs()) {
        (0, 0) => M,
        (1, _) | (2 | 3, 0) => 1.0,
        (2, _) => 2.0 / 3f64.sqrt(),
        (3, 1) => (45.0f64 / 32.0).sqrt(),
        (3, 2) => 3.0 / 5f64.sqrt(),
        (3, 3) => (8.0f64 / 5.0).sqrt(),
        _ => unreachable!("Furse-Malham stops at third order"),
    }
}

/// AmbiX of orders 1 to 3, and every Furse-Malham format of those orders. The letters of each are the
/// table of "The AMB Ambisonic File Format" (R. Dobson,
/// <http://dream.cs.bath.ac.uk/researchdev/wave-ex/bformat.html>), by horizontal and vertical order; equal orders are
/// the full-sphere B-format.
fn listed_formats() -> Vec<Listed> {
    let order = |n| AmbisonicOrder::new(n).unwrap();
    let amb = [
        (1, 0, "WXY"),
        (1, 1, "WXYZ"),
        (2, 0, "WXYUV"),
        (2, 1, "WXYZUV"),
        (2, 2, "WXYZRSTUV"),
        (3, 0, "WXYUVPQ"),
        (3, 1, "WXYZUVPQ"),
        (3, 2, "WXYZRSTUVPQ"),
        (3, 3, "WXYZRSTUVKLMNOPQ"),
    ];
    let mut formats: Vec<Listed> = amb
        .iter()
        .map(|&(h, v, letters)| Listed {
            name: format!("FuMa ({h}, {v})"),
            map: ChannelMap::Ambisonic(AmbisonicFormat::fuma_mixed(order(h), order(v)).unwrap()),
            fuma: true,
            channels: letters.chars().map(lettered).collect(),
        })
        .collect();
    for n in 1..=3 {
        formats.push(Listed {
            name: format!("AmbiX {n}"),
            map: ChannelMap::Ambisonic(AmbisonicFormat::ambix(order(n))),
            fuma: false,
            // ACN order: the degrees ascending, the indices ascending within each.
            channels: (0..=i32::from(n))
                .flat_map(|l| (-l..=l).map(move |m| (l, m)))
                .collect(),
        });
    }
    formats
}

/// The channel of `dst` that channel `k` of `src` feeds, and its gain, or `None` when `dst` does not
/// store that harmonic.
fn fed(src: &Listed, dst: &Listed, k: usize) -> Option<(usize, f64)> {
    let harmonic = src.channels[k];
    let j = dst.channels.iter().position(|&h| h == harmonic)?;
    let over_sn3d = |f: &Listed| {
        if f.fuma {
            fuma_over_sn3d(harmonic)
        } else {
            1.0
        }
    };
    Some((j, over_sn3d(dst) / over_sn3d(src)))
}

/// Every pair of AmbiX, B-format and mixed-order formats of orders 1 to 3: an input of one channel
/// comes out on the one channel that stores its harmonic, at the ratio of the two scales, and nowhere
/// when the destination does not store it.
#[test]
fn one_component_comes_out_on_its_own_channel_of_every_format() {
    let formats = listed_formats();
    for src in &formats {
        for dst in &formats {
            let pair = format!("{} to {}", src.name, dst.name);
            let f = fold(&src.map, &dst.map);
            assert_eq!(f.inputs().count(), src.channels.len(), "{pair}");
            assert_eq!(f.outputs().count(), dst.channels.len(), "{pair}");
            for k in 0..src.channels.len() {
                let mut input = vec![0.0; src.channels.len()];
                input[k] = 1.0;
                let mut output = vec![f64::NAN; dst.channels.len()];
                let mut block = Block::new(
                    Planes::new(&input, f.inputs()).unwrap(),
                    PlanesMut::new(&mut output, f.outputs()).unwrap(),
                )
                .unwrap();
                f.process(&mut block).unwrap();
                let want = fed(src, dst, k);
                for (j, &got) in output.iter().enumerate() {
                    let gain = match want {
                        Some((to, gain)) if to == j => gain,
                        _ => 0.0,
                    };
                    near(got, gain, &format!("{pair}, input {k}, output {j}"));
                }
            }
        }
    }
}

/// A horizontal signal of second order is `W X Y U V`: `U` and `V` are read from and written to their
/// own channels of a full-sphere set, and `Z`, `R`, `S` and `T` are silent or dropped.
#[test]
fn a_horizontal_format_converts_to_and_from_a_full_sphere_one() {
    let order = |n| AmbisonicOrder::new(n).unwrap();
    let mixed = |h| ChannelMap::Ambisonic(AmbisonicFormat::fuma_mixed(order(h), order(0)).unwrap());
    let ambix = |n| ChannelMap::Ambisonic(AmbisonicFormat::ambix(order(n)));
    let fuma = ChannelMap::Ambisonic(AmbisonicFormat::fuma(order(2)).unwrap());
    let (r2, u) = (core::f64::consts::SQRT_2, 3f64.sqrt() / 2.0);
    let check = |src: &ChannelMap, dst: &ChannelMap, want: &[f64]| {
        // Input channel `i` carries `i + 1`, so each output names the channel it was read from.
        let f = fold(src, dst);
        let input: Vec<f64> = (1..=f.inputs().count()).map(|i| i as f64).collect();
        let mut output = vec![f64::NAN; f.outputs().count()];
        let mut block = Block::new(
            Planes::new(&input, f.inputs()).unwrap(),
            PlanesMut::new(&mut output, f.outputs()).unwrap(),
        )
        .unwrap();
        f.process(&mut block).unwrap();
        assert_eq!(output.len(), want.len());
        for (j, (&got, &want)) in output.iter().zip(want).enumerate() {
            near(got, want, &format!("{src:?} to {dst:?}, output {j}"));
        }
    };
    // `W Y Z X V T R S U` from `W X Y U V`.
    check(
        &mixed(2),
        &ambix(2),
        &[r2, 3.0, 0.0, 2.0, 5.0 * u, 0.0, 0.0, 0.0, 4.0 * u],
    );
    check(
        &mixed(2),
        &fuma,
        &[1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 0.0, 4.0, 5.0],
    );
    check(&mixed(1), &ambix(1), &[r2, 3.0, 0.0, 2.0]);
    check(
        &ambix(2),
        &mixed(2),
        &[1.0 / r2, 4.0, 2.0, 9.0 / u, 5.0 / u],
    );
    check(&fuma, &mixed(2), &[1.0, 2.0, 3.0, 8.0, 9.0]);
}

/// Every format the types accept, to every format: a fold or a named error.
#[test]
fn every_ambisonic_format_folds_to_every_other_or_is_refused_by_name() {
    use AmbisonicNormalization::*;
    let order = |n| AmbisonicOrder::new(n).unwrap();
    let mut formats = Vec::new();
    for n in 0..=AmbisonicOrder::MAX.get() {
        for ordering in [AmbisonicOrdering::Acn, AmbisonicOrdering::FuMa] {
            for normalization in [Sn3d, N3d, MaxN, FuMa, Sn2d, N2d] {
                formats.extend(AmbisonicFormat::new(order(n), ordering, normalization));
            }
        }
        for v in 0..n {
            formats.extend(AmbisonicFormat::fuma_mixed(order(n), order(v)));
        }
    }
    for &from in &formats {
        for &to in &formats {
            let built =
                Fold::<f64>::between(&ChannelMap::Ambisonic(from), &ChannelMap::Ambisonic(to));
            match built {
                Ok(f) => assert_eq!(f.outputs(), to.channels(), "{from:?} to {to:?}"),
                Err(FoldError::PlanarNormalization { .. }) => {}
                Err(e) => panic!("{from:?} to {to:?}: {e}"),
            }
        }
    }
}

/// Every MaxN harmonic peaks at one over the sphere, at every order: SN3D times the gain of the fold
/// into MaxN, over elevations every 0.0137 degrees, at the azimuths where the cosine or the sine of
/// an index is one. A peak is missed by at most `n^2 step^2 / 8`, under `4e-7` at degree 7.
#[test]
fn every_maxn_harmonic_of_every_order_peaks_at_one() {
    use AmbisonicNormalization::*;
    let top = AmbisonicOrder::MAX.get();
    let sn3d = AmbisonicFormat::ambix(AmbisonicOrder::MAX);
    let channels = sn3d.channels().count();
    let mut peaks = vec![0.0f64; channels];
    let azimuths = core::iter::once(0.0).chain((1..=top).map(|m| 90.0 / f64::from(m)));
    for az in azimuths {
        let mut el = -90.0f64;
        while el <= 90.0 {
            let d = Direction::new(Azimuth::new(az), Elevation::new(el).unwrap());
            for (peak, y) in peaks
                .iter_mut()
                .zip(Harmonics::new(sn3d, d).unwrap().as_slice())
            {
                *peak = peak.max(y.abs());
            }
            el += 0.0137;
        }
    }
    for n in 0..=top {
        let f = fold(&acn(n, Sn3d), &acn(n, MaxN));
        let of_order = usize::from(n + 1) * usize::from(n + 1);
        for (c, peak) in peaks.iter().enumerate().take(of_order) {
            let at = row(&f, c)[0].1 * peak;
            assert!(
                at <= 1.0 + 1e-12 && at > 1.0 - 1e-6,
                "order {n} channel {c}: {at}"
            );
        }
    }
}

/// At every order every pair of full-sphere scales that has a format there builds, and its gain is
/// the gain out of SN3D into the one over the gain into the other: N3D's and MaxN's at every order,
/// FuMa's up to third.
#[test]
fn every_pair_of_scales_converts_at_every_order_it_has() {
    use AmbisonicNormalization::*;
    for n in 0..=AmbisonicOrder::MAX.get() {
        let scales: &[AmbisonicNormalization] = if n <= AmbisonicOrder::FUMA_MAX.get() {
            &[Sn3d, N3d, MaxN, FuMa]
        } else {
            &[Sn3d, N3d, MaxN]
        };
        let channels = usize::from(n + 1) * usize::from(n + 1);
        for &from in scales {
            for &to in scales {
                let f = fold(&acn(n, from), &acn(n, to));
                let (out_of, into) = (
                    fold(&acn(n, Sn3d), &acn(n, from)),
                    fold(&acn(n, Sn3d), &acn(n, to)),
                );
                for c in 0..channels {
                    let want = row(&into, c)[0].1 / row(&out_of, c)[0].1;
                    near(row(&f, c)[0].1, want, "one scale into another");
                }
            }
        }
    }
}
