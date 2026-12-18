use super::*;
use tutti_spectrum::{ColumnCount, Grid};
use tutti_test_support::range_contract::{RangeContract, check_range_contract};

fn triads() -> ChordTemplates {
    ChordTemplates::triads()
}

/// A chroma frame with `tones` at weight 1.
fn frame(tones: &[usize]) -> [f64; 12] {
    let mut f = [0.0; 12];
    tones.iter().for_each(|&t| f[t] = 1.0);
    f
}

fn grid(frames: &[[f64; 12]]) -> Grid<f64, Class> {
    Grid::new(frames.concat(), ColumnCount::TWELVE).unwrap()
}

fn scores(t: &ChordTemplates, chroma: &[f64; 12]) -> Vec<f64> {
    let mut out = vec![0.0; usize::from(t.states())];
    t.scores(Spectrum::of_classes(chroma), &mut out).unwrap();
    out
}

fn state_of(t: &ChordTemplates, chord: Chord) -> usize {
    (0..t.states())
        .find(|&s| t.chord(s) == Some(chord))
        .map(usize::from)
        .unwrap()
}

fn decode(t: &ChordTemplates, frames: &[[f64; 12]]) -> Vec<Option<Chord>> {
    decode_chords(t, grid(frames).as_view(), ChordConfig::default()).unwrap()
}

const C_MAJOR: [usize; 3] = [0, 4, 7];
const A_MINOR: [usize; 3] = [9, 0, 4];
const G_MAJOR: [usize; 3] = [7, 11, 2];

/// A triad's chroma scores 1 against its own template (cosine similarity of equal vectors), and
/// the triad on the same root with the other third scores `2/3` (two of three tones shared).
#[test]
fn a_triad_scores_one_against_itself() {
    let t = triads();
    let s = scores(&t, &frame(&C_MAJOR));
    assert!((s[state_of(&t, Chord::major(PitchClass::C))] - 1.0).abs() < 1e-12);
    assert!((s[state_of(&t, Chord::minor(PitchClass::C))] - 2.0 / 3.0).abs() < 1e-12);
    let s = scores(&t, &frame(&A_MINOR));
    assert!((s[state_of(&t, Chord::minor(PitchClass::A))] - 1.0).abs() < 1e-12);
    assert!((s[state_of(&t, Chord::major(PitchClass::C))] - 2.0 / 3.0).abs() < 1e-12);
}

/// The figures the "no chord" score is set between, derived by hand: one pitch class matches each
/// triad containing it at `1/sqrt(3)`, a bare fifth at `sqrt(2/3)`, and a triad with a third at
/// 0.15 of the root and the fifth at `2.15 / (sqrt(2.0225) sqrt 3)`.
#[test]
fn the_no_chord_score_sits_between_the_partial_and_the_weak_triad() {
    let t = triads();
    let no_chord = usize::from(t.states()) - 1;
    assert!((t.no_chord().get() - 0.85).abs() < 1e-12);

    let single = scores(&t, &frame(&[0]));
    let best = single[..no_chord].iter().copied().fold(0.0, f64::max);
    assert!((best - 1.0 / 3f64.sqrt()).abs() < 1e-12);

    let fifth = scores(&t, &frame(&[0, 7]));
    let best = fifth[..no_chord].iter().copied().fold(0.0, f64::max);
    assert!((best - (2.0f64 / 3.0).sqrt()).abs() < 1e-12);
    assert!(best < 0.85);

    let mut weak = frame(&[0, 7]);
    weak[4] = 0.15;
    let s = scores(&t, &weak);
    let c_major = s[state_of(&t, Chord::major(PitchClass::C))];
    assert!((c_major - 2.15 / (2.0225f64.sqrt() * 3f64.sqrt())).abs() < 1e-12);
    assert!(c_major > 0.85);
}

/// A frame with no energy, or a NaN, scores "no chord" 1 and everything else 0.
#[test]
fn a_silent_or_non_finite_frame_scores_no_chord() {
    let t = triads();
    for chroma in [[0.0; 12], {
        let mut f = frame(&C_MAJOR);
        f[2] = f64::NAN;
        f
    }] {
        let s = scores(&t, &chroma);
        assert_eq!(s[s.len() - 1], 1.0);
        assert!(s[..s.len() - 1].iter().all(|&v| v == 0.0));
    }
}

/// The score does not depend on the chroma's level.
#[test]
fn the_scores_do_not_depend_on_the_level() {
    let t = triads();
    let base = frame(&C_MAJOR);
    let scaled = base.map(|v| v * 1e-12);
    let (a, b) = (scores(&t, &base), scores(&t, &scaled));
    for (x, y) in a.iter().zip(&b) {
        assert!((x - y).abs() < 1e-12);
    }
}

/// A sustained change is kept; a one-frame flicker of another chord is removed. The default
/// prior makes a one-frame excursion cost two switches against `sharpness * (1 - 1/3)` gained.
#[test]
fn smoothing_removes_a_flicker_and_keeps_a_sustained_change() {
    let t = triads();
    let (c, g) = (frame(&C_MAJOR), frame(&G_MAJOR));
    let c_major = Some(Chord::major(PitchClass::C));
    let g_major = Some(Chord::major(PitchClass::G));

    let mut frames = vec![c; 10];
    frames[5] = g;
    assert_eq!(decode(&t, &frames), vec![c_major; 10]);

    let frames: Vec<_> = (0..16).map(|i| if i < 8 { c } else { g }).collect();
    let want: Vec<_> = (0..16)
        .map(|i| if i < 8 { c_major } else { g_major })
        .collect();
    assert_eq!(decode(&t, &frames), want);
}

/// A frame with pitch but no triad reads as no chord, and a silent frame too.
#[test]
fn a_frame_that_names_no_triad_reads_no_chord() {
    let t = triads();
    let frames = [frame(&[0]); 6];
    assert_eq!(decode(&t, &frames), vec![None; 6]);
    assert_eq!(decode(&t, &[[0.0; 12]; 6]), vec![None; 6]);
}

/// No frames decode to no chords.
#[test]
fn no_frames_decode_to_nothing() {
    assert!(decode(&triads(), &[]).is_empty());
}

/// The decode is the best path of the model: its total (the emissions `sharpness * score` plus
/// `ln p` for each stay and `ln((1 - p) / (states - 1))` for each switch) equals the best of all
/// paths over four frames, found by brute force. `StickyTransition` is the model the old
/// `sticky_viterbi` ran, so the totals agree with it by construction.
#[test]
fn the_decode_is_the_best_path_of_the_model() {
    let t = triads();
    let states = usize::from(t.states());
    let frames: [[f64; 12]; 4] = [
        frame(&C_MAJOR),
        [0.9, 0.0, 0.1, 0.0, 0.8, 0.2, 0.0, 0.7, 0.3, 0.1, 0.0, 0.0],
        frame(&[7, 11, 2, 5]),
        frame(&A_MINOR),
    ];
    let config = ChordConfig {
        self_transition: SelfTransition::new(0.5).unwrap(),
        sharpness: Sharpness::new(3.0).unwrap(),
    };
    let emission: Vec<Vec<f64>> = frames
        .iter()
        .map(|f| {
            scores(&t, f)
                .iter()
                .map(|s| s * config.sharpness.get())
                .collect()
        })
        .collect();
    let (stay, switch) = (0.5f64.ln(), (0.5 / (states - 1) as f64).ln());
    let total = |path: &[usize]| -> f64 {
        path.iter()
            .enumerate()
            .map(|(i, &s)| emission[i][s])
            .sum::<f64>()
            + path
                .windows(2)
                .map(|w| if w[0] == w[1] { stay } else { switch })
                .sum::<f64>()
    };
    let mut best = f64::NEG_INFINITY;
    for a in 0..states {
        for b in 0..states {
            for c in 0..states {
                for d in 0..states {
                    best = best.max(total(&[a, b, c, d]));
                }
            }
        }
    }
    let decoded = decode_chords(&t, grid(&frames).as_view(), config).unwrap();
    let path: Vec<usize> = decoded
        .iter()
        .map(|c| c.map_or(states - 1, |c| state_of(&t, c)))
        .collect();
    assert!(
        (total(&path) - best).abs() < 1e-9,
        "{} vs {best}",
        total(&path)
    );
}

/// A table with a dominant seventh reads a seventh chord: the table is data.
#[test]
fn a_seventh_in_the_table_is_read_as_a_seventh() {
    let dominant_seventh = PitchClassSet::new(0b0100_1001_0001).unwrap(); // root, third, fifth, seventh
    let t = ChordTemplates::new(
        &[
            Chord::major(PitchClass::C).intervals,
            Chord::minor(PitchClass::C).intervals,
            dominant_seventh,
        ],
        Normalized::new(0.85).unwrap(),
    )
    .unwrap();
    assert_eq!(t.states(), 37);
    let g7 = Chord::new(PitchClass::G, dominant_seventh);
    // G B D F.
    let read = decode(&t, &[frame(&[7, 11, 2, 5]); 4]);
    assert_eq!(read, vec![Some(g7); 4]);
    // With only the triads the same frames read the G major triad: the seventh is not a shape.
    let read = decode(&triads(), &[frame(&[7, 11, 2, 5]); 4]);
    assert_eq!(read, vec![Some(Chord::major(PitchClass::G)); 4]);
}

/// Chords come back with the root as their bass, and the last state, and any past it, is none.
#[test]
fn a_state_names_its_chord() {
    let t = triads();
    assert_eq!(t.chord(0), Some(Chord::major(PitchClass::C)));
    assert_eq!(t.chord(11), Some(Chord::major(PitchClass::B)));
    assert_eq!(t.chord(12), Some(Chord::minor(PitchClass::C)));
    assert_eq!(t.chord(23), Some(Chord::minor(PitchClass::B)));
    assert_eq!(t.chord(24), None);
    assert_eq!(t.chord(25), None);
    assert_eq!(t.states(), 25);
}

/// A NaN, an infinity or a negative value in the chromagram is named and decodes nothing.
#[test]
fn bad_input_is_refused_by_name() {
    let t = triads();
    let decode_err = |frames: &[[f64; 12]], config: ChordConfig| {
        decode_chords(&t, grid(frames).as_view(), config).unwrap_err()
    };
    let ok = [frame(&C_MAJOR)];
    let mut bad = ok;
    bad[0][3] = f64::NAN;
    assert_eq!(
        decode_err(&bad, ChordConfig::default()),
        ChordError::NonFiniteInput
    );
    bad[0][3] = f64::INFINITY;
    assert_eq!(
        decode_err(&bad, ChordConfig::default()),
        ChordError::NonFiniteInput
    );
    bad[0][3] = -1.0;
    assert_eq!(
        decode_err(&bad, ChordConfig::default()),
        ChordError::NegativeInput
    );
}

/// Tables are refused by name: none, an empty shape, too many, and a scores slice of the wrong
/// length.
#[test]
fn bad_tables_are_refused_by_name() {
    let n = Normalized::new(0.85).unwrap();
    let triad = Chord::major(PitchClass::C).intervals;
    assert_eq!(
        ChordTemplates::new(&[], n).unwrap_err(),
        ChordError::NoShapes
    );
    assert_eq!(
        ChordTemplates::new(&[triad, PitchClassSet::EMPTY], n).unwrap_err(),
        ChordError::EmptyShape(1)
    );
    let many = vec![triad; 5462]; // 5462 * 12 + 1 = 65545 states
    assert_eq!(
        ChordTemplates::new(&many, n).unwrap_err(),
        ChordError::TooManyShapes(5462)
    );
    assert!(ChordTemplates::new(&many[..5461], n).is_ok()); // 65533 states

    let t = triads();
    let mut short = [0.0; 24];
    assert_eq!(
        t.scores(Spectrum::of_classes(&[0.0f64; 12]), &mut short)
            .unwrap_err(),
        ChordError::ScoresLength {
            states: 25,
            found: 24
        }
    );
}

/// The settings refuse what they cannot hold, and none clamps.
#[test]
fn the_settings_refuse_what_they_cannot_hold() {
    check_range_contract(&RangeContract {
        new: SelfTransition::new,
        get: SelfTransition::get,
        valid: &[0.001, 0.5, 0.9, 0.999],
        invalid: &[0.0, 0.0009, 0.9991, 1.0, -0.1, f64::NAN, f64::INFINITY],
    });
    check_range_contract(&RangeContract {
        new: Sharpness::new,
        get: Sharpness::get,
        valid: &[0.01, 8.0, 100.0],
        invalid: &[0.0, 0.009, 100.01, -1.0, f64::NAN, f64::INFINITY],
    });
}

/// A decode whose back pointers pass the bound is refused by name before it allocates them. The
/// largest table has `5461 * 12 + 1 = 65533` states, so the 2^27 bound is passed at 2049 frames
/// (`2048 * 65533` is under it, `2049 * 65533` over); the 2049 frames are 200 KB of chroma.
#[test]
fn a_decode_past_the_back_pointer_bound_is_refused_by_name() {
    let shapes = vec![Chord::major(PitchClass::C).intervals; 5461];
    let big = ChordTemplates::new(&shapes, Normalized::clamped(0.85)).unwrap();
    assert_eq!(big.states(), 65_533);
    let frames = 2049;
    assert!(frames * usize::from(big.states()) > tutti_dsp_analysis::MAX_BACK_POINTERS);
    assert!(2048 * usize::from(big.states()) <= tutti_dsp_analysis::MAX_BACK_POINTERS);
    let chroma = vec![[0.5f64; 12]; frames];
    assert_eq!(
        decode_chords(&big, grid(&chroma).as_view(), ChordConfig::default()).unwrap_err(),
        ChordError::TooLarge {
            frames,
            states: 65_533
        }
    );
}
