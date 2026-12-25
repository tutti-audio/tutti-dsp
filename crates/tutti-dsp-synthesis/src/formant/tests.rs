use tutti_dsp_fixtures::{assert_tail_covers, impulse, noise, render};

use super::*;
use tutti_buffers::{Planes, PlanesMut};
use tutti_dsp_interpolation::{Modulation, Offset};

/// The floor of most tail tests here.
const FLOOR: Db = Db::new(-60.0);

const RATE: SampleRate = SampleRate::HZ_48000;

const VOICES: [Voice; 5] = [
    Voice::Bass,
    Voice::Tenor,
    Voice::Countertenor,
    Voice::Alto,
    Voice::Soprano,
];
const VOWELS: [Vowel; 5] = [Vowel::A, Vowel::E, Vowel::I, Vowel::O, Vowel::U];

fn filter<F: Float>(of: &Formants) -> FormantFilter<F> {
    FormantFilter::new(of, ChannelCount::MONO, RATE)
}

/// The impulse response of `filter`, `frames` long, in blocks of `cut`.
fn strike<F: Float>(filter: &mut FormantFilter<F>, frames: usize, cut: usize) -> Vec<F> {
    render(
        ChannelCount::MONO,
        ChannelCount::MONO,
        &impulse::<F>(frames),
        cut,
        |_, block| filter.process(block).unwrap(),
    )
}

/// The magnitude response at `frequency` (Hz) of the impulse response `h`.
fn magnitude(h: &[f64], frequency: f64) -> f64 {
    tutti_dsp_fixtures::dtft_magnitude(h, std::f64::consts::TAU * frequency / RATE.get())
}

/// Where the magnitude response is greatest within 5% of `want` (a frequency in Hz, in steps of 1 Hz),
/// and whether that is inside the interval and not at an end of it, which means the response has a
/// local maximum there.
fn peak_near(h: &[f64], want: f64) -> (f64, bool) {
    let grid: Vec<f64> = (((0.95 * want) as usize)..=((1.05 * want) as usize))
        .map(|k| k as f64)
        .collect();
    let m: Vec<f64> = grid.iter().map(|&f| magnitude(h, f)).collect();
    let at = (0..m.len()).max_by(|&a, &b| m[a].total_cmp(&m[b])).unwrap();
    (grid[at], at > 0 && at + 1 < m.len())
}

/// **The peaks of the response are at the table's first three formants.** For every voice and every
/// vowel of the Csound table the magnitude response of the filter, read from its impulse response, has
/// a local maximum within 5% of each of F1, F2 and F3 (found over a grid of 1 Hz) of the table (the table's own figures, typed
/// here for the oracle: 800, 1150 and 2800 Hz for the alto "a", and so on from the page). The
/// skirts of the neighbours move a peak by a few percent where two formants are near; a formant a
/// third of the way off, or a filter built on the wrong table row, is over the bound.
#[test]
fn the_response_peaks_at_the_first_three_formants_of_the_table() {
    // F1, F2 and F3 of the Csound manual, Appendix D, in the order bass, tenor, countertenor, alto,
    // soprano and the vowels a e i o u.
    let table: [[f64; 3]; 25] = [
        [600.0, 1040.0, 2250.0],
        [400.0, 1620.0, 2400.0],
        [250.0, 1750.0, 2600.0],
        [400.0, 750.0, 2400.0],
        [350.0, 600.0, 2400.0],
        [650.0, 1080.0, 2650.0],
        [400.0, 1700.0, 2600.0],
        [290.0, 1870.0, 2800.0],
        [400.0, 800.0, 2600.0],
        [350.0, 600.0, 2700.0],
        [660.0, 1120.0, 2750.0],
        [440.0, 1800.0, 2700.0],
        [270.0, 1850.0, 2900.0],
        [430.0, 820.0, 2700.0],
        [370.0, 630.0, 2750.0],
        [800.0, 1150.0, 2800.0],
        [400.0, 1600.0, 2700.0],
        [350.0, 1700.0, 2700.0],
        [450.0, 800.0, 2830.0],
        [325.0, 700.0, 2530.0],
        [800.0, 1150.0, 2900.0],
        [350.0, 2000.0, 2800.0],
        [270.0, 2140.0, 2950.0],
        [450.0, 800.0, 2830.0],
        [325.0, 700.0, 2700.0],
    ];
    for (v, voice) in VOICES.into_iter().enumerate() {
        for (w, vowel) in VOWELS.into_iter().enumerate() {
            let mut f = filter::<f64>(&Formants::csound(voice, vowel));
            let h = strike(&mut f, 8_000, 8_000);
            for (n, want) in table[5 * v + w].into_iter().enumerate() {
                let (peak, inside) = peak_near(&h, want);
                assert!(
                    inside,
                    "{voice:?} {vowel:?} F{}: no peak within 5% of the table's {want} Hz (greatest at {peak} Hz)",
                    n + 1
                );
            }
        }
    }
}

/// The table's own entries are what the page gives: the alto "a" is 800, 1150, 2800, 3500 and 4950 Hz
/// at 0, -4, -20, -36 and -60 dB with bandwidths of 80, 90, 120, 130 and 140 Hz.
#[test]
fn the_alto_a_is_the_pages_row() {
    let a = Formants::csound(Voice::Alto, Vowel::A);
    let got: Vec<(f64, f64, f64)> = a
        .as_slice()
        .iter()
        .map(|f| (f.frequency.get(), f.bandwidth.get(), f.gain.get()))
        .collect();
    assert_eq!(
        got,
        [
            (800.0, 80.0, 0.0),
            (1150.0, 90.0, -4.0),
            (2800.0, 120.0, -20.0),
            (3500.0, 130.0, -36.0),
            (4950.0, 140.0, -60.0),
        ]
    );
}

/// A formant's bandwidth is its -3 dB width: one formant alone (the others silent) is 1/sqrt(2) of
/// its peak at the frequencies `f +- bandwidth / 2`, to 5% (the Cookbook band-pass has its half-power
/// points a bandwidth apart in the analog prototype, prewarped, so the digital ones are not exactly
/// symmetric). Formants at a wrong bandwidth are far over the bound.
#[test]
fn a_formants_bandwidth_is_its_half_power_width() {
    let lone = |f: f64, bw: f64| {
        let mut formants = [Formant::new(Hz::new(0.0), Hz::new(1.0), Db::new(0.0)); FORMANTS];
        formants[0] = Formant::new(Hz::new(f), Hz::new(bw), Db::new(0.0));
        let mut filter = filter::<f64>(&Formants::new(formants));
        strike(&mut filter, 24_000, 24_000)
    };
    for (f, bw) in [(1_000.0, 100.0), (500.0, 40.0), (3_000.0, 200.0)] {
        let h = lone(f, bw);
        let peak = magnitude(&h, f);
        assert!((peak - 1.0).abs() < 1e-3, "unit gain at the centre: {peak}");
        for edge in [f - bw / 2.0, f + bw / 2.0] {
            let r = magnitude(&h, edge) * std::f64::consts::SQRT_2;
            assert!(
                (r - 1.0).abs() < 0.05,
                "{f} Hz, bandwidth {bw}: {r} at {edge}"
            );
        }
    }
}

/// A formant's level scales its peak: -20 dB is a tenth.
#[test]
fn a_formants_level_scales_its_peak() {
    let one = |db: f64| {
        let mut formants = [Formant::new(Hz::new(0.0), Hz::new(1.0), Db::new(0.0)); FORMANTS];
        formants[0] = Formant::new(Hz::new(1_000.0), Hz::new(100.0), Db::new(db));
        let mut filter = filter::<f64>(&Formants::new(formants));
        magnitude(&strike(&mut filter, 24_000, 24_000), 1_000.0)
    };
    assert!((one(-20.0) / one(0.0) - 0.1).abs() < 1e-3);
}

/// Formants that are not played (at or above Nyquist, not above 0 Hz, no width, NaN) add nothing; the
/// other formants are as if alone.
#[test]
fn a_formant_that_cannot_ring_is_silent() {
    let played = Formant::new(Hz::new(1_000.0), Hz::new(100.0), Db::new(0.0));
    let silent = |f: Formant| {
        let mut formants = [f; FORMANTS];
        formants[0] = played;
        let mut filter = filter::<f64>(&Formants::new(formants));
        strike(&mut filter, 4_800, 4_800)
    };
    let reference = {
        let mut formants =
            [Formant::new(Hz::new(24_000.0), Hz::new(100.0), Db::new(0.0)); FORMANTS];
        formants[0] = played;
        let mut filter = filter::<f64>(&Formants::new(formants));
        strike(&mut filter, 4_800, 4_800)
    };
    assert!(reference.iter().any(|&y| y != 0.0));
    for bad in [
        Formant::new(Hz::new(24_000.0), Hz::new(100.0), Db::new(0.0)),
        Formant::new(Hz::new(30_000.0), Hz::new(100.0), Db::new(0.0)),
        Formant::new(Hz::new(0.0), Hz::new(100.0), Db::new(0.0)),
        Formant::new(Hz::new(-5.0), Hz::new(100.0), Db::new(0.0)),
        Formant::new(Hz::new(2_000.0), Hz::new(0.0), Db::new(0.0)),
        Formant::new(Hz::new(f64::NAN), Hz::new(100.0), Db::new(0.0)),
        Formant::new(Hz::new(2_000.0), Hz::new(f64::NAN), Db::new(0.0)),
    ] {
        assert_eq!(silent(bad), reference, "{bad:?}");
    }
}

/// `between` moves each figure in a line: at 0 the first table, at 1 the second, at one half the
/// means.
#[test]
fn between_moves_each_formant_in_a_line() {
    let a = Formants::csound(Voice::Alto, Vowel::A);
    let i = Formants::csound(Voice::Alto, Vowel::I);
    assert_eq!(a.between(&i, Mix::DRY), a);
    assert_eq!(a.between(&i, Mix::WET), i);
    let half = a.between(&i, Mix::new(0.5).unwrap());
    let first = half.as_slice()[0];
    assert_eq!(first.frequency.get(), 575.0);
    assert_eq!(first.bandwidth.get(), 65.0);
    assert_eq!(first.gain.get(), 0.0);
    assert_eq!(half.as_slice()[1].gain.get(), -12.0);
}

/// Any cut of the stream renders the same bits.
#[test]
fn any_block_size_gives_the_same_bits() {
    let x: Vec<f64> = noise(3_000, 6);
    let run = |cut: usize| {
        let mut f = filter::<f64>(&Formants::csound(Voice::Tenor, Vowel::O));
        f.retarget(&Formants::csound(Voice::Tenor, Vowel::E).into());
        render(
            ChannelCount::MONO,
            ChannelCount::MONO,
            &x,
            cut,
            |_, block| {
                f.process(block).unwrap();
            },
        )
    };
    assert_eq!(run(3_000), run(97));
    assert_eq!(run(3_000), run(1));
}

/// A retarget moves the filter to the new vowel: after the 5 ms ramp its response is that of a filter
/// built on the new vowel, bit for bit.
#[test]
fn a_retarget_lands_on_the_new_vowel() {
    let mut f = filter::<f64>(&Formants::csound(Voice::Bass, Vowel::U));
    f.retarget(&Formants::csound(Voice::Soprano, Vowel::I).into());
    let _ = strike(&mut f, 2_000, 512);
    f.reset();
    let moved = strike(&mut f, 3_000, 512);
    let fresh = strike(
        &mut filter::<f64>(&Formants::csound(Voice::Soprano, Vowel::I)),
        3_000,
        512,
    );
    assert_eq!(moved, fresh);
}

/// A NaN in the input is passed on in its block and the next block is clean, and the declared tail
/// covers the ring-out.
#[test]
fn a_non_finite_input_does_not_latch_and_the_tail_covers() {
    let mut f = filter::<f32>(&Formants::csound(Voice::Soprano, Vowel::A));
    let mut x = vec![0.5f32; 256];
    x[10] = f32::NAN;
    let out = render(
        ChannelCount::MONO,
        ChannelCount::MONO,
        &x,
        256,
        |_, block| {
            f.process(block).unwrap();
        },
    );
    assert!(out[10..].iter().any(|y| y.is_nan()));
    let after = render(
        ChannelCount::MONO,
        ChannelCount::MONO,
        &vec![0.5f32; 256],
        256,
        |_, block| f.process(block).unwrap(),
    );
    assert!(after.iter().all(|y| y.is_finite()));
    let mut f = filter::<f32>(&Formants::csound(Voice::Bass, Vowel::E));
    let Tail::Finite(frames) = f.tail(FLOOR) else {
        panic!("finite")
    };
    let out = strike(&mut f, 120_000, 4_800);
    assert_tail_covers("formant filter", &[1.0], frames.get(), FLOOR, &[&out]);
    tutti_dsp_fixtures::assert_tail_covers_worst_input(
        "formant filter",
        &[&out],
        frames.get(),
        FLOOR,
        frames.get(),
        |x| {
            let mut f = filter::<f32>(&Formants::csound(Voice::Bass, Vowel::E));
            vec![render(
                ChannelCount::MONO,
                ChannelCount::MONO,
                x,
                4_800,
                |_, block| f.process(block).unwrap(),
            )]
        },
    );
}

/// The tail covers the worst input of peak 1 for every voice and vowel, and is within 1.3 times the
/// sum of the response and 8 frames: the five formants share the floor, which costs a fraction of a time
/// constant of the slowest.
#[test]
fn the_tail_covers_the_worst_input_for_every_voice_and_vowel_and_is_near_the_sum() {
    let floor = FLOOR;
    for voice in VOICES {
        for vowel in VOWELS {
            let of = Formants::csound(voice, vowel);
            let mut f = filter::<f64>(&of);
            let Tail::Finite(frames) = f.tail(FLOOR) else {
                panic!("{voice:?} {vowel:?}: {:?}", f.tail(FLOOR))
            };
            let length = frames.get().max(64);
            let out = strike(&mut f, frames.get() + length + 1, 4_800);
            tutti_dsp_fixtures::assert_tail_covers_worst_input(
                &format!("{voice:?} {vowel:?}"),
                &[&out],
                frames.get(),
                floor,
                length,
                |x| {
                    let mut f = filter::<f64>(&of);
                    vec![render(
                        ChannelCount::MONO,
                        ChannelCount::MONO,
                        x,
                        4_800,
                        |_, block| f.process(block).unwrap(),
                    )]
                },
            );
            let amplitude = floor.to_amplitude().get();
            let (mut sum, mut measured) = (0.0, 0);
            for (k, v) in out.iter().enumerate().rev() {
                sum += v.abs();
                if sum > amplitude {
                    measured = k;
                    break;
                }
            }
            assert!(
                frames.get() as f64 <= 1.3 * measured as f64 + 8.0,
                "{voice:?} {vowel:?}: stated {frames:?}, measured {measured}"
            );
        }
    }
}

/// At -120 dB the tail covers the worst input of peak 1 for every voice and vowel, in `f32` and
/// `f64`, and is well past the figure at -60 dB.
#[test]
fn the_tail_covers_the_worst_input_at_a_hundred_and_twenty_db() {
    fn covers<F: Float>(of: &Formants) {
        let floor = Db::new(-120.0);
        let (Tail::Finite(frames), Tail::Finite(near)) =
            (filter::<F>(of).tail(floor), filter::<F>(of).tail(FLOOR))
        else {
            panic!("finite")
        };
        let frames = frames.get();
        assert!(frames > near.get() * 3 / 2, "{frames} {near:?}");
        let length = frames.max(64);
        let out = strike(&mut filter::<F>(of), frames + length + 1, 4_800);
        tutti_dsp_fixtures::assert_tail_covers_worst_input(
            "formant filter",
            &[&out],
            frames,
            floor,
            length,
            |x| {
                let mut f = filter::<F>(of);
                vec![render(
                    ChannelCount::MONO,
                    ChannelCount::MONO,
                    x,
                    4_800,
                    |_, block| f.process(block).unwrap(),
                )]
            },
        );
    }
    for voice in VOICES {
        for vowel in VOWELS {
            covers::<f64>(&Formants::csound(voice, vowel));
        }
        covers::<f32>(&Formants::csound(voice, Vowel::U));
    }
}

/// Renders `input` through `filter` with `mix` as the signal of the morph, in blocks of the `cuts`
/// in turn.
fn drive<F: Float>(
    filter: &mut FormantFilter<F>,
    input: &[F],
    mix: &[F],
    cuts: &[usize],
) -> Vec<F> {
    let mut out = vec![F::ZERO; input.len()];
    let (mut at, mut k) = (0, 0);
    while at < input.len() {
        let end = input.len().min(at + cuts[k % cuts.len()]);
        k += 1;
        let mut block = Block::new(
            Planes::mono(&input[at..end]),
            PlanesMut::mono(&mut out[at..end]),
        )
        .unwrap();
        let signal = Modulation {
            law: Offset::Linear,
            frames: &mix[at..end],
        };
        filter.process_modulated(signal, &mut block).unwrap();
        at = end;
    }
    out
}

fn a_to_i() -> FormantControls {
    FormantControls {
        formants: Formants::csound(Voice::Bass, Vowel::A),
        toward: Formants::csound(Voice::Soprano, Vowel::I),
        mix: Mix::clamped(0.0),
    }
}

/// With a morph signal that moves and rests, the output is the same bits however the stream is
/// cut; the signal at 1 is the second vowel, and zeros leave the first.
#[test]
fn a_morph_signal_moves_the_vowel_the_same_at_any_block_size() {
    let n = 4_000;
    let x: Vec<f32> = noise(n, 3).iter().map(|&v| v as f32).collect();
    let mix: Vec<f32> = (0..n)
        .map(|i| match i {
            900..1_700 => 0.0,
            _ => (i as f32 / 53.0).sin().abs(),
        })
        .collect();
    let ready = || {
        let mut f = filter::<f32>(&a_to_i().formants);
        f.retarget(&a_to_i());
        f
    };
    let whole = drive(&mut ready(), &x, &mix, &[n]);
    for cuts in [&[1][..], &[7], &[64], &[3, 130, 1, 11]] {
        assert_eq!(drive(&mut ready(), &x, &mix, cuts), whole, "{cuts:?}");
    }

    let impulse = impulse::<f64>(512);
    for (at, vowel) in [(0.0, a_to_i().formants), (1.0, a_to_i().toward)] {
        let mut f = filter::<f64>(&a_to_i().formants);
        f.retarget(&a_to_i());
        // Past the ramp of the retarget, so the second vowel is a target and no blend.
        f.jump_to_target();
        let got = drive(&mut f, &impulse, &vec![at; 512], &[512]);
        let want = strike(&mut filter::<f64>(&vowel), 512, 512);
        assert_eq!(got, want, "mix {at}");
    }
}

/// A morph thrown from end to end every stride and every few stays bounded on noise, though the
/// vowels are far apart and narrow.
#[test]
fn a_morph_thrown_about_stays_bounded() {
    let narrow =
        |f: f64| Formants::new([Formant::new(Hz::new(f), Hz::new(2.0), Db::new(0.0)); FORMANTS]);
    let controls = FormantControls {
        formants: narrow(40.0),
        toward: narrow(20_000.0),
        mix: Mix::clamped(0.0),
    };
    let n = 48_000;
    let x = noise(n, 7);
    for every in [8, 16, 24] {
        let throw: Vec<f64> = (0..n).map(|i| ((i / every) % 2) as f64).collect();
        let mut f = filter::<f64>(&controls.formants);
        f.retarget(&controls);
        f.jump_to_target();
        let out = drive(&mut f, &x, &throw, &[512]);
        let peak = out.iter().fold(0.0f64, |p, v| p.max(v.abs()));
        assert!(peak < 100.0, "{every}: {peak:e}");
    }
}

/// A formant louder than +200 dB plays at +200 dB, finite in both floats.
#[test]
fn a_gain_past_the_limit_plays_at_the_limit() {
    fn check<F: Float + core::fmt::Debug>(gain: f64) {
        let at = |gain: f64| {
            let mut formants = Formants::csound(Voice::Alto, Vowel::A);
            formants.0[0].gain = Db::new(gain);
            strike(&mut filter::<F>(&formants), 512, 64)
        };
        let (got, limit) = (at(gain), at(200.0));
        for (n, (y, want)) in got.iter().zip(&limit).enumerate() {
            assert!((*y).into().is_finite(), "{gain}, frame {n}: {y:?}");
            assert_eq!(y, want, "{gain}, frame {n}");
        }
    }
    for gain in [800.0, 1e4, f64::MAX] {
        check::<f32>(gain);
        check::<f64>(gain);
    }
}
