use tutti_dsp_fixtures::{noise, sine};

use super::*;

const RATE: SampleRate = SampleRate::HZ_48000;

/// The peak level the path reports for a sine at `frequency` after the filter has reached steady state.
fn heard(filter: KeyFilter, frequency: f64) -> f64 {
    let mut path = KeyPath::<f64>::new(ChannelCount::MONO, RATE);
    path.retarget(filter).unwrap();
    let key = sine(24_000, Hz::new(frequency), RATE);
    let mut out = vec![0.0; key.len()];
    path.levels(&Planes::mono(&key), 0..key.len(), &mut out);
    out[12_000..].iter().fold(0.0f64, |p, &l| p.max(l))
}

/// A Butterworth high-pass at 200 Hz has the magnitude `r^2 / sqrt(1 + r^4)` at `r = f / 200` (the
/// analog prototype, prewarped, so the frequency is the corner's own); the band-pass is unity at its
/// centre and falls either side.
#[test]
fn the_responses_have_their_analytic_magnitudes() {
    let high_pass = KeyFilter::high_pass(Hz::new(200.0));
    for f in [50.0f64, 100.0, 200.0, 400.0] {
        // The bilinear transform warps the frequency axis by tan(pi f / fs): compare in the
        // prewarped variable, which is the filter's own.
        let t = |f: f64| (core::f64::consts::PI * f / 48_000.0).tan();
        let rw = t(f) / t(200.0);
        let want_warped = rw * rw / (1.0f64 + rw.powi(4)).sqrt();
        let got = heard(high_pass, f);
        assert!(
            (got - want_warped).abs() < 2e-3,
            "{f} Hz: {got} against {want_warped}"
        );
    }
    let band_pass = KeyFilter::BandPass {
        cutoff: Hz::new(1_000.0),
        q: Q::new(4.0).unwrap(),
    };
    assert!((heard(band_pass, 1_000.0) - 1.0).abs() < 2e-3);
    assert!(heard(band_pass, 250.0) < 0.3);
    assert!(heard(band_pass, 4_000.0) < 0.3);
}

/// With the filter off the level is the key's own magnitude.
#[test]
fn off_is_the_key_itself() {
    assert!((heard(KeyFilter::Off, 100.0) - 1.0).abs() < 1e-3);
}

/// A cutoff the rate cannot place is refused by the check and by the switch, and the path keeps
/// what it had.
#[test]
fn a_cutoff_outside_the_rate_is_refused() {
    let mut path = KeyPath::<f32>::new(ChannelCount::MONO, RATE);
    let too_high = KeyFilter::high_pass(Hz::new(24_000.0));
    assert!(matches!(
        path.check(too_high),
        Err(DesignError::Cutoff { .. })
    ));
    assert!(path.retarget(too_high).is_err());
    assert!(path.coefficients.is_none());
    assert!(path.retarget(KeyFilter::high_pass(Hz::new(0.0))).is_err());
}

/// A switch in from off starts the filter from silence; a switch between the two responses keeps
/// the state; a non-finite key sample is heard as itself for the call and the state is clean after.
#[test]
fn a_switch_resets_from_off_keeps_between_responses_and_a_nan_does_not_latch() {
    let mut path = KeyPath::<f32>::new(ChannelCount::MONO, RATE);
    let loud = [1.0f32; 64];
    path.retarget(KeyFilter::high_pass(Hz::new(100.0))).unwrap();
    let mut out = [0.0f32; 64];
    path.levels(&Planes::mono(&loud), 0..64, &mut out);
    let state = path.states[0];
    assert_ne!(state, SvfState::default());
    path.retarget(KeyFilter::BandPass {
        cutoff: Hz::new(100.0),
        q: Q::BUTTERWORTH,
    })
    .unwrap();
    assert_eq!(path.states[0], state);
    path.retarget(KeyFilter::Off).unwrap();
    path.retarget(KeyFilter::high_pass(Hz::new(100.0))).unwrap();
    assert_eq!(path.states[0], SvfState::default());

    let mut bad = [0.5f32; 16];
    bad[4] = f32::NAN;
    bad[5] = f32::INFINITY;
    let mut out = [0.0f32; 16];
    path.levels(&Planes::mono(&bad), 0..16, &mut out);
    assert!(out.iter().all(|l| l.is_finite()));
    assert_eq!(
        path.states[0],
        SvfState::default(),
        "the channel resets after the bad call"
    );
    path.levels(&Planes::mono(&[0.5f32; 16]), 0..16, &mut out);
    assert!(out.iter().all(|&l| l.is_finite() && l > 0.0));
}

/// No frame of a silent key exceeds the bound the band-pass states from its states, whatever it
/// rang from and however sharp it is; a path with no filter states 0.
#[test]
fn a_silent_key_stays_under_the_stated_level() {
    let rate = SampleRate::HZ_48000;
    let mut path = KeyPath::<f64>::new(ChannelCount::MONO, rate);
    assert_eq!(path.silent_level_bound(), 0.0);
    for (cutoff, q) in [
        (60.0, 16.0),
        (1_000.0, 2.0),
        (1_000.0, 0.025),
        (20_000.0, 0.5),
    ] {
        path.retarget(KeyFilter::BandPass {
            cutoff: Hz::new(cutoff),
            q: Q::new(q).unwrap(),
        })
        .unwrap();
        for stop in [1, 7, 100, 799] {
            path.reset();
            let drive: Vec<f64> = (0..stop)
                .map(|n| {
                    (core::f64::consts::TAU * cutoff * n as f64 / 48_000.0)
                        .sin()
                        .signum()
                })
                .collect();
            let mut out = vec![0.0; stop];
            path.levels(&Planes::mono(&drive), 0..stop, &mut out);
            let bound = path.silent_level_bound();
            let silence = vec![0.0; 4_000];
            let mut out = vec![0.0; 4_000];
            path.levels(&Planes::mono(&silence), 0..4_000, &mut out);
            let largest = out.iter().fold(0.0f64, |m, &x| m.max(x));
            assert!(largest <= bound, "{cutoff} {q} {stop}: {largest} > {bound}");
        }
    }
}

/// The lift covers the most a filtered key can peak over its input, the sum of the magnitudes of
/// the impulse response, and is within 9 dB of it, the most where the two poles meet.
#[test]
fn the_lift_of_a_filter_covers_the_sum_of_its_impulse_response() {
    let q = |q| Q::new(q).unwrap();
    for filter in [
        KeyFilter::high_pass(Hz::new(100.0)),
        KeyFilter::HighPass {
            cutoff: Hz::new(100.0),
            q: q(30.0),
        },
        KeyFilter::HighPass {
            cutoff: Hz::new(15_000.0),
            q: q(4.0),
        },
        KeyFilter::BandPass {
            cutoff: Hz::new(1_000.0),
            q: q(0.5),
        },
        KeyFilter::BandPass {
            cutoff: Hz::new(1_000.0),
            q: q(20.0),
        },
    ] {
        let mut path = KeyPath::<f64>::new(ChannelCount::MONO, RATE);
        path.retarget(filter).unwrap();
        let mut impulse = vec![0.0; 200_000];
        impulse[0] = 1.0;
        let mut out = vec![0.0; impulse.len()];
        path.levels(&Planes::mono(&impulse), 0..impulse.len(), &mut out);
        let norm = Amplitude::clamped(out.iter().sum());
        let (norm, lift) = (Db::from_amplitude(norm).get(), path.lift().unwrap().get());
        assert!(norm <= lift, "{filter:?}: {norm} dB over {lift} dB");
        assert!(lift <= norm.max(0.0) + 9.0, "{filter:?}: {lift} for {norm}");
    }
}

/// States a resonant filter made ring past the figure of a milder one that takes them over: the
/// tail counts them.
#[test]
fn the_tail_after_a_change_covers_what_the_states_still_ring() {
    let ringing = KeyFilter::BandPass {
        cutoff: Hz::new(50.0),
        q: Q::new(30.0).unwrap(),
    };
    let mild = KeyFilter::high_pass(Hz::new(2_000.0));
    for floor in [-60.0, -120.0] {
        let floor = Db::new(floor);
        let mut path = KeyPath::<f64>::new(ChannelCount::MONO, RATE);
        path.retarget(ringing).unwrap();
        let key = sine(96_000, Hz::new(50.0), RATE);
        let mut out = vec![0.0; key.len()];
        path.levels(&Planes::mono(&key), 0..key.len(), &mut out);
        let asked = path.tail_at(mild, floor);
        path.retarget(mild).unwrap();
        let tail = path.tail(floor);
        assert_eq!(asked, tail);
        let silence = vec![0.0; 96_000];
        let mut out = vec![0.0; silence.len()];
        path.levels(&Planes::mono(&silence), 0..silence.len(), &mut out);
        let level = floor.get().min(Db::FLOOR.get());
        let level = Db::new(level).to_amplitude().get();
        let rang = out.iter().rposition(|&y| y > level).map_or(0, |n| n + 1);
        let tail = tail.samples().unwrap().get();
        assert!(rang <= tail, "{floor:?}: {rang} > {tail}");
    }
}

/// The channels of a key path are independent: the level of a key of several channels is the
/// loudest of what a mono path makes of each, bit for bit, with a filter that stays and one that a
/// signal drives, over blocks of odd sizes, through a NaN in one channel and after it.
#[test]
fn the_level_of_several_channels_is_the_loudest_of_mono_paths() {
    let band = |centre| KeyFilter::BandPass {
        cutoff: Hz::new(centre),
        q: Q::new(4.0).unwrap(),
    };
    for width in [2, 3, 5] {
        let count = ChannelCount::clamped(width);
        let path = |width| {
            let mut path = KeyPath::<f64>::new(width, RATE);
            path.retarget(band(900.0)).unwrap();
            path
        };
        let mut wide = path(count);
        let mut mono = vec![path(ChannelCount::MONO); width];
        for (block, &n) in [1, 33, 64, 7, 65].iter().enumerate() {
            let mut key: Vec<f64> = (0..width)
                .flat_map(|c| noise(n, (100 * block + c + 1) as u64))
                .collect();
            if block == 2 {
                key[(width - 2) * n + n / 3] = f64::NAN;
            }
            // Odd blocks run through designs that differ from frame to frame.
            let designs: Vec<_> = (0..n)
                .map(|k| {
                    band(300.0 + 20.0 * k as f64)
                        .design::<f64>(RATE)
                        .unwrap()
                        .unwrap()
                })
                .collect();
            let level = |path: &mut KeyPath<f64>, key: Planes<'_, f64>| {
                let mut out = vec![0.0; n];
                if block % 2 == 0 {
                    path.levels(&key, 0..n, &mut out);
                } else {
                    path.levels_designed(&key, 0..n, &mut out, &designs);
                }
                out
            };
            let got = level(&mut wide, Planes::new(&key, count).unwrap());
            let mut loudest = vec![0.0f64; n];
            for (mono, key) in mono.iter_mut().zip(key.chunks_exact(n)) {
                for (loudest, level) in loudest.iter_mut().zip(level(mono, Planes::mono(key))) {
                    *loudest = loudest.max(level);
                }
            }
            let bits = |x: &[f64]| x.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(
                bits(&got),
                bits(&loudest),
                "{width} channels, block {block}"
            );
        }
    }
}
