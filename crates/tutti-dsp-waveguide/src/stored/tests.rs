use crate::testing::{PLAIN_KARPLUS, PLAIN_WAVEGUIDE};
use core::f64::consts::TAU;

use tutti_dsp_fir::OversamplingFactor;
use tutti_dsp_fixtures::noise;
use tutti_units::{Amplitude, Cents, Db, Hz, Normalized, SampleRate, Samples, Seconds, Tail};

use super::*;
use crate::testing::rings_to;
use crate::{
    BowedControls, BowedString, Brass, BrassControls, Bridge, BridgeAdmittance, CaptureVelocity,
    Clarinet, ClarinetControls, ConicalBore, DecayPoint, DoubleReed, DoubleReedControls, Flute,
    FluteControls, HammerControls, HighestPitch, Inharmonicity, KarplusStrong,
    KarplusStrongControls, LowestPitch, ReflectionPole, StrikeSpeed, StringCount, StringDecay,
    StringLoss, StruckControls, StruckString, WaveguideControls, WaveguideString,
};

const RATE: SampleRate = SampleRate::HZ_48000;

/// The excitations of peak 1: noise, a square at the period, a steady push, one frame and a sine.
fn excitations(period: usize) -> Vec<Vec<f64>> {
    let mut all = Vec::new();
    for len in [1, period / 3 + 1, 3 * period + 7, 40 * period] {
        all.push(noise(len, 17));
        all.push(
            (0..len)
                .map(|n| if n % period < period / 2 { 1.0 } else { -1.0 })
                .collect(),
        );
        all.push(vec![1.0; len]);
        all.push(
            (0..len)
                .map(|n| (TAU * n as f64 / period as f64).sin())
                .collect(),
        );
    }
    all
}

/// Runs `i` with nothing driving it, a frame at a time by `tick`, and asserts that the figure
/// `stored` gives before each frame covers every frame from then on: the output `n` frames on is at
/// most `most / s^n`. With `falls`, the figure must also fall by `s` a frame, which a state the
/// figure leaves out cannot do once it reaches one that it counts.
#[track_caller]
fn assert_bounds<I>(
    what: &str,
    i: &mut I,
    frames: usize,
    falls: bool,
    stored: impl Fn(&I) -> Stored,
    mut tick: impl FnMut(&mut I) -> f64,
) {
    let mut most = Vec::with_capacity(frames);
    let mut y = Vec::with_capacity(frames);
    let mut ever = Vec::with_capacity(frames);
    let mut s = 1.0;
    for _ in 0..frames {
        let figure = stored(i);
        s = figure.circle;
        assert!(figure.most.is_finite(), "{what}: no figure");
        most.push(figure.most);
        ever.push(figure.ever);
        y.push(tick(i).abs());
    }
    assert!(s > 1.0, "{what}: no circle past the unit one");
    // Rounding, and the words a line writes as 0.
    let slack = |x: f64| x * (1.0 + 1e-9) + 1e-15;
    let mut onward: f64 = 0.0;
    let mut loudest: f64 = 0.0;
    for n in (0..frames).rev() {
        loudest = y[n].max(loudest);
        assert!(
            loudest <= slack(ever[n]),
            "{what}: from frame {n} the output reaches {loudest}, past the energy's {}",
            ever[n]
        );
        assert!(
            n + 1 == frames || slack(ever[n]) >= ever[n + 1],
            "{what}: the energy's figure grows at frame {n}"
        );
        onward = y[n].max(onward * s);
        assert!(
            onward <= slack(most[n]),
            "{what}: from frame {n} the output reaches {onward}, past the figure {}",
            most[n]
        );
        if falls && n + 1 < frames {
            assert!(
                slack(most[n]) >= most[n + 1] * s,
                "{what}: the figure does not fall at frame {n}: {} then {}",
                most[n],
                most[n + 1]
            );
        }
    }
}

fn karplus(f: f64, decay: f64, stiffness: f64) -> KarplusStrongControls {
    KarplusStrongControls {
        frequency: Hz::new(f),
        decay: Some(Seconds::new(decay)),
        inharmonicity: Inharmonicity::new(stiffness).unwrap(),
        ..PLAIN_KARPLUS
    }
}

#[test]
fn a_karplus_strong_string_is_bounded_from_every_state() {
    let dull = KarplusStrongControls {
        dynamics: Some(crate::DynamicsBandwidth::new(Hz::new(200.0)).unwrap()),
        ..karplus(440.0, 0.2, 0.0)
    };
    let guitar = KarplusStrongControls {
        loss: StringLoss::default(),
        ..karplus(82.4, 1.0, 1e-4)
    };
    for controls in [
        karplus(220.0, 1.0, 0.0),
        karplus(110.0, 0.5, 3e-4),
        dull,
        guitar,
    ] {
        let period = (48_000.0 / controls.frequency.get()) as usize;
        for (k, x) in excitations(period).iter().enumerate() {
            let mut s = KarplusStrong::<f64>::new(LowestPitch::DEFAULT, RATE);
            s.retarget(&controls);
            x.iter().for_each(|&x| {
                s.tick(x);
            });
            // Half of the states are read by another design than the one that made them.
            if k % 2 == 1 {
                s.retarget(&karplus(controls.frequency.get() * 1.31, 0.7, 1e-4));
            }
            assert_bounds(
                "karplus",
                &mut s,
                20 * period,
                true,
                KarplusStrong::stored,
                |s| s.tick(0.0),
            );
        }
    }
}

fn waveguide(f: f64, decay: f64, pickup: f64) -> WaveguideControls {
    WaveguideControls {
        frequency: Hz::new(f),
        decay: Some(Seconds::new(decay)),
        pickup: Normalized::new(pickup).unwrap(),
        ..PLAIN_WAVEGUIDE
    }
}

#[test]
fn a_waveguide_string_is_bounded_from_every_state() {
    let stiff = WaveguideControls {
        inharmonicity: Inharmonicity::new(5e-4).unwrap(),
        loss: StringLoss::OnePole {
            high_decay: Some(Seconds::new(0.1)),
        },
        ..waveguide(110.0, 1.0, 0.1)
    };
    for controls in [
        waveguide(220.0, 0.5, 0.3),
        waveguide(987.0, 0.2, 0.9),
        stiff,
        WaveguideControls {
            loss: StringLoss::default(),
            ..waveguide(82.4, 1.0, 0.3)
        },
    ] {
        let period = (48_000.0 / controls.frequency.get()) as usize;
        for (k, x) in excitations(period).iter().enumerate() {
            let mut s = WaveguideString::<f64>::new(LowestPitch::DEFAULT, RATE);
            s.retarget(&controls);
            x.iter().for_each(|&x| {
                s.tick(x);
            });
            if k % 2 == 1 {
                s.retarget(&waveguide(controls.frequency.get() * 0.71, 0.4, 0.5));
            }
            assert_bounds(
                "waveguide",
                &mut s,
                20 * period,
                true,
                WaveguideString::stored,
                |s| s.tick(0.0),
            );
        }
    }
}

#[test]
fn a_clarinet_is_bounded_from_every_state() {
    for (f, pole) in [(220.0, -0.7), (880.0, -0.3), (110.0, -0.9)] {
        let controls = ClarinetControls {
            frequency: Hz::new(f),
            reflection: ReflectionPole::new(pole).unwrap(),
            ..ClarinetControls::DEFAULT
        };
        let period = (48_000.0 / f) as usize;
        for (k, x) in excitations(period).iter().enumerate() {
            let mut c = Clarinet::<f64>::new(LowestPitch::DEFAULT, RATE);
            c.retarget(&controls);
            x.iter().for_each(|&x| {
                c.tick(x);
            });
            if k % 2 == 1 {
                c.retarget(&ClarinetControls {
                    frequency: Hz::new(f * 1.21),
                    ..controls
                });
            }
            assert_bounds(
                "clarinet",
                &mut c,
                30 * period,
                false,
                Clarinet::stored,
                |c| c.tick(0.0),
            );
        }
    }
}

#[test]
fn a_flute_is_bounded_from_every_state() {
    for f in [220.0, 1_300.0] {
        let controls = FluteControls {
            frequency: Hz::new(f),
            ..FluteControls::DEFAULT
        };
        let period = (48_000.0 / f) as usize;
        for (k, x) in excitations(period).iter().enumerate() {
            let mut flute = Flute::<f64>::new(LowestPitch::DEFAULT, RATE);
            flute.retarget(&controls);
            x.iter().for_each(|&x| {
                flute.tick(x);
            });
            if k % 2 == 1 {
                flute.retarget(&FluteControls {
                    frequency: Hz::new(f * 0.81),
                    ..controls
                });
            }
            assert_bounds("flute", &mut flute, 20 * period, true, Flute::stored, |f| {
                f.tick(0.0)
            });
        }
    }
}

fn brass_controls(bore: f64, note: u32) -> BrassControls {
    BrassControls {
        frequency: Hz::new(bore),
        lip: BrassControls::lip_for(Hz::new(bore * f64::from(note))),
        ..BrassControls::DEFAULT
    }
}

fn brass(factor: Option<OversamplingFactor>) -> Brass<f64> {
    let highest = HighestPitch::new(Hz::new(1_000.0)).unwrap();
    Brass::with_oversampling(LowestPitch::DEFAULT, highest, RATE, factor)
}

#[test]
fn a_brass_is_bounded_from_every_state() {
    for (bore, note) in [(110.0, 3), (233.0, 2)] {
        let period = (48_000.0 / bore) as usize;
        for x in excitations(period) {
            let mut b = brass(None);
            b.retarget(&brass_controls(bore, note));
            x.iter().for_each(|&x| {
                b.tick(x);
            });
            assert_bounds("brass", &mut b, 20 * period, true, Brass::stored, |b| {
                b.tick(0.0)
            });
        }
    }
}

#[test]
fn a_reed_on_a_cone_is_bounded_from_every_state() {
    for f in [220.0, 660.0] {
        let controls = DoubleReedControls {
            frequency: Hz::new(f),
            ..DoubleReedControls::DEFAULT
        };
        let period = (48_000.0 / f) as usize;
        let highest = HighestPitch::new(Hz::new(1_000.0)).unwrap();
        for (k, x) in excitations(period).iter().enumerate() {
            let mut reed = DoubleReed::<f64>::new(LowestPitch::DEFAULT, highest, RATE);
            reed.retarget(&controls);
            x.iter().for_each(|&x| {
                reed.tick(x);
            });
            let mut bore: ConicalBore<f64> = reed.bore.clone();
            assert_bounds(
                "cone",
                &mut bore,
                20 * period,
                true,
                ConicalBore::stored,
                |b| b.tick(|open, _| open),
            );
            // Any passive reed: it lets through a part of the pressure that changes each frame.
            let mut bore = reed.bore.clone();
            let shares = noise(20 * period, k as u64);
            let mut n = 0;
            assert_bounds(
                "cone under a moving reed",
                &mut bore,
                20 * period,
                true,
                ConicalBore::stored,
                |b| {
                    let t = shares[n].abs();
                    n += 1;
                    b.tick(|open, _| t * open)
                },
            );
        }
    }
}

fn bowed(factor: Option<OversamplingFactor>, f: f64) -> BowedString<f64> {
    let highest = HighestPitch::new(Hz::new(1_500.0)).unwrap();
    let mut s = BowedString::with_oversampling(LowestPitch::DEFAULT, highest, RATE, factor);
    s.retarget(&BowedControls {
        frequency: Hz::new(f),
        capture: CaptureVelocity::new(0.2).unwrap(),
        ..BowedControls::DEFAULT
    });
    s
}

#[test]
fn a_bowed_string_is_bounded_from_every_state() {
    let force = Normalized::new(0.7).unwrap();
    for f in [110.0, 440.0] {
        let period = (48_000.0 / f) as usize;
        for x in excitations(period) {
            let mut s = bowed(None, f);
            x.iter().for_each(|&x| {
                s.tick(0.2 * x, force);
            });
            let mut lifted = s.clone();
            lifted.tick(0.0, Normalized::MIN);
            assert_bounds(
                "lifted bow",
                &mut lifted,
                20 * period,
                false,
                BowedString::stored,
                |s| s.bridge_force(0.0, Normalized::MIN),
            );
            s.tick(0.0, force);
            assert_bounds(
                "still bow",
                &mut s,
                20 * period,
                false,
                BowedString::stored,
                |s| s.bridge_force(0.0, force),
            );
        }
    }
}

fn struck(count: StringCount, factor: Option<OversamplingFactor>, f: f64) -> StruckString<f64> {
    let highest = HighestPitch::new(Hz::new(1_000.0)).unwrap();
    let mut s = StruckString::with_oversampling(LowestPitch::DEFAULT, highest, count, RATE, factor);
    s.retarget(&StruckControls {
        frequency: Hz::new(f),
        detune: [Cents::new(0.0), Cents::new(2.0), Cents::new(-3.0)],
        bridge: Bridge::Admittance(BridgeAdmittance::new(0.002).unwrap()),
        // Times of its own far shorter than a piano's, so that the ring is done within a test.
        decay: StringDecay::Times {
            fundamental: Seconds::new(4.0),
            high: DecayPoint {
                frequency: Hz::new(4_000.0),
                time: Seconds::new(1.0),
            },
        },
        ..StruckControls::DEFAULT
    });
    s
}

/// Strikes `s` and runs it until the hammer has gone and `more` frames after.
fn strike(s: &mut StruckString<f64>, speed: f64, more: usize) {
    s.strike(&HammerControls::DEFAULT, StrikeSpeed::new(speed).unwrap());
    let mut n = 0;
    while s.tail_now(Db::new(-60.0).to_amplitude()) == Tail::Unknown {
        s.tick();
        n += 1;
        assert!(n < 48_000, "the hammer stays");
    }
    (0..more).for_each(|_| {
        s.tick();
    });
}

#[test]
fn a_struck_string_is_bounded_from_every_state() {
    for (count, f) in [
        (StringCount::One, 110.0),
        (StringCount::Two, 262.0),
        (StringCount::Three, 880.0),
    ] {
        let period = (48_000.0 / f) as usize;
        for (speed, more) in [(0.3, 0), (5.0, 1), (2.0, period / 3), (2.0, 7 * period)] {
            let mut s = struck(count, None, f);
            strike(&mut s, speed, more);
            strike(&mut s, speed * 0.5, more / 2);
            assert_bounds(
                "struck",
                &mut s,
                30 * period,
                true,
                StruckString::stored,
                |s| s.tick(),
            );
        }
    }
}

/// The frames of silence after which `y` is at most `floor`, against the figure read before them.
#[track_caller]
fn assert_reading_covers(what: &str, now: Tail, y: &[f64], floor: Db) {
    let ring = rings_to(y, 1.0, floor);
    match now {
        Tail::Finite(frames) => assert!(
            ring < frames.get(),
            "{what}: the ring reaches {ring}, past the reading {frames:?}"
        ),
        Tail::None => assert!(
            y.iter().all(|y| y.abs() <= floor.to_amplitude().get()),
            "{what}: a reading of no tail, and a ring to {ring}"
        ),
        other => panic!("{what}: {other:?}"),
    }
}

#[test]
fn the_reading_of_an_oversampled_instrument_covers_its_half_bands() {
    let floor = Db::new(-60.0);
    let factor = Some(OversamplingFactor::X4);
    let mut b = brass(factor);
    b.retarget(&brass_controls(220.0, 3));
    for blown in [1, 480, 9_600] {
        (0..blown).for_each(|_| {
            b.tick(0.6);
        });
        b.tick(0.0);
        let now = b.tail_now(floor.to_amplitude());
        let y: Vec<f64> = (0..48_000).map(|_| b.tick(0.0)).collect();
        assert_reading_covers("brass", now, &y, floor);
    }
    let force = Normalized::new(0.5).unwrap();
    let mut s = bowed(factor, 220.0);
    for bowed in [30, 480, 9_600] {
        (0..bowed).for_each(|_| {
            s.tick(0.2, force);
        });
        s.tick(0.0, Normalized::MIN);
        let now = s.tail_now(floor.to_amplitude());
        let y: Vec<f64> = (0..96_000).map(|_| s.tick(0.0, Normalized::MIN)).collect();
        assert_reading_covers("bowed", now, &y, floor);
    }
    let mut s = struck(StringCount::Three, factor, 440.0);
    for more in [0, 480] {
        strike(&mut s, 2.0, more);
        let now = s.tail_now(floor.to_amplitude());
        let y: Vec<f64> = (0..96_000).map(|_| s.tick()).collect();
        assert_reading_covers("struck", now, &y, floor);
    }
}

#[test]
fn a_silent_instrument_has_no_tail_and_one_being_played_has_an_unknown_one() {
    let floor = Db::new(-60.0);
    let highest = HighestPitch::new(Hz::new(1_000.0)).unwrap();
    let mut karplus = KarplusStrong::<f64>::new(LowestPitch::DEFAULT, RATE);
    let mut string = WaveguideString::<f64>::new(LowestPitch::DEFAULT, RATE);
    let mut clarinet = Clarinet::<f64>::new(LowestPitch::DEFAULT, RATE);
    let mut flute = Flute::<f64>::new(LowestPitch::DEFAULT, RATE);
    let mut reed = DoubleReed::<f64>::new(LowestPitch::DEFAULT, highest, RATE);
    let mut b = brass(None);
    let mut bow = bowed(None, 220.0);
    let mut s = struck(StringCount::Two, None, 220.0);
    for tail in [
        karplus.tail_now(floor.to_amplitude()),
        string.tail_now(floor.to_amplitude()),
        clarinet.tail_now(floor.to_amplitude()),
        flute.tail_now(floor.to_amplitude()),
        reed.tail_now(floor.to_amplitude()),
        reed.bore.tail_now(floor.to_amplitude()),
        b.tail_now(floor.to_amplitude()),
        bow.tail_now(floor.to_amplitude()),
        s.tail_now(floor.to_amplitude()),
    ] {
        assert_eq!(tail, Tail::None);
    }
    // No level at all is reached by silence only.
    assert_eq!(string.tail_now(Amplitude::SILENT), Tail::None);
    let mut plucked = WaveguideString::<f64>::new(LowestPitch::DEFAULT, RATE);
    plucked.tick(1.0);
    assert_eq!(plucked.tail_now(Amplitude::SILENT), Tail::Unbounded);
    clarinet.tick(0.5);
    flute.tick(0.5);
    reed.tick(0.5);
    b.tick(0.5);
    bow.tick(0.2, Normalized::MAX);
    s.strike(&HammerControls::DEFAULT, StrikeSpeed::new(1.0).unwrap());
    karplus.retarget_in(&self::karplus(330.0, 1.0, 0.0), Samples::new(480));
    assert_eq!(karplus.tail_now(floor.to_amplitude()), Tail::Unknown);
    for tail in [
        clarinet.tail_now(floor.to_amplitude()),
        flute.tail_now(floor.to_amplitude()),
        reed.tail_now(floor.to_amplitude()),
        b.tail_now(floor.to_amplitude()),
        bow.tail_now(floor.to_amplitude()),
        s.tail_now(floor.to_amplitude()),
    ] {
        assert_eq!(tail, Tail::Unknown);
    }
    string.retarget_in(&waveguide(330.0, 1.0, 0.3), Samples::new(480));
    assert_eq!(string.tail_now(floor.to_amplitude()), Tail::Unknown);
}

/// The frames of silence after a note until the reading is [`Tail::None`], asked every 64 frames as
/// a graph asks every block: at least the ring, and `tighter` times under the ceiling that
/// [`tail`] gives at the note's end.
#[track_caller]
fn assert_done_sooner<I>(
    what: &str,
    i: &mut I,
    ceiling: impl Fn(&I, Db) -> Tail,
    now: impl Fn(&I, Amplitude) -> Tail,
    mut silent: impl FnMut(&mut I) -> f64,
    tighter: usize,
) {
    let floor = Db::new(-60.0);
    let mut y = vec![silent(i)];
    let most = ceiling(i, floor).samples().expect("a ceiling").get() / tighter;
    while now(i, floor.to_amplitude()) != Tail::None {
        assert!(
            y.len() < most,
            "{what}: still a tail after {} frames",
            y.len()
        );
        (0..64).for_each(|_| y.push(silent(i)));
    }
    let done = y.len();
    y.extend((0..48_000).map(|_| silent(i)));
    let ring = rings_to(&y, 1.0, floor);
    assert!(
        ring < done,
        "{what}: no tail after {done} frames, and a ring to {ring}"
    );
}

/// Half a second of a note, then silence.
fn play<I>(i: &mut I, mut tick: impl FnMut(&mut I, usize)) {
    (0..24_000).for_each(|n| tick(i, n));
}

#[test]
fn the_reading_is_done_far_sooner_than_the_ceiling() {
    let highest = HighestPitch::new(Hz::new(1_000.0)).unwrap();
    let force = Normalized::new(0.5).unwrap();

    let mut k = KarplusStrong::<f64>::new(LowestPitch::DEFAULT, RATE);
    play(&mut k, |k, n| {
        k.tick(if n < 200 { 1.0 } else { 0.0 });
    });
    assert_done_sooner(
        "karplus",
        &mut k,
        KarplusStrong::tail,
        KarplusStrong::tail_now,
        |k| k.tick(0.0),
        2,
    );

    let mut w = WaveguideString::<f64>::new(LowestPitch::DEFAULT, RATE);
    play(&mut w, |w, n| {
        w.tick(if n == 0 { 1.0 } else { 0.0 });
    });
    assert_done_sooner(
        "waveguide",
        &mut w,
        WaveguideString::tail,
        WaveguideString::tail_now,
        |w| w.tick(0.0),
        5,
    );

    let mut c = Clarinet::<f64>::new(LowestPitch::DEFAULT, RATE);
    play(&mut c, |c, _| {
        c.tick(0.6);
    });
    assert_done_sooner(
        "clarinet",
        &mut c,
        Clarinet::tail,
        Clarinet::tail_now,
        |c| c.tick(0.0),
        800,
    );

    // The flute's ceiling is near its ring already.
    let mut f = Flute::<f64>::new(LowestPitch::DEFAULT, RATE);
    play(&mut f, |f, _| {
        f.tick(0.6);
    });
    assert_done_sooner(
        "flute",
        &mut f,
        Flute::tail,
        Flute::tail_now,
        |f| f.tick(0.0),
        1,
    );

    let mut r = DoubleReed::<f64>::new(LowestPitch::DEFAULT, highest, RATE);
    play(&mut r, |r, _| {
        r.tick(0.6);
    });
    assert_done_sooner(
        "reed",
        &mut r,
        DoubleReed::tail,
        DoubleReed::tail_now,
        |r| r.tick(0.0),
        8,
    );

    let mut b = brass(None);
    b.retarget(&brass_controls(220.0, 3));
    play(&mut b, |b, _| {
        b.tick(0.6);
    });
    assert_done_sooner(
        "brass",
        &mut b,
        Brass::tail,
        Brass::tail_now,
        |b| b.tick(0.0),
        5,
    );

    let mut s = bowed(None, 220.0);
    play(&mut s, |s, _| {
        s.tick(0.2, force);
    });
    assert_done_sooner(
        "lifted bow",
        &mut s.clone(),
        BowedString::tail,
        BowedString::tail_now,
        |s| s.tick(0.0, Normalized::MIN),
        2,
    );
    assert_done_sooner(
        "still bow",
        &mut s,
        BowedString::tail,
        BowedString::tail_now,
        |s| s.tick(0.0, force),
        8,
    );

    // The bridge's loss is part of the strings' times, so the ceiling, which counts the strings'
    // own, is only a few times this reading.
    let mut s = struck(StringCount::One, None, 262.0);
    strike(&mut s, 2.0, 0);
    assert_done_sooner(
        "struck",
        &mut s,
        StruckString::tail,
        StruckString::tail_now,
        |s| s.tick(),
        2,
    );
}
