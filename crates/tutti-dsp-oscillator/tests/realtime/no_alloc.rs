//! Every method of an oscillator and an LFO runs without allocating. Every loop in them is over
//! the frames asked for or over a fixed count of terms, so none grows with the input.

use std::num::{NonZeroU32, NonZeroUsize};
use std::sync::Arc;

use assert_no_alloc::assert_no_alloc;
use tutti_dsp_oscillator::{
    Blit, Lfo, LfoWave, MinBlepOscillator, MinBlepSynced, MinBlepTable, MinBlepWave, Oscillator,
    OscillatorStep, OscillatorWave, PulseOscillator, PulseWidth, SubWave, SyncedOscillator, Unison,
    UnisonCopies, UnisonOscillator, UnisonTarget, UnisonWave,
};
use tutti_units::{Bipolar, Cents, Hz, Normalized, Phase, SampleRate, Samples, Seconds};

const WAVES: [OscillatorWave; 4] = [
    OscillatorWave::Sine,
    OscillatorWave::Saw,
    OscillatorWave::Square,
    OscillatorWave::Triangle,
];

#[test]
fn an_oscillator_ticks_without_allocating() {
    let mut oscillators = WAVES.map(Oscillator::new);
    let step = OscillatorStep::<f32>::new(Hz::new(1_234.5), SampleRate::HZ_48000);
    let mut peak = 0.0f32;
    assert_no_alloc(|| {
        for oscillator in &mut oscillators {
            for _ in 0..4_800 {
                peak = peak.max(oscillator.tick(step).abs());
            }
        }
    });
    assert!(peak > 0.9 && peak < 1.1, "{peak}");
}

/// In `f64`, with a step built for every sample (the frequency modulated), and a start phase,
/// `restart` and the getter.
#[test]
fn a_modulated_f64_oscillator_runs_without_allocating() {
    let mut peak = 0.0f64;
    assert_no_alloc(|| {
        for wave in WAVES {
            let mut oscillator = Oscillator::with_phase(wave, Phase::wrapped(0.25).unwrap());
            for n in 0..4_800u32 {
                let hz = Hz::new(200.0 + f64::from(n % 97) * 50.0);
                let step = OscillatorStep::<f64>::new(hz, SampleRate::HZ_48000);
                peak = peak.max(oscillator.tick(step).abs());
            }
            oscillator.restart();
            assert_eq!(oscillator.wave(), wave);
        }
    });
    assert!(peak > 0.9 && peak < 1.1, "{peak}");
}

#[test]
fn a_random_lfo_advances_locates_and_reads_without_allocating() {
    let mut lfos = [
        Lfo::new(
            LfoWave::SampleAndHold { seed: 1 },
            Hz::new(5.0),
            SampleRate::HZ_48000,
        ),
        Lfo::new(
            LfoWave::SmoothRandom { seed: 2 },
            Hz::new(-5.0),
            SampleRate::HZ_48000,
        ),
    ]
    .map(|lfo| lfo.with_delay(Seconds::new(0.5)));
    let mut peak = 0.0f64;
    assert_no_alloc(|| {
        for lfo in &mut lfos {
            for k in 0..10_000 {
                lfo.advance(Samples::new(16));
                peak = peak.max(lfo.value().get().abs());
                if k % 1_000 == 0 {
                    lfo.locate(f64::from(k));
                }
            }
        }
    });
    assert!(peak > 0.5, "{peak}");
}

#[test]
fn an_lfo_advances_and_reads_without_allocating() {
    let mut lfo = Lfo::new(LfoWave::Triangle, Hz::new(5.0), SampleRate::HZ_48000);
    let mut peak = 0.0f64;
    assert_no_alloc(|| {
        for _ in 0..10_000 {
            lfo.advance(Samples::new(16));
            peak = peak.max(lfo.value().get().abs());
        }
    });
    assert!(peak > 0.9, "{peak}");
}

/// Building, retargeting, locating and resetting an LFO of every wave, with a delay and a fade-in,
/// and reading its curve, none of it allocates.
#[test]
fn building_and_steering_an_lfo_runs_without_allocating() {
    let mut sum = 0.0f64;
    assert_no_alloc(|| {
        for wave in [
            LfoWave::Sine,
            LfoWave::Triangle,
            LfoWave::Square,
            LfoWave::Sawtooth,
            LfoWave::SawtoothDown,
        ] {
            let mut lfo = Lfo::new(wave, Hz::new(3.0), SampleRate::HZ_48000)
                .with_delay(Seconds::new(0.01))
                .with_fade_in(Seconds::new(0.02));
            for round in 0..50 {
                lfo.retarget(Hz::new(1.0 + f64::from(round)), SampleRate::HZ_44100);
                lfo.advance(Samples::new(100));
                sum += lfo.value().get() + lfo.cycles();
                if round % 10 == 0 {
                    lfo.locate(f64::from(round) * 0.37);
                    lfo.locate(1e300);
                    lfo.locate(f64::NAN);
                }
            }
            lfo.restart();
            sum += lfo.value().get() + wave.start().get();
        }
    });
    assert!(sum.is_finite());
}

/// A pulse with a width and a synced oscillator with both frequencies changing on every sample, in
/// both floats, run without allocating.
#[test]
fn a_pulse_and_a_synced_oscillator_tick_without_allocating() {
    let rate = SampleRate::HZ_48000;
    let mut pulse = PulseOscillator::new();
    let mut synced = WAVES.map(SyncedOscillator::new);
    let (mut peak32, mut peak64) = (0.0f32, 0.0f64);
    assert_no_alloc(|| {
        for n in 0..4_800u32 {
            let width = Normalized::new(f64::from(n % 100) / 99.0).unwrap();
            let step = OscillatorStep::<f32>::new(Hz::new(300.0 + f64::from(n % 89) * 40.0), rate);
            peak32 = peak32.max(pulse.tick(step, width).abs());
            for oscillator in &mut synced {
                let master =
                    OscillatorStep::<f64>::new(Hz::new(100.0 + f64::from(n % 31) * 20.0), rate);
                let slave =
                    OscillatorStep::<f64>::new(Hz::new(500.0 + f64::from(n % 97) * 30.0), rate);
                peak64 = peak64.max(oscillator.tick(master, slave).abs());
            }
        }
        pulse.restart();
        synced[0].restart();
    });
    assert!(peak32 > 0.9 && peak32 < 1.1, "{peak32}");
    assert!(peak64 > 0.9 && peak64 < 1.5, "{peak64}");
}

/// The train, in both widths with a step built for every sample, tick
/// without allocating; the 128-bit product and the sines are fixed work.
#[test]
fn a_blit_ticks_without_allocating() {
    let mut train = Blit::new();
    let mut peak = 0.0f64;
    assert_no_alloc(|| {
        for n in 0..4_800u32 {
            let hz = Hz::new(100.0 + f64::from(n % 89) * 53.0);
            let step = OscillatorStep::<f64>::new(hz, SampleRate::HZ_48000);
            let step32 = OscillatorStep::<f32>::new(hz, SampleRate::HZ_48000);
            peak = peak.max(train.tick(step).abs());
            peak = peak.max(f64::from(train.tick(step32).abs()));
        }
    });
    assert!(peak > 0.9 && peak.is_finite(), "{peak}");
}

/// A minBLEP oscillator, free-running and synced, ticks, fills and adds jumps without allocating:
/// the ring and the table are built before.
#[test]
fn a_minblep_oscillator_runs_without_allocating() {
    let mut ramp = vec![0.0; 33];
    for (j, v) in ramp.iter_mut().enumerate() {
        *v = j as f64 / 32.0;
    }
    let table = Arc::new(MinBlepTable::new(&ramp, NonZeroUsize::new(8).unwrap()).unwrap());
    let mut free = [MinBlepWave::Saw, MinBlepWave::Square]
        .map(|wave| MinBlepOscillator::new(wave, Arc::clone(&table)));
    let mut synced = MinBlepSynced::new(MinBlepWave::Saw, table);
    let master = OscillatorStep::<f64>::new(Hz::new(1_000.0), SampleRate::HZ_48000);
    let slave = OscillatorStep::<f64>::new(Hz::new(7_654.3), SampleRate::HZ_48000);
    let mut block = [0.0f64; 256];
    let mut peak = 0.0f64;
    assert_no_alloc(|| {
        for oscillator in &mut free {
            for _ in 0..40 {
                oscillator.fill(&mut block, slave);
                peak = peak.max(block.iter().fold(0.0, |m, v| f64::max(m, v.abs())));
            }
        }
        for _ in 0..10_000 {
            peak = peak.max(synced.tick(master, slave).abs());
        }
    });
    assert!(peak > 0.9 && peak < 3.0, "{peak}");
}

/// A pulse, a sample and hold twice a cycle, a step sequence and a sum of sub-waves, with a count
/// of cycles that ends inside the run.
#[test]
fn an_lfo_reads_steps_and_sub_waves_without_allocating() {
    let levels = [0.5, -1.0, 0.25].map(Bipolar::clamped);
    let waves = [
        SubWave::new(LfoWave::Pulse {
            width: PulseWidth::QUARTER,
        }),
        SubWave::new(LfoWave::SampleAndHoldTwice { seed: 4 }),
    ];
    let mut lfo = Lfo::new(LfoWave::Sine, Hz::new(50.0), SampleRate::HZ_48000)
        .with_cycles(NonZeroU32::new(5).unwrap());
    let mut peak = 0.0f64;
    assert_no_alloc(|| {
        for _ in 0..1_000 {
            lfo.advance(Samples::new(16));
            peak = peak.max(lfo.stepped(&levels).get().abs() + lfo.mix(&waves).abs());
        }
    });
    assert!(peak > 1.0, "{peak}");
    assert_eq!(lfo.mix(&waves), 0.0);
}

/// The law and the oscillator of its copies, of one copy and of eight, ramped on a grid and mixed
/// as each wave, run without allocating.
#[test]
fn a_unison_is_set_and_mixed_without_allocating() {
    let half = Normalized::new(0.5).unwrap();
    let laws = [1, 8].map(|n| Unison::even(UnisonCopies::new(n).unwrap()));
    let mut left = [0.0f32; 16];
    let mut right = [0.0f32; 16];
    let mut peak = 0.0f32;
    assert_no_alloc(|| {
        for law in laws.into_iter().chain([Unison::supersaw()]) {
            let mut oscillator = UnisonOscillator::new(law.copies());
            let mut target = UnisonTarget::default();
            for (i, copy) in law.at(Cents::new(30.0), half, half).iter().enumerate() {
                let hz = copy.ratio * Hz::new(1_000.0);
                target.steps[i] = OscillatorStep::new(hz, SampleRate::HZ_48000);
                (target.left[i], target.right[i]) = (copy.gain, copy.gain);
            }
            for wave in [
                UnisonWave::Sine,
                UnisonWave::Saw,
                UnisonWave::Pulse,
                UnisonWave::Triangle,
            ] {
                oscillator.ramp_to(&target, Samples::new(16));
                for _ in 0..100 {
                    (left, right) = ([0.0; 16], [0.0; 16]);
                    oscillator.mix_into(wave, &mut left, &mut right);
                    oscillator.mix_mono_into(wave, &mut left);
                    peak = left.iter().fold(peak, |m, x| m.max(x.abs()));
                }
            }
        }
    });
    assert!(peak > 0.5 && peak < 8.0, "{peak}");
}
