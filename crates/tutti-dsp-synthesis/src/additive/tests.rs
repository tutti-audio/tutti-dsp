use realfft::RealFftPlanner;
use tutti_test_support::range_contract::{RangeContract, check_range_contract};
use tutti_units::{Amplitude, FrequencyRatio, Hz, SampleRate};

use super::*;
use tutti_dsp_fixtures::lock_in;

const RATE: SampleRate = SampleRate::HZ_48000;
/// Whole periods of every multiple of 10 Hz at 48 kHz.
const WINDOW: usize = 4800;
/// `f64` round-off over a window of sines: a few hundred ulps of 1.
const ROUND_OFF: f64 = 1e-12;

fn partial(ratio: f64, amplitude: f64) -> Partial {
    Partial::new(
        FrequencyRatio::new(ratio).unwrap(),
        Amplitude::new(amplitude).unwrap(),
    )
}

fn controls(frequency: f64, level: f64) -> AdditiveControls {
    AdditiveControls {
        frequency: Hz::new(frequency),
        level: Amplitude::new(level).unwrap(),
    }
}

fn bank(partials: &[Partial]) -> AdditiveBank<f64> {
    AdditiveBank::new(Partials::try_from(partials).unwrap(), RATE)
}

fn render(partials: &[Partial], controls: &AdditiveControls) -> Vec<f64> {
    let mut bank = bank(partials);
    bank.retarget(controls);
    let mut out = vec![0.0; WINDOW];
    bank.process(&mut out);
    out
}

/// **A bank's spectrum has exactly its partials at their amplitudes.** The window is whole
/// periods of every multiple of 10 Hz, so the DFT bin `hz / 10` of a partial holds its amplitude
/// (`2 |X_k| / N`) and every other bin is zero, to the round-off of the sines and the transform.
/// A partial that is not in the bank, or at another amplitude, fails a bin.
#[test]
fn the_spectrum_holds_exactly_the_partials_at_their_amplitudes() {
    let partials = [
        partial(1.0, 0.5),
        partial(2.5, 0.25),
        partial(7.0, 0.125),
        partial(13.0, 0.0625),
        partial(40.0, 0.03125),
    ];
    let out = render(&partials, &controls(480.0, 0.5));
    let fft = RealFftPlanner::<f64>::new().plan_fft_forward(WINDOW);
    let mut input = out.clone();
    let mut bins = fft.make_output_vec();
    fft.process(&mut input, &mut bins).unwrap();
    let expected: Vec<(usize, f64)> = partials
        .iter()
        .map(|p| {
            let hz = 480.0 * p.ratio.get();
            ((hz / 10.0) as usize, p.amplitude.get() * 0.5)
        })
        .collect();
    for (k, bin) in bins.iter().enumerate() {
        let amplitude = 2.0 * bin.norm() / WINDOW as f64;
        let want = expected
            .iter()
            .find(|(bin, _)| *bin == k)
            .map_or(0.0, |&(_, a)| a);
        assert!(
            (amplitude - want).abs() <= ROUND_OFF,
            "bin {k} ({} Hz): {amplitude} against {want}",
            k * 10
        );
    }
}

/// A partial at `ratio * f` and amplitude `a` is the line `a sin(2 pi ratio f t)`, which a window
/// of whole periods reads as `(0, -a)` exactly, in phase as well as amplitude; the output level
/// scales every amplitude.
#[test]
fn each_partial_appears_at_its_frequency_and_amplitude_and_phase() {
    let partials = [partial(1.0, 0.5), partial(2.5, 0.25), partial(7.0, 0.125)];
    let out = render(&partials, &controls(480.0, 0.5));
    for (hz, amplitude) in [(480.0, 0.25), (1_200.0, 0.125), (3_360.0, 0.0625)] {
        let (re, im) = lock_in(&out, Hz::new(hz), RATE);
        assert!(re.abs() <= ROUND_OFF, "{hz} Hz: re {re}");
        assert!((im + amplitude).abs() <= ROUND_OFF, "{hz} Hz: im {im}");
    }
}

/// A partial above the Nyquist is not played: a partial at 25.2 kHz would fold to 22.8 kHz at its
/// full amplitude, and the bank has nothing there; the partial just below (23.52 kHz) is heard at
/// its exact amplitude.
#[test]
fn a_partial_above_the_nyquist_is_absent_and_the_one_below_is_heard() {
    let partials = [partial(1.0, 0.5), partial(49.0, 0.25), partial(52.5, 0.75)];
    let out = render(&partials, &controls(480.0, 1.0));
    let (_, below) = lock_in(&out, Hz::new(23_520.0), RATE);
    assert!((below + 0.25).abs() <= ROUND_OFF);
    for hz in [25_200.0, 22_800.0] {
        let (re, im) = lock_in(&out, Hz::new(hz), RATE);
        assert!(re.hypot(im) <= ROUND_OFF, "{hz} Hz");
    }
    let (_, first) = lock_in(&out, Hz::new(480.0), RATE);
    assert!((first + 0.5).abs() <= ROUND_OFF);
}

/// Raising the frequency drops the partials it pushes past the Nyquist: at 5 kHz the third partial
/// (15 kHz) is heard, at 9 kHz (27 kHz) it is not.
#[test]
fn a_frequency_that_pushes_a_partial_past_the_nyquist_drops_it() {
    let partials = [partial(1.0, 1.0), partial(3.0, 1.0)];
    let low = render(&partials, &controls(5_000.0, 1.0));
    let (_, im) = lock_in(&low, Hz::new(15_000.0), RATE);
    assert!((im + 1.0).abs() <= ROUND_OFF);
    let high = render(&partials, &controls(9_000.0, 1.0));
    for hz in [27_000.0, 21_000.0] {
        let (re, im) = lock_in(&high, Hz::new(hz), RATE);
        assert!(re.hypot(im) <= ROUND_OFF, "{hz} Hz");
    }
}

/// A partial that is not finite plays nothing, and the rest of the bank is unchanged.
#[test]
fn a_frequency_that_is_not_finite_plays_nothing() {
    let partials = [partial(1.0, 1.0)];
    for hz in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let out = render(&partials, &controls(hz, 1.0));
        assert!(out.iter().all(|&y| y == 0.0), "{hz}");
    }
}

/// The phases run on across blocks of any cut: the stream in blocks of 1, 7 and 4800 is one
/// stream, bit for bit.
#[test]
fn any_cut_of_the_stream_into_blocks_renders_the_same_samples() {
    let partials = [partial(1.0, 1.0), partial(2.0, 0.5), partial(5.5, 0.25)];
    let whole = render(&partials, &controls(480.0, 1.0));
    for size in [1, 7, 64, 1000] {
        let mut bank = bank(&partials);
        bank.retarget(&controls(480.0, 1.0));
        let mut out = vec![0.0; WINDOW];
        for chunk in out.chunks_mut(size) {
            bank.process(chunk);
        }
        assert_eq!(out, whole, "blocks of {size}");
    }
}

/// A retarget to another frequency moves the step and not the phase: the sine at 480 Hz for 100
/// frames and then at 960 Hz is continuous at the change (the phase after 100 frames at 480 Hz is
/// `100 * 480 / 48000` cycles, and the next sample at 960 Hz is that phase's sine).
#[test]
fn a_retarget_continues_from_the_phase_it_had() {
    let mut bank = bank(&[partial(1.0, 1.0)]);
    bank.retarget(&controls(480.0, 1.0));
    let mut first = [0.0; 100];
    bank.process(&mut first);
    bank.retarget(&controls(960.0, 1.0));
    let mut second = [0.0; 50];
    bank.process(&mut second);
    let phase = 100.0 * 480.0 / 48_000.0;
    for (n, &y) in second.iter().enumerate() {
        let want = (core::f64::consts::TAU * (phase + n as f64 * 960.0 / 48_000.0)).sin();
        assert!(
            (y - want).abs() <= ROUND_OFF,
            "frame {n}: {y} against {want}"
        );
    }
}

/// `reset` returns every phase to 0: the block after it is the first block again.
#[test]
fn reset_returns_the_phases_to_zero() {
    let partials = [partial(1.0, 1.0), partial(3.0, 0.5)];
    let mut bank = bank(&partials);
    bank.retarget(&controls(480.0, 1.0));
    let mut first = vec![0.0; 300];
    bank.process(&mut first);
    bank.process(&mut [0.0; 17]);
    bank.reset();
    let mut again = vec![0.0; 300];
    bank.process(&mut again);
    assert_eq!(first, again);
}

/// A clone is a bank of its own at the same place: it renders what the original does, and the
/// two do not share phases.
#[test]
fn a_clone_continues_independently_of_the_original() {
    let mut a = bank(&[partial(1.0, 1.0), partial(2.0, 0.5)]);
    a.retarget(&controls(440.0, 1.0));
    a.process(&mut [0.0; 123]);
    let mut b = a.clone();
    let (mut ya, mut yb) = ([0.0; 64], [0.0; 64]);
    a.process(&mut ya);
    b.process(&mut yb);
    assert_eq!(ya, yb);
    // Moving the clone does not move the original.
    b.process(&mut [0.0; 40]);
    let mut next = [0.0; 64];
    a.process(&mut next);
    let mut c = bank(&[partial(1.0, 1.0), partial(2.0, 0.5)]);
    c.retarget(&controls(440.0, 1.0));
    c.process(&mut [0.0; 123 + 64]);
    let mut want = [0.0; 64];
    c.process(&mut want);
    assert_eq!(next, want);
}

/// A partial pushed past the Nyquist by a retarget leaves no tone at the Nyquist: the step it
/// would run at is cut off, which at a phase of a quarter cycle (100 frames at 15 kHz is 31.25
/// periods) would be a full-amplitude alternating tone.
#[test]
fn a_partial_pushed_past_the_nyquist_mid_stream_leaves_no_nyquist_tone() {
    let mut bank = bank(&[partial(1.0, 0.5), partial(3.0, 1.0)]);
    bank.retarget(&controls(5_000.0, 1.0));
    bank.process(&mut [0.0; 100]);
    bank.retarget(&controls(9_000.0, 1.0));
    let mut out = vec![0.0; WINDOW];
    bank.process(&mut out);
    let nyquist: f64 = out
        .iter()
        .enumerate()
        .map(|(n, y)| if n % 2 == 0 { *y } else { -*y })
        .sum::<f64>()
        / WINDOW as f64;
    assert!(nyquist.abs() <= ROUND_OFF, "{nyquist}");
}

#[test]
fn a_bank_has_between_one_and_256_partials() {
    let one = partial(1.0, 1.0);
    assert!(Partials::try_from(&[][..]).is_err());
    assert_eq!(
        Partials::try_from(&[one; 256][..]).unwrap().count().get(),
        256
    );
    assert_eq!(
        Partials::try_from(&[one; 257][..]),
        Err(tutti_units::OutOfRange(257))
    );
    check_range_contract(&RangeContract {
        new: PartialCount::new,
        get: PartialCount::get,
        valid: &[1, 2, 255, 256],
        invalid: &[0, 257, u16::MAX],
    });
}
