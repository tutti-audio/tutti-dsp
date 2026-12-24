use super::*;
use crate::testing::{cents, frames_to_rest, peak_near};
use crate::{Clarinet, ClarinetControls};
use assert_no_alloc::assert_no_alloc;
use core::f64::consts::TAU;
use tutti_dsp_fixtures::{assert_tail_covers, dtft_magnitude, noise};
use tutti_test_support::range_contract::{RangeContract, check_range_contract};

fn flow_of(aperture: f64, recovery: f64) -> DoubleReedFlow {
    DoubleReedFlow::new(
        ReedAperture::new(aperture).unwrap(),
        PressureRecovery::new(recovery).unwrap(),
    )
}

fn controls(frequency: f64, apex: f64, loss: f64) -> DoubleReedControls {
    DoubleReedControls {
        frequency: Hz::new(frequency),
        apex: ApexRatio::new(apex).unwrap(),
        loss: RadiationLoss::new(loss).unwrap(),
        reed: DoubleReedFlow::DEFAULT,
    }
}

/// The default reed and bore at `frequency` Hz.
fn at(frequency: f64) -> DoubleReedControls {
    controls(frequency, 0.3, 0.03)
}

fn reed_at<F: Real>(c: &DoubleReedControls, rate: f64) -> DoubleReed<F> {
    let highest = HighestPitch::new(Hz::new(2_000.0)).unwrap();
    let mut r = DoubleReed::new(
        LowestPitch::DEFAULT,
        highest,
        SampleRate::new(rate).unwrap(),
    );
    r.retarget(c);
    r
}

fn reed(c: &DoubleReedControls) -> DoubleReed<f64> {
    reed_at(c, 48_000.0)
}

/// A second of a steady blow at `rate`; the last third of a second or so.
fn steady_at(c: &DoubleReedControls, pressure: f64, rate: f64) -> Vec<f64> {
    let mut x = vec![pressure; rate as usize];
    reed_at(c, rate).process(&mut x);
    let window = (16_384.0 * rate / 48_000.0) as usize;
    x.split_off(x.len() - window)
}

fn steady(c: &DoubleReedControls, pressure: f64) -> Vec<f64> {
    steady_at(c, pressure, 48_000.0)
}

/// The Hann-windowed level of `x` at `w` radians a frame.
fn level(x: &[f64], w: f64) -> f64 {
    let len = x.len() as f64;
    let windowed: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(n, &v)| v * (0.5 - 0.5 * (TAU * n as f64 / len).cos()))
        .collect();
    dtft_magnitude(&windowed, w) * 4.0 / len
}

fn loudest(x: &[f64]) -> f64 {
    x.iter().fold(0.0, |a, v| a.max(v.abs()))
}

#[test]
fn the_aperture_and_recovery_keep_the_range_checked_shape() {
    check_range_contract(&RangeContract {
        new: ReedAperture::new,
        get: ReedAperture::get,
        valid: &[0.05, 0.3, 0.4],
        invalid: &[0.049, 0.0, 0.401, -0.3, f64::NAN, f64::INFINITY],
    });
    check_range_contract(&RangeContract {
        new: PressureRecovery::new,
        get: PressureRecovery::get,
        valid: &[-1.0, 0.0, 0.5, 0.9],
        invalid: &[-1.001, 0.901, 1.0, f64::NAN, f64::INFINITY],
    });
}

/// The flow at the drop `x - psi x (1 - x)^2` is `zeta (1 - x) sqrt(x)` over the whole reed, the
/// same in `f32`; a drop of 1 or more shuts it, and suction passes `-zeta sqrt(-drop)`.
#[test]
fn the_flow_is_the_reeds_opening_times_bernoulli() {
    for zeta in [0.05, 0.3, 0.4] {
        for psi in [-1.0, 0.0, 0.5, 0.9] {
            let reed = flow_of(zeta, psi);
            for i in 0..=100 {
                let x = f64::from(i) / 100.0;
                let drop = x - psi * x * (1.0 - x) * (1.0 - x);
                let want = zeta * (1.0 - x) * x.sqrt();
                let got = reed.flow(drop);
                assert!((got - want).abs() < 1e-9, "{zeta} {psi} {x}: {got} {want}");
                let single = f64::from(reed.flow(drop as f32));
                assert!((single - want).abs() < 2e-3, "{zeta} {psi} {x}: {single}");
            }
            for drop in [1.0, 1.5, 1e9] {
                assert_eq!(reed.flow(drop), 0.0);
            }
            for drop in [-0.04, -1.0, -9.0] {
                assert!((reed.flow::<f64>(drop) + zeta * (-drop).sqrt()).abs() < 1e-12);
            }
        }
    }
}

/// The flow is largest at a drop of `(1 - 4 psi / 9) / 3`: a third with no recovery, 0.26 at the
/// default's.
#[test]
fn the_recovery_moves_the_largest_flow_to_a_lower_pressure() {
    for (psi, want) in [(0.0, 1.0 / 3.0), (0.5, 0.259_259)] {
        let reed = flow_of(0.3, psi);
        let at = (0..1_000)
            .map(|i| f64::from(i) / 1_000.0)
            .max_by(|&a, &b| reed.flow(a).total_cmp(&reed.flow(b)))
            .unwrap();
        assert!((at - want).abs() < 2e-3, "{psi}: {at}");
    }
}

/// The root against the bore holds both laws: `f = flow(drive - z f)`.
#[test]
fn the_reed_and_the_bore_agree_on_the_flow() {
    for zeta in [0.05, 0.4] {
        for psi in [-1.0, 0.5, 0.9] {
            let reed = flow_of(zeta, psi);
            for z in [0.0, 0.3, 1.0] {
                for i in -30..=30 {
                    let drive = f64::from(i) / 20.0;
                    let f = reed.flow_against(drive, z);
                    let want = reed.flow(drive - z * f);
                    assert!(
                        (f - want).abs() < 1e-9,
                        "{zeta} {psi} {z} {drive}: {f} {want}"
                    );
                }
            }
        }
    }
}

/// Silent at a pressure of 0.3 and, the reed shut, at 1; speaking at the threshold the docs state.
#[test]
fn a_note_speaks_above_the_threshold_and_is_silent_below_it() {
    for (f0, speaks) in [(220.0, 0.36), (440.0, 0.36), (880.0, 0.4)] {
        for silent in [0.3, 1.0] {
            let top = loudest(&steady(&at(f0), silent));
            assert!(top < 1e-3, "{f0} Hz at {silent}: {top}");
        }
        let top = loudest(&steady(&at(f0), speaks));
        assert!(top > 0.05, "{f0} Hz at {speaks}: {top}");
    }
}

/// The cents from the nearest harmonic of the pitch to the strongest partial near it.
fn off(c: &DoubleReedControls, pressure: f64, rate: f64) -> f64 {
    let y = steady_at(c, pressure, rate);
    assert!(loudest(&y) > 2e-3, "{c:?} at {pressure}, {rate}: silent");
    let w = TAU * c.frequency.get() / rate;
    let n = (1..=8)
        .max_by(|&a, &b| level(&y, w * f64::from(a)).total_cmp(&level(&y, w * f64::from(b))))
        .unwrap();
    let want = w * f64::from(n);
    cents(peak_near(&y, want), want)
}

/// Cases over the range the docs bound, with the worst found in a sweep of it: pitch, apex, loss,
/// aperture, recovery and pressure.
const BOUNDED: [(f64, f64, f64, f64, f64, f64); 9] = [
    (58.27, 0.38, 0.01, 0.3, 0.9, 0.36),
    (58.27, 0.3, 0.03, 0.3, 0.5, 0.7),
    (98.0, 0.3, 0.03, 0.3, 0.5, 0.38),
    (220.0, 0.45, 0.1, 0.3, 0.0, 0.7),
    (440.0, 0.3, 0.03, 0.1, 0.5, 0.85),
    (880.0, 0.3, 0.03, 0.3, 0.5, 0.5),
    (1_500.0, 0.45, 0.01, 0.3, -1.0, 0.85),
    (2_000.0, 0.38, 0.01, 0.3, 0.5, 0.7),
    (220.0, 0.3, 0.03, 0.3, 0.5, 1.5),
];

fn holds_the_bound(rate: f64) {
    for (f0, apex, loss, zeta, psi, pm) in BOUNDED {
        let c = DoubleReedControls {
            reed: flow_of(zeta, psi),
            ..controls(f0, apex, loss)
        };
        // A pressure of 1 or more holds a still reed shut, so it is reached from a softer blow.
        if pm >= 1.0 {
            let mut r = reed_at::<f64>(&c, rate);
            r.process(&mut vec![0.7; rate as usize / 2]);
            let mut x = vec![pm; rate as usize / 2];
            r.process(&mut x);
            let y = &x[x.len() - (rate / 3.0) as usize..];
            assert!(loudest(y) > 2e-3, "{f0} Hz at {pm}, {rate}: silent");
            let w = TAU * f0 / rate;
            let off = cents(peak_near(y, w), w);
            assert!(off.abs() < 3.5, "{f0} Hz at {pm}, {rate}: {off}");
            continue;
        }
        let off = off(&c, pm, rate);
        assert!(
            off.abs() < 3.5,
            "{f0} Hz, {apex}, {zeta}, {psi}, {pm}, {rate}: {off}"
        );
    }
}

#[test]
fn the_pitch_holds_at_44_1_khz() {
    holds_the_bound(44_100.0);
}

#[test]
fn the_pitch_holds_at_48_khz() {
    holds_the_bound(48_000.0);
}

#[test]
fn the_pitch_holds_at_96_khz() {
    holds_the_bound(96_000.0);
}

/// A narrow apex with a wide aperture pulls past the bound, to under 12 cents.
#[test]
fn a_narrow_apex_and_a_wide_reed_pull_further() {
    let c = DoubleReedControls {
        reed: flow_of(0.4, 0.5),
        ..controls(58.27, 0.2, 0.01)
    };
    let off = off(&c, 0.5, 48_000.0).abs();
    assert!((3.5..12.0).contains(&off), "{off}");
}

/// The second harmonic is over half the first, where the clarinet's is under a twentieth.
#[test]
fn even_harmonics_are_strong_where_a_clarinets_are_weak() {
    for f0 in [110.0, 220.0, 440.0] {
        let w = TAU * f0 / 48_000.0;
        let ratio = |y: &[f64]| {
            let at = peak_near(y, w);
            level(y, 2.0 * at) / level(y, at)
        };
        for pm in [0.45, 0.55] {
            let cone = ratio(&steady(&at(f0), pm));
            assert!(cone > 0.5, "{f0} Hz, {pm}: {cone}");
            let mut c = Clarinet::<f64>::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
            c.retarget(&ClarinetControls {
                frequency: Hz::new(f0),
                ..ClarinetControls::DEFAULT
            });
            let mut x = vec![pm; 48_000];
            c.process(&mut x);
            let cylinder = ratio(&x[48_000 - 16_384..]);
            assert!(cylinder < 0.05, "{f0} Hz, {pm}: {cylinder}");
        }
    }
}

/// The spectral centroid, in harmonics, of the partials of `f0` under 2.6 radians a frame.
fn centroid(f0: f64, pressure: f64) -> f64 {
    let y = steady(&at(f0), pressure);
    let w = peak_near(&y, TAU * f0 / 48_000.0);
    let (mut moment, mut power) = (0.0, 0.0);
    for k in (1..30).take_while(|&k| w * f64::from(k) < 2.6) {
        let a = level(&y, w * f64::from(k));
        moment += f64::from(k) * a * a;
        power += a * a;
    }
    moment / power
}

/// The tone brightens from the threshold to a pressure of 0.45, and darkens again well past it.
#[test]
fn more_pressure_brightens_the_tone_from_the_threshold() {
    for f0 in [110.0, 220.0] {
        let [soft, firm, hard] = [0.34, 0.45, 0.8].map(|pm| centroid(f0, pm));
        assert!(firm > 1.2 * soft, "{f0} Hz: {soft} {firm}");
        assert!(hard < firm, "{f0} Hz: {firm} {hard}");
    }
}

/// At a narrow apex a harder blow takes the note to its octave: no partial is left at the pitch.
#[test]
fn the_second_register_is_the_octave() {
    let c = controls(220.0, 0.2, 0.03);
    let w = TAU * 220.0 / 48_000.0;
    for (pm, register) in [(0.45, 1.0), (0.7, 2.0)] {
        let y = steady(&c, pm);
        let off = cents(peak_near(&y, register * w), register * w);
        assert!(off.abs() < 3.5, "{pm}: {off}");
        let [first, octave] = [w, 2.0 * w].map(|w| level(&y, w));
        if register > 1.0 {
            assert!(first < 0.02 * octave, "{pm}: {first} {octave}");
        } else {
            assert!(first > octave, "{pm}: {first} {octave}");
        }
    }
}

/// While blown the tail is not known; with the breath stopped the instrument is under the floor of
/// the pressure past it, after a steady blow and after a rough one of either sign. The bound is far
/// longer than the ring: at least five times the ring left above the floor.
#[test]
fn the_reed_is_silent_past_its_tail_once_the_breath_stops() {
    let rough: Vec<f64> = noise(12_000, 9).iter().map(|v| v.signum()).collect();
    for c in [at(440.0), controls(880.0, 0.2, 0.01), at(2_000.0)] {
        for blow in [vec![0.6; 12_000], rough.clone()] {
            for floor in [Db::new(-60.0), Db::new(-120.0)] {
                let mut r = reed(&c);
                r.process(&mut blow.clone());
                assert_eq!(r.tail(floor), Tail::Unknown);
                let first = r.tick(0.0);
                let Tail::Finite(tail) = r.tail(floor) else {
                    panic!("a finite tail")
                };
                let tail = tail.get();
                let mut y = vec![0.0; tail + 4_800];
                r.process(&mut y[1..]);
                y[0] = first;
                let what = format!("{} Hz, {floor:?}", c.frequency.get());
                assert_tail_covers(&what, &[1.0], tail, floor, &[&y]);
                let ring = y
                    .iter()
                    .rposition(|v| v.abs() > floor.to_amplitude().get())
                    .unwrap_or(0);
                assert!(tail > 5 * ring, "{what}: {tail} against {ring}");
            }
        }
    }
}

/// After a blow the instrument comes to rest, and gives exactly nothing from then on.
#[test]
fn the_reed_comes_to_rest_after_the_breath_stops() {
    flush_denormals::with_no_denormals(|| {
        let mut r = reed_at::<f32>(&at(440.0), 48_000.0);
        assert!(r.is_at_rest());
        let mut x = vec![0.0f32; 4_800];
        r.process(&mut x);
        assert!(x.iter().all(|&y| y == 0.0) && r.is_at_rest());
        let frames = frames_to_rest(
            &mut r,
            |r, x| r.process(x),
            DoubleReed::is_at_rest,
            4_800,
            480_000,
        );
        assert!(frames.is_some());
        let mut silence = vec![0.0f32; 4_800];
        r.process(&mut silence);
        assert!(silence.iter().all(|&y| y == 0.0));
    });
}

fn bits(y: &[f64]) -> Vec<u64> {
    y.iter().map(|v| v.to_bits()).collect()
}

/// A reset instrument gives, bit for bit, what a new one at its controls gives, and is at rest.
#[test]
fn a_reset_reed_is_a_new_one() {
    let c = at(220.0);
    let mut r = reed(&c);
    r.process(&mut vec![0.6; 3_000]);
    assert!(!r.is_at_rest());
    r.reset();
    assert!(r.is_at_rest());
    assert!(matches!(r.tail(Db::new(-60.0)), Tail::Finite(_)));
    let (mut again, mut fresh) = (vec![0.6; 3_000], vec![0.6; 3_000]);
    r.process(&mut again);
    reed(&c).process(&mut fresh);
    assert_eq!(bits(&again), bits(&fresh));
}

/// `advance` ends a blow as a frame of no pressure does, and on an instrument at rest it leaves what
/// running silence leaves.
#[test]
fn advance_is_running_silence_on_a_reed_at_rest() {
    let c = at(440.0);
    let mut r = reed(&c);
    r.tick(0.6);
    r.advance(Samples::new(0));
    assert_eq!(r.tail(Db::new(-60.0)), Tail::Unknown);
    r.advance(Samples::new(1));
    assert!(matches!(r.tail(Db::new(-60.0)), Tail::Finite(_)));
    let (mut ran, mut skipped) = (reed(&c), reed(&c));
    ran.process(&mut vec![0.0; 1_000]);
    skipped.advance(Samples::new(1_000));
    let (mut x, mut y) = (vec![0.6; 1_000], vec![0.6; 1_000]);
    ran.process(&mut x);
    skipped.process(&mut y);
    assert_eq!(x, y);
}

/// A NaN or an infinity in the pressure does not latch: the instrument is reset after the block, and
/// the next one is a new instrument's bit for bit.
#[test]
fn a_non_finite_pressure_resets_the_reed() {
    let c = at(440.0);
    for bad in [f64::NAN, f64::NEG_INFINITY] {
        let mut r = reed(&c);
        let mut x = vec![0.6; 2_000];
        x[1_000] = bad;
        r.process(&mut x);
        assert!(r.is_finite(), "{bad}");
        let (mut after, mut fresh) = (vec![0.6; 2_000], vec![0.6; 2_000]);
        r.process(&mut after);
        reed(&c).process(&mut fresh);
        assert!(fresh.iter().any(|&y| y != 0.0));
        assert_eq!(bits(&after), bits(&fresh), "{bad}");
    }
}

/// An endless pressure shuts the reed: nothing that is not finite reaches the bore.
#[test]
fn an_infinite_pressure_shuts_the_reed() {
    let mut r = reed(&at(440.0));
    let mut x = vec![0.6; 2_000];
    x[1_000] = f64::INFINITY;
    r.process(&mut x);
    assert!(r.is_finite() && x.iter().all(|y| y.is_finite()));
    assert!(x[1_500..].iter().any(|&y| y != 0.0));
}

/// At the corners of the controls and under a hostile pressure, far past any mouth's and of either
/// sign, every output is finite and the instrument stays bounded by what it is blown with.
#[test]
fn every_output_is_finite_at_the_corners() {
    let pressures: Vec<f32> = noise(2_000, 5).iter().map(|&v| 1e4 * v as f32).collect();
    for frequency in [0.0, f64::NAN, 1.0, 100.0, 1e9] {
        for (apex, loss) in [(0.2, 0.01), (0.45, 0.1)] {
            for (zeta, psi) in [(0.05, -1.0), (0.4, 0.9)] {
                let c = DoubleReedControls {
                    reed: flow_of(zeta, psi),
                    ..controls(frequency, apex, loss)
                };
                for blow in [pressures.clone(), vec![1e4; 2_000], vec![-1e4; 2_000]] {
                    let mut r = reed_at::<f32>(&c, 48_000.0);
                    let mut x = blow;
                    for p in &mut x {
                        *p = r.tick(*p);
                    }
                    assert!(x.iter().all(|y| y.is_finite() && y.abs() < 1e7), "{c:?}");
                }
            }
        }
    }
}

/// Nothing but `new` allocates.
#[test]
fn the_per_block_methods_do_not_allocate() {
    let mut r = reed(&at(440.0));
    let mut x = vec![0.6; 512];
    assert_no_alloc(|| {
        r.retarget(&at(87.0));
        r.process(&mut x);
        r.tick(0.0);
        let _ = r.tail(Db::new(-60.0));
        let _ = (r.is_at_rest(), r.is_finite());
        r.advance(Samples::new(64));
        r.reset();
    });
}

#[cfg(feature = "param")]
#[test]
fn the_reed_controls_are_param_values_with_their_own_ranges() {
    use tutti_param::{Param, ParamValue};

    let aperture = |v| ReedAperture::new(v).unwrap();
    let control = Param::new(aperture(0.3));
    let reader = control.clone();
    control.store(aperture(0.1));
    assert_eq!(reader.load(), aperture(0.1));
    assert_eq!(ReedAperture::checked_from_cell(0.5), None);
    assert_eq!(ReedAperture::checked_from_cell(f64::NAN), None);
    assert_eq!(ReedAperture::from_cell(0.9).to_cell(), 0.4);

    let recovery = |v| PressureRecovery::new(v).unwrap();
    let control = Param::new(recovery(0.5));
    control.store(recovery(-0.5));
    assert_eq!(control.load(), recovery(-0.5));
    assert_eq!(PressureRecovery::checked_from_cell(1.0), None);
    assert_eq!(PressureRecovery::from_cell(2.0).to_cell(), 0.9);
}

#[test]
fn the_defaults_are_the_ones_stated() {
    let reed = DoubleReedControls::DEFAULT;
    assert_eq!(reed, at(440.0));
    assert_eq!(reed.reed, flow_of(0.3, 0.5));
    let cone = ConeControls::DEFAULT;
    assert_eq!(
        (cone.frequency, cone.apex.get(), cone.loss.get()),
        (Hz::new(220.0), 0.3, 0.03)
    );
}
