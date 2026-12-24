//! Least-squares fits of a level in dB over time.

use tutti_units::Seconds;

use crate::Level;

/// The two-line fit is taken when it leaves under this part of the one line's squared error.
const TWO_LINES: f64 = 0.5;

/// ... and when the two lines' rates differ by at least this many dB/s.
const RATES_APART: f64 = 1.0;

/// The fewest points of each of two lines.
const FEWEST: usize = 4;

/// A straight line `level = start - rate * time`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Line {
    /// The level at time 0, in dB.
    pub start: f64,
    /// How fast the level falls, in dB/s: positive for a decay.
    pub rate: f64,
    /// The mean squared distance of the points from the line, in dB².
    pub error: f64,
}

/// The least-squares line through `points`, or `None` for fewer than two or all at one time.
#[must_use]
pub fn line(points: &[Level]) -> Option<Line> {
    let n = points.len() as f64;
    if points.len() < 2 {
        return None;
    }
    let t = points.iter().map(|p| p.time).sum::<f64>() / n;
    let y = points.iter().map(|p| p.db).sum::<f64>() / n;
    let spread: f64 = points.iter().map(|p| (p.time - t).powi(2)).sum();
    if spread <= 0.0 {
        return None;
    }
    let slope = points
        .iter()
        .map(|p| (p.time - t) * (p.db - y))
        .sum::<f64>()
        / spread;
    let error = points
        .iter()
        .map(|p| (p.db - y - slope * (p.time - t)).powi(2))
        .sum::<f64>()
        / n;
    Some(Line {
        start: y - slope * t,
        rate: -slope,
        error,
    })
}

/// The decay of a level: one straight line in dB, or two that meet at a knee, as a piano's prompt
/// sound and aftersound.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecayFit {
    /// The level of the fit at time 0, in dB.
    pub start: f64,
    /// The rate before the knee, or of the one line, in dB/s: positive for a decay.
    pub early: f64,
    /// The rate after the knee, in dB/s.
    pub late: Option<f64>,
    /// Where the two lines meet.
    pub knee: Option<Seconds>,
}

impl DecayFit {
    /// The time to fall 60 dB at the early rate, or `None` for a level that does not fall.
    #[must_use]
    pub fn t60(&self) -> Option<Seconds> {
        (self.early > 0.0).then(|| Seconds::new(60.0 / self.early))
    }
}

/// Solves the symmetric system `m x = v` of three unknowns by Gaussian elimination.
fn solve3(mut m: [[f64; 4]; 3]) -> Option<[f64; 3]> {
    for col in 0..3 {
        let pivot = (col..3).max_by(|&a, &b| m[a][col].abs().total_cmp(&m[b][col].abs()))?;
        m.swap(col, pivot);
        if m[col][col].abs() < 1e-12 {
            return None;
        }
        let pivot_row = m[col];
        for (r, row) in m.iter_mut().enumerate() {
            if r != col {
                let f = row[col] / pivot_row[col];
                for (x, p) in row.iter_mut().zip(pivot_row) {
                    *x -= f * p;
                }
            }
        }
    }
    Some(core::array::from_fn(|i| m[i][3] / m[i][i]))
}

/// The continuous line with a bend at `knee`: `a + b t + c max(0, t - knee)`.
fn bent(points: &[Level], knee: f64) -> Option<([f64; 3], f64)> {
    let mut m = [[0.0; 4]; 3];
    for p in points {
        let row = [1.0, p.time, (p.time - knee).max(0.0), p.db];
        for (i, out) in m.iter_mut().enumerate() {
            for (x, r) in out.iter_mut().zip(row) {
                *x += row[i] * r;
            }
        }
    }
    let [a, b, c] = solve3(m)?;
    let error = points
        .iter()
        .map(|p| (p.db - a - b * p.time - c * (p.time - knee).max(0.0)).powi(2))
        .sum::<f64>()
        / points.len() as f64;
    Some(([a, b, c], error))
}

/// The decay of `points`, in time order: the least-squares line, or the two lines that meet at a
/// point's time where they leave under half its squared error and their rates are at least 1 dB/s
/// apart. `None` as for [`line`](fn@line).
#[must_use]
pub fn two_lines(points: &[Level]) -> Option<DecayFit> {
    let one = line(points)?;
    let mut best: Option<([f64; 3], f64, f64)> = None;
    if points.len() >= 2 * FEWEST {
        for p in &points[FEWEST - 1..points.len() - FEWEST] {
            if let Some((c, error)) = bent(points, p.time)
                && best.is_none_or(|b| error < b.1)
            {
                best = Some((c, error, p.time));
            }
        }
    }
    Some(match best {
        Some(([a, b, c], error, knee))
            if error < TWO_LINES * one.error && c.abs() >= RATES_APART =>
        {
            DecayFit {
                start: a,
                early: -b,
                late: Some(-(b + c)),
                knee: Some(Seconds::new(knee)),
            }
        }
        _ => DecayFit {
            start: one.start,
            early: one.rate,
            late: None,
            knee: None,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn points(level: impl Fn(f64) -> f64) -> Vec<Level> {
        (0..200)
            .map(|i| {
                let time = 0.02 * f64::from(i);
                Level {
                    time,
                    db: level(time),
                }
            })
            .collect()
    }

    #[test]
    fn a_straight_level_is_one_line() {
        let fit = two_lines(&points(|t| -3.0 - 12.0 * t)).unwrap();
        assert!((fit.early - 12.0).abs() < 1e-9 && (fit.start + 3.0).abs() < 1e-9);
        assert_eq!((fit.late, fit.knee), (None, None));
        assert!((fit.t60().unwrap().get() - 5.0).abs() < 1e-9);
    }

    /// 30 dB/s to a knee at 1.2 s and 4 dB/s after it.
    #[test]
    fn a_bent_level_is_two_lines_and_a_knee() {
        let fit = two_lines(&points(|t| {
            if t < 1.2 {
                -30.0 * t
            } else {
                -36.0 - 4.0 * (t - 1.2)
            }
        }))
        .unwrap();
        assert!((fit.early - 30.0).abs() < 1e-6, "{fit:?}");
        assert!((fit.late.unwrap() - 4.0).abs() < 1e-6, "{fit:?}");
        assert!((fit.knee.unwrap().get() - 1.2).abs() < 1e-9, "{fit:?}");
    }
}
