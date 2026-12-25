use alloc::vec::Vec;

use tutti_dsp_fixtures::noise;

use super::*;

/// The sum of one frame taken alone: the definition, added from 0 in the order of `k`.
fn alone(taps: &[f32], x: &[f32], n: usize) -> f32 {
    taps.iter()
        .enumerate()
        .take(n + 1)
        .fold(0.0, |sum, (k, &h)| sum + h * x[n - k])
}

/// Every frame has the bits of its sum taken alone, whether it is summed beside others or not:
/// through blocks of every length about [`SIDE`], taps shorter and longer than a block, and a line
/// that wraps many times and is skipped over.
#[test]
fn a_frame_summed_beside_others_has_its_own_bits() {
    let signal: Vec<f32> = noise(4_000, 5).iter().map(|&v| v as f32).collect();
    for len in [1, 2, 7, 8, 9, 40, 301] {
        let taps: Vec<f32> = noise(len, 9).iter().map(|&v| v as f32).collect();
        let mut line = Line::new(len - 1, 33);
        // What the line has taken, the skipped silence included.
        let mut taken = Vec::new();
        let mut at = 0;
        for i in 0.. {
            let frames = [1, 7, 8, 9, 16, 33, 2][i % 7].min(signal.len() - at);
            if frames == 0 {
                break;
            }
            let block = &signal[at..at + frames];
            at += frames;
            let start = taken.len();
            taken.extend_from_slice(block);
            let mut out = alloc::vec![0.0f32; frames];
            convolve(&taps, line.push(block), &mut out, |y, sum| *y = sum);
            for (n, &y) in (start..).zip(&out) {
                assert_eq!(y.to_bits(), alone(&taps, &taken, n).to_bits(), "{len} {n}");
            }
            #[cfg(feature = "fft")]
            if i % 9 == 4 {
                let silence = [3, len, 2 * len + 1][i % 3];
                line.skip(silence);
                taken.resize(taken.len() + silence, 0.0);
            }
        }
    }
}
