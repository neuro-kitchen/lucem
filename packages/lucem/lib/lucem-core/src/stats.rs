//! Host statistics lucem's crates share (no GPU). Percentiles and histograms of plain values are
//! kitchen-math's (`kitchen_math::stats::host`); Otsu's split is here, one search for every
//! caller (the session's channel histograms, histology's tissue and cells, the op gallery's
//! preview), each keeping its own bins and where in a bin its threshold falls.

/// Otsu's split of a histogram: the last bin of the lower class, the one that maximises the
/// between-class variance (the first of equal ones). `None` when no split leaves both classes
/// non-empty (no counts, or all in one bin).
pub fn otsu_bin(hist: &[f64]) -> Option<usize> {
    let total: f64 = hist.iter().sum();
    let sum_all: f64 = hist.iter().enumerate().map(|(i, &c)| i as f64 * c).sum();
    let (mut w0, mut sum0, mut best, mut at) = (0.0, 0.0, -1.0, None);
    for (i, &c) in hist.iter().enumerate() {
        w0 += c;
        sum0 += i as f64 * c;
        let w1 = total - w0;
        if w0 == 0.0 {
            continue;
        }
        if w1 == 0.0 {
            break;
        }
        let (m0, m1) = (sum0 / w0, (sum_all - sum0) / w1);
        let between = w0 * w1 * (m0 - m1) * (m0 - m1);
        if between > best {
            best = between;
            at = Some(i);
        }
    }
    at
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn otsu_splits_two_modes() {
        let mut hist = vec![0.0; 16];
        hist[2] = 10.0;
        hist[3] = 5.0;
        hist[12] = 8.0;
        let at = otsu_bin(&hist).unwrap();
        assert!((3..12).contains(&at), "{at}");
        assert_eq!(otsu_bin(&[0.0, 7.0, 0.0]), None);
        assert_eq!(otsu_bin(&[]), None);
    }
}
