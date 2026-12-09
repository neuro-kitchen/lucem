//! The range a channel is scaled from before the ops see it: one factor per channel, never per
//! tile, so a value means the same in every tile and at every zoom.
//!
//! Dividing by the type's range (65535 for 16-bit) sent 12-bit data stored in 16 bits to the ops
//! as 0–0.06, and every op with an absolute setting (Threshold 0.1, Sigmoid's cutoff, Bilateral's
//! colour sigma, Rolling ball's height) was off by the same factor. The range is now where the
//! channel's values really lie: the file's window when it says less than the type's range, else
//! the 99.9th percentile of the coarsest level, measured once. Values above it are kept (over 1),
//! never clipped.

use super::Pyramid;

/// Planes of a volume the measurement reads at most (evenly spread).
const PLANES: usize = 16;

impl Pyramid {
    /// `(low, high)` of channel `channel` in raw values: the ops get `(v − low) / (high − low)`.
    pub fn ops_range(&self, channel: usize) -> (f32, f32) {
        let ranges = self.ops_ranges.get_or_init(|| (0..self.channels.len()).map(|c| self.measure_range(c)).collect());
        ranges.get(channel).copied().unwrap_or((0.0, 1.0))
    }

    /// The ops' ranges as whoever has the data measured them (a remote image's description): this
    /// pyramid then never measures. Ignored once they are known.
    pub fn set_ops_ranges(&self, ranges: Vec<(f32, f32)>) {
        if ranges.len() == self.channels.len() {
            let _ = self.ops_ranges.set(ranges);
        }
    }

    fn measure_range(&self, c: usize) -> (f32, f32) {
        let info = &self.channels[c];
        let (lo, top) = info.range;
        // The file says where its values lie (12-bit data in 16 bits: window 0–4095)
        if info.window.1 > lo && info.window.1 < top {
            return (lo, info.window.1);
        }
        let level = self.coarsest();
        let l = &self.levels[level];
        let step = l.depth.div_ceil(PLANES).max(1);
        let mut values: Vec<f32> = Vec::new();
        for z in (0..l.depth).step_by(step) {
            if let Ok(v) = self.read_region_at(level, c, z, 0, 0, l.width, l.height) {
                values.extend(v.into_iter().filter(|x| x.is_finite()));
            }
        }
        if values.is_empty() {
            return (lo, top);
        }
        let k = ((values.len() - 1) as f64 * 0.999).round() as usize;
        let (_, high, _) = values.select_nth_unstable_by(k, |a, b| a.total_cmp(b));
        let high = *high;
        if high > lo { (lo, high) } else { (lo, top) }
    }
}

#[cfg(test)]
mod tests {
    use super::super::ChannelInfo;
    use super::*;

    fn channel(window: (f32, f32), range: (f32, f32)) -> ChannelInfo {
        ChannelInfo { label: "c".into(), color: [255; 3], window, range, active: true }
    }

    #[test]
    fn the_files_window_or_the_measured_values_set_the_range() {
        // 12-bit values in 16 bits, the file's window says so
        let v: Vec<f32> = (0..64 * 64).map(|i| (i % 4096) as f32).collect();
        let p = Pyramid::from_volume(
            "w",
            vec![channel((0.0, 4095.0), (0.0, 65535.0))],
            vec![v.clone()],
            [1, 64, 64],
            None,
            None,
            "uint16",
        )
        .unwrap();
        assert_eq!(p.ops_range(0), (0.0, 4095.0));
        // No window: measured (the 99.9th percentile of the values, under 4096)
        let p = Pyramid::from_volume(
            "m",
            vec![channel((0.0, 65535.0), (0.0, 65535.0))],
            vec![v],
            [1, 64, 64],
            None,
            None,
            "uint16",
        )
        .unwrap();
        let (lo, hi) = p.ops_range(0);
        assert_eq!(lo, 0.0);
        assert!((4000.0..4096.0).contains(&hi), "{hi}");
    }
}
