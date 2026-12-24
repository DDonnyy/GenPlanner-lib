//! Loss of the borders that climb faster than a street may.

use candle_core::{CpuStorage, Layout, Shape, Tensor};
use std::sync::Arc;

/// Heights on a regular grid over the unit square, in the units of the coordinates.
pub struct Relief {
    pub heights: Vec<f32>,
    /// grid points along x; rows follow y
    pub columns: usize,
    /// largest rise per unit of length
    pub max_grade: f32,
}

impl Relief {
    pub fn new(heights: Vec<f32>, columns: usize, max_grade: f32) -> anyhow::Result<Self> {
        let rows = heights.len() / columns.max(1);
        anyhow::ensure!(
            columns > 1 && rows > 1 && rows * columns == heights.len(),
            "heights must fill a grid of at least 2 x 2 points"
        );
        anyhow::ensure!(
            heights.iter().all(|h| h.is_finite()),
            "heights must be finite"
        );
        anyhow::ensure!(
            max_grade.is_finite() && max_grade > 0.0,
            "max_grade must be positive"
        );
        Ok(Relief {
            heights,
            columns,
            max_grade,
        })
    }

    /// Height and its gradient at a point; points outside the grid take the values of its edge.
    fn at(&self, x: f32, y: f32) -> (f32, [f32; 2]) {
        let rows = self.heights.len() / self.columns;
        let (kx, ky) = ((self.columns - 1) as f32, (rows - 1) as f32);
        let (u, v) = (x.clamp(0.0, 1.0) * kx, y.clamp(0.0, 1.0) * ky);
        let (i, j) = (
            (u as usize).min(self.columns - 2),
            (v as usize).min(rows - 2),
        );
        let (s, t) = (u - i as f32, v - j as f32);
        let h = |di: usize, dj: usize| self.heights[(j + dj) * self.columns + i + di];
        let (a, b, c, d) = (h(0, 0), h(1, 0), h(0, 1), h(1, 1));
        let low = a + (b - a) * s;
        let high = c + (d - c) * s;
        let along_x = ((b - a) * (1.0 - t) + (d - c) * t) * kx;
        (low + (high - low) * t, [along_x, (high - low) * ky])
    }

    /// Length that the climb of a border would need beyond its own, and the gradient of this length
    /// with respect to both ends. The border is measured in short steps, so a hill in its middle counts.
    fn missing_length(&self, p: [f32; 2], q: [f32; 2]) -> (f32, [f32; 2], [f32; 2]) {
        const STEP: f32 = 0.04;
        let (dx, dy) = (q[0] - p[0], q[1] - p[1]);
        let length = (dx * dx + dy * dy).sqrt();
        let (mut sum, mut at_p, mut at_q) = (0.0, [0.0; 2], [0.0; 2]);
        if !length.is_finite() || length < 1e-6 {
            return (sum, at_p, at_q);
        }
        let steps = (length / STEP).ceil().clamp(1.0, 50.0) as usize;
        let own = length / steps as f32;
        let point = |k: usize| {
            let t = k as f32 / steps as f32;
            (t, self.at(p[0] + dx * t, p[1] + dy * t))
        };
        let (mut t0, mut start) = point(0);
        for k in 1..=steps {
            let (t1, end) = point(k);
            let rise = end.0 - start.0;
            let missing = rise.abs() / self.max_grade - own;
            if missing > 0.0 {
                sum += missing;
                let sign = rise.signum() / self.max_grade;
                for (axis, d) in [dx, dy].into_iter().enumerate() {
                    let direction = d / length / steps as f32;
                    at_p[axis] +=
                        sign * (end.1[axis] * (1.0 - t1) - start.1[axis] * (1.0 - t0)) + direction;
                    at_q[axis] += sign * (end.1[axis] * t1 - start.1[axis] * t0) - direction;
                }
            }
            (t0, start) = (t1, end);
        }
        (sum, at_p, at_q)
    }
}

/// Sum of the missing lengths of the borders `edge2vtx`.
pub struct Layer {
    pub edge2vtx: Vec<usize>,
    pub relief: Arc<Relief>,
}

impl Layer {
    /// Numbers of both vertices of each border.
    fn edges(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        (0..self.edge2vtx.len() / 2).map(|e| (self.edge2vtx[2 * e], self.edge2vtx[2 * e + 1]))
    }
}

fn vertex(xy: &[f32], i: usize) -> [f32; 2] {
    [xy[2 * i], xy[2 * i + 1]]
}

impl candle_core::CustomOp1 for Layer {
    fn name(&self) -> &'static str {
        "climb"
    }

    fn cpu_fwd(
        &self,
        storage: &CpuStorage,
        _layout: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        let xy = storage.as_slice::<f32>()?;
        let sum = self
            .edges()
            .map(|(a, b)| self.relief.missing_length(vertex(xy, a), vertex(xy, b)).0)
            .sum::<f32>();
        let storage = candle_core::WithDType::to_cpu_storage_owned(vec![sum]);
        Ok((storage, Shape::from_dims(&[])))
    }

    fn bwd(
        &self,
        vertices: &Tensor,
        _sum: &Tensor,
        grad_sum: &Tensor,
    ) -> candle_core::Result<Option<Tensor>> {
        let scale = grad_sum.to_scalar::<f32>()?;
        let xy = vertices.flatten_all()?.to_vec1::<f32>()?;
        let mut grad = vec![0f32; xy.len()];
        for (a, b) in self.edges() {
            let (_, at_p, at_q) = self.relief.missing_length(vertex(&xy, a), vertex(&xy, b));
            for axis in 0..2 {
                grad[2 * a + axis] += scale * at_p[axis];
                grad[2 * b + axis] += scale * at_q[axis];
            }
        }
        Ok(Some(Tensor::from_vec(
            grad,
            vertices.shape(),
            vertices.device(),
        )?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Ground that rises along x by 0.2 per unit.
    fn slope() -> Relief {
        let heights = (0..36).map(|i| (i % 6) as f32 * 0.04).collect();
        Relief::new(heights, 6, 0.08).unwrap()
    }

    #[test]
    fn only_borders_that_climb_too_fast_cost_something() {
        let relief = slope();
        let across = relief.missing_length([0.5, 0.1], [0.5, 0.9]).0;
        let up = relief.missing_length([0.1, 0.5], [0.9, 0.5]).0;
        assert_eq!(across, 0.0);
        // a rise of 0.16 needs a length of 2 and has 0.8
        assert!((up - 1.2).abs() < 1e-4);
        assert_eq!(relief.missing_length([0.5, 0.5], [0.5, 0.5]).0, 0.0);
    }

    #[test]
    fn gradient_matches_finite_differences() {
        let heights = (0..64)
            .map(|i| {
                let (x, y) = ((i % 8) as f32 / 7.0, (i / 8) as f32 / 7.0);
                0.3 * x * x + 0.2 * x * y
            })
            .collect();
        let relief = Relief::new(heights, 8, 0.05).unwrap();
        let (p, q) = ([0.21, 0.33], [0.72, 0.58]);
        let (_, at_p, at_q) = relief.missing_length(p, q);
        let step = 2e-3;
        for axis in 0..2 {
            for (end, analytic) in [(0, at_p[axis]), (1, at_q[axis])] {
                let value = |change: f32| {
                    let (mut a, mut b) = (p, q);
                    if end == 0 {
                        a[axis] += change;
                    } else {
                        b[axis] += change;
                    }
                    relief.missing_length(a, b).0
                };
                let numeric = (value(step) - value(-step)) / (2.0 * step);
                assert!((numeric - analytic).abs() < 0.15, "{numeric} {analytic}");
            }
        }
    }
}
