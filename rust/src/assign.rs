//! Assignment of zones to the cells of a street frame.
//!
//! Simulated annealing on single cells, then a repair that leaves no patch below the minimum area of its zone,
//! then moves of whole patches and of cells between patches while they lower the same energy.

const AREA_ABS: f64 = 12.0;
const AREA_REL: f64 = 6.0;
const FORBIDDEN: f64 = 12.0;
const WANTED: f64 = 40.0;
const SMALL_PATCH: f64 = 8.0;
pub const FREE: usize = usize::MAX;

/// A penalty for a cell with a zone from `who` that has a cell with a zone from `what` within reach
/// (`near == false`) or has none (`near == true`). `reach` holds symmetric pairs of different cells.
pub struct Rule {
    pub who: Vec<bool>,
    pub what: Vec<bool>,
    pub near: bool,
    pub weight: f64,
    pub reach: Vec<Vec<usize>>,
    /// cells that already have such a zone within reach outside the plan
    pub outside: Vec<bool>,
}

pub struct Problem {
    pub area: Vec<f64>,
    pub district: Vec<usize>,
    pub adjacent: Vec<Vec<usize>>,
    /// cost of every zone in every cell
    pub cost: Vec<Vec<f64>>,
    pub affinity: Vec<Vec<f64>>,
    pub forbidden: Vec<Vec<bool>>,
    pub wanted: Vec<(usize, usize)>,
    pub target: Vec<f64>,
    pub min_area: Vec<f64>,
    /// zone fixed in a cell, or `FREE`
    pub locked: Vec<usize>,
    pub rules: Vec<Rule>,
}

/// SplitMix64: small, fast, and the same on every platform.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut v = self.0;
        v = (v ^ (v >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        v = (v ^ (v >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        v ^ (v >> 31)
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn below(&mut self, n: usize) -> usize {
        (self.unit() * n as f64) as usize
    }
    fn shuffled(&mut self, n: usize) -> Vec<usize> {
        let mut order: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            order.swap(i, self.below(i + 1));
        }
        order
    }
}

struct State<'a> {
    p: &'a Problem,
    zone: Vec<usize>,
    weight: Vec<f64>,
    total: f64,
    zone_area: Vec<f64>,
    district_area: Vec<Vec<f64>>,
    contacts: Vec<Vec<usize>>,
    /// per rule and cell: number of `what` cells within reach
    counts: Vec<Vec<usize>>,
    cells_of: Vec<Vec<usize>>,
}

impl<'a> State<'a> {
    fn new(p: &'a Problem, zone: Vec<usize>) -> Self {
        let n = p.area.len();
        let z = p.target.len();
        let total: f64 = p.area.iter().sum();
        let districts = p.district.iter().max().map_or(0, |d| d + 1);
        let mut s = State {
            p,
            weight: p.area.iter().map(|a| a * n as f64 / total).collect(),
            total,
            zone_area: vec![0.0; z],
            district_area: vec![vec![0.0; z]; districts],
            contacts: vec![vec![0; z]; z],
            counts: Vec::new(),
            cells_of: vec![Vec::new(); districts],
            zone,
        };
        for i in 0..n {
            s.zone_area[s.zone[i]] += p.area[i];
            s.district_area[p.district[i]][s.zone[i]] += p.area[i];
            s.cells_of[p.district[i]].push(i);
            for &j in &p.adjacent[i] {
                if i < j {
                    s.touch(s.zone[i], s.zone[j], true);
                }
            }
        }
        for rule in &p.rules {
            let count = |i: usize| {
                let inside = rule.reach[i].iter().filter(|&&j| rule.what[s.zone[j]]);
                inside.count() + rule.outside[i] as usize
            };
            let counted = (0..n).map(count).collect();
            s.counts.push(counted);
        }
        s
    }

    fn touch(&mut self, a: usize, b: usize, add: bool) {
        let (a, b) = (a.min(b), a.max(b));
        if add {
            self.contacts[a][b] += 1;
        } else {
            self.contacts[a][b] -= 1;
        }
    }

    fn area_energy(&self, z: usize) -> f64 {
        let gap = self.zone_area[z] - self.p.target[z];
        self.p.area.len() as f64
            * (AREA_ABS * gap.abs() / self.total + AREA_REL * (gap / self.p.target[z]).powi(2))
    }

    fn small_energy(&self, district: usize, z: usize) -> f64 {
        let v = self.district_area[district][z];
        if v < self.total * 1e-9 {
            0.0
        } else {
            SMALL_PATCH * (1.0 - v / self.p.min_area[z]).max(0.0)
        }
    }

    fn pair_energy(&self, a: usize, b: usize) -> f64 {
        if self.p.forbidden[a][b] {
            FORBIDDEN
        } else {
            -self.p.affinity[a][b]
        }
    }

    fn wanted_energy(&self) -> f64 {
        let missing = |&&(a, b): &&(usize, usize)| self.contacts[a.min(b)][a.max(b)] == 0;
        WANTED * self.p.wanted.iter().filter(missing).count() as f64
    }

    fn broken(rule: &Rule, count: usize) -> bool {
        rule.near == (count == 0)
    }

    fn energy(&self) -> f64 {
        let mut e = self.wanted_energy();
        for z in 0..self.p.target.len() {
            e += self.area_energy(z);
            for d in 0..self.district_area.len() {
                e += self.small_energy(d, z);
            }
        }
        for i in 0..self.zone.len() {
            e += self.p.cost[i][self.zone[i]];
            for &j in &self.p.adjacent[i] {
                if i < j {
                    e += self.pair_energy(self.zone[i], self.zone[j]);
                }
            }
            for (rule, counts) in self.p.rules.iter().zip(&self.counts) {
                if rule.who[self.zone[i]] && Self::broken(rule, counts[i]) {
                    e += rule.weight * self.weight[i];
                }
            }
        }
        e
    }

    /// Gives the cell another zone and returns the change of the energy.
    fn flip(&mut self, i: usize, new: usize) -> f64 {
        let p = self.p;
        let old = self.zone[i];
        if old == new {
            return 0.0;
        }
        let d = p.district[i];
        let partial = |s: &Self| {
            s.area_energy(old)
                + s.area_energy(new)
                + s.small_energy(d, old)
                + s.small_energy(d, new)
                + s.wanted_energy()
        };
        let mut delta = p.cost[i][new] - p.cost[i][old] - partial(self);
        self.zone_area[old] -= p.area[i];
        self.zone_area[new] += p.area[i];
        self.district_area[d][old] -= p.area[i];
        self.district_area[d][new] += p.area[i];
        for &j in &p.adjacent[i] {
            let other = self.zone[j];
            delta += self.pair_energy(new, other) - self.pair_energy(old, other);
            self.touch(old, other, false);
            self.touch(new, other, true);
        }
        delta += partial(self);
        for (rule, counts) in p.rules.iter().zip(self.counts.iter_mut()) {
            if Self::broken(rule, counts[i]) {
                delta += rule.weight
                    * self.weight[i]
                    * (rule.who[new] as i32 - rule.who[old] as i32) as f64;
            }
            if rule.what[old] != rule.what[new] {
                for &j in &rule.reach[i] {
                    let before = Self::broken(rule, counts[j]);
                    counts[j] = if rule.what[new] {
                        counts[j] + 1
                    } else {
                        counts[j] - 1
                    };
                    let after = Self::broken(rule, counts[j]);
                    if rule.who[self.zone[j]] && before != after {
                        delta += rule.weight * self.weight[j] * if after { 1.0 } else { -1.0 };
                    }
                }
            }
        }
        self.zone[i] = new;
        delta
    }

    fn anneal(&mut self, rng: &mut Rng, steps: usize) {
        let (n, z) = (self.zone.len(), self.p.target.len());
        let (hot, cold) = (3.0f64, 0.05f64);
        let cooling = (cold / hot).powf(1.0 / steps as f64);
        let mut temperature = hot;
        for _ in 0..steps {
            temperature *= cooling;
            let i = rng.below(n);
            if self.p.locked[i] != FREE {
                continue;
            }
            if rng.unit() < 0.5 {
                // two cells exchange their zones, so the shares stay
                let j = rng.below(n);
                let (a, b) = (self.zone[i], self.zone[j]);
                if a == b || self.p.locked[j] != FREE {
                    continue;
                }
                let delta = self.flip(i, b) + self.flip(j, a);
                if delta > 0.0 && rng.unit() >= (-delta / temperature).exp() {
                    self.flip(j, b);
                    self.flip(i, a);
                }
                continue;
            }
            let near = &self.p.adjacent[i];
            let new = if !near.is_empty() && rng.unit() < 0.5 {
                self.zone[near[rng.below(near.len())]]
            } else {
                rng.below(z)
            };
            let old = self.zone[i];
            if new == old {
                continue;
            }
            let delta = self.flip(i, new);
            if delta > 0.0 && rng.unit() >= (-delta / temperature).exp() {
                self.flip(i, old);
            }
        }
    }

    /// Patch of a cell: connected cells of one zone in one district.
    fn patch(&self, start: usize) -> Vec<usize> {
        let mut patch = vec![start];
        let mut next = 0;
        while next < patch.len() {
            for &j in &self.p.adjacent[patch[next]] {
                let same = self.zone[j] == self.zone[start]
                    && self.p.district[j] == self.p.district[start];
                if same && !patch.contains(&j) {
                    patch.push(j);
                }
            }
            next += 1;
        }
        patch
    }

    fn patches(&self, district: usize) -> Vec<Vec<usize>> {
        let mut found: Vec<Vec<usize>> = Vec::new();
        for &i in &self.cells_of[district] {
            if !found.iter().any(|patch| patch.contains(&i)) {
                found.push(self.patch(i));
            }
        }
        found
    }

    fn size(&self, patch: &[usize]) -> f64 {
        patch.iter().map(|&i| self.p.area[i]).sum()
    }

    fn is_small(&self, patch: &[usize]) -> bool {
        self.size(patch) < self.p.min_area[self.zone[patch[0]]] * 0.999
    }

    fn small_count(&self, district: usize) -> usize {
        self.patches(district)
            .iter()
            .filter(|patch| self.is_small(patch))
            .count()
    }

    /// Small patches grow into neighbours of their district or give way to them; locked cells stay.
    fn repair(&mut self, district: usize) {
        let cells = self.cells_of[district].len();
        let mut stuck: Vec<usize> = Vec::new();
        for step in 0..6 * cells {
            let patches = self.patches(district);
            let share =
                |patch: &Vec<usize>| self.size(patch) / self.p.min_area[self.zone[patch[0]]];
            let Some(small) = patches
                .iter()
                .filter(|patch| self.is_small(patch) && !patch.iter().any(|i| stuck.contains(i)))
                .max_by(|a, b| share(a).total_cmp(&share(b)))
            else {
                break;
            };
            let z = self.zone[small[0]];
            let mut around: Vec<usize> = small
                .iter()
                .flat_map(|&i| self.p.adjacent[i].iter().copied())
                .filter(|&j| self.p.district[j] == district && !small.contains(&j))
                .collect();
            around.sort_unstable();
            around.dedup();
            let held = small.iter().any(|&i| self.p.locked[i] != FREE);
            let wants = held
                || step < 2 * cells
                    && self.zone_area[z] <= self.p.target[z] * 1.02
                    && share(small) >= 0.4;
            let spare = |j: usize| {
                let from = self.zone[j];
                let rest = self.size(&self.patch(j)) - self.p.area[j];
                let whole = rest >= self.p.min_area[from];
                self.zone_area[from] / self.p.target[from] + if whole { 1.0 } else { 0.0 }
                    - if self.makes_forbidden(j, z) { 3.0 } else { 0.0 }
            };
            let taken = around
                .iter()
                .copied()
                .filter(|&j| self.p.locked[j] == FREE)
                .max_by(|&a, &b| spare(a).total_cmp(&spare(b)));
            if let (true, Some(j)) = (wants, taken) {
                self.flip(j, z);
            } else if held || around.is_empty() {
                stuck.push(small[0]);
            } else {
                // the neighbour whose zone gives the lowest energy takes the whole patch
                let small = small.clone();
                let mut zones: Vec<usize> = around.iter().map(|&j| self.zone[j]).collect();
                zones.sort_unstable();
                zones.dedup();
                let best = zones
                    .into_iter()
                    .map(|to| (self.try_patch(&small, to), to))
                    .min_by(|a, b| a.0.total_cmp(&b.0));
                if let Some((_, to)) = best {
                    self.recolour(&small, to);
                }
            }
        }
    }

    fn makes_forbidden(&self, cell: usize, zone: usize) -> bool {
        let clash = |&j: &usize| self.p.forbidden[zone][self.zone[j]];
        self.p.adjacent[cell].iter().any(clash)
    }

    fn recolour(&mut self, patch: &[usize], to: usize) -> f64 {
        patch.iter().map(|&i| self.flip(i, to)).sum()
    }

    fn try_patch(&mut self, patch: &[usize], to: usize) -> f64 {
        let from = self.zone[patch[0]];
        let delta = self.recolour(patch, to);
        self.recolour(patch, from);
        delta
    }

    /// Moves whole patches to other zones and single cells between patches while the energy falls.
    fn settle(&mut self, rng: &mut Rng) {
        const GAIN: f64 = -1e-9;
        for _ in 0..8 {
            let mut moved = false;
            for d in rng.shuffled(self.cells_of.len()) {
                for patch in self.patches(d) {
                    let from = self.zone[patch[0]];
                    // an earlier move of this sweep may have joined the patch to another one
                    if patch
                        .iter()
                        .any(|&i| self.p.locked[i] != FREE || self.zone[i] != from)
                    {
                        continue;
                    }
                    let size = self.size(&patch);
                    let best = (0..self.p.target.len())
                        .filter(|&to| to != from && self.p.min_area[to] <= size)
                        .map(|to| (self.try_patch(&patch, to), to))
                        .min_by(|a, b| a.0.total_cmp(&b.0));
                    if let Some((delta, to)) = best {
                        if delta < GAIN {
                            self.recolour(&patch, to);
                            moved = true;
                        }
                    }
                }
                let mut small = self.small_count(d);
                for k in rng.shuffled(self.cells_of[d].len()) {
                    let i = self.cells_of[d][k];
                    if self.p.locked[i] != FREE {
                        continue;
                    }
                    for &j in &self.p.adjacent[i] {
                        let (from, to) = (self.zone[i], self.zone[j]);
                        if from == to || self.p.district[j] != d {
                            continue;
                        }
                        if self.flip(i, to) < GAIN {
                            let left = self.small_count(d);
                            if left <= small {
                                small = left;
                                moved = true;
                                continue;
                            }
                        }
                        self.flip(i, from);
                    }
                }
            }
            if !moved {
                break;
            }
        }
    }
}

fn one_start(p: &Problem, mut rng: Rng, steps_per_cell: usize) -> (f64, State<'_>) {
    let n = p.area.len();
    let sum: f64 = p.target.iter().sum();
    let start = (0..n)
        .map(|i| {
            if p.locked[i] != FREE {
                return p.locked[i];
            }
            let mut left = rng.unit() * sum;
            for (z, t) in p.target.iter().enumerate() {
                left -= t;
                if left <= 0.0 {
                    return z;
                }
            }
            p.target.len() - 1
        })
        .collect();
    let mut state = State::new(p, start);
    state.anneal(&mut rng, (steps_per_cell * n).max(20_000));
    for d in 0..state.cells_of.len() {
        state.repair(d);
    }
    state.settle(&mut rng);
    (state.energy(), state)
}

/// Zone and patch number of every cell: the best of `starts` independent runs, `threads` at a time.
/// The number of threads does not change the result.
pub fn assign(
    p: &Problem,
    seed: u64,
    steps_per_cell: usize,
    starts: usize,
    threads: usize,
) -> (Vec<usize>, Vec<usize>) {
    let n = p.area.len();
    let mut seeds = Rng(seed);
    let seeds: Vec<u64> = (0..starts.max(1)).map(|_| seeds.next()).collect();
    let mut runs: Vec<(f64, State)> = Vec::new();
    for group in seeds.chunks(threads.max(1)) {
        std::thread::scope(|scope| {
            let handles: Vec<_> = group
                .iter()
                .map(|&s| scope.spawn(move || one_start(p, Rng(s), steps_per_cell)))
                .collect();
            for handle in handles {
                match handle.join() {
                    Ok(run) => runs.push(run),
                    Err(panic) => std::panic::resume_unwind(panic),
                }
            }
        });
    }
    let (_, state) = runs
        .into_iter()
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .expect("at least one start");

    let mut patch_of = vec![0; n];
    let mut number = 0;
    for d in 0..state.cells_of.len() {
        for patch in state.patches(d) {
            for i in patch {
                patch_of[i] = number;
            }
            number += 1;
        }
    }
    (state.zone, patch_of)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 12 x 12 cells of area 1 in four districts and three zones: 0 homes, 1 industry, 2 parks.
    fn grid() -> Problem {
        let side = 12usize;
        let n = side * side;
        let at = |i: usize| (i % side, i / side);
        let reach = |r: usize| -> Vec<Vec<usize>> {
            (0..n)
                .map(|i| {
                    let (x, y) = at(i);
                    let close = |&j: &usize| {
                        let (u, v) = at(j);
                        j != i && x.abs_diff(u) <= r && y.abs_diff(v) <= r
                    };
                    (0..n).filter(close).collect()
                })
                .collect()
        };
        let adjacent = (0..n)
            .map(|i| {
                let (x, y) = at(i);
                (0..n)
                    .filter(|&j| x.abs_diff(at(j).0) + y.abs_diff(at(j).1) == 1)
                    .collect()
            })
            .collect();
        let mut locked = vec![FREE; n];
        locked[0] = 1;
        locked[n - 1] = 2;
        locked[side - 1] = 2;
        let mut forbidden = vec![vec![false; 3]; 3];
        forbidden[0][1] = true;
        forbidden[1][0] = true;
        Problem {
            area: vec![1.0; n],
            district: (0..n).map(|i| at(i).0 / 6 + 2 * (at(i).1 / 6)).collect(),
            adjacent,
            cost: vec![vec![0.0; 3]; n],
            affinity: vec![
                vec![0.7, 0.0, 0.3],
                vec![0.0, 1.6, 0.0],
                vec![0.3, 0.0, 0.8],
            ],
            forbidden,
            wanted: vec![(0, 2)],
            target: vec![72.0, 24.0, 48.0],
            min_area: vec![2.0, 12.0, 6.0],
            locked,
            rules: vec![
                Rule {
                    who: vec![true, false, false],
                    what: vec![false, true, false],
                    near: false,
                    weight: 8.0,
                    reach: reach(2),
                    outside: vec![false; n],
                },
                Rule {
                    who: vec![true, false, false],
                    what: vec![false, false, true],
                    near: true,
                    weight: 2.5,
                    reach: reach(3),
                    outside: vec![false; n],
                },
            ],
        }
    }

    #[test]
    fn flip_returns_the_exact_change_of_energy() {
        let p = grid();
        let mut rng = Rng(5);
        let mut state = State::new(&p, (0..144).map(|i| i % 3).collect());
        for _ in 0..500 {
            let before = state.energy();
            let delta = state.flip(rng.below(144), rng.below(3));
            assert!((state.energy() - before - delta).abs() < 1e-6);
        }
    }

    #[test]
    fn plan_keeps_locks_minimum_patches_shares_and_bans() {
        let p = grid();
        for seed in 0..5 {
            let (zone, patch) = assign(&p, seed, 100, 8, 4);
            assert_eq!((zone[0], zone[143], zone[11]), (1, 2, 2));
            for k in 0..=*patch.iter().max().unwrap() {
                let cells: Vec<usize> = (0..144).filter(|&i| patch[i] == k).collect();
                assert!(cells.len() as f64 >= p.min_area[zone[cells[0]]]);
            }
            for (z, target) in p.target.iter().enumerate().take(3) {
                let area = zone.iter().filter(|&&v| v == z).count() as f64;
                assert!((area - target).abs() <= 6.0, "zone {z}: {area}");
            }
            let clashes = (0..144).flat_map(|i| p.adjacent[i].iter().map(move |&j| (i, j)));
            assert_eq!(
                clashes
                    .filter(|&(i, j)| p.forbidden[zone[i]][zone[j]])
                    .count(),
                0
            );
        }
    }

    #[test]
    fn same_seed_repeats_the_plan_with_any_number_of_threads() {
        let p = grid();
        assert_eq!(assign(&p, 3, 50, 3, 1), assign(&p, 3, 50, 3, 3));
    }
}
