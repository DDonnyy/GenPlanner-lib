mod assign;
mod climb;
mod loss_topo;
mod polygonmesh2_to_areas;
mod polygonmesh2_to_cogs;
mod voronoi2;
mod voronoi_core;
mod vtx2xyz_to_edgevector;

use crate::voronoi2::VoronoiInfo;

use pyo3::prelude::*;
use std::panic;

use crate::loss_topo::edge2vtvx_forbidden_wall;
use candle_core::{DType, Tensor};
use std::collections::HashSet;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::Arc;

/// Weight of the length that a border would need beyond its own to climb at the allowed grade.
const CLIMB_WEIGHT: f64 = 300.0;

#[pyfunction]
#[allow(clippy::too_many_arguments)] // the keyword arguments of the Python function
#[pyo3(signature = (
    boundary_xy,
    generator_points_xy,
    point2zone,
    point_fixed_mask,
    zone_target_area,
    zone_neighbors,
    zone_forbidden,
    write_logs,
    run_name,
    max_iterations = 2000,
    heights = None,
    height_columns = 0,
    max_grade = 0.08
))]
fn optimize_territory_zoning(
    py: Python<'_>,
    boundary_xy: Vec<f32>,
    generator_points_xy: Vec<f32>,
    point2zone: Vec<usize>,
    point_fixed_mask: Vec<f32>,
    zone_target_area: Vec<f32>,
    zone_neighbors: Vec<(usize, usize)>,
    zone_forbidden: Vec<(usize, usize)>,
    write_logs: bool,
    run_name: String,
    max_iterations: usize,
    heights: Option<Vec<f32>>,
    height_columns: usize,
    max_grade: f32,
) -> PyResult<(Vec<f32>, Vec<Vec<f32>>)> {
    // other Python threads run while Rust computes
    let result = py.detach(|| {
        panic::catch_unwind(|| {
            let relief = heights
                .map(|heights| climb::Relief::new(heights, height_columns, max_grade))
                .transpose()?;
            optimize_zoning(
                boundary_xy,
                generator_points_xy,
                point2zone,
                point_fixed_mask,
                zone_target_area,
                zone_neighbors,
                zone_forbidden,
                write_logs,
                run_name,
                max_iterations,
                relief,
            )
        })
    });
    match result {
        Ok(Ok(value)) => Ok(value),
        Ok(Err(e)) => Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
            e.to_string(),
        )),
        Err(panic_info) => {
            let panic_message = if let Some(s) = panic_info.downcast_ref::<&str>() {
                s.to_string()
            } else if let Some(s) = panic_info.downcast_ref::<String>() {
                s.clone()
            } else {
                "Unknown panic occurred".to_string()
            };
            Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                panic_message,
            ))
        }
    }
}

/// Pairs of cells as a symmetric list of neighbours per cell.
fn pairs_to_lists(pairs: &[(usize, usize)], cells: usize) -> anyhow::Result<Vec<Vec<usize>>> {
    let mut lists = vec![Vec::new(); cells];
    for &(a, b) in pairs {
        anyhow::ensure!(a < cells && b < cells, "pair ({a}, {b}) is out of range");
        if a != b {
            lists[a].push(b);
            lists[b].push(a);
        }
    }
    for list in &mut lists {
        list.sort_unstable();
        list.dedup();
    }
    Ok(lists)
}

/// Who, what, near, weight, pairs of cells within reach, cells with such a zone within reach outside the plan.
type RuleArgs = (
    Vec<usize>,
    Vec<usize>,
    bool,
    f64,
    Vec<(usize, usize)>,
    Vec<usize>,
);

#[pyfunction]
#[allow(clippy::too_many_arguments)] // the keyword arguments of the Python function
#[pyo3(signature = (
    cell_area, district, adjacent, cost, affinity, forbidden, wanted, target_area, min_area, locked, rules, seed,
    steps_per_cell = 100, starts = 8, threads = 1
))]
fn assign_zones(
    py: Python<'_>,
    cell_area: Vec<f64>,
    district: Vec<usize>,
    adjacent: Vec<(usize, usize)>,
    cost: Vec<Vec<f64>>,
    affinity: Vec<Vec<f64>>,
    forbidden: Vec<(usize, usize)>,
    wanted: Vec<(usize, usize)>,
    target_area: Vec<f64>,
    min_area: Vec<f64>,
    locked: Vec<(usize, usize)>,
    rules: Vec<RuleArgs>,
    seed: u64,
    steps_per_cell: usize,
    starts: usize,
    threads: usize,
) -> PyResult<(Vec<usize>, Vec<usize>)> {
    let problem = || -> anyhow::Result<assign::Problem> {
        let (n, z) = (cell_area.len(), target_area.len());
        anyhow::ensure!(
            n > 0 && z > 0,
            "at least one cell and one zone are required"
        );
        anyhow::ensure!(
            district.len() == n && cost.len() == n,
            "every cell needs a district and costs"
        );
        anyhow::ensure!(
            cost.iter().all(|row| row.len() == z)
                && affinity.len() == z
                && affinity.iter().all(|row| row.len() == z)
                && min_area.len() == z,
            "costs, affinity and minimum areas must cover every zone"
        );
        anyhow::ensure!(
            cell_area
                .iter()
                .chain(&target_area)
                .chain(&min_area)
                .all(|&a| a.is_finite() && a > 0.0),
            "areas must be positive"
        );
        let mut banned = vec![vec![false; z]; z];
        for &(a, b) in forbidden.iter().chain(&wanted) {
            anyhow::ensure!(a < z && b < z, "zone pair ({a}, {b}) is out of range");
        }
        for &(a, b) in &forbidden {
            banned[a][b] = true;
            banned[b][a] = true;
        }
        let mut fixed = vec![assign::FREE; n];
        for &(cell, zone) in &locked {
            anyhow::ensure!(
                cell < n && zone < z,
                "locked cell ({cell}, {zone}) is out of range"
            );
            fixed[cell] = zone;
        }
        let mask = |zones: &[usize]| (0..z).map(|k| zones.contains(&k)).collect::<Vec<bool>>();
        let rules = rules
            .iter()
            .map(|(who, what, near, weight, pairs, outside)| {
                Ok(assign::Rule {
                    who: mask(who),
                    what: mask(what),
                    near: *near,
                    weight: *weight,
                    reach: pairs_to_lists(pairs, n)?,
                    outside: (0..n).map(|i| outside.contains(&i)).collect(),
                })
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        Ok(assign::Problem {
            adjacent: pairs_to_lists(&adjacent, n)?,
            area: cell_area,
            district,
            cost,
            affinity,
            forbidden: banned,
            wanted,
            target: target_area,
            min_area,
            locked: fixed,
            rules,
        })
    };
    let problem =
        problem().map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(e.to_string()))?;
    Ok(py.detach(|| assign::assign(&problem, seed, steps_per_cell, starts, threads)))
}

#[pymodule]
fn _rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(optimize_territory_zoning, m)?)?;
    m.add_function(wrap_pyfunction!(assign_zones, m)?)?;
    Ok(())
}

pub fn edge2vtvx_wall(voronoi_info: &VoronoiInfo, point2zone: &[usize]) -> Vec<usize> {
    let point2cell_idx = &voronoi_info.point2cell_idx;
    let idx2vtxv = &voronoi_info.cell_idx2vertex_idx;
    let mut edge2vtxv = vec![0usize; 0];
    // get wall between rooms
    for i_site in 0..point2cell_idx.len() - 1 {
        let i_zone = point2zone[i_site];
        if i_zone == usize::MAX {
            continue;
        }
        let num_vtx_in_site = point2cell_idx[i_site + 1] - point2cell_idx[i_site];
        for i0_vtx in 0..num_vtx_in_site {
            let i1_vtx = (i0_vtx + 1) % num_vtx_in_site;
            let idx = point2cell_idx[i_site] + i0_vtx;
            let i0_vtxv = idx2vtxv[idx];
            let i1_vtxv = idx2vtxv[point2cell_idx[i_site] + i1_vtx];
            let j_site = voronoi_info.idx2site[idx];
            if j_site == usize::MAX {
                continue;
            }
            if i_site >= j_site {
                continue;
            }
            let j_room = point2zone[j_site];
            if i_zone == j_room {
                continue;
            }
            edge2vtxv.push(i0_vtxv);
            edge2vtxv.push(i1_vtxv);
        }
    }
    edge2vtxv
}

pub fn zone2area(
    sum_sites_for_rooms: &Tensor,
    point2cell_idx: &[usize],
    idx2vtxv: &[usize],
    voronoi_vertices_xy: &candle_core::Tensor,
) -> candle_core::Result<candle_core::Tensor> {
    let polygonmesh2_to_areas = polygonmesh2_to_areas::Layer {
        elem2idx: Vec::<usize>::from(point2cell_idx),
        idx2vtx: Vec::<usize>::from(idx2vtxv),
    };
    let site2areas = voronoi_vertices_xy.apply_op1(polygonmesh2_to_areas)?;
    let site2areas = site2areas.reshape((site2areas.dim(0).unwrap(), 1))?;
    sum_sites_for_rooms.matmul(&site2areas)
}

fn open_jsonl(path: &str) -> anyhow::Result<BufWriter<File>> {
    let f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?;
    Ok(BufWriter::new(f))
}

#[allow(clippy::too_many_arguments)] // mirrors optimize_territory_zoning
pub fn optimize_zoning(
    boundary_xy: Vec<f32>,         // Границы полигона
    generator_points_xy: Vec<f32>, // Движимые и зафиксированные точки
    point2zone: Vec<usize>,        // Принадлежность точки к зоне
    point_fixed_mask: Vec<f32>,
    zone_target_area: Vec<f32>,
    zone_neighbors: Vec<(usize, usize)>,
    zone_forbidden: Vec<(usize, usize)>,
    write_logs: bool,
    run_name: String,
    max_iterations: usize,
    relief: Option<climb::Relief>, // ground heights, if streets must follow them
) -> anyhow::Result<(Vec<f32>, Vec<Vec<f32>>)> {
    let relief = relief.map(Arc::new);
    anyhow::ensure!(max_iterations > 0, "max_iterations must be positive");
    anyhow::ensure!(
        generator_points_xy.len() == point2zone.len() * 2,
        "generator_points_xy must contain two coordinates per point2zone entry"
    );
    anyhow::ensure!(
        point_fixed_mask.len() == generator_points_xy.len(),
        "point_fixed_mask must contain two flags per site"
    );
    anyhow::ensure!(
        !zone_target_area.is_empty(),
        "zone_target_area must contain at least one zone"
    );
    for (i_site, &zone_idx) in point2zone.iter().enumerate() {
        anyhow::ensure!(
            zone_idx == usize::MAX || zone_idx < zone_target_area.len(),
            "point2zone[{i_site}] contains invalid zone index {zone_idx}"
        );
        anyhow::ensure!(
            zone_idx != usize::MAX
                || point_fixed_mask[2 * i_site] == 0.0 && point_fixed_mask[2 * i_site + 1] == 0.0,
            "fixed site {i_site} has no zone"
        );
    }
    for (i_pair, &(a, b)) in zone_neighbors.iter().enumerate() {
        anyhow::ensure!(
            a < zone_target_area.len() && b < zone_target_area.len(),
            "zone_neighbors[{i_pair}] contains an invalid zone index"
        );
    }
    let fixed_flags = point_fixed_mask.iter().filter(|&&x| x != 0.0).count();
    let has_fixed_sites = fixed_flags > 0;

    let num_zones = zone_target_area.len();
    let num_sites = point2zone.len();
    let mut zone_fixed_points: Vec<Vec<(f32, f32)>> = vec![vec![]; num_zones];

    for i_site in 0..num_sites {
        let zone_idx = point2zone[i_site];
        let x_flag = point_fixed_mask[i_site * 2];
        let y_flag = point_fixed_mask[i_site * 2 + 1];

        if x_flag != 0.0 || y_flag != 0.0 {
            let x = generator_points_xy[i_site * 2];
            let y = generator_points_xy[i_site * 2 + 1];
            zone_fixed_points[zone_idx].push((x, y));
        }
    }

    // +++ список “двигающихся” сайтов: у кого обе компоненты флага == 0
    let movable_sites: Vec<usize> = (0..num_sites)
        .filter(|&i| point_fixed_mask[i * 2] == 0.0 && point_fixed_mask[i * 2 + 1] == 0.0)
        .collect();

    let mut log_writer: Option<BufWriter<std::fs::File>> = None;

    if write_logs {
        let log_path = format!("{}.jsonl", run_name);
        log_writer = Some(open_jsonl(&log_path)?);
    }

    let generator_points_xy = candle_core::Var::from_slice(
        &generator_points_xy,
        candle_core::Shape::from_dims(&[generator_points_xy.len() / 2, 2]),
        &candle_core::Device::Cpu,
    )
    .unwrap();

    let point_fixed_mask = candle_core::Var::from_slice(
        &point_fixed_mask,
        candle_core::Shape::from_dims(&[point_fixed_mask.len() / 2, 2]),
        &candle_core::Device::Cpu,
    )
    .unwrap();

    let generator_points_xy_ini = candle_core::Tensor::from_vec(
        generator_points_xy
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()?,
        candle_core::Shape::from_dims(&[generator_points_xy.dims2()?.0, 2usize]),
        &candle_core::Device::Cpu,
    )
    .unwrap();

    assert_eq!(point2zone.len(), generator_points_xy.dims2()?.0);

    let zone_target_area = {
        let num_zones = zone_target_area.len();
        candle_core::Tensor::from_vec(
            zone_target_area,
            candle_core::Shape::from_dims(&[num_zones, 1]),
            &candle_core::Device::Cpu,
        )
        .unwrap()
    };

    let mut zone_site_mask = vec![0f32; num_sites * num_zones];
    for (i_site, &i_zone) in point2zone.iter().enumerate() {
        if i_zone == usize::MAX {
            continue;
        }
        zone_site_mask[i_zone * num_sites + i_site] = 1f32;
    }
    let sum_sites_for_rooms = Tensor::from_slice(
        &zone_site_mask,
        candle_core::Shape::from_dims(&[num_zones, num_sites]),
        &candle_core::Device::Cpu,
    )?;
    let total_area_trg = Tensor::from_vec(
        vec![del_msh_core::polyloop2::area(&boundary_xy)],
        candle_core::Shape::from_dims(&[]),
        &candle_core::Device::Cpu,
    )?;
    let zero_loss = Tensor::zeros((), DType::F32, &candle_core::Device::Cpu)?;
    let forbidden_pairs: HashSet<(usize, usize)> = zone_forbidden
        .iter()
        .filter(|&&(a, b)| a != usize::MAX && b != usize::MAX && a != b)
        .map(|&(a, b)| if a < b { (a, b) } else { (b, a) })
        .collect();

    let adamw_params = candle_nn::ParamsAdamW {
        lr: 0.2,
        ..Default::default()
    };
    use candle_nn::Optimizer;
    let mut zoning_optimizer =
        candle_nn::AdamW::new(vec![generator_points_xy.clone()], adamw_params)?;

    let n_sites = point2zone.len();
    let base_iterations = 1000;
    let mut num_iterations = base_iterations + ((n_sites.saturating_sub(10) * 1000) / 50);

    if fixed_flags > 0 {
        num_iterations = (num_iterations as f32 * 1.1).round() as usize;
    }
    num_iterations = num_iterations.min(max_iterations);

    let max_lr = 0.09;
    let min_lr = 0.002;
    let lr_decay_start_iter = num_iterations / 2;

    // Sites can coincide, or a bisector can hit a vertex, on the way to a good division. Moving the free sites by
    // about 1/10000 of the polygon gets past such a position; a degenerate start is still an error.
    let voronoi_or_nudge = |iter_idx: usize| -> anyhow::Result<(Tensor, VoronoiInfo)> {
        let mut nudges = 0;
        loop {
            let diagram = voronoi2::voronoi(&boundary_xy, &generator_points_xy, |i_site| {
                point2zone[i_site] != usize::MAX
            });
            if diagram.is_ok() || iter_idx == 0 || nudges == 5 {
                return diagram;
            }
            nudges += 1;
            let mut xy = generator_points_xy.flatten_all()?.to_vec1::<f32>()?;
            for &i_site in &movable_sites {
                for axis in 0..2 {
                    let phase = (i_site * 2 + axis + 7 * nudges + iter_idx) as f32;
                    xy[i_site * 2 + axis] += 1e-4 * (phase * 12.9898).sin();
                }
            }
            generator_points_xy.set(&Tensor::from_vec(
                xy,
                (num_sites, 2),
                &candle_core::Device::Cpu,
            )?)?;
        }
    };

    for iter_idx in 0..num_iterations {
        let learning_rate = if iter_idx < lr_decay_start_iter {
            max_lr
        } else {
            let decay_progress = (iter_idx - lr_decay_start_iter) as f32
                / (num_iterations - lr_decay_start_iter) as f32;
            min_lr
                + 0.5 * (max_lr - min_lr) * (1.0 + f32::cos(std::f32::consts::PI * decay_progress))
        };

        zoning_optimizer.set_params(candle_nn::ParamsAdamW {
            lr: learning_rate as f64,
            beta2: 0.95,
            ..Default::default()
        });

        let (voronoi_vertices_xy, voronoi_info) = voronoi_or_nudge(iter_idx)?;
        let edge2vtxv_wall = edge2vtvx_wall(&voronoi_info, &point2zone);

        let loss_climb = match &relief {
            Some(relief) => voronoi_vertices_xy.apply_op1(climb::Layer {
                edge2vtx: edge2vtxv_wall.clone(),
                relief: relief.clone(),
            })?,
            None => zero_loss.clone(),
        };

        let loss_walllen = {
            let vtx2xyz_to_edgevector = vtx2xyz_to_edgevector::Layer {
                edge2vtx: edge2vtxv_wall,
            };
            let edge2xy = voronoi_vertices_xy.apply_op1(vtx2xyz_to_edgevector)?;
            edge2xy.abs()?.sum_all()?
        };

        let loss_forbidden_walllen = if forbidden_pairs.is_empty() {
            zero_loss.clone()
        } else {
            let edge2vtxv_forbidden =
                edge2vtvx_forbidden_wall(&voronoi_info, &point2zone, &forbidden_pairs);
            if edge2vtxv_forbidden.is_empty() {
                zero_loss.clone()
            } else {
                let op = vtx2xyz_to_edgevector::Layer {
                    edge2vtx: edge2vtxv_forbidden,
                };
                let edge2xy = voronoi_vertices_xy.apply_op1(op)?;
                // edge2xy.abs()?.sum_all()?
                edge2xy.sqr()?.sum_all()?
            }
        };

        let (loss_each_area, loss_total_area) = {
            let zone2area = zone2area(
                &sum_sites_for_rooms,
                &voronoi_info.point2cell_idx,
                &voronoi_info.cell_idx2vertex_idx,
                &voronoi_vertices_xy,
            )?;
            /*
            {
                let zone2area = zone2area.flatten_all()?.to_vec1::<f32>()?;
                let total_area = del_msh::polyloop2::area_(&boundary_xy);
                for i_zone in 0..zone2area.len() {
                    println!("    room:{} area:{}", i_zone, zone2area[i_zone]/total_area);
                }
            }
            */
            let loss_each_area = zone2area.sub(&zone_target_area)?.sqr()?.sum_all()?;
            let loss_total_area = (zone2area.sum_all()? - &total_area_trg)?.abs()?;
            (loss_each_area, loss_total_area)
        };
        // println!("  loss each_area {}", loss_each_area.to_vec0::<f32>()?);
        // println!("  loss total_area {}", loss_total_area.to_vec0::<f32>()?);

        let loss_topo = loss_topo::compute_topo_loss(
            &generator_points_xy,
            &point2zone,
            zone_target_area.dims2()?.0,
            &voronoi_info,
            &zone_neighbors,
        )?;

        let loss_group_fix = if has_fixed_sites {
            loss_topo::compute_group_fix_loss(
                &generator_points_xy,
                &zone_fixed_points,
                &point2zone,
            )?
        } else {
            zero_loss.clone()
        };
        // println!("  loss topo: {}", loss_topo.to_vec0::<f32>()?);
        // let loss_fix = generator_points_xy.sub(&generator_points_xy_ini)?.mul(&point_fixed_mask)?.sum_all()?;
        // let loss_fix = generator_points_xy.sub(&generator_points_xy_ini)?.mul(&point_fixed_mask)?.sum_all()?;

        let loss_fix = if has_fixed_sites {
            generator_points_xy
                .sub(&generator_points_xy_ini)?
                .mul(&point_fixed_mask)?
                .sqr()?
                .sqr()?
                .sum_all()?
        } else {
            zero_loss.clone()
        };

        let loss_lloyd = voronoi2::loss_lloyd(
            &voronoi_info.point2cell_idx,
            &voronoi_info.cell_idx2vertex_idx,
            &generator_points_xy,
            &voronoi_vertices_xy,
        )?;

        let loss_each_area = loss_each_area.affine(50000.0, 0.0)?.clone();
        let loss_total_area = loss_total_area.affine(100000.0, 0.0)?.clone();
        let loss_walllen = loss_walllen.affine(50.0, 0.0)?;
        let loss_topo = loss_topo.affine(350.0, 0.0)?;
        let loss_fix = loss_fix.affine(10000000., 0.0)?;
        let loss_lloyd = loss_lloyd.affine(120.0, 0.0)?;
        let loss_group_fix = loss_group_fix.affine(80.0, 0.0)?;
        let loss_forbidden_walllen = loss_forbidden_walllen.affine(2000.0, 0.0)?;
        let loss_climb = loss_climb.affine(CLIMB_WEIGHT, 0.0)?;

        if let Some(w) = log_writer.as_mut() {
            // losses
            let loss_each_area_v = loss_each_area.to_vec0::<f32>()?;
            let loss_total_area_v = loss_total_area.to_vec0::<f32>()?;
            let loss_walllen_v = loss_walllen.to_vec0::<f32>()?;
            let loss_topo_v = loss_topo.to_vec0::<f32>()?;
            let loss_fix_v = loss_fix.to_vec0::<f32>()?;
            let loss_lloyd_v = loss_lloyd.to_vec0::<f32>()?;
            let loss_group_fix_v = loss_group_fix.to_vec0::<f32>()?;
            let loss_forbidden_v = loss_forbidden_walllen.to_vec0::<f32>()?;
            let loss_climb_v = loss_climb.to_vec0::<f32>()?;

            let xy = generator_points_xy.flatten_all()?.to_vec1::<f32>()?;

            let mut s = String::with_capacity(256 + movable_sites.len() * 64);

            use std::fmt::Write as _;

            s.push('{');
            write!(&mut s, "\"iter\":{},", iter_idx).unwrap();
            write!(&mut s, "\"lr\":{},", learning_rate).unwrap();

            s.push_str("\"loss\":{");
            write!(&mut s, "\"each_area\":{},", loss_each_area_v).unwrap();
            write!(&mut s, "\"total_area\":{},", loss_total_area_v).unwrap();
            write!(&mut s, "\"walllen\":{},", loss_walllen_v).unwrap();
            write!(&mut s, "\"topo\":{},", loss_topo_v).unwrap();
            write!(&mut s, "\"fix\":{},", loss_fix_v).unwrap();
            write!(&mut s, "\"lloyd\":{},", loss_lloyd_v).unwrap();
            write!(&mut s, "\"group_fix\":{},", loss_group_fix_v).unwrap();
            write!(&mut s, "\"forbidden\":{},", loss_forbidden_v).unwrap();
            write!(&mut s, "\"climb\":{}", loss_climb_v).unwrap();
            s.push_str("},");

            s.push_str("\"sites\":[");
            for (k, &i_site) in movable_sites.iter().enumerate() {
                if k > 0 {
                    s.push(',');
                }
                let x = xy[i_site * 2];
                let y = xy[i_site * 2 + 1];
                let z = point2zone[i_site];

                write!(
                    &mut s,
                    "{{\"i\":{},\"z\":{},\"x\":{},\"y\":{}}}",
                    i_site, z, x, y
                )
                .unwrap();
            }
            s.push_str("]}");

            writeln!(w, "{s}")?;
        }

        let loss = (loss_each_area
            + loss_total_area
            + loss_walllen
            + loss_topo
            + loss_fix
            + loss_lloyd
            + loss_group_fix
            + loss_forbidden_walllen
            + loss_climb)?;

        zoning_optimizer.backward_step(&loss)?;
    }

    if let Some(mut w) = log_writer {
        w.flush()?;
    }

    let (voronoi_vertices_xy_fin, voronoi_info_fin) = voronoi_or_nudge(num_iterations)?;
    let xy_all = generator_points_xy.flatten_all()?.to_vec1::<f32>()?;

    let edge2vtxv_wall_fin = edge2vtvx_wall(&voronoi_info_fin, &point2zone);

    let vtx_xy = voronoi_vertices_xy_fin.flatten_all()?.to_vec1::<f32>()?;

    let mut wall_edges: Vec<Vec<f32>> = Vec::with_capacity(edge2vtxv_wall_fin.len() / 2);
    for e in (0..edge2vtxv_wall_fin.len()).step_by(2) {
        let i0 = edge2vtxv_wall_fin[e];
        let i1 = edge2vtxv_wall_fin[e + 1];

        let x0 = vtx_xy[i0 * 2];
        let y0 = vtx_xy[i0 * 2 + 1];
        let x1 = vtx_xy[i1 * 2];
        let y1 = vtx_xy[i1 * 2 + 1];

        wall_edges.push(vec![x0, y0, x1, y1]);
    }

    Ok((xy_all, wall_edges))
}
