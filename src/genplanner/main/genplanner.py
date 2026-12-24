import concurrent.futures
import math
import multiprocessing
import os
import queue
import time
from datetime import datetime
from pathlib import Path
from typing import Literal

import geopandas as gpd
import pandas as pd
from shapely.geometry import MultiPolygon, Polygon

from genplanner import config
from genplanner.errors import GenPlannerArgumentError, GenPlannerInitError
from genplanner.main.init_validation import (
    add_static_fix_points,
    check_zone_column,
    cut_by_existing_terr_zones,
    cut_by_roads,
    cut_out_features,
    prepare_fixed_points_and_balance_ratios,
    resolve_relation_matrix,
)
from genplanner.norms import PlanningNorms
from genplanner.tasks.outside_roads import road_ranks
from genplanner.tasks.plan import PlanInput, generate_plan
from genplanner.utils import territory_splitter
from genplanner.zone_relations.relation_matrix import ZoneRelationMatrix
from genplanner.zones import FunctionalZone, basic_func_zone

logger = config.logger


class GenPlanner:
    """
    Attributes:
        original_territory: Copy of the input `features_gdf`.
        original_crs: CRS of the input territory.
        local_crs: Estimated local projected CRS (UTM).
        territory_to_work_with: Prepared working territory polygons in `local_crs`.
        existing_terr_zones: Prepared existing zones in `local_crs`.
        static_fix_points: Fixed points derived from existing zones (column `fixed_zone`).
        user_roads: Prepared roads in `local_crs` (column `roads_width` always present).
        source_multipolygon: True if the working territory contains multiple polygons.
        run_name: Run identifier (and log directory prefix).
    """

    def __init__(
        self,
        features_gdf: gpd.GeoDataFrame,
        roads_gdf: gpd.GeoDataFrame | None = None,
        roads_extend_distance: float = 5,
        exclude_gdf: gpd.GeoDataFrame | None = None,
        exclude_buffer: float = 5,
        existing_terr_zones: gpd.GeoDataFrame | None = None,
        existing_tz_fill_ratio: float = 0.7,
        existing_tz_merge_radius=50,
        simplify_geometry_value=0.01,
        parallel=True,
        parallel_max_workers=None,
        rust_write_logs=False,
        run_name=None,
        max_run_seconds: float | None = 900,
        max_optimization_iterations: int = 2000,
        seed: int | None = None,
        surrounding_roads: gpd.GeoDataFrame | None = None,
        surrounding_zones: gpd.GeoDataFrame | None = None,
        norms: PlanningNorms | None = None,
    ):
        """
        Initialize a territory zoning pipeline.

        The planner prepares the input territory geometry into a working GeoDataFrame
        in a local projected CRS, optionally applies exclusions, cuts the territory by
        roads, integrates existing territorial zones, and configures runtime settings
        such as parallel execution and optimizer logging.

        High-level preprocessing steps:
          1) Keep only Polygon/MultiPolygon features from `features_gdf`.
          2) Reproject to a local CRS (estimated UTM) and explode multipart geometries.
          3) If `exclude_gdf` is provided: clip, buffer by `exclude_buffer`, subtract.
          4) If `roads_gdf` is provided: normalize/deduplicate, extend by
             `roads_extend_distance`, split the territory, and keep roads that intersect
             produced splitters; fill missing `roads_width` with a default and warn.
          5) If `existing_terr_zones` is provided: validate schema, clip to territory,
             merge territory fragments into existing zones when coverage ratio exceeds
             `existing_tz_fill_ratio`, then cut the remaining territory by those zones.
          6) If existing zones exist: build static fixed points from existing zones
             using `existing_tz_merge_radius` and snap them to the territory boundary.

        Args:
            features_gdf:
                Input territory geometry as a GeoDataFrame. Only Polygon and MultiPolygon
                geometries are used. If the final working set has more than one polygon,
                the planner will run a "multi feature" task variant.
            roads_gdf:
                Optional roads GeoDataFrame used to split the territory. Any geometry type
                is accepted, but it is expected to contain line-like geometries after
                normalization. The `roads_width` column is optional; if missing, it will
                be filled with a default width and a warning will be logged.
            roads_extend_distance:
                Distance (in local CRS units, typically meters) used to extend road
                linestrings before splitting.
            exclude_gdf:
                Optional exclusion geometries (e.g., water, protected areas). If provided,
                they are buffered and subtracted from the territory.
            exclude_buffer:
                Buffer distance (local CRS units) applied to `exclude_gdf` before subtraction.
            existing_terr_zones:
                Optional existing territorial zones to preserve and merge into the output.
                If provided, it must contain a `territory_zone` column.
            existing_tz_fill_ratio:
                Minimum ratio of a territory polygon area that must be covered by an
                existing zone for that polygon to be merged into the existing zone
                instead of being split further. Must be in [0, 1].
            existing_tz_merge_radius:
                Radius (local CRS units) used to merge nearby fragments of the same
                existing zone when deriving static fix points, and to stabilize representative
                point selection.
            simplify_geometry_value:
                Internal simplification factor in normalized 0..1 space used for speed/robustness
                trade-offs. It does not directly change the final output geometry, but can
                influence processing.
            parallel:
                Whether to divide several polygons at a time in threads; the optimizer runs outside the Python
                interpreter lock. The result does not depend on the number of threads.
            parallel_max_workers:
                Maximum worker count for parallel execution. If None and parallel is enabled,
                defaults to `max(1, cpu_count - 1)`.
            rust_write_logs:
                If True, enables Rust optimizer logs and creates a directory for `run_name`.
            run_name:
                Optional run identifier used as a log/artifact prefix. If None, an auto name
                like `gp_DDMMYY_HH_MM` is generated.
            max_run_seconds:
                Generation time budget in seconds, measured after initialization
                (default: 900). Pass None to disable the limit. Raises TimeoutError
                with the completed task count when exceeded.
            max_optimization_iterations:
                Maximum iterations for each Rust Voronoi optimization attempt.
            seed:
                Optional seed; the same input and seed give the same plan.
            surrounding_roads:
                Roads around the territory. Arterial and district roads that reach its border go on inside it and
                set the top level of the division. The rank of a road comes from the OSM column ``highway``
                (motorway to secondary: arterial, tertiary: district), else from ``road_lvl``, else from
                ``roads_width`` compared with ``config.roads_width_def``. Parts of ``roads_gdf`` outside the
                territory are used in the same way.
            surrounding_zones:
                Zones around the territory with the column ``territory_zone``. New zones near them follow the
                relation matrix, the sanitary gaps and the access distances; the surrounding zones are not returned.
            norms:
                Planning norms; the default is ``PlanningNorms()``.

        Raises:
            GenPlannerInitError:
                If `features_gdf` has no valid Polygon/MultiPolygon geometries, or CRS checks fail,
                or `existing_terr_zones` is provided without the required `territory_zone` column.

        """
        self.original_territory = features_gdf.copy()
        self.original_crs = features_gdf.crs
        self.local_crs = features_gdf.estimate_utm_crs()
        self.simplify_geometry_value = simplify_geometry_value
        if max_run_seconds is not None and (
            isinstance(max_run_seconds, bool)
            or not isinstance(max_run_seconds, (int, float))
            or not math.isfinite(max_run_seconds)
            or max_run_seconds <= 0
        ):
            raise ValueError("max_run_seconds must be a positive number or None")
        if (
            isinstance(max_optimization_iterations, bool)
            or not isinstance(max_optimization_iterations, int)
            or max_optimization_iterations < 1
        ):
            raise ValueError("max_optimization_iterations must be a positive integer")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise ValueError("seed must be an integer or None")
        self.max_run_seconds = max_run_seconds
        self.max_optimization_iterations = max_optimization_iterations
        self.seed = seed
        if norms is not None and not isinstance(norms, PlanningNorms):
            raise ValueError("norms must be a PlanningNorms instance or None")
        self.norms = norms if norms is not None else PlanningNorms()
        self.surrounding_zones = gpd.GeoDataFrame()
        self.outside_roads = gpd.GeoDataFrame()
        self.existing_terr_zones = gpd.GeoDataFrame()
        self.static_fix_points = gpd.GeoDataFrame()
        self.territory_to_work_with = gpd.GeoDataFrame()

        if roads_gdf is None:
            roads_gdf = gpd.GeoDataFrame()
        if exclude_gdf is None:
            exclude_gdf = gpd.GeoDataFrame()
        if existing_terr_zones is None:
            existing_terr_zones = gpd.GeoDataFrame()

        self._create_working_gdf(
            features_gdf=features_gdf,
            exclude_gdf=exclude_gdf,
            exclude_buffer=exclude_buffer,
            roads_gdf=roads_gdf,
            roads_extend_distance=roads_extend_distance,
            existing_terr_zones=existing_terr_zones,
            existing_tz_fill_ratio=existing_tz_fill_ratio,
            existing_tz_merge_radius=existing_tz_merge_radius,
        )

        if surrounding_zones is not None and len(surrounding_zones) > 0:
            self.surrounding_zones = check_zone_column(surrounding_zones, "surrounding_zones").to_crs(self.local_crs)
        outside = [roads for roads in (roads_gdf, surrounding_roads) if roads is not None and len(roads) > 0]
        if outside:
            outside = [roads.to_crs(self.local_crs) for roads in outside]
            for roads in outside:
                roads["road_rank"] = road_ranks(roads, config.roads_width_def)
            outside = pd.concat([roads[["road_rank", "geometry"]] for roads in outside], ignore_index=True)
            self.outside_roads = outside[outside["road_rank"].notna()].explode(ignore_index=True)

        self.parallel = bool(parallel)
        self.rust_write_logs = bool(rust_write_logs)

        cpu_total = os.cpu_count() or 1

        if not self.parallel or cpu_total < 2:
            self.parallel_max_workers = 1
            logger.info("Parallel execution disabled.")
        else:
            if parallel_max_workers is None:
                self.parallel_max_workers = max(1, cpu_total - 1)
                logger.debug(f"Parallel execution enabled | workers={self.parallel_max_workers} (auto)")
            else:
                self.parallel_max_workers = max(1, int(parallel_max_workers))
                logger.debug(f"Parallel execution enabled | workers={self.parallel_max_workers} (manual)")
        if self.rust_write_logs:
            logger.info("Rust optimizer logs enabled.")
        if run_name is None:
            now = datetime.now()
            self.run_name = now.strftime("gp_%d%m%y_%H_%M")
        else:
            self.run_name = str(run_name)

    def _create_working_gdf(
        self,
        features_gdf: gpd.GeoDataFrame,
        exclude_gdf: gpd.GeoDataFrame,
        exclude_buffer: float,
        roads_gdf: gpd.GeoDataFrame,
        roads_extend_distance: float,
        existing_terr_zones: gpd.GeoDataFrame,
        existing_tz_fill_ratio: float,
        existing_tz_merge_radius: float,
    ):

        features_gdf = features_gdf[features_gdf.geom_type.isin(["MultiPolygon", "Polygon"])]

        if len(features_gdf) == 0:
            raise GenPlannerInitError("No valid geometries in provided territory_gdf GeoDataFrame")

        features_gdf = features_gdf.to_crs(self.local_crs)
        if not features_gdf.geometry.is_valid.all():
            features_gdf.geometry = features_gdf.geometry.make_valid()
        features_gdf = features_gdf.explode(ignore_index=True)
        features_gdf = features_gdf[features_gdf.geom_type == "Polygon"].reset_index(drop=True)

        if len(exclude_gdf) > 0:
            exclude_gdf = exclude_gdf.to_crs(self.local_crs)
            features_gdf = cut_out_features(features_gdf, exclude_gdf, exclude_buffer)

        if len(roads_gdf) > 0:
            roads_gdf = roads_gdf.to_crs(self.local_crs)
            features_gdf, roads_gdf = cut_by_roads(features_gdf, roads_gdf, roads_extend_distance)
            self.user_roads = roads_gdf
        else:
            self.user_roads = gpd.GeoDataFrame(geometry=[], crs=self.local_crs)

        if len(existing_terr_zones) > 0:
            existing_terr_zones = existing_terr_zones.to_crs(self.local_crs)
            features_gdf, existing_terr_zones = cut_by_existing_terr_zones(
                features_gdf, existing_terr_zones, existing_tz_fill_ratio
            )
            self.existing_terr_zones = existing_terr_zones

        if len(existing_terr_zones) > 0:
            self.static_fix_points = add_static_fix_points(features_gdf, existing_terr_zones, existing_tz_merge_radius)

        self.source_multipolygon = not len(features_gdf) == 1
        self.territory_to_work_with = features_gdf

    def _finish(self, generated_zones: gpd.GeoDataFrame, generated_roads: gpd.GeoDataFrame):
        """Add the existing zones and roads and cut the roads out of the zones."""
        complete_zones = pd.concat([generated_zones, self.existing_terr_zones], ignore_index=True)
        generated_roads = pd.concat([generated_roads, self.user_roads], ignore_index=True)

        if complete_zones.geometry.isna().any() or complete_zones.geometry.is_empty.any():
            raise ValueError("Generated zones contain missing or empty geometries")

        if len(generated_roads) > 0:
            roads_poly = generated_roads.copy()
            roads_poly.geometry = roads_poly.geometry.buffer(roads_poly.roads_width / 2, quad_segs=4)
            complete_zones = territory_splitter(
                complete_zones, roads_poly, reproject_attr=True, select_by_point=True, working_crs=self.local_crs
            ).reset_index(drop=True)
        else:
            complete_zones = complete_zones.reset_index(drop=True)

        return complete_zones.to_crs(self.original_crs), generated_roads.to_crs(self.original_crs)

    RelationMatrixArg = ZoneRelationMatrix | Literal["empty", "default"] | None

    def features2terr_zones(
        self,
        funczone: FunctionalZone = basic_func_zone,
        relation_matrix: RelationMatrixArg = "default",
        terr_zones_fix_points: gpd.GeoDataFrame = None,
    ) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
        """
        Generate territorial zones for the prepared territory.

        Lays out the main streets, gives zones to small cells between them and
        joins the cells into territorial zones without further subdivision
        into blocks. Existing zones reduce the target ratios of the new ones
        and are included in the result.

        Args:
            funczone:
                Functional zoning definition containing a mapping
                of TerritoryZone objects to target area ratios.
                Must be an instance of ``FunctionalZone``.

            relation_matrix:
                Zone adjacency/preference definition.

                Supported values:
                  - "default": builds a matrix using predefined forbidden
                    neighborhood rules for the zone kinds in ``funczone``.
                  - "empty": creates an empty relation matrix with no
                    encoded adjacency constraints.
                  - ZoneRelationMatrix instance: validated against the
                    zone kinds of ``funczone`` (missing zones raise an error;
                    extra zones produce a warning).
                  - None: treated as "default".

            terr_zones_fix_points:
                Optional GeoDataFrame of fixed points. The place of each point
                belongs to its zone; a zone can have any number of points.

                Required schema:
                  - geometry: Point (all geometries must be Points)
                  - fixed_zone: TerritoryZone (must match keys of ``funczone.zones_ratio``)

                Validation rules:
                  - All geometries must be Points.
                  - All ``fixed_zone`` values must exist in the zone ratio dict.
                  - All points must lie within the working territory.
                  - If existing zones reduce a zone’s remaining ratio to zero,
                    corresponding fixed points are removed automatically.

        Returns:
            tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
                A pair ``(zones_gdf, roads_gdf)`` in the original input CRS:

                  - zones_gdf:
                        Final territorial zone polygons, including merged
                        existing zones (if provided).
                  - roads_gdf:
                        Road geometries used/generated during splitting.
                        The column ``roads_width`` is always present.

        Raises:
            GenPlannerArgumentError:
                If ``funczone`` is not a ``FunctionalZone`` or if
                ``terr_zones_fix_points`` schema is invalid.

            FixPointsOutsideTerritoryError:
                If any fixed point lies outside the working territory.

            RelationMatrixError:
                If the relation matrix is invalid or inconsistent with
                the zone kinds in ``funczone``.

        """
        return self._features2terr_zones(funczone, relation_matrix, terr_zones_fix_points, split_further=False)

    def features2terr_zones2blocks(
        self,
        funczone: FunctionalZone = basic_func_zone,
        relation_matrix: RelationMatrixArg = "default",
        terr_zones_fix_points: gpd.GeoDataFrame = None,
    ) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
        """
        Generate territorial zones and subdivide them into blocks.

        Generates zones as :meth:`features2terr_zones` does and divides each
        of them into blocks. The size of the blocks follows
        ``min_block_area`` of the zone.

        All preprocessing steps, validation rules, relation matrix handling,
        fixed point integration, and existing zone balancing are identical
        to :meth:`features2terr_zones`.

        Args:
            funczone:
                Functional zoning definition containing TerritoryZone objects
                and their target area ratios. Must be a ``FunctionalZone``.

            relation_matrix:
                Zone adjacency/preference definition. Supported values:

                  - "default": builds a relation matrix from predefined
                    forbidden neighborhood rules.
                  - "empty": creates an empty relation matrix.
                  - ZoneRelationMatrix instance: validated against
                    ``funczone`` zone kinds.
                  - None: treated as "default".

            terr_zones_fix_points:
                Optional GeoDataFrame of fixed zone anchor points.

                Required schema:
                  - geometry: Point
                  - fixed_zone: TerritoryZone (must match keys of ``funczone.zones_ratio``)

                All validation and balancing rules are identical to
                :meth:`features2terr_zones`.

        Returns:
            tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
                A pair ``(blocks_gdf, roads_gdf)`` in the original input CRS:

                  - blocks_gdf:
                        Blocks with the zone they belong to, including existing
                        zones (if provided).
                  - roads_gdf:
                        Road geometries used/generated during splitting.

        Raises:
            GenPlannerArgumentError:
                If ``funczone`` is invalid or fixed point schema is incorrect.

            FixPointsOutsideTerritoryError:
                If any fixed point lies outside the working territory.

            RelationMatrixError:
                If the relation matrix is invalid or inconsistent.

        """
        return self._features2terr_zones(funczone, relation_matrix, terr_zones_fix_points, split_further=True)

    def _features2terr_zones(
        self,
        funczone: FunctionalZone,
        relation_matrix: RelationMatrixArg,
        terr_zones_fix_points: gpd.GeoDataFrame,
        split_further: bool,
    ) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:

        if not isinstance(funczone, FunctionalZone):
            raise GenPlannerArgumentError("funczone arg must be of type FunctionalZone")

        new_fixed_zones, new_zone_ratio = prepare_fixed_points_and_balance_ratios(
            funczone.zones_ratio,
            terr_zones_fix_points,
            self.static_fix_points,
            self.territory_to_work_with,
            self.existing_terr_zones,
        )
        changes = []

        all_zones = set(funczone.zones_ratio) | set(new_zone_ratio)

        for zone in all_zones:
            old_val = funczone.zones_ratio.get(zone)
            new_val = new_zone_ratio.get(zone)

            if old_val != new_val:
                changes.append(f"{zone.name}: {old_val} -> {new_val}")

        if changes:
            changes_str = "\n".join(changes)
            logger.debug(f"ratio changes:\n{changes_str}")

        new_funczone = FunctionalZone(new_zone_ratio, funczone.name)

        relation_matrix = resolve_relation_matrix(new_funczone, relation_matrix)

        given = set(terr_zones_fix_points["fixed_zone"]) if terr_zones_fix_points is not None else set()
        points = list(zip(new_fixed_zones["fixed_zone"], new_fixed_zones["geometry"])) if len(new_fixed_zones) else []
        around = [zones for zones in (self.existing_terr_zones, self.surrounding_zones) if len(zones) > 0]
        run_name = f"{self.run_name}/"
        if self.rust_write_logs:
            Path(run_name).mkdir(parents=True, exist_ok=True)
        zones, roads = generate_plan(
            PlanInput(
                polygons=list(self.territory_to_work_with.geometry),
                ratios=new_funczone.zones_ratio,
                relations=relation_matrix,
                norms=self.norms,
                crs=self.local_crs,
                fixed_points=[(zone, point) for zone, point in points if zone in given],
                continued_points=[(zone, point) for zone, point in points if zone not in given],
                surroundings=[pair for zones in around for pair in zip(zones["territory_zone"], zones.geometry)],
                outside_roads=(
                    list(zip(self.outside_roads.geometry, self.outside_roads["road_rank"].astype(int)))
                    if len(self.outside_roads) > 0
                    else []
                ),
                inside_roads=(
                    list(zip(self.user_roads.geometry, self.user_roads["roads_width"]))
                    if len(self.user_roads) > 0
                    else []
                ),
                split_parcels=split_further,
                road_widths=dict(config.roads_width_def),
                simplify=self.simplify_geometry_value,
                max_iterations=self.max_optimization_iterations,
                write_logs=self.rust_write_logs,
                run_name=run_name,
                deadline=time.monotonic() + self.max_run_seconds if self.max_run_seconds is not None else None,
                seed=self.seed,
                workers=self.parallel_max_workers,
            )
        )
        zones["func_zone"] = new_funczone
        return self._finish(zones, roads)

    # def split_features(
    #     self, zones_ratio_dict: dict = None, zones_n: int = None, roads_width=None, fixed_zones: gpd.GeoDataFrame = None
    # ):
    #     """
    #     Splits every feature in working gdf according to provided zones_ratio_dict or zones_n
    #     """
    #     if zones_ratio_dict is None and zones_n is None:
    #         raise RuntimeError("Either zones_ratio_dict or zones_n must be set")
    #     if zones_ratio_dict is not None and len(zones_ratio_dict) in [0, 1]:
    #         raise ValueError("zones_ratio_dict ")
    #     if fixed_zones is None:
    #         fixed_zones = gpd.GeoDataFrame()
    #     if len(fixed_zones) > 0:
    #         if zones_ratio_dict is None:
    #             raise ValueError("zones_ratio_dict should not be None for generating fixed zones")
    #         fixed_zones = self._prepare_fixed_zones_and_balance_ratios(zones_ratio_dict, fixed_zones)
    #     if zones_n is not None:
    #         zones_ratio_dict = {x: 1 / zones_n for x in range(zones_n)}
    #     if len(zones_ratio_dict) > 8:
    #         raise RuntimeError("Use poly2block, to split more than 8 parts")
    #     args = (self.territory_to_work_with, zones_ratio_dict, roads_width, fixed_zones)
    #     return self._run(gdf_splitter, *args)

    # def features2blocks(self, terr_zone: TerritoryZone) -> (gpd.GeoDataFrame, gpd.GeoDataFrame):
    #     if not isinstance(terr_zone, TerritoryZone):
    #         raise TypeError("terr_zone arg must be of type TerritoryZone")
    #     if not "territory_zone" in self.territory_to_work_with.columns:
    #         logger.warning(
    #             f"territory_zone column not found in working gdf. All geometry's territory zone set to {terr_zone}"
    #         )
    #         self.territory_to_work_with["territory_zone"] = terr_zone
    #     return self._run(multi_feature2blocks_initial, self.territory_to_work_with)


def _merge_gdfs(gdfs: list[gpd.GeoDataFrame], local_crs):
    if not gdfs:
        return gpd.GeoDataFrame(geometry=[], crs=local_crs)
    return gpd.GeoDataFrame(pd.concat(gdfs, ignore_index=True), crs=local_crs, geometry="geometry")


def split_queue(
    task_queue: queue.Queue,
    local_crs,
    parallel: bool,
    max_workers: int | None,
    deadline: float | None = None,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:

    splitted: list[gpd.GeoDataFrame] = []
    roads_all: list[gpd.GeoDataFrame] = []
    completed_tasks = 0

    def check_deadline():
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError(f"GenPlanner generation time limit exceeded after {completed_tasks} tasks")

    if not parallel:
        while True:
            check_deadline()
            try:
                func, task, kwargs = task_queue.get_nowait()
            except queue.Empty:
                break

            try:
                result: dict = func(task, **kwargs)
            except TimeoutError as exc:
                raise TimeoutError(f"GenPlanner generation time limit exceeded after {completed_tasks} tasks") from exc
            completed_tasks += 1
            check_deadline()

            for nt in result.get("new_tasks", []) or []:
                task_queue.put(nt)

            gen = result.get("generation")
            if isinstance(gen, gpd.GeoDataFrame) and len(gen) > 0:
                splitted.append(gen)

            roads = result.get("generated_roads")
            if isinstance(roads, gpd.GeoDataFrame) and len(roads) > 0:
                roads_all.append(roads)

        return _merge_gdfs(splitted, local_crs), _merge_gdfs(roads_all, local_crs)

    workers = int(max_workers or multiprocessing.cpu_count())

    future_to_path: dict[concurrent.futures.Future, tuple[int, ...]] = {}
    ordered_zones: list[tuple[tuple[int, ...], gpd.GeoDataFrame]] = []
    ordered_roads: list[tuple[tuple[int, ...], gpd.GeoDataFrame]] = []
    root_task_index = 0

    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
        while True:
            check_deadline()
            while len(future_to_path) < workers:
                check_deadline()
                try:
                    queued = task_queue.get_nowait()
                except queue.Empty:
                    break
                if len(queued) == 3:
                    task_path = (root_task_index,)
                    root_task_index += 1
                    func, task, kwargs = queued
                else:
                    task_path, func, task, kwargs = queued
                future = executor.submit(func, task, **kwargs)
                future_to_path[future] = task_path

            if not future_to_path:
                break

            done, _ = concurrent.futures.wait(
                future_to_path.keys(),
                return_when=concurrent.futures.FIRST_COMPLETED,
            )

            for fut in done:
                task_path = future_to_path.pop(fut)
                try:
                    result: dict = fut.result()
                except TimeoutError as exc:
                    raise TimeoutError(
                        f"GenPlanner generation time limit exceeded after {completed_tasks} tasks"
                    ) from exc
                completed_tasks += 1
                check_deadline()

                for child_index, nt in enumerate(result.get("new_tasks", []) or []):
                    task_queue.put((task_path + (child_index,), *nt))

                gen = result.get("generation")
                if isinstance(gen, gpd.GeoDataFrame) and len(gen) > 0:
                    ordered_zones.append((task_path, gen))

                roads = result.get("generated_roads")
                if isinstance(roads, gpd.GeoDataFrame) and len(roads) > 0:
                    ordered_roads.append((task_path, roads))

    zones = [gdf for _, gdf in sorted(ordered_zones, key=lambda item: item[0])]
    roads = [gdf for _, gdf in sorted(ordered_roads, key=lambda item: item[0])]
    return _merge_gdfs(zones, local_crs), _merge_gdfs(roads, local_crs)
