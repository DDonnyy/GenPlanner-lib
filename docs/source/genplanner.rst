.. meta::
   :title: GenPlanner class: generate zones, blocks and roads for a territory
   :description: How to use the GenPlanner class: territory, roads, exclusions, existing zones and anchor points as inputs; zones or blocks and roads as GeoDataFrames.

GenPlanner
==========

.. currentmodule:: genplanner

:class:`GenPlanner` is the main orchestration class of the library.
It prepares input territory geometry, applies preprocessing (roads, exclusions,
existing zones), and executes the zoning pipeline.

The planner operates in a projected local CRS (UTM), but all outputs are
returned in the original CRS of the input territory.

See also:

- :doc:`zones`
- :doc:`relations`

------------------------------------------------

Conceptual pipeline
-------------------

1. Prepare the territory: exclusions, existing roads and existing zones.
2. Balance the target ratios and build the relation matrix.
3. Lay out the main streets, starting from the roads around the site.
4. Assign zones to small cells between the streets.
5. Join the cells into zones and, with ``features2terr_zones2blocks``, divide the zones into blocks.

See :doc:`method` for details and limitations.

------------------------------------------------

Minimal example
---------------

.. code-block:: python

   import geopandas as gpd
   from genplanner import GenPlanner
   from genplanner.zones import basic_func_zone

   territory = gpd.read_file("territory.geojson")

   gp = GenPlanner(features_gdf=territory)

   zones_gdf, roads_gdf = gp.features2terr_zones(
       funczone=basic_func_zone
   )

Generate blocks instead of zone-level polygons:

.. code-block:: python

   blocks_gdf, roads_gdf = gp.features2terr_zones2blocks(
       funczone=basic_func_zone
   )

------------------------------------------------

Relation matrix
---------------

The ``relation_matrix`` argument controls adjacency rules between zones.
See :doc:`relations` for details.

Supported values:

- ``"default"`` — built from predefined forbidden neighborhood rules
- ``"empty"`` — no adjacency constraints
- :class:`~genplanner.ZoneRelationMatrix` instance
- ``None`` — treated as ``"default"``

Example:

.. code-block:: python

   from genplanner import ZoneRelationMatrix
   from genplanner.zones import default_terr_zones

   res = default_terr_zones.residential_terr
   ind = default_terr_zones.industrial_terr

   mat = ZoneRelationMatrix.from_pairs(
       zones=[res, ind],
       forbidden=[(res, ind)],
   )

   zones, roads = gp.features2terr_zones(
       relation_matrix=mat
   )

------------------------------------------------

Fixed zone anchor points
------------------------

Both zoning methods accept an optional argument:

``terr_zones_fix_points: GeoDataFrame``

The place of every point belongs to its zone in the result. One zone can have any number of points, and points of
different zones can lie close to each other. New streets avoid the points. A zone with a point is kept even when its
share is smaller than one block; the zone then grows to its smallest block. Points of a zone whose share is already
filled by ``existing_terr_zones`` are ignored with a warning.

Requirements:

- Geometry must be ``Point``
- Column ``fixed_zone`` must be present
- ``fixed_zone`` values must be :class:`~genplanner.zones.territory_zones.TerritoryZone` objects
  present in ``funczone.zones_ratio``

All fixed points must lie inside the working territory.

Example:

.. code-block:: python

   import geopandas as gpd
   from shapely.geometry import Point
   from genplanner.zones import default_terr_zones

   fix_points = gpd.GeoDataFrame(
       {
           "fixed_zone": [
               default_terr_zones.residential_terr,
               default_terr_zones.business_terr,
           ],
           "geometry": [
               Point(30.1, 59.9),
               Point(30.2, 59.91),
           ],
       },
       crs="EPSG:4326",
   )

   zones, roads = gp.features2terr_zones(
       terr_zones_fix_points=fix_points
   )

------------------------------------------------

Existing zones integration
--------------------------

If ``existing_terr_zones`` is provided:

- Parts of the territory that are sufficiently covered by one existing zone are merged into it.
- Target ratios are reduced by the area of the existing zones.
- New zones near an existing one follow the relation matrix, the sanitary gaps and the access distances.
- The largest existing area of each zone goes on next to it if the zone still has a share to fill.
- The result includes the existing zones.

------------------------------------------------

Surroundings of the site
------------------------

Roads and zones around the site shape the plan but are not returned:

.. code-block:: python

   gp = GenPlanner(
       features_gdf=territory,
       surrounding_roads=roads_around,  # for example, OSM edges with the column "highway"
       surrounding_zones=zones_around,  # polygons with TerritoryZone objects in "territory_zone"
   )

Arterial and district roads that reach the border go on inside the site and set the top level of the division. The rank
of a road comes from the first of these columns that has a known value:

.. list-table::
   :header-rows: 1

   * - Column
     - Arterial
     - District
   * - ``highway`` (OSM)
     - ``motorway``, ``trunk``, ``primary``, ``secondary``
     - ``tertiary``
   * - ``road_lvl``
     - ``high speed highway``, ``regulated highway, arterial``
     - ``regulated highway``, ``regulated highway, district``
   * - ``roads_width``
     - from ``config.roads_width_def["high speed highway"]``
     - from ``config.roads_width_def["regulated highway"]``

Other roads are local and are not continued. Parts of ``roads_gdf`` outside the territory are used in the same way.

------------------------------------------------

Terrain
-------

``elevation`` gives the heights of the ground in metres. It accepts:

- the path of a raster, such as a digital elevation model, in any CRS;
- a GeoDataFrame of points or contour lines with heights in the column ``elevation`` (another name goes to
  ``elevation_column``) or in the Z coordinates;
- a function ``f(x, y)`` that takes coordinate arrays in the CRS of the territory.

.. code-block:: python

   gp = GenPlanner(features_gdf=territory, elevation="dem.tif")
   blocks, roads = gp.features2terr_zones2blocks()

   blocks["slope"]      # mean slope of the ground, 0.05 is 5%
   roads["grade_max"]   # steepest grade of the street over 50 m

Rasters need the optional dependency rasterio: ``pip install "genplanner[elevation]"``. Use a model of the ground
rather than of the surface if you can, because roofs and trees look like slopes.

``slopes`` gives polygons with the slope of the ground in degrees in the column ``slope_deg``. They work without heights
or together with them; the steeper value then counts for the zones. Heights are the better input: they tell in which
direction a street climbs.

Streets keep to ``max_grades`` of :class:`~genplanner.PlanningNorms`, and zones avoid ground above ``slope_limits``. Set
``unbuildable_slope`` to leave steep ground out of the plan altogether:

.. code-block:: python

   norms = PlanningNorms(max_grades=(0.05, 0.06, 0.08), unbuildable_slope=0.2)
   gp = GenPlanner(features_gdf=territory, elevation="dem.tif", slopes=slope_polygons, norms=norms)

See :doc:`method` for the way the terrain takes part in the generation.

------------------------------------------------

Planning norms
--------------

:class:`~genplanner.PlanningNorms` holds the areas and distances of planning norms. Pass your own values for regional or
local norms:

.. code-block:: python

   from genplanner import GenPlanner, PlanningNorms, TerritoryZoneKind

   norms = PlanningNorms(
       microdistrict_area=300_000,
       sanitary_gaps={TerritoryZoneKind.INDUSTRIAL: 500, TerritoryZoneKind.SPECIAL: 300},
   )
   gp = GenPlanner(features_gdf=territory, norms=norms)

.. autoclass:: genplanner.PlanningNorms

------------------------------------------------

Full example with roads, exclusions, existing zones and fixed anchors
----------------------------------------------------------------------

.. code-block:: python

   import geopandas as gpd
   from shapely.geometry import Point
   from genplanner import GenPlanner, default_terr_zones

   roads = gpd.read_file("roads.geojson")
   territory = gpd.read_file("territory.geojson")
   exclude = gpd.read_file("exclude_features.geojson")
   existing_zones = gpd.read_file("existing_zones.geojson")

   terr_zone_map = {
       "industrial": default_terr_zones.industrial_terr,
       "special": default_terr_zones.special_terr,
   }

   existing_zones["territory_zone"] = (
       existing_zones["territory_zone"]
       .map(terr_zone_map)
   )

   # Optional: add anchor points for certain zones
   fix_points = gpd.GeoDataFrame(
       {
           "fixed_zone": [
               default_terr_zones.industrial_terr,
           ],
           "geometry": [
               Point(30.15, 59.92),
           ],
       },
       crs=territory.crs,
   )

   gp = GenPlanner(
       features_gdf=territory,
       roads_gdf=roads,
       exclude_gdf=exclude,
       existing_terr_zones=existing_zones,
       parallel=True,
   )

   new_zones, new_roads = gp.features2terr_zones2blocks(
       terr_zones_fix_points=fix_points
   )

Visualize:

.. code-block:: python

   m = new_zones.explore(column="territory_zone", tiles="cartodb positron")
   new_roads.explore(m=m, column="road_lvl")

------------------------------------------------

Parallel execution
------------------

If ``parallel=True`` (default), several polygons are divided at a time in threads. The optimizer runs outside the
Python interpreter lock, so threads use several CPU cores.

- The number of threads defaults to ``cpu_count - 1``; set it with ``parallel_max_workers``.
- The result depends on ``seed`` only, not on the number of threads.

------------------------------------------------

Logging
-------

If ``rust_write_logs=True``:

- A directory named after ``run_name`` is created.
- Optimizer logs are written per split attempt.

Useful for debugging zoning instability.

------------------------------------------------

Returned objects
----------------

Both zoning methods return:

``(zones_or_blocks_gdf, roads_gdf)``

- All geometries are returned in the original input CRS.
- ``roads_width`` column is always present.
- With a terrain, zones have the column ``slope``, and with heights roads have ``grade_max``; both are ratios.
- ``road_lvl`` is ``regulated highway, arterial``, ``regulated highway, district``, ``local road, level 1`` (between
  zones), ``local road, level 2`` (between blocks) or ``user_roads``.

------------------------------------------------

API reference
-------------

.. currentmodule:: genplanner

.. autosummary::
   :toctree: generated
   :nosignatures:

   GenPlanner
