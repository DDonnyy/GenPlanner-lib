.. meta::
   :title: How GenPlanner generates zones, blocks and roads: method and limitations
   :description: The method behind GenPlanner: outside roads continued inside a site, districts and microdistricts, assignment of zones to cells by simulated annealing, parcels sized by zone, planning norms, and the limits of the result.

Method and limitations
======================

Overview
--------

GenPlanner plans a site from the top down: first the main streets, then the zones between them, then the parcels of
each zone. The shares of the zones, the smallest parcel of each zone, neighbour rules, fixed points, sanitary gaps and
the surroundings of the site all take part in one assignment.

Inputs
------

- A territory: polygons with a CRS.
- Target shares of zones: a :class:`~genplanner.FunctionalZone`. Each :class:`~genplanner.TerritoryZone` has its own
  smallest parcel, ``min_block_area``.
- Optional roads, exclusions, existing zones and fixed points (see :doc:`genplanner`), and rules for neighbours
  (see :doc:`relations`).
- Optional surroundings: roads and zones around the site.
- Optional :class:`~genplanner.PlanningNorms`.

Method
------

1. **Preparation.** The territory is projected to its UTM zone. Exclusions are removed, and existing roads cut it into
   parts.
2. **Main streets.** Arterial and district roads that reach the border from outside go on inside: opposite roads are
   joined by a smooth line, the others run to the first main street or to the opposite border. The parts between them
   are divided into districts (about 200 ha) and microdistricts (about 45 ha). Blocks between existing roads are
   grouped into microdistricts instead.
3. **Cells and zones.** Each microdistrict is divided into small cells, and every cell gets a zone. Simulated annealing
   looks for the assignment with the lowest sum of penalties:

   - the difference between the areas and the target shares;
   - patches smaller than the smallest parcel of their zone;
   - forbidden neighbours, and required neighbours that are missing;
   - housing and recreation inside the sanitary gap of industry;
   - housing too far from recreation and business zones;
   - the position in the site: business and transport at main streets, industry and agriculture away from the centre;
   - the zones around the site, by the same rules.

   Cells with a fixed point never change their zone. Small patches then grow or join their neighbours. The best of
   eight independent runs is kept.
4. **Parcels.** Neighbouring cells of one zone within a microdistrict form a patch, and each patch is divided into
   parcels of at least 1.25 times the smallest parcel of the zone, so that parcels keep their size after the streets
   are cut out.
5. **Junctions.** Streets that reach a common border from two sides close to each other are joined into one crossing.

All divisions into equal parts use one optimizer. Each part gets several points, and the Voronoi cells of its points
together form the part. The optimizer moves the points to reduce the error of the areas, the length of the borders and
the number of broken parts. The gradient passes through the construction of the Voronoi diagram, as proposed by Wu,
Tojo and Umetani.

Planning norms
--------------

The defaults of :class:`~genplanner.PlanningNorms` come from Russian norms:

.. list-table::
   :header-rows: 1

   * - Value
     - Default
     - Source
   * - District between arterial roads
     - 200 ha
     - SP 42.13330, 6.1.11: at most 250 ha
   * - Microdistrict between district roads
     - 45 ha
     - SP 42.13330, 6.1.11: at most 60 ha
   * - Gap between industry and housing or recreation
     - 300 m
     - SanPiN 2.2.1/2.1.1.1200-03: hazard class III; 1000, 500, 300, 100 and 50 m for classes I to V
   * - Way from housing to greenery
     - 400 m
     - SP 42.13330: garden within 400 m
   * - Distance between junctions
     - 400, 200 and 60 m
     - SP 42.13330, 8.59: arterial, district and local streets

The smallest parcel of each territorial zone is set by local land use rules (Urban Planning Code of the Russian
Federation, article 38), so it belongs to the zone and not to the norms.

Outputs
-------

Two GeoDataFrames in the CRS of the input: zones or parcels, and roads with their level and width in metres.

Limitations
-----------

- Shares, gaps, access distances and neighbour rules are penalties, not guarantees: when they contradict each other, the
  result is a compromise. Check the plan against the norms that apply to the site.
- A zone is left out when its share of the site is smaller than 80% of its smallest parcel, unless it has a fixed point.
- A fixed point holds its zone, but an existing road or the continuation of an outside road can still pass over it.
- Road widths are carriageways by default. Set ``config.roads_width_def`` to the widths between red lines to reserve
  land for whole streets.
- Most junctions of local streets are T-junctions; real cities have more crossings.
- Population, building density, schools, terrain, water protection zones and engineering networks are not considered.
- The result is a sketch for comparing options. It does not replace checks against planning regulations.

References
----------

- Wu, X., Tojo, K. and Umetani, N. (2024). *Free-form Floor Plan Design using Differentiable Voronoi Diagram*.
  Pacific Graphics 2024. Code: https://github.com/nobuyuki83/floor_plan
