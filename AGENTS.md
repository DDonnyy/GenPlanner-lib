# GenPlanner repository guide

Guidance for coding agents and contributors working in this repository. Commands
below use the project CLI and do not depend on a particular editor or agent.

## Project overview

GenPlanner generates territorial zones and roads from polygonal territory inputs.
The public Python package is in `src/genplanner`; its Voronoi optimizer is a Rust
extension built with maturin. Python 3.11–3.14 are supported. Dependency
groups and their resolved versions live in `pyproject.toml` and `uv.lock`.

## Commands

```bash
uv sync --all-groups       # install Python dependencies and build the extension
make test                  # Python regression tests
make coverage-xml          # coverage.xml for CI
make format-check          # isort and black, without edits
make lint                  # pylint
make rust-check            # cargo fmt, clippy and unit tests
make docs                  # strict Sphinx build
make build                 # source distribution and wheels
make version-next          # dry-run Semantic Release version
```

Use `make format` for formatting. The source and tests follow a 120-character
line length; isort skips `__init__.py`. Run relevant tests after editing Python
or Rust. A Rust change also needs a rebuilt extension before Python tests can
exercise the new native code.

## Architecture

```text
src/genplanner/
  __init__.py                  public imports
  _config.py                   logger and generation defaults
  _version.py                  VERSION for genplanner.__version__
  main/genplanner.py           GenPlanner API, input and output of a run
  main/init_validation.py     input preparation, exclusions, roads, fixed zones
  norms.py                    PlanningNorms: areas and distances of planning norms
  tasks/plan.py               generation: streets, zones of cells, parcels
  tasks/outside_roads.py      continuation of the roads around the site
  tasks/street_net.py         streets of one level made straight, continuous and smooth
  tasks/terrain.py            heights and slopes on a grid, grades of lines, gentle routes
  tasks/steep_streets.py      removal of streets that are too steep
  tasks/polygon_splitter.py   division of one polygon with the Voronoi optimizer
  utils/geom_utils.py         geometry normalization and road splitting
  zones/                      zone definitions and default sets
  zone_relations/             adjacency and forbidden-neighbor rules
  errors/                     public exceptions
rust/src/
  lib.rs                      PyO3 entry points and optimization loop
  assign.rs                   assignment of zones to cells
  climb.rs                    loss of borders that climb too steeply
  voronoi2.rs                 Voronoi geometry and loss calculation
  voronoi_core.rs             locally maintained Voronoi core
tests/                        small, offline regression tests
docs/source/                  Sphinx source and API pages
```

`GenPlanner` prepares input GeoDataFrames in a projected CRS, removes excluded
areas, splits by input roads, and accounts for existing zones and fixed points.
`features2terr_zones()` and `features2terr_zones2blocks()` pass a `PlanInput` to
`generate_plan()`. It divides polygons with
`genplanner._rust.optimize_territory_zoning()`, several at a time in threads
because the Rust functions release the GIL, and gives zones to cells with
`genplanner._rust.assign_zones()`. The number of threads must not change the
result. Final geometries and roads are returned in the original CRS.

The Voronoi core was brought into `rust/src/voronoi_core.rs` so failures can be
fixed here. Keep its attribution in `rust/third_party/del-msh-core-LICENSE`.
The extension is built for the stable ABI (PyO3 abi3), so one wheel per platform
covers every supported Python. `rust/Cargo.lock` is committed; a new crate must not
need a C compiler, because macOS wheels are cross-built on Linux with Zig.
Python exceptions should carry actionable input context; never let a native
panic cross the PyO3 boundary.

## Tests and data

`tests/test_plan_generation.py` checks whole plans: coverage, shares, parcel sizes,
fixed points, relations, gaps and surroundings.
`tests/test_street_net.py` checks how the streets of one level are straightened.
`tests/test_terrain.py` checks the inputs with heights and slopes and how plans follow them.
`tests/test_generation_regressions.py` covers geometry preservation, duplicate
roads, bounded generation, parallel execution, and degenerate Voronoi input.
`tests/test_config.py` checks that logging leaves the application's sinks alone.
`tests/test_public_api.py` checks the package surface and version alignment.
The large 1551/1552 reproductions are local diagnostics, not part of the test
suite. `reports/scenario_1552/` contains local visualizations and is ignored by
Git. Do not commit input data, generated maps, logs, or benchmark outputs.

## CI, documentation, and releases

`quality.yml` runs lint, Rust checks, tests on Python 3.11–3.14, and coverage. After
a squash merge it repeats only coverage if `main` has exactly the files that the pull
request tested. `newest-dependencies.yml` tests the latest release and the source
with the newest dependencies every Sunday, including the macOS wheel. `coverage.yml` posts coverage for
fork pull requests. A successful main-branch test run starts `release.yml`;
Semantic Release updates the version, changelog and tag, builds distributions,
and publishes to PyPI through Trusted Publishing. To publish a tag whose automatic
run stopped before PyPI, run `release.yml` by hand with that tag. `docs.yml` builds
pull request previews and deploys documentation with GitHub Pages Actions after a
push to `main` and after a release. Pages
uses **Source: GitHub Actions**; there is no `gh-pages` deployment branch.

The version fields in `pyproject.toml`, `rust/Cargo.toml`, `rust/Cargo.lock`,
`src/genplanner/_version.py`, and `CITATION.cff` are maintained by Semantic Release. Follow `CONTRIBUTING.md` for Conventional
Commits. Separate points in commit bodies with blank lines so release notes
render correctly. Do not change version fields or create release tags manually.
Every documentation page starts with a `.. meta::` title and description, and
`docs/source/llms.md` lists tasks and public names; the strict docs build fails when
either is missing or names something that does not exist. Keep the README short and
put details in the documentation.

Do not commit or push unless the user explicitly asks; when asked to commit,
do not add an agent co-author trailer.
