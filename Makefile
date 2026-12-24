PACKAGE := src/genplanner
TESTS := tests
FORMAT_PATHS := $(PACKAGE) $(TESTS) scripts
UV ?= uv
UV_RUN ?= $(UV) run
export BLACK_CACHE_DIR := .black-cache
export PYLINTHOME := .pylint-cache

.PHONY: help install install-dev lock update lint rust-check format format-check test coverage-xml docs build \
        version version-next changelog

help:
	@echo "Available targets:"
	@echo "  install       - install the package into the current Python environment"
	@echo "  install-dev   - sync all dependency groups with uv and build the extension"
	@echo "  lock          - refresh uv.lock"
	@echo "  update        - upgrade locked dependencies"
	@echo "  lint          - run pylint on the package"
	@echo "  rust-check    - cargo fmt --check, clippy and unit tests for rust/"
	@echo "  format        - format code with isort and black"
	@echo "  format-check  - check formatting with isort and black"
	@echo "  test          - run the test suite"
	@echo "  coverage-xml  - run tests and write coverage.xml for CI"
	@echo "  docs          - build the documentation (docs/_build/html)"
	@echo "  build         - build wheel and sdist with uv"
	@echo "  version       - print the current version"
	@echo "  version-next  - print the version semantic-release would compute (no changes)"
	@echo "  changelog     - regenerate CHANGELOG.md from commit history (no release)"

install:
	python -m pip install .

install-dev:
	$(UV) sync --locked --all-groups

lock:
	$(UV) lock

update:
	$(UV) lock --upgrade

lint:
	$(UV_RUN) --locked --no-default-groups --group lint python -m pylint --errors-only $(PACKAGE)
	$(UV_RUN) --locked --no-default-groups --group lint python -m pylint --fail-under=9.0 $(PACKAGE)

rust-check:
	cd rust && cargo fmt --check && cargo clippy --release --all-targets -- -D warnings && cargo test --release

format:
	$(UV_RUN) --locked --no-default-groups --group lint python -m isort $(FORMAT_PATHS)
	$(UV_RUN) --locked --no-default-groups --group lint python -m black $(FORMAT_PATHS)

format-check:
	$(UV_RUN) --locked --no-default-groups --group lint python -m isort --check-only $(FORMAT_PATHS)
	$(UV_RUN) --locked --no-default-groups --group lint python -m black --check $(FORMAT_PATHS)

test:
	$(UV_RUN) --locked --no-default-groups --group test python -m pytest -q

coverage-xml:
	$(UV_RUN) --locked --no-default-groups --group test python -m pytest -q --cov=genplanner --cov-report=term-missing --cov-report=xml:coverage.xml

docs:
	$(UV_RUN) --locked --no-default-groups --group docs sphinx-build -n -W -b html -d docs/_build/doctrees docs/source docs/_build/html --keep-going

build:
	$(UV) build

version:
	python -c "import tomllib; print(tomllib.load(open('pyproject.toml', 'rb'))['project']['version'])"

version-next:
	$(UV_RUN) --locked --no-default-groups --group release semantic-release --noop version --print

changelog:
	$(UV_RUN) --locked --no-default-groups --group release semantic-release changelog
