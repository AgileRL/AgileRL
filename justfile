set shell := ["bash", "-cu"]

index := "https://pypi.org/simple"

default:
    @just --list

# ---------------------------------------------------------------------------
# Build / publish
# ---------------------------------------------------------------------------

# Remove dist/.
clean-dist:
    rm -rf dist

# Build agilerl into dist/.
build: clean-dist
    uv build --package agilerl --out-dir dist

check-dist: build
    uv publish --dry-run --check-url {{ index }} dist/*

# Publish agilerl. --check-url skips a version already on the index.
publish: check-dist
    uv publish --check-url {{ index }} dist/*

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

# Run pytest.
# Usage:
#   just test [no-parallel] [cov] [pytest args...]
test *args:
    bash scripts/run-tests.sh {{args}}

# ---------------------------------------------------------------------------
# Type checking
# ---------------------------------------------------------------------------

# Static type checking with the pinned ty pre-commit hook, as the Type checks
# workflow runs it.
typecheck:
    uv sync --group dev
    uvx pre-commit run ty --all-files

# This tree's .pre-commit-config.yaml (AgileRL/AgileRL git root).
pre-commit *args:
    uvx pre-commit run --all-files {{ args }}
