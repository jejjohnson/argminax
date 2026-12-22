---
paths:
  - "tests/**"
---

# Tests

## What enforces them

Most rules here are tests, so CI tells you when one breaks. Read a test's docstring before changing what it checks.

| Test | Enforces |
|---|---|
| `tests/test_public_api.py` | `__all__` sorted, unique and importable; `SUBMODULES` and `SUBPACKAGES` are exactly the modules and packages; every module declares a sorted `__all__`; the `py.typed` marker ships; `__version__` is dotted |
| `tests/test_capabilities.py` | `docs/api/capabilities.md` is current; no name is bound to two different objects |
| `--doctest-modules` on `src/argminax` (`addopts`) | Every docstring `Examples:` block runs and prints what it says |
| `tests/test_exceptions.py` | The hierarchy: every error is an `ArgminaxError` and its stdlib base |
| `tests/conftest.py` | Every test runs with `jax_enable_x64` on |
| `tests/test_harness.py` | The reference harness in `tests/_harness.py`: the linear-Gaussian closed forms agree with each other (Ŝ with the inverse Hessian of J, the evidence with the Laplace identity) to 1e-12, and each helper passes on its exact case and fails on a perturbed one |
| The `bare-install` job in `environments.yml` | A plain `pip install .` imports argminax without the test group, and `argminax.blr` without optax: a transform then raises `MissingExtraError` naming `argminax[optax]` |
| `uv lock --check` in `lint.yml`, and the checks in `release-please.yml` | `uv.lock` matches `pyproject.toml` on every PR; on the release PR, which GitHub runs no workflows for, the lockfile and the tests are checked from the release job and posted as the "release PR checks" check run |
| `tests/test_build_docs.py` | The two-tool docs pipeline: inventory parsing, anchor repair, link checking, the inventory port and the absolute nav URL in `docs/myst.yml`, the files copied to the site root (`ROOT_FILES`) |
| `[tool.coverage.report] fail_under = 90` | Coverage of `src/argminax` in the unit tier's run in CI |
| `strict_markers = true` | Only the registered markers (`docs`, `slow`, `integration`, `validation`) exist |
| ruff (`select = E, F, I, UP, B, SIM, RUF`), ty | Lint (the whole repo, notebook code cells included), format, types on `src/argminax` and `scripts` |

### Test tiers

The tiers, their names and the workflows are the same in every repository of the stack; the rules are in geostack's [testing strategy](https://github.com/jejjohnson/geostack/blob/main/docs/design/testing_strategy.md).

- **Unmarked (unit):** offline, deterministic, at most 5 s. The job summary lists every test over that, and CI fails one that takes over 10 s in a file the pull request changes. The margin is for slow runners and for compilation, which the first test to need a function pays for.
- **`@pytest.mark.docs`:** reads a README, a docs page, a notebook or a skill card. A docs-only pull request runs only these, so CI fails an unmarked test that opens such a file.
- **`@pytest.mark.slow`:** correct but over 5 s (a large sweep, a long fit). Make it smaller first. For a parametrised test, mark only the expensive cases (`pytest.param(..., marks=pytest.mark.slow)`).
- **`@pytest.mark.integration`:** an end-to-end workflow, an optional dependency, or several stack libraries together.
- **`@pytest.mark.validation`:** compares with a reference outside the repository: published numbers, data, another implementation.

| Event | Tiers |
|---|---|
| Pull request | unit and docs, by what changed |
| Pull request with the `ci:full` label | slow and integration too |
| Push to main, or `gh workflow run ci.yml --ref <branch>` | unit, docs, slow, integration |
| Weekly (`full-tests.yml`) | all, on the lowest and the newest Python |

Coverage of the unit tier is gated by `fail_under` in `pyproject.toml`. A failure on main files an issue labelled `ci-failure`, and the next run that passes the same tests closes it. `uv run --script .github/scripts/ci.py plan origin/main` shows what a branch would run. What differs from other repositories goes in `[tool.geostack.ci]` in `pyproject.toml`; `ci.yml` and the `ci*.py` scripts are synced from pypackage_template and are never edited here. The bare install is checked by `environments.yml`.

### Tests that assert on random draws

argminax draws random numbers only from a `key` argument (perturbation sampling, Hutchinson probes), never from a host RNG.

- **Incidental randomness** (any draw would do): a fixed key (`jax.random.key(0)`), so a failure reproduces.
- **Sampling behaviour under test** (a Monte Carlo estimate, a statistical property): bound the statistic by its own sampling distribution (a number of standard errors, a test's p-value floor), not by a tolerance tuned on one draw, and say in a comment where the bound comes from. `assert_within_stderr` and `assert_sample_covariance` in `tests/_harness.py` do this for Hutchinson-type estimates and sample covariances.
