# AGENTS.md

Standing instructions for **every** coding agent working in this repository (Claude Code, Copilot, Codex, Gemini, …). This is the single source of truth: `CLAUDE.md` and `.github/copilot-instructions.md` point here. Rules that matter only for some files are in `.claude/rules/`: see "Rules by path".

## What this repo is

argminax is the GeoStack's optimisation library with uncertainty at the minimum. It finds x̂ = argmin J(x), then says how sharp that minimum is (the posterior covariance Ŝ = (KᵀSε⁻¹K + Sₐ⁻¹)⁻¹, the averaging kernel A = I − ŜSₐ⁻¹, the degrees of freedom for signal) and how x̂ depends on what went in. It extends optimistix as gaussx extends lineax: its solvers are optimistix solvers and its adjoints are optimistix adjoints, so `optx.minimise` and `optx.least_squares` keep working. It also extends optax: `argminax.blr` holds the Bayesian learning rule as optax transforms that carry the same Gaussian during training (Wave 5, [#58](https://github.com/jejjohnson/argminax/issues/58)).

The design lives in the geostack repository, in [`docs/design/libraries/argminax.md`](https://github.com/jejjohnson/geostack/blob/main/docs/design/libraries/argminax.md) and [`argminax_details.md`](https://github.com/jejjohnson/geostack/blob/main/docs/design/libraries/argminax_details.md). The backlog is five wave epics, [#8](https://github.com/jejjohnson/argminax/issues/8) to [#12](https://github.com/jejjohnson/argminax/issues/12), under [geostack#134](https://github.com/jejjohnson/geostack/issues/134). The issues are newer than the design page where the two disagree, so read the live issue before starting work.

People build on this package, so **the package is a library of primitives**: new code composes what is here, and anything genuinely new lands where the next person will find and reuse it.

It is one package, `src/argminax/`. Logic lives in `argminax._src.<module>`, and each area has one public module (`src/argminax/<module>.py`) that only re-exports it. The top-level `argminax.__all__` holds the exceptions and `__version__`; everything else is reached through its area module (`argminax.curvature`, `argminax.solve`, …). Imports only point down this table, and each area module appears with the first feature issue that needs it:

The module map is in [`.claude/rules/code.md`](.claude/rules/code.md).

`curvature` sits below `diagnose`, which reads the operators it builds; `adjoint` and `solve` sit beside `curvature`, and none of the four imports `diagnose`. `blr` may import `curvature` and nothing else in the package, and no other module imports `blr`. `bayesopt` imports no other area, and none imports it.

### Boundaries

- **Core tier 1.** argminax imports JAX, Equinox, einx, lineax, optimistix, jaxtyping and gaussx (tier 0), and extends optimistix. It never imports pipekit, pipekit-cycle, integrix, vardax, pyrox or any GeoModels library (radtrax, plumax, somax, …): those import argminax. `to_optimistix_adjoint` reads pipekit-cycle's adjoint specs by class name for exactly this reason (#16).
- **One step is gaussx's; the loop is argminax's.** A single Newton or Gauss–Newton step's algebra (`newton_update`, `gauss_newton_precision`), structured solves and log-determinants come from gaussx; argminax iterates them to a tolerance and reads the curvature at the end.
- **The caller owns the cost.** A consumer passes J or its residuals r in, in optimistix's `fn(y, args)` form; argminax never builds a forward model, an observation operator or a covariance from data.
- **optimistix is pinned to one minor version** (`optimistix>=0.1.0,<0.2`), because `KStep.apply` reads the private layout of optimistix's solve inputs. Raising the pin means re-running the adjoint tests against the new layout.
- **Maps are gauss-flows-maps'; the push-forward is argminax's.** Reparametrisation maps x = g(u) (positive and bounded states, flows) live in `gauss_flows_maps.reparam`, which sits beside argminax in Core tier 1, so argminax never imports it. `argminax.solve.push_forward` and `sample` take any object with `forward` and `inverse` (the `Reparametrisation` protocol); gauss-flows-maps is only a test dependency, and the maps are built inside `tests/solve/test_reparam.py` (#111).
- **No GP in argminax.** `argminax.bayesopt` takes a surrogate through `fit(θ, c) → Surrogate`; pyrox-gp's `surrogate_fit` gives a Gaussian process, and the tests use a small exact GP in `tests/bayesopt/_gp.py`.
- **Optional extras are imported lazily.** `matfree` (stochastic Lanczos quadrature) is the `argminax[matfree]` extra and optax is the `argminax[optax]` extra; a function that needs one imports it when called and raises `MissingExtraError` naming the extra. `import argminax.blr` therefore works without optax, and optax types appear only under `TYPE_CHECKING`.
- **A transform is stepped, a solver converges.** The transforms of `argminax.blr` are optax `GradientTransformation`s: the caller steps them on minibatches, they never run to a tolerance and they report no `RESULTS`. They take the gradient of the cost, as every optax optimiser does, and a curvature estimate is the curvature of the cost (positive semidefinite), never the Hessian of a log-likelihood (decided in #59).

Dependencies point one way. The consumers are vardax, radtrax, plumax, pyrox-gp, pyrox-lgm, pyrox-nn and gaussx (whose `laplace_mode` moves here); their switch-over issues sit under [#12](https://github.com/jejjohnson/argminax/issues/12). Keep their imports working: a rename or removal of a public name goes through a deprecation (the old name keeps working with a `DeprecationWarning` that names the replacement for at least one release).

## Rules by path

Claude Code loads a rule file when it opens a matching file. With any other agent, read the file before you change anything on its paths.

| Before you change… | Read | It holds |
|---|---|---|
| `src/**`, `scripts/**` | [`.claude/rules/code.md`](.claude/rules/code.md) | Module map, What it is built on, Reuse before you write, The contracts, House style: Python |
| `src/**`, `scripts/**`, `docs/**`, `README.md`, `mkdocs.yml` | [`.claude/rules/maths.md`](.claude/rules/maths.md) | Maths notation |
| `tests/**` | [`.claude/rules/tests.md`](.claude/rules/tests.md) | What enforces them, Test tiers, Tests that assert on random draws |
| `docs/**`, `README.md`, `mkdocs.yml` | [`.claude/rules/docs.md`](.claude/rules/docs.md) | Prose and diagrams, Documentation |

## Reuse before you write

Before writing a helper, a solver, an operator or a diagnostic, find out whether it exists:

1. **Search the capability index.** [`docs/api/capabilities.md`](docs/api/capabilities.md) lists every public name once, at its public home, grouped by the module that defines it, with a one-line summary, and the top-level API of JAX, Equinox, lineax, optimistix and gaussx. It is generated (`uv run poe capabilities`) and checked by `tests/test_capabilities.py`, so it is current.
2. **Search the private helpers** in the table of `.claude/rules/code.md`: several invariants live in exactly one place each.
3. **If it is missing, add it to the module that owns the concept**, at the lowest layer every caller can reach, not inline in the one caller you have today; a helper two modules need goes into `argminax._src`.
4. **One object, one name.** A name means one thing across the package and its submodules (`tests/test_capabilities.py`); a deliberate exception is listed with its reason in `ALLOWED_SHARED_NAMES` in `scripts/capabilities.py`.

The table of what to use instead of the usual hand-written code is in [`.claude/rules/code.md`](.claude/rules/code.md), under the same heading.

## Recipes

The step-by-step recipes for the common jobs are the skills in `.claude/skills/<name>/SKILL.md`, plain Markdown that any agent can follow; the read-only reviewers are in `.claude/agents/`.

There is no downstream Claude Code plugin or `llms.txt` yet. Add them (a `plugins/argminax/` plugin with a `use-argminax` skill, published by `.claude-plugin/marketplace.json`) once Wave 1 gives consumers something to learn.

## Working in the repo

Always run Python tools through `uv run` (never the system Python); `git`, `ls` and other non-Python commands need no `uv run`.

```bash
uv run poe                  # list every task (they live in [tool.poe.tasks] in pyproject.toml)
uv run poe install          # uv sync --all-groups + pre-commit hooks
uv run poe test             # the unit tier: unmarked tests and doctests, no coverage (the quick loop)
uv run poe test-docs        # the docs tier: tests that read a README, a page or a notebook
uv run poe test-extended    # the slow and integration tiers (CI runs them after the merge)
uv run poe test-all         # every tier
uv run poe lint             # ruff check .   (entire repo)
uv run poe format           # ruff format . && ruff check --fix .
uv run poe typecheck        # ty check src/argminax scripts (what CI runs)
uv run poe check            # lint + format-check + typecheck + the unit tier
uv run poe capabilities     # regenerate docs/api/capabilities.md
uv run poe docs             # build both docs halves into public/ and check every link
uv run poe docs-check       # strict validation of both halves, no themed render
uv run poe docs-api         # Zensical API reference only (zensical build --strict)
uv run poe docs-serve       # build, then serve public/ at :8000
uv run poe precommit        # every pre-commit hook on every file
uv run poe build            # wheel + sdist into dist/
```

Extra arguments after a task name are passed to its command (`uv run poe test tests/test_exceptions.py -k stdlib`).

A partial run never reaches the coverage gate; `ci.py` passes `--no-cov` outside CI, and a plain `pytest` does not measure coverage:

```bash
uv run pytest tests/test_exceptions.py::test_errors_alias_the_closest_stdlib_exception -v
```

### Before every commit

While you work, run the tests of what you changed, once. Before the pull request, run the checks below once, from the repo root, and fix every failure. While you fix one, re-run only what failed; do not repeat a check that passed on the same files. For a bug that is hard to reproduce or a risky change, check as much as you need to.

1. `uv run poe test`: zero failures (doctests included).
2. `uv run --group lint ruff check .`: the **entire** repo, which includes `tests/`, `scripts/` and the code cells of `docs/notebooks/*.ipynb`. Never lint a subdirectory: `ruff check src/argminax/` misses errors CI catches.
3. `uv run --group lint ruff format --check .`
4. `uv run poe typecheck` (`ty check src/argminax scripts`, as CI runs it).
5. After changing a public API: `uv run poe capabilities`, and the `docs/api` page.
6. After changing docs, docstrings, `mkdocs.yml` or `docs/myst.yml`: `uv run poe docs` (or at least `uv run poe docs-api` when only docstrings changed).
7. After changing a dependency: `uv lock`, and commit `uv.lock`.

If a check cannot run where you are, say which one and leave it to CI.

## How to work

- State your assumptions. If a request has several readings, name them; if something is unclear, stop and ask; say so when a simpler approach exists.
- Do what was asked, with the least code that solves it, in the style of the file you are in. If you notice other work worth doing, list it at the end and leave it alone.
- A bug fix or a feature comes with the test that would have caught it.

## Git, commits and pull requests

- **Never** push to or merge into `main` unless explicitly told to ("push to main", "merge to main"). Work on a feature branch and commit locally; never run `git push` unless asked. "Merge the branch" means push the feature branch, not merge into `main`. Confirm before any action that affects a shared branch.
- Commit messages and PR titles follow [Conventional Commits](https://www.conventionalcommits.org/) with a lowercase subject (`feat(curvature): add …`); CI validates PR titles (`conventional-commits.yml`). Types: `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `build`, `ci`, `chore`, `revert`. Breaking changes use `!` and a `BREAKING CHANGE:` footer.
- **No AI attribution.** No `Co-Authored-By:` trailer for an AI on any commit and no "Generated with …" line in a PR description, unless the maintainer asks for one; keep human co-authors' trailers. The one standing request is the PR template's short "Who did the work" section, which names the model and harness when an agent did the work and is deleted otherwise.
- **PR descriptions are for a human who did not watch the work:** why first, a small before/after table, what stays the same, one or two bullets on how it was tested. Label behaviour as "Today (bug): …" and "After this PR: …". Link review comments rather than naming reviewers.
- Write one `Closes #N` line per issue.
- Releases are cut by release-please (`release-please-config.json`): it bumps the version and writes `CHANGELOG.md` from the `feat`, `fix`, `perf` and `revert` commits; don't bump versions by hand.
- **Never replace or remove an existing PR title or description.** An agent called for a small follow-up tends to write a fresh description scoped to its own work and silently discard the rest: read the existing description first and only append checklist items or update their status. Change the title only to fix a Conventional Commits violation.
- Code review follows [`CODE_REVIEW.md`](CODE_REVIEW.md); issues follow the label taxonomy and epic model in [`docs/contributing.md`](docs/contributing.md).
- After you fix a review comment, resolve its thread. Fix it in code and push the fix first; do not post a reply. Don't resolve threads you didn't address. Where GraphQL is refused (Claude's cloud sessions), use the GitHub tools the session offers for review threads.

## Plans

Plans and scratch design notes go in `.plans/` (gitignored, never committed); track work in GitHub issues. Draft a whole wave of issues from `docs/templates/wave-backlog.md` (see `docs/contributing.md`).
