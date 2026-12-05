"""The ask/tell loop: its contract, a noisy 1-D oracle and the regret gate on Branin.

The surrogate is the small exact GP in ``_gp.py``; argminax has no GP of its own.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _gp import make_fit

from argminax.bayesopt import (
    BayesOpt,
    BayesOptState,
    Surrogate,
    expected_improvement,
    lower_confidence_bound,
)
from argminax.exceptions import ValidationError


LOWER, UPPER = jnp.array([0.0, -1.0]), jnp.array([1.0, 2.0])


def _loop(**kwargs) -> BayesOpt:
    return BayesOpt(
        fit=make_fit(LOWER, UPPER),
        acquisition=expected_improvement,
        bounds=(LOWER, UPPER),
        **kwargs,
    )


def _bowl(theta):
    return jnp.sum((theta - jnp.array([0.4, 0.5])) ** 2)


def test_the_test_gp_is_a_surrogate() -> None:
    thetas = jnp.array([[0.1, 0.0], [0.9, 1.0], [0.5, 0.5]])
    surrogate = make_fit(LOWER, UPPER)(thetas, jax.vmap(_bowl)(thetas))
    assert isinstance(surrogate, Surrogate)


def test_init_holds_no_runs() -> None:
    state = _loop().init()
    assert state.thetas.shape == (0, 2)
    assert state.costs.shape == (0,)


def test_tell_appends_a_run() -> None:
    loop = _loop()
    state = loop.tell(loop.init(), jnp.array([0.2, 0.3]), 1.5)
    state = loop.tell(state, jnp.array([0.7, 1.0]), 0.5)
    np.testing.assert_array_equal(state.thetas, [[0.2, 0.3], [0.7, 1.0]])
    np.testing.assert_array_equal(state.costs, [1.5, 0.5])


def test_tell_keeps_the_costs_precision_with_narrower_bounds() -> None:
    lower, upper = LOWER.astype(jnp.float32), UPPER.astype(jnp.float32)
    loop = BayesOpt(
        fit=make_fit(lower, upper),
        acquisition=expected_improvement,
        bounds=(lower, upper),
    )
    # 1e-8 apart: equal in float32, distinct in a float64 simulation's costs
    state = loop.tell(loop.init(), jnp.array([0.2, 0.3]), np.float64(1.00000002))
    state = loop.tell(state, jnp.array([0.7, 1.0]), np.float64(1.00000001))
    assert state.thetas.dtype == jnp.float32
    assert state.costs.dtype == jnp.float64
    assert int(jnp.argmin(state.costs)) == 1


def test_the_first_runs_are_uniform_draws_in_the_box() -> None:
    loop = _loop(n_initial=3)
    state = loop.init()
    for i in range(3):
        theta = loop.ask(state, key=jax.random.key(i))
        assert bool(jnp.all((theta >= LOWER) & (theta <= UPPER)))
        state = loop.tell(state, theta, _bowl(theta))
    # the default is D_θ + 1 = 3 draws
    assert _loop()._n_initial == 3


def test_ask_after_the_initial_runs_stays_in_the_box_and_improves() -> None:
    loop = _loop()
    thetas = jnp.array([[0.0, -1.0], [1.0, 2.0], [0.0, 2.0], [1.0, -1.0]])
    state = BayesOptState(thetas=thetas, costs=jax.vmap(_bowl)(thetas))
    theta = loop.ask(state, key=jax.random.key(0))
    assert theta.shape == (2,)
    assert bool(jnp.all((theta >= LOWER) & (theta <= UPPER)))
    # EI points inside the corners, toward the bowl's minimum
    assert float(_bowl(theta)) < float(jnp.min(state.costs))


def test_run_returns_the_best_run_and_its_history() -> None:
    result = _loop().run(_bowl, 6, key=jax.random.key(0))
    assert result.history.shape == (6, 3)
    np.testing.assert_array_equal(result.history[:, :2], result.state.thetas)
    np.testing.assert_array_equal(result.history[:, 2], result.state.costs)
    assert float(result.best_cost) == float(jnp.min(result.state.costs))
    np.testing.assert_array_equal(
        result.best_theta, result.state.thetas[jnp.argmin(result.state.costs)]
    )


def test_lower_confidence_bound_fits_the_acquisition_slot() -> None:
    loop = BayesOpt(
        fit=make_fit(LOWER, UPPER),
        acquisition=functools.partial(lower_confidence_bound, beta=4.0),
        bounds=(LOWER, UPPER),
    )
    result = loop.run(_bowl, 5, key=jax.random.key(1))
    assert result.history.shape == (5, 3)


@pytest.mark.parametrize(
    ("kwargs", "name"),
    [
        ({"bounds": (jnp.zeros(2), jnp.ones(3))}, "bounds"),
        ({"bounds": (jnp.zeros((2, 2)), jnp.ones((2, 2)))}, "bounds"),
        ({"num_restarts": 0}, "num_restarts"),
        ({"num_raw_samples": 0}, "num_raw_samples"),
        ({"max_steps": 0}, "max_steps"),
        ({"n_initial": 0}, "n_initial"),
    ],
)
def test_bad_options_raise_naming_the_argument(kwargs: dict, name: str) -> None:
    options = {
        "fit": make_fit(LOWER, UPPER),
        "acquisition": expected_improvement,
        "bounds": (LOWER, UPPER),
    } | kwargs
    with pytest.raises(ValidationError, match=name):
        BayesOpt(**options)


def test_run_needs_a_positive_budget() -> None:
    with pytest.raises(ValidationError, match="n_runs"):
        _loop().run(_bowl, 0, key=jax.random.key(0))


# --- oracles ---------------------------------------------------------------


@pytest.mark.slow
def test_a_noisy_quadratic_is_minimised_within_the_budget() -> None:
    # c(θ) = (θ − 0.3)² + 10⁻³ ε: at |θ − 0.3| = 0.05 the cost differs by 2.5
    # noise standard deviations, so the best run lands within 0.05 of 0.3.
    lower, upper = jnp.array([0.0]), jnp.array([1.0])
    loop = BayesOpt(
        fit=make_fit(lower, upper, noise=1e-2),
        acquisition=expected_improvement,
        bounds=(lower, upper),
    )
    for seed in range(5):
        noise_keys = iter(jax.random.split(jax.random.key(1000 + seed), 12))

        def cost(theta, noise_keys=noise_keys):
            noise = 1e-3 * jax.random.normal(next(noise_keys))
            return (theta[0] - 0.3) ** 2 + noise

        result = loop.run(cost, 12, key=jax.random.key(seed))
        assert abs(float(result.best_theta[0]) - 0.3) < 0.05, seed


def _branin(theta):
    x1, x2 = theta[0], theta[1]
    b, c, t = 5.1 / (4 * jnp.pi**2), 5 / jnp.pi, 1 / (8 * jnp.pi)
    return (x2 - b * x1**2 + c * x1 - 6.0) ** 2 + 10 * (1 - t) * jnp.cos(x1) + 10


BRANIN_MIN = 0.397887357729738
BRANIN_LOWER, BRANIN_UPPER = jnp.array([-5.0, 0.0]), jnp.array([10.0, 15.0])
BUDGET = 30
SEEDS = 20


@pytest.fixture(scope="module")
def branin_regrets() -> tuple[np.ndarray, np.ndarray]:
    """Regret c⋆ − c_min of BO and of random search, 30 runs each, 20 seeds."""
    loop = BayesOpt(
        fit=make_fit(BRANIN_LOWER, BRANIN_UPPER),
        acquisition=expected_improvement,
        bounds=(BRANIN_LOWER, BRANIN_UPPER),
    )
    bayes, random = [], []
    for seed in range(SEEDS):
        bo_key, random_key = jax.random.split(jax.random.key(seed))
        result = loop.run(_branin, BUDGET, key=bo_key)
        bayes.append(float(result.best_cost) - BRANIN_MIN)
        draws = jax.random.uniform(random_key, (BUDGET, 2))
        points = BRANIN_LOWER + (BRANIN_UPPER - BRANIN_LOWER) * draws
        random.append(float(jnp.min(jax.vmap(_branin)(points))) - BRANIN_MIN)
    return np.array(bayes), np.array(random)


@pytest.mark.slow
def test_branin_is_minimised_within_the_budget(branin_regrets) -> None:
    bayes, _ = branin_regrets
    # Measured: median regret 0.04 and worst 0.59 over the 20 seeds; Branin's
    # three minima are 0.398 and its range over the box is 0.4 to 308.
    assert float(np.median(bayes)) < 0.1
    assert float(np.max(bayes)) < 1.0


@pytest.mark.slow
def test_branin_regret_beats_random_search(branin_regrets) -> None:
    bayes, random = branin_regrets
    gain = random - bayes
    stderr = np.std(gain, ddof=1) / np.sqrt(SEEDS)
    # The paired mean gain must sit beyond two standard errors of the seeds
    # (measured: 0.54 ± 0.16, so 3.4 standard errors).
    assert float(np.mean(gain)) > 2 * float(stderr)
