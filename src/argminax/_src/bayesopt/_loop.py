"""The ask/tell loop of Bayesian optimisation, behind a `Surrogate` protocol.

The loop knows nothing about Gaussian processes: ``fit`` turns the runs so
far into anything with ``predict(X) → (mean, variance)``, and the next run is
the point of the box that maximises an acquisition of that mean and variance.
The maximisation is an optimistix minimiser from several starts.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import optimistix as optx
from jaxtyping import Array, ArrayLike, Float, PRNGKeyArray

from argminax.exceptions import ValidationError


__all__ = [
    "Acquisition",
    "BayesOpt",
    "BayesOptResult",
    "BayesOptState",
    "Surrogate",
]

# The unit box is reached through z = sigmoid(u); starts are kept this far
# from its faces, where the logit is infinite.
_FACE_MARGIN = 1e-6


@runtime_checkable
class Surrogate(Protocol):
    """A model of the cost with a predictive mean and variance.

    pyrox-gp's ``ConditionedGP`` satisfies it; so does any object with this
    method.
    """

    def predict(
        self, X: Float[Array, "M state"]
    ) -> tuple[Float[Array, " M"], Float[Array, " M"]]:
        """Return the predictive mean μ_c and variance σ_c² at M points."""
        ...


type Acquisition = Callable[
    [Float[Array, " M"], Float[Array, " M"], Float[Array, ""]], Float[Array, " M"]
]
"""A score of (μ_c, σ_c², c⋆) that the loop maximises, such as EI."""


class BayesOptState(eqx.Module):
    """The runs so far: n points θ in the box and their costs c.

    Attributes:
        thetas: The points run so far, shape (n, D_θ).
        costs: Their costs, shape (n,).
    """

    thetas: Float[Array, "n state"]
    costs: Float[Array, " n"]


class BayesOptResult(eqx.Module):
    """The outcome of `BayesOpt.run`.

    Attributes:
        best_theta: The run with the lowest cost, shape (D_θ,).
        best_cost: Its cost.
        history: Every run in order, each row (θ, c), shape (n_runs, D_θ + 1).
        state: The final state, to resume with `BayesOpt.ask`.
    """

    best_theta: Float[Array, " state"]
    best_cost: Float[Array, ""]
    history: Float[Array, "n_runs state_plus_one"]
    state: BayesOptState


def _negative_acquisition(u: Float[Array, " state"], args: Any) -> Float[Array, ""]:
    """−a(θ) at θ = θ_lo + (θ_hi − θ_lo) ⊙ sigmoid(u), the minimiser's cost."""
    surrogate, acquisition, best, lower, upper = args
    theta = lower + (upper - lower) * jax.nn.sigmoid(u)
    mean, variance = surrogate.predict(einx.id("state -> 1 state", theta))
    score = acquisition(mean, variance, best)
    return -score[0]


class BayesOpt(eqx.Module):
    """Bayesian optimisation of a costly cost c(θ) over a box.

        θₙ₊₁ = argmax_{θ ∈ [θ_lo, θ_hi]} a(μ_c(θ), σ_c²(θ), c⋆),  c⋆ = minᵢ cᵢ

    μ_c and σ_c² are the predictive mean and variance of the surrogate that
    ``fit`` returns for the runs so far, a is the acquisition and c⋆ the
    lowest cost observed. The first ``n_initial`` runs are drawn uniformly
    from the box; each later one refits the surrogate and maximises the
    acquisition.

    Algorithm:
        1. Fit the surrogate to the n runs so far.
        2. Score ``num_raw_samples`` uniform points and the best run so far.
        3. From the ``num_restarts`` best of them, minimise −a in the
           unconstrained u with θ = θ_lo + (θ_hi − θ_lo) ⊙ sigmoid(u).
        4. Return the best of the minimisers' ends and the scored points.

    `ask` and `tell` let a caller run each cost outside JAX (a batch job, an
    external model); `run` is the loop for a cost that is a Python callable.

    Attributes:
        fit: (θ (n, D_θ), c (n,)) → a `Surrogate` of the cost.
        acquisition: The score to maximise, such as `expected_improvement`;
            `lower_confidence_bound` with its ``beta`` bound by
            ``functools.partial``.
        bounds: The box (θ_lo, θ_hi), each shape (D_θ,).
        n_initial: Uniform draws before the first fit; ``None`` means D_θ + 1,
            and at least 2.
        num_restarts: Starts of the inner minimiser.
        num_raw_samples: Uniform points scored to choose the starts.
        solver: The optimistix minimiser for the inner maximisation.
        max_steps: Its step budget per start.

    References:
        Garnett, R. (2023). *Bayesian Optimization*. Cambridge University
        Press. doi:10.1017/9781108348973.

    Examples:
        >>> import einx
        >>> import equinox as eqx
        >>> import jax
        >>> import jax.numpy as jnp
        >>> from argminax.bayesopt import BayesOpt, expected_improvement
        >>> class Bowl(eqx.Module):  # a fixed surrogate, for the example only
        ...     def predict(self, X):
        ...         mean = einx.sum("m [state]", (X - 0.3) ** 2)
        ...         return mean, jnp.full_like(mean, 1e-2)
        >>> loop = BayesOpt(
        ...     fit=lambda thetas, costs: Bowl(),
        ...     acquisition=expected_improvement,
        ...     bounds=(jnp.zeros(2), jnp.ones(2)),
        ... )
        >>> state = loop.init()
        >>> theta = loop.ask(state, key=jax.random.key(0))
        >>> theta.shape
        (2,)
        >>> state = loop.tell(state, theta, 1.0)
        >>> state.thetas.shape, state.costs.shape
        ((1, 2), (1,))
    """

    fit: Callable[[Array, Array], Surrogate] = eqx.field(static=True)
    acquisition: Acquisition = eqx.field(static=True)
    bounds: tuple[Float[Array, " state"], Float[Array, " state"]]
    n_initial: int | None = eqx.field(static=True, default=None)
    num_restarts: int = eqx.field(static=True, default=8)
    num_raw_samples: int = eqx.field(static=True, default=512)
    solver: optx.AbstractMinimiser = optx.BFGS(rtol=1e-8, atol=1e-8)
    max_steps: int = eqx.field(static=True, default=100)

    def __check_init__(self) -> None:
        lower, upper = self.bounds
        if jnp.ndim(lower) != 1 or jnp.shape(lower) != jnp.shape(upper):
            msg = (
                "'bounds' must be two vectors of one shape (D_θ,), got "
                f"{jnp.shape(lower)} and {jnp.shape(upper)}"
            )
            raise ValidationError(msg)
        for name in ("num_restarts", "num_raw_samples", "max_steps"):
            value = getattr(self, name)
            if value < 1:
                msg = f"{name!r} must be a positive integer, got {value}"
                raise ValidationError(msg)
        if self.n_initial is not None and self.n_initial < 1:
            msg = f"'n_initial' must be a positive integer, got {self.n_initial}"
            raise ValidationError(msg)

    @property
    def _dim(self) -> int:
        return jnp.shape(self.bounds[0])[0]

    @property
    def _n_initial(self) -> int:
        if self.n_initial is not None:
            return self.n_initial
        return max(2, self._dim + 1)

    def init(self) -> BayesOptState:
        """Return the state with no runs.

        Returns:
            A `BayesOptState` with θ of shape (0, D_θ) and c of shape (0,).
        """
        lower = jnp.asarray(self.bounds[0])
        return BayesOptState(
            thetas=jnp.zeros((0, self._dim), lower.dtype),
            costs=jnp.zeros((0,), lower.dtype),
        )

    def _uniform(self, shape: tuple[int, ...], key: PRNGKeyArray) -> Array:
        lower, upper = (jnp.asarray(b) for b in self.bounds)
        z = jax.random.uniform(key, (*shape, self._dim), lower.dtype)
        return lower + (upper - lower) * z

    def ask(self, state: BayesOptState, *, key: PRNGKeyArray) -> Float[Array, " state"]:
        """Return the next point to run.

            θₙ₊₁ = argmax_θ a(μ_c(θ), σ_c²(θ), c⋆)

        Args:
            state: The runs so far.
            key: A PRNG key for the initial draws and the starts.

        Returns:
            θₙ₊₁ inside the box, shape (D_θ,).
        """
        lower, upper = (jnp.asarray(b) for b in self.bounds)
        n_runs = state.costs.shape[0]
        if n_runs < self._n_initial:
            return self._uniform((), key)

        # --- fit ---
        surrogate = self.fit(state.thetas, state.costs)
        best = jnp.min(state.costs)
        best_theta = state.thetas[jnp.argmin(state.costs)]

        # --- score raw points, keep the best as starts ---
        raw = self._uniform((self.num_raw_samples,), key)
        candidates = einx.id("m d, d -> (m + 1) d", raw, best_theta)
        mean, variance = surrogate.predict(candidates)
        scores = self.acquisition(mean, variance, best)
        num_starts = min(self.num_restarts, candidates.shape[0])
        _, top = jax.lax.top_k(scores, num_starts)
        starts = candidates[top]

        # --- minimise −a from each start, in u with θ = θ_lo + Δθ ⊙ sigmoid(u) ---
        z0 = jnp.clip(
            (starts - lower) / (upper - lower), _FACE_MARGIN, 1 - _FACE_MARGIN
        )
        u0 = jnp.log(z0) - jnp.log1p(-z0)
        args = (surrogate, self.acquisition, best, lower, upper)

        def minimise(u: Array) -> Array:
            solution = optx.minimise(
                _negative_acquisition,
                self.solver,
                u,
                args,
                max_steps=self.max_steps,
                throw=False,
            )
            return solution.value

        ends = jax.vmap(minimise)(u0)
        thetas = lower + (upper - lower) * jax.nn.sigmoid(ends)

        # --- keep the best end, falling back to the best start ---
        mean, variance = surrogate.predict(thetas)
        end_scores = self.acquisition(mean, variance, best)
        end_scores = jnp.where(jnp.isfinite(end_scores), end_scores, -jnp.inf)
        all_thetas = einx.id("s d, s d -> (s + s) d", thetas, starts)
        all_scores = einx.id("s, s -> (s + s)", end_scores, scores[top])
        return all_thetas[jnp.argmax(all_scores)]

    def tell(
        self,
        state: BayesOptState,
        theta: Float[ArrayLike, " state"],
        cost: Float[ArrayLike, ""],
    ) -> BayesOptState:
        """Return the state with the run (θ, c) added.

        Args:
            state: The runs so far.
            theta: The point that was run, shape (D_θ,).
            cost: Its cost.

        Returns:
            The state with n + 1 runs; the next `ask` refits on all of them.
            θ takes the bounds' dtype, and the costs are promoted to the
            cost's dtype when it is wider.
        """
        theta = jnp.asarray(theta, state.thetas.dtype)
        # the cost keeps its own precision: a float64 simulation with float32
        # bounds promotes the costs rather than losing digits to the bounds
        cost = jnp.asarray(cost)
        # jnp, not einx: the run axis is empty before the first run, and einx
        # cannot concatenate along an axis of size zero.
        return BayesOptState(
            thetas=jnp.concatenate([state.thetas, theta[jnp.newaxis]]),
            costs=jnp.concatenate([state.costs, cost[jnp.newaxis]]),
        )

    def run(
        self,
        cost_fn: Callable[[Array], ArrayLike],
        n_runs: int,
        *,
        key: PRNGKeyArray,
    ) -> BayesOptResult:
        """Run the loop for ``n_runs`` evaluations of a Python cost.

        The cost is called eagerly, once per run, so it may be anything that
        takes θ and returns a number: a JAX function, a wrapped simulation or
        a remote job.

        Args:
            cost_fn: θ (D_θ,) → c, the cost to minimise.
            n_runs: The budget of runs, the initial draws included.
            key: A PRNG key, split once per run.

        Returns:
            A `BayesOptResult` with the best run and the history.

        Raises:
            ValidationError: If ``n_runs`` is not a positive integer.
        """
        if n_runs < 1:
            msg = f"'n_runs' must be a positive integer, got {n_runs}"
            raise ValidationError(msg)
        state = self.init()
        for run_key in jax.random.split(key, n_runs):
            theta = self.ask(state, key=run_key)
            state = self.tell(state, theta, cost_fn(theta))
        best = jnp.argmin(state.costs)
        dtype = jnp.result_type(state.thetas, state.costs)
        history = einx.id(
            "n d, n -> n (d + 1)",
            state.thetas.astype(dtype),
            state.costs.astype(dtype),
        )
        return BayesOptResult(
            best_theta=state.thetas[best],
            best_cost=state.costs[best],
            history=history,
            state=state,
        )
