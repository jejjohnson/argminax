"""A small exact GP surrogate for the loop's tests; argminax has no GP of its own.

Points are scaled to the unit box and costs standardised; the RBF lengthscale is
the best of a short grid by log marginal likelihood, so the fit is deterministic.
"""

from __future__ import annotations

import einx
import equinox as eqx
import jax.numpy as jnp
import jax.scipy.linalg as jsl
from jaxtyping import Array, Float


_LENGTHSCALES = jnp.array([0.05, 0.1, 0.2, 0.3, 0.5, 1.0])


def _rbf(a: Array, b: Array, lengthscale: Array) -> Array:
    sq = einx.sum("m n [d]", einx.subtract("m d, n d -> m n d", a, b) ** 2)
    return jnp.exp(-0.5 * sq / lengthscale**2)


class ExactGP(eqx.Module):
    """The posterior of a zero-mean RBF GP on standardised costs."""

    z_train: Float[Array, "n d"]
    chol: Float[Array, "n n"]
    alpha: Float[Array, " n"]
    lengthscale: Float[Array, ""]
    lower: Float[Array, " d"]
    upper: Float[Array, " d"]
    shift: Float[Array, ""]
    scale: Float[Array, ""]

    def predict(self, X: Float[Array, "m d"]) -> tuple[Array, Array]:
        z = (X - self.lower) / (self.upper - self.lower)
        k_star = _rbf(z, self.z_train, self.lengthscale)
        mean = k_star @ self.alpha
        v = jsl.solve_triangular(self.chol, einx.id("m n -> n m", k_star), lower=True)
        variance = jnp.maximum(1.0 - einx.sum("[n] m", v**2), 0.0)
        return self.shift + self.scale * mean, self.scale**2 * variance


def make_fit(lower: Array, upper: Array, noise: float = 1e-6):
    """Return fit(thetas, costs) → ExactGP for the box (lower, upper)."""

    def fit(thetas: Array, costs: Array) -> ExactGP:
        z = (thetas - lower) / (upper - lower)
        shift = jnp.mean(costs)
        scale = jnp.maximum(jnp.std(costs), 1e-12)
        y = (costs - shift) / scale
        n = y.shape[0]

        def factor(lengthscale: Array) -> tuple[Array, Array, Array]:
            gram = _rbf(z, z, lengthscale) + noise * jnp.eye(n)
            chol = jnp.linalg.cholesky(gram)
            alpha = jsl.cho_solve((chol, True), y)
            # log p(y) up to a constant: −½ yᵀα − ∑ log Lᵢᵢ
            evidence = -0.5 * y @ alpha - jnp.sum(jnp.log(jnp.diag(chol)))
            return chol, alpha, jnp.where(jnp.isfinite(evidence), evidence, -jnp.inf)

        evidences = jnp.stack([factor(ell)[2] for ell in _LENGTHSCALES])
        lengthscale = _LENGTHSCALES[jnp.argmax(evidences)]
        chol, alpha, _ = factor(lengthscale)
        return ExactGP(z, chol, alpha, lengthscale, lower, upper, shift, scale)

    return fit
