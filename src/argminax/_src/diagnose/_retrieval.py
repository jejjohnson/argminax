"""What the curvature at a minimum says: averaging kernel, information, conditioning.

Each holds for any linear-Gaussian posterior, not only for retrievals. Exact
for a small state, stochastic with a reported standard error above, and
always under ``jit`` and ``vmap``, with randomness only from keys. The
averaging kernel is written J_x̂ = ∂x̂/∂x (Rodgers' A), the posterior
covariance and precision Σ_x∣y and Λ_x∣y, and the prior covariance Σ_x, for a
state x ∈ ℝ^D_x.
"""

from __future__ import annotations

from collections.abc import Callable
from types import ModuleType

import einx
import equinox as eqx
import gaussx_linalg
import jax
import jax.numpy as jnp
import lineax as lx
from jaxtyping import Array, Float, PRNGKeyArray

from argminax._src.curvature import Laplace
from argminax.exceptions import MissingExtraError, ValidationError


__all__ = [
    "TraceEstimate",
    "averaging_kernel",
    "condition_number",
    "degrees_of_freedom",
    "information_content",
]


class TraceEstimate(eqx.Module):
    """A scalar diagnostic and its standard error.

    Attributes:
        value: The estimate.
        stderr: Its standard error: exactly 0 when the value was computed
            exactly, otherwise the sample standard deviation of the probe
            terms over √N_ℰ, for N_ℰ probes. It does not see the bias of an
            inexact solve.
    """

    value: Float[Array, ""]
    stderr: Float[Array, ""]


def _require_vector_mode(posterior: Laplace) -> None:
    if jnp.ndim(posterior.mode) != 1:
        msg = (
            "'posterior' must have a one-dimensional mode, got shape "
            f"{jnp.shape(posterior.mode)}; flatten the state first"
        )
        raise ValidationError(msg)


def _require_probes(num_probes: int) -> None:
    if (
        isinstance(num_probes, bool)
        or not isinstance(num_probes, int)
        or num_probes < 2
    ):
        msg = f"'num_probes' must be an integer of at least 2, got {num_probes!r}"
        raise ValidationError(msg)


def _mean_and_stderr(terms: Float[Array, " member"]) -> TraceEstimate:
    """The mean of N_ℰ probe terms and its standard error."""
    num_terms = terms.shape[0]
    # t̄ = (1/N_ℰ) ∑ₑ t⁽ᵉ⁾
    mean = einx.mean("member ->", terms)
    # s = √(∑ₑ (t⁽ᵉ⁾ − t̄)² / (N_ℰ − 1)), the sample standard deviation
    spread = jnp.std(terms, ddof=1)
    # s / √N_ℰ
    stderr = spread / jnp.sqrt(num_terms)
    return TraceEstimate(value=mean, stderr=stderr)


def _exact(value: Float[Array, ""]) -> TraceEstimate:
    """An exactly computed value, whose standard error is 0."""
    stderr = jnp.zeros_like(value)
    return TraceEstimate(value=value, stderr=stderr)


def averaging_kernel(
    posterior: Laplace, prior_cov: lx.AbstractLinearOperator | None = None
) -> lx.AbstractLinearOperator:
    """Return the averaging kernel J_x̂ = ∂x̂/∂x of a Laplace posterior, lazily.

        J_x̂ = I − Σ_x∣y Λ_x,   in whitened coordinates J_x̂ = I − Λ_x∣y⁻¹

    with Σ_x∣y = Λ_x∣y⁻¹ the posterior covariance and Λ_x = Σ_x⁻¹ the prior
    precision, all D_x × D_x. J_x̂ says how much a change in the true state
    moves the retrieved one: J_x̂ = I means the measurement decides
    everything, J_x̂ = 0 means the prior does (Rodgers 2000, ch. 2, where it
    is A). Without ``prior_cov`` the posterior is taken to be in whitened
    coordinates (prior 𝒩(0, I)), where J_x̂ is symmetric with eigenvalues
    σᵢ²/(1 + σᵢ²) in [0, 1), σᵢ the singular values of the whitened
    Jacobian. Each product is one solve with Λ_x∣y (and, with ``prior_cov``,
    one with Σ_x); rows of J_x̂ are never formed unless asked for.

    Args:
        posterior: The posterior 𝒩(x̂, Λ_x∣y⁻¹), with a vector mode.
        prior_cov: The prior covariance Σ_x, for a posterior in physical
            coordinates; ``None`` for whitened ones.

    Returns:
        J_x̂, a D_x × D_x lazy operator; tagged symmetric and positive
        semidefinite in whitened coordinates, untagged otherwise.

    Raises:
        ValidationError: If the mode is not one-dimensional.

    Examples:
        One unknown measured with the prior's own variance: Λ_x∣y = 2, so
        half the retrieved state comes from the measurement.

        >>> import jax.numpy as jnp
        >>> from argminax.curvature import gauss_newton
        >>> from argminax.diagnose import averaging_kernel
        >>> def residuals(x, y):
        ...     return y - x, x
        >>> posterior = gauss_newton(residuals, jnp.zeros(1), jnp.ones(1))
        >>> kernel = averaging_kernel(posterior)
        >>> bool(jnp.allclose(kernel.as_matrix(), 0.5))
        True

        In physical coordinates with Σ_x = 2: Λ_x∣y = 1 + ½, Σ_x∣y = ⅔, so
        J_x̂ = 1 − Σ_x∣y Λ_x = ⅔.

        >>> import lineax as lx
        >>> prior_cov = lx.DiagonalLinearOperator(jnp.full(1, 2.0))
        >>> def physical_residuals(x, y):
        ...     return y - x, x / jnp.sqrt(2.0)
        >>> physical = gauss_newton(physical_residuals, jnp.zeros(1), jnp.ones(1))
        >>> kernel = averaging_kernel(physical, prior_cov)
        >>> bool(jnp.allclose(kernel.as_matrix(), 2.0 / 3.0))
        True
    """
    _require_vector_mode(posterior)
    covariance = posterior.covariance()
    structure = posterior.precision.in_structure()
    if prior_cov is None:

        def whitened(vector: Float[Array, " state"]) -> Float[Array, " state"]:
            # Λ_x∣y⁻¹ v
            covariance_vector = covariance.mv(vector)
            # J_x̂ v = v − Λ_x∣y⁻¹ v
            return vector - covariance_vector

        return lx.FunctionLinearOperator(
            whitened,
            structure,
            (lx.symmetric_tag, lx.positive_semidefinite_tag),
        )

    def physical(vector: Float[Array, " state"]) -> Float[Array, " state"]:
        # Λ_x v = Σ_x⁻¹ v
        prior_precision_vector = gaussx_linalg.solve(prior_cov, vector)
        # Σ_x∣y Λ_x v
        covariance_vector = covariance.mv(prior_precision_vector)
        # J_x̂ v = v − Σ_x∣y Λ_x v
        return vector - covariance_vector

    return lx.FunctionLinearOperator(physical, structure)


def degrees_of_freedom(
    kernel: lx.AbstractLinearOperator,
    *,
    num_probes: int = 32,
    key: PRNGKeyArray | None = None,
) -> TraceEstimate:
    """Return the degrees of freedom for signal, the trace of the averaging kernel.

        dₛ = tr J_x̂ = ∑ᵢ σᵢ²/(1 + σᵢ²),   dₛ ≈ (1/N_ℰ) ∑ₑ v⁽ᵉ⁾ᵀ J_x̂ v⁽ᵉ⁾

    σᵢ are the singular values of the whitened Jacobian and v⁽ᵉ⁾ ∈ {−1, +1}^D_x
    the e-th of N_ℰ Rademacher probes. Without a key the trace is exact
    (`gaussx_linalg.trace`, which forms the diagonal of J_x̂ by D_x products); with
    one it is Hutchinson's estimate over the N_ℰ probes from the key, each
    one product with J_x̂ (so one solve), with the standard error of the N_ℰ
    terms. Because dₛ = D_x − tr(Λ_x∣y⁻¹) in whitened coordinates and
    v⁽ᵉ⁾ᵀ v⁽ᵉ⁾ = D_x for a Rademacher probe, this is the same estimator as
    probing tr(Λ_x∣y⁻¹).

    Algorithm:
        1. Without a key, return the exact trace of J_x̂.
        2. With one, draw N_ℰ Rademacher probes v⁽ᵉ⁾ from the key.
        3. Average v⁽ᵉ⁾ᵀ J_x̂ v⁽ᵉ⁾ over the probes, with the standard error
           of the N_ℰ terms.

    Args:
        kernel: The averaging kernel J_x̂, from `averaging_kernel`.
        num_probes: Number of probes N_ℰ, used only with a key.
        key: Random key for the probes; ``None`` for the exact trace.

    Returns:
        dₛ and its standard error (0 when exact).

    Raises:
        ValidationError: If ``num_probes`` is below 2.

    Examples:
        >>> import jax
        >>> import jax.numpy as jnp
        >>> from argminax.curvature import gauss_newton
        >>> from argminax.diagnose import averaging_kernel, degrees_of_freedom
        >>> def residuals(x, y):
        ...     return y - x, x
        >>> posterior = gauss_newton(residuals, jnp.zeros(3), jnp.ones(3))
        >>> exact = degrees_of_freedom(averaging_kernel(posterior))
        >>> bool(jnp.allclose(exact.value, 1.5)), bool(exact.stderr == 0.0)
        (True, True)

        A diagonal J_x̂ is probed exactly by Rademacher probes.

        >>> probed = degrees_of_freedom(
        ...     averaging_kernel(posterior), key=jax.random.key(0)
        ... )
        >>> bool(jnp.allclose(probed.value, 1.5))
        True

        One probe has no spread to estimate, so it is rejected:

        >>> degrees_of_freedom(  # doctest: +IGNORE_EXCEPTION_DETAIL
        ...     averaging_kernel(posterior), num_probes=1, key=jax.random.key(0)
        ... )
        Traceback (most recent call last):
        ...
        ValidationError: 'num_probes' must be an integer of at least 2, got 1

    References:
        Hutchinson, M. F. (1990). A stochastic estimator of the trace of the
        influence matrix for Laplacian smoothing splines. Communications in
        Statistics, Simulation and Computation 19(2), 433–450.
        doi:10.1080/03610919008812866.
    """
    if key is None:
        return _exact(gaussx_linalg.trace(kernel))
    _require_probes(num_probes)
    structure = kernel.in_structure()
    probe_shape = (num_probes, *structure.shape)
    # v⁽ᵉ⁾ ∈ {−1, +1}^D_x
    probes = jax.random.rademacher(key, probe_shape, structure.dtype)

    def probe_term(probe: Float[Array, " state"]) -> Float[Array, ""]:
        # J_x̂ v
        kernel_probe = kernel.mv(probe)
        # vᵀ J_x̂ v
        return jnp.vdot(probe, kernel_probe)

    terms = jax.vmap(probe_term)(probes)
    # dₛ ≈ (1/N_ℰ) ∑ₑ v⁽ᵉ⁾ᵀ J_x̂ v⁽ᵉ⁾
    return _mean_and_stderr(terms)


def _require_matfree(purpose: str) -> tuple[ModuleType, ModuleType]:
    """matfree's ``decomp`` and ``funm``, or an error naming what needs them."""
    try:
        from matfree import decomp, funm
    except ImportError as error:  # pragma: no cover - matfree comes with gaussx
        msg = f"{purpose} needs the 'matfree' extra: pip install 'argminax[matfree]'"
        raise MissingExtraError(msg) from error
    return decomp, funm


def _slq_logdet(
    operator: lx.AbstractLinearOperator,
    *,
    num_probes: int,
    num_matvecs: int,
    key: PRNGKeyArray,
) -> TraceEstimate:
    """log det M of a symmetric positive definite M, by stochastic Lanczos quadrature.

    Returns the estimate with its standard error over the N_ℰ probes.
    """
    decomp, funm = _require_matfree("a stochastic log-determinant")
    structure = operator.in_structure()
    size = structure.shape[0]
    # Lanczos cannot take more steps than the operator has dimensions
    num_steps = min(num_matvecs, size)
    tridiagonalise = decomp.tridiag_sym(num_steps)
    integrand = funm.monte_carlo_funm_sym_logdet(tridiagonalise)
    # v⁽ᵉ⁾ ∈ {−1, +1}^D_x
    probes = jax.random.rademacher(key, (num_probes, size), structure.dtype)
    matvec: Callable[[Array], Array] = operator.mv

    def probe_term(probe: Float[Array, " state"]) -> Float[Array, ""]:
        # vᵀ log(M) v, by num_matvecs Lanczos steps
        return integrand(matvec, probe)

    terms = jax.vmap(probe_term)(probes)
    # log det M ≈ (1/N_ℰ) ∑ₑ v⁽ᵉ⁾ᵀ log(M) v⁽ᵉ⁾
    return _mean_and_stderr(terms)


def _logdet_estimate(
    posterior: Laplace,
    *,
    num_probes: int,
    num_matvecs: int,
    key: PRNGKeyArray | None,
) -> TraceEstimate:
    """log det Λ_x∣y, exact (`gaussx_linalg.logdet`) without a key, by SLQ with one."""
    if key is None:
        return _exact(gaussx_linalg.logdet(posterior.precision))
    _require_probes(num_probes)
    return _slq_logdet(
        posterior.precision, num_probes=num_probes, num_matvecs=num_matvecs, key=key
    )


def information_content(
    posterior: Laplace,
    prior_cov: lx.AbstractLinearOperator | None = None,
    *,
    num_probes: int = 32,
    num_matvecs: int = 30,
    key: PRNGKeyArray | None = None,
) -> TraceEstimate:
    """Return the information content of the measurement, in nats.

        𝕀[x; y] = ½ log det(Σ_x Λ_x∣y) = ½ (log det Λ_x∣y + log det Σ_x)
                = ½ ∑ᵢ log(1 + σᵢ²)

    𝕀[x; y] is the entropy the measurement removed from the prior, the
    mutual information between state and measurement (Rodgers 2000, ch. 2,
    where it is H); in whitened coordinates (``prior_cov=None``)
    log det Σ_x = 0. Without a key log det Λ_x∣y is exact (`gaussx_linalg.logdet`);
    with one it is stochastic Lanczos quadrature over N_ℰ Rademacher probes
    of ``num_matvecs`` Lanczos steps each, from the ``matfree`` extra, with
    the standard error of the N_ℰ terms. log det Σ_x is always exact.

    Algorithm:
        1. log det Λ_x∣y: exact without a key; with one, stochastic Lanczos
           quadrature over N_ℰ Rademacher probes, with its standard error.
        2. log det Σ_x: exact, or 0 in whitened coordinates.
        3. 𝕀[x; y] = ½ (log det Λ_x∣y + log det Σ_x), with half the standard
           error of log det Λ_x∣y.

    Args:
        posterior: The posterior 𝒩(x̂, Λ_x∣y⁻¹), with a vector mode.
        prior_cov: The prior covariance Σ_x, for a posterior in physical
            coordinates; ``None`` for whitened ones.
        num_probes: Number of probes N_ℰ, used only with a key.
        num_matvecs: Lanczos steps per probe, capped at D_x.
        key: Random key for the probes; ``None`` for the exact value.

    Returns:
        𝕀[x; y] and its standard error (0 when exact).

    Raises:
        ValidationError: If the mode is not one-dimensional or
            ``num_probes`` is below 2.
        MissingExtraError: With a key, if ``matfree`` is not installed.

    Examples:
        One unknown measured with the prior's own variance: Λ_x∣y = 2, so
        𝕀[x; y] = ½ log 2.

        >>> import jax.numpy as jnp
        >>> from argminax.curvature import gauss_newton
        >>> from argminax.diagnose import information_content
        >>> def residuals(x, y):
        ...     return y - x, x
        >>> posterior = gauss_newton(residuals, jnp.zeros(1), jnp.ones(1))
        >>> content = information_content(posterior)
        >>> bool(jnp.allclose(content.value, 0.5 * jnp.log(2.0)))
        True

        In physical coordinates with Σ_x = 2: Λ_x∣y = 1 + ½, so
        𝕀[x; y] = ½ log(Σ_x Λ_x∣y) = ½ log 3.

        >>> import lineax as lx
        >>> prior_cov = lx.DiagonalLinearOperator(jnp.full(1, 2.0))
        >>> def physical_residuals(x, y):
        ...     return y - x, x / jnp.sqrt(2.0)
        >>> physical = gauss_newton(physical_residuals, jnp.zeros(1), jnp.ones(1))
        >>> content = information_content(physical, prior_cov)
        >>> bool(jnp.allclose(content.value, 0.5 * jnp.log(3.0)))
        True

    References:
        Ubaru, S., Chen, J. & Saad, Y. (2017). Fast estimation of tr(f(A))
        via stochastic Lanczos quadrature. SIAM J. Matrix Anal. Appl. 38(4),
        1075–1099. doi:10.1137/16M1104974.
    """
    _require_vector_mode(posterior)
    log_det = _logdet_estimate(
        posterior, num_probes=num_probes, num_matvecs=num_matvecs, key=key
    )
    # log det Σ_x, which is 0 in whitened coordinates
    prior_log_det = 0.0 if prior_cov is None else gaussx_linalg.logdet(prior_cov)
    # log det Λ_x∣y + log det Σ_x
    total_log_det = log_det.value + prior_log_det
    # 𝕀[x; y] = ½ (log det Λ_x∣y + log det Σ_x)
    value = 0.5 * total_log_det
    # log det Σ_x is exact, so only log det Λ_x∣y carries an error
    stderr = 0.5 * log_det.stderr
    return TraceEstimate(value=value, stderr=stderr)


def _lanczos_eigenvalues(
    operator: lx.AbstractLinearOperator, *, num_steps: int, key: PRNGKeyArray
) -> Float[Array, " step"]:
    """Ritz values of a symmetric H from Lanczos with full reorthogonalisation.

        Qᵀ H Q = T,   T tridiagonal with diagonal α and off-diagonal β

    The start vector is Gaussian. When H has only m distinct eigenvalues, the
    Krylov space is exhausted after m steps: β_m is then rounding error, and
    the steps after it are noise or 0/0. They are cut off, and their places in
    T hold α₁, a Rayleigh quotient of H, which moves neither end of the
    spectrum.
    """
    decomp, _ = _require_matfree("a matrix-free condition number")
    structure = operator.in_structure()
    size = structure.shape[0]
    # Lanczos cannot take more steps than the operator has dimensions
    tridiagonalise = decomp.tridiag_sym(min(num_steps, size), materialize=False)
    start = jax.random.normal(key, (size,), structure.dtype)
    matvec: Callable[[Array], Array] = operator.mv
    diagonal, off_diagonal = tridiagonalise(matvec, start).J_small
    # the size of H so far: max over the steps up to j of |α| and β
    entry_size = jnp.maximum(jnp.abs(diagonal[:-1]), jnp.abs(off_diagonal))
    operator_size = jax.lax.cummax(entry_size)
    # rounding of a vector of D_x entries, with a margin of 10
    tolerance = 10.0 * jnp.sqrt(size) * jnp.finfo(structure.dtype).eps
    # β_j > tol · ‖H‖, false for the NaN of a 0/0 step
    continues = off_diagonal > tolerance * operator_size
    coupled = jnp.cumprod(continues).astype(bool)
    kept = jnp.concatenate([jnp.ones(1, dtype=bool), coupled])
    diagonal = jnp.where(kept, diagonal, diagonal[0])
    off_diagonal = jnp.where(coupled, off_diagonal, 0.0)
    # T
    tridiagonal = (
        jnp.diag(diagonal) + jnp.diag(off_diagonal, 1) + jnp.diag(off_diagonal, -1)
    )
    return jnp.linalg.eigvalsh(tridiagonal)


def condition_number(
    hessian: lx.AbstractLinearOperator,
    *,
    num_steps: int | None = None,
    key: PRNGKeyArray | None = None,
) -> Float[Array, ""]:
    """Return the condition number of a symmetric positive definite operator.

        κ(H) = λ_max / λ_min

    λ_max and λ_min are the largest and smallest eigenvalues of H, the
    curvature at a minimum. Conjugate gradients reduce the error by about
    (√κ − 1)/(√κ + 1) per step, so κ says whether a problem needs whitening or
    a preconditioner before a solver is chosen. For a whitened Gauss–Newton
    precision I + J̃ᵀJ̃ the eigenvalues are 1 + σᵢ², σᵢ the singular values of
    the whitened Jacobian J̃, so λ_min ≥ 1 and κ ≤ 1 + σ_max².

    Without ``num_steps`` the eigenvalues are exact (`gaussx_linalg.eigvals`,
    which forms H unless its structure gives them), for a small state. With
    ``num_steps`` and a key they come from that many Lanczos steps, one
    product with H each, from the ``matfree`` extra. Lanczos finds λ_max from
    below and λ_min from above, so the estimate is a lower bound on κ, up to
    rounding, and grows with ``num_steps``. It is exact once ``num_steps``
    reaches the number of distinct eigenvalues, which for I + J̃ᵀJ̃ is at most
    one more than the number of observations.

    The gradient is defined while λ_max and λ_min are simple eigenvalues. For
    a multiple of the identity, where κ has its minimum 1 with a kink, the
    gradient of the Lanczos estimate can be NaN.

    Args:
        hessian: H, a D_x × D_x operator tagged symmetric or positive
            semidefinite, such as the ``precision`` of a
            `argminax.curvature.Laplace`.
        num_steps: Lanczos steps, capped at D_x; ``None`` for the exact value.
        key: Random key for the Lanczos start vector, given with ``num_steps``.

    Returns:
        κ(H), or ``inf`` when an eigenvalue (or its Lanczos estimate) is not
        positive, so H is not positive definite.

    Raises:
        ValidationError: If ``hessian`` is not tagged symmetric or does not
            act on vectors, if ``num_steps`` is below 2, or if only one of
            ``num_steps`` and ``key`` is given.
        MissingExtraError: With ``num_steps``, if ``matfree`` is not installed.

    Examples:
        Two unknowns with the prior's variance, one measured with a tenth of
        its standard deviation: Λ_x∣y = diag(1 + 100, 1).

        >>> import jax
        >>> import jax.numpy as jnp
        >>> from argminax.curvature import gauss_newton
        >>> from argminax.diagnose import condition_number
        >>> def residuals(x, y):
        ...     return (y - x[:1]) / 0.1, x
        >>> posterior = gauss_newton(residuals, jnp.zeros(2), jnp.ones(1))
        >>> bool(jnp.allclose(condition_number(posterior.precision), 101.0))
        True

        By products only, exact here because H has two distinct eigenvalues:

        >>> estimate = condition_number(
        ...     posterior.precision, num_steps=2, key=jax.random.key(0)
        ... )
        >>> bool(jnp.allclose(estimate, 101.0))
        True

        An operator that is not positive definite:

        >>> import lineax as lx
        >>> indefinite = lx.DiagonalLinearOperator(jnp.array([1.0, -1.0]))
        >>> bool(jnp.isinf(condition_number(indefinite)))
        True

    References:
        Golub, G. H. & Van Loan, C. F. (2013). Matrix Computations, 4th ed.,
        chapter 10. Johns Hopkins University Press.
    """
    structure = hessian.in_structure()
    if not isinstance(structure, jax.ShapeDtypeStruct) or len(structure.shape) != 1:
        msg = f"'hessian' must act on vectors, got input structure {structure}"
        raise ValidationError(msg)
    if not (lx.is_symmetric(hessian) or lx.is_positive_semidefinite(hessian)):
        msg = (
            "'hessian' must be tagged symmetric or positive semidefinite, for "
            "example with lineax.TaggedLinearOperator(hessian, lineax.symmetric_tag)"
        )
        raise ValidationError(msg)
    if num_steps is None:
        if key is not None:
            msg = "'key' is only used with 'num_steps', which was not given"
            raise ValidationError(msg)
        eigenvalues = gaussx_linalg.eigvals(hessian)
    else:
        if (
            isinstance(num_steps, bool)
            or not isinstance(num_steps, int)
            or num_steps < 2
        ):
            msg = f"'num_steps' must be an integer of at least 2, got {num_steps!r}"
            raise ValidationError(msg)
        if key is None:
            msg = "'num_steps' needs a 'key' for the Lanczos start vector"
            raise ValidationError(msg)
        eigenvalues = _lanczos_eigenvalues(hessian, num_steps=num_steps, key=key)
    smallest = jnp.min(eigenvalues)
    largest = jnp.max(eigenvalues)
    # written so that a NaN eigenvalue gives NaN, not inf
    singular = smallest <= 0.0
    safe_smallest = jnp.where(singular, 1.0, smallest)
    # κ = λ_max / λ_min
    return jnp.where(singular, jnp.inf, largest / safe_smallest)
