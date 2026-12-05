# Solvers

Solvers optimistix lacks, each an optimistix solver called through `optx.minimise` or `optx.least_squares`.

The covariance and site forms of the Laplace loop (`laplace_mode_covariance`, `laplace_mode_sites`) differentiate their mode implicitly, through `adjoint=`. The default, `safe_implicit_adjoint(lx.GMRES(rtol=1e-8, atol=1e-8, restart=20, max_steps=50))`, solves the tangent system from products with the Jacobian of the fixed-point map, so no N × N matrix is formed, and a failed solve returns a value instead of raising. To change it, pass any `optx.ImplicitAdjoint`: a tighter GMRES for a hard problem, or `optx.ImplicitAdjoint(lx.AutoLinearSolver(well_posed=True))` for the dense LU used before.

`laplace_mode_covariance` solves every step against $\mat{A} = \mat{K}_{XX} + \gmat{\Lambda}_\text{site}^{-1}$ through the gaussx solver strategy passed as `solver=`, by `gaussx_infer.site_posterior`, and takes its log-marginal from `gaussx_infer.site_log_evidence`. With an iterative strategy and a matrix-free prior (a `lx.FunctionLinearOperator`, say), no $N \times N$ array is formed in the loop, in the gradient of the mode or in the log-marginal; pass `with_variance=False` for a large $N$, since the marginal variances cost $N$ solves, and ask `fit.site_posterior.variance(...)` later for the points that need them.

| `solver=` | Each Newton step | `log_marginal` |
|---|---|---|
| `None`, `gaussx_linalg.DenseSolver()` | one Cholesky of $\mat{A}$, $O(N^3)$; a structured prior is densified with a `gaussx_linalg.DenseFallbackWarning` | standard form, exact |
| `gaussx_linalg.CGSolver(rtol=..., atol=...)` | conjugate gradients, one product with $\mat{K}_{XX}$ per CG step | pseudo-observation form, stochastic Lanczos log-determinant |
| `gaussx_linalg.CGSolver(preconditioner=gaussx_linalg.PartialCholeskyPreconditioner(rank=k, shift=None))` | preconditioned CG, with the per-point shifts $\vect{d} = 1 / \gvect{\lambda}$ read from $\mat{A}$ | as CG |
| `gaussx_linalg.BBMMSolver(...)` | conjugate gradients | pseudo-observation form, one shared mBCG pass, probes drawn from `key=` |
| `gaussx_linalg.compose_solver(solver, logdet=gaussx_linalg.DenseLogdet())` | `solver` | standard form, exact |

An iterative step is inexact, and the loop's test $\Vert \Delta \vect{f} \Vert_\infty < \text{tol}$ cannot resolve below the solver's error, so give the solver an `rtol` at least ten times tighter than `tol`, relative to the scale of $\vect{f}$. Every solve of the loop, and the one at the mode, is checked against the strategy's own tolerances by `gaussx_linalg.linear_solve_with_info`: it never raises there, and a solve that misses them makes `converged` false, since a solve that stops early can repeat the same wrong step while $\Vert \Delta \vect{f} \Vert_\infty$ falls to zero. The variances and the log-marginal solve through the strategy itself, which raises when it runs out of steps (`throw=True`, its default); inside a sampler such as NUTS build it with `throw=False`. CG starts every step from zero: gaussx strategies take no initial guess yet, so a warm start from the previous step is a follow-up.

`site_fixed_point` is the loop over Gaussian sites that is not a Newton method: expectation propagation and posterior linearisation iterate a damped site update s ← T(s) to a fixed point, and their gradient comes from the implicit function theorem at that point (by default `safe_implicit_adjoint(lx.GMRES(rtol=1e-10, atol=1e-10, restart=20, max_steps=50))`, from products alone). The split is that the loop and its gradient are argminax's, and one update is the caller's, built from gaussx's site primitives (`gaussx_infer.cavity_distribution`, `gaussx_infer.ep_tilted_moments`, `gaussx_infer.newton_update`, `gaussx_infer.damped_natural_update`). Damping, precision floors, step caps and the first-iteration special case of cavity methods stay in the update, since they differ between strategies.

A bounded state is solved in an unconstrained control $\vect{u}$ and reported in $\vect{x} = g(\vect{u})$. `push_forward` linearises a `Laplace` posterior in $\vect{u}$ into $\mathcal{N}(g(\hat{\vect{u}}), \mat{J} \gmat{\Sigma}_u \mat{J}^\top)$ with $\mat{J} = \partial g / \partial \vect{u}$ at $\hat{\vect{u}}$, and `sample` maps draws of the posterior through $g$, which stays exact for the Gaussian in $\vect{u}$ and never leaves the constrained set, so prefer it near a bound. Both take any object with `forward` and `inverse` (the `Reparametrisation` protocol). When the map also has an elementwise `derivative`, $\mat{J}$ is its diagonal; otherwise it comes from `jax.jacfwd(reparam.forward)`. The maps themselves (exp, softplus and sigmoid with bounds, Cholesky factors, simplex weights) live in `gauss_flows_maps.reparam`, which argminax does not import: build the map there and pass it in.

```python
from argminax.solve import push_forward, sample
from gauss_flows_maps.reparam import Reparametrised

positive = Reparametrised("softplus")
posterior_x = push_forward(positive, posterior_u)
draws = sample(positive, posterior_u, 1000, key=key)
```

::: argminax.solve
    options:
      show_root_heading: true
      show_root_full_path: false
