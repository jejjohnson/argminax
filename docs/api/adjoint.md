# Adjoints

Adjoints of a minimiser stopped early, passed as `adjoint=` to `optx.minimise` or `optx.least_squares`. At a converged minimum, use optimistix's own `ImplicitAdjoint`.

`hypergradient` states a bilevel problem with these adjoints: the value and gradient of an outer loss $\mathcal{L}(\hat{\vect{z}}(\gvect{\nu}), \gvect{\nu})$ with respect to hyperparameters $\gvect{\nu}$ (a prior scale, an error variance, a penalty weight), through the inner minimum $\hat{\vect{z}}(\gvect{\nu}) = \mathrm{argmin}_{\vect{z}} \mathcal{J}(\vect{z}; \gvect{\nu})$. With the default `optx.ImplicitAdjoint` it checks first that the inner cost has a Hessian-vector product, which a cost that integrates an ODE with diffrax's default `RecursiveCheckpointAdjoint` lacks; `KStep` needs none. It returns a `BilevelSolution` that carries the inner solve's `optx.RESULTS`, and it refuses `throw=False` with an implicit adjoint, whose gradient is meaningless at a point that is not a minimum; a solve stopped early on purpose takes `KStep`.

`safe_implicit_adjoint` with `lx.GMRES(rtol=1e-8, atol=1e-8, restart=20, max_steps=50)` is the default `adjoint=` of `argminax.solve.laplace_mode_covariance` and `argminax.solve.laplace_mode_sites`; pass `safe_implicit_adjoint` with another lineax solver, or any `optx.ImplicitAdjoint`, to change it.

![Three ways to differentiate a solve: unrolling through every iteration, the implicit adjoint at the minimum, and KStep and OneStep through the last k updates](https://raw.githubusercontent.com/jejjohnson/geostack/main/docs/images/libraries/argminax_adjoints/argminax_adjoints.png)

::: argminax.adjoint
    options:
      show_root_heading: true
      show_root_full_path: false
