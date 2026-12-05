# Bayesian optimisation

The solvers in `argminax.solve` follow a gradient. When one run of the model takes minutes, has no gradient, or returns a noisy number, we cannot afford the hundreds of evaluations a gradient-free search needs either. Bayesian optimisation spends a little computation between runs to spend fewer runs: it fits a surrogate with a predictive variance to the runs so far, and runs next where an acquisition says improvement is most likely (Garnett 2023). For a differentiable model, the gradient-based solvers usually win; this is for the other cases.

## The loop

### Notation

| Symbol | Shape | Meaning |
|---|---|---|
| $\gvect{\theta}$ | $(D_\theta,)$ | the parameters, inside the box $[\gvect{\theta}_{\mathrm{lo}}, \gvect{\theta}_{\mathrm{hi}}]$ |
| $c(\gvect{\theta})$ | scalar | the cost of one run, to be minimised |
| $\mu_c$, $\sigma_c^2$ | scalar | the surrogate's predictive mean and variance of $c$ |
| $c^\star$ | scalar | the lowest cost observed so far |
| $\Phi$, $\varphi$ | | the standard normal distribution and density functions |

Each round fits the surrogate to the $n$ runs so far and runs the point that maximises an acquisition $a(\mu_c, \sigma_c^2, c^\star)$ over the box. The first $D_\theta + 1$ runs are uniform draws, since there is nothing to fit yet.

$$\gvect{\theta}_{n+1} = \mathrm{argmax}_{\gvect{\theta}} a(\mu_c(\gvect{\theta}), \sigma_c^2(\gvect{\theta}), c^\star)$$

### The acquisitions

Expected improvement weighs how much a run may improve on $c^\star$ by how likely it is, with $\gamma = (c^\star - \mu_c) / \sigma_c$:

$$\mathrm{EI}(\gvect{\theta}) = (c^\star - \mu_c) \Phi(\gamma) + \sigma_c \varphi(\gamma)$$

Probability of improvement is $\Phi(\gamma)$, which explores less. The lower confidence bound $\mu_c - \sqrt{\beta} \sigma_c$ is minimised; [`lower_confidence_bound`](xref:api#argminax.bayesopt.lower_confidence_bound) returns it negated, so that all three are maximised. At a point already run under a noise-free surrogate, $\sigma_c = 0$, and the code returns the limits ($\max(c^\star - \mu_c, 0)$ for EI) with finite gradients.

### The inner maximisation

The acquisition is cheap but multimodal. [`BayesOpt`](xref:api#argminax.bayesopt.BayesOpt) scores 512 uniform points and the best run so far, starts an optimistix BFGS from the 8 best of them in unconstrained coordinates $\gvect{\theta} = \gvect{\theta}_{\mathrm{lo}} + (\gvect{\theta}_{\mathrm{hi}} - \gvect{\theta}_{\mathrm{lo}}) \odot \mathrm{sigmoid}(\vect{u})$, and keeps the best end. All four numbers are fields of `BayesOpt`.

## Calibrating one parameter

A run's cost is the misfit of a model with one unknown parameter. The surrogate comes from pyrox-gp, whose `surrogate_fit` learns a Gaussian process's hyperparameters on the runs so far; argminax holds no GP.

```python
import jax
import jax.numpy as jnp
import pyrox_gp
from argminax.bayesopt import BayesOpt, expected_improvement

# Shapes: D_θ = 1; 12 runs

def cost(theta):                                  # (1,) → (): one costly run
    return run_model_and_score(theta[0])          # user: your simulation's misfit

loop = BayesOpt(
    fit=pyrox_gp.surrogate_fit(kernel),           # (n, 1), (n,) → a ConditionedGP
    acquisition=expected_improvement,
    bounds=(jnp.array([0.0]), jnp.array([1e-3])),
)
result = loop.run(cost, n_runs=12, key=jax.random.key(0))
result.best_theta, result.history                 # (1,), (12, 2)
```

When a run happens outside Python (a batch job, a remote model), drive the loop by hand: `ask` gives the next point, and `tell` adds its cost when it comes back.

```python
state = loop.init()
for key in jax.random.split(jax.random.key(0), 12):
    theta = loop.ask(state, key=key)              # (1,)
    state = loop.tell(state, theta, submit_and_wait(theta))  # user: the run
```

Any object with `predict(X) → (mean, variance)` is a [`Surrogate`](xref:api#argminax.bayesopt.Surrogate), so a random forest or a neural ensemble with a variance fits the loop as well.

## What to watch

- **The surrogate's scale.** EI compares $c^\star - \mu_c$ with $\sigma_c$, so a surrogate that is overconfident stops exploring early. Standardising the costs and scaling the box to the unit cube before fitting, as pyrox-gp's `surrogate_fit` does, keeps the hyperparameters in a sensible range.
- **Noisy costs.** $c^\star$ is the lowest observed cost, which a lucky draw can pull down. Give the surrogate a noise variance so that it does not interpolate the noise.
- **Compilation.** The surrogate grows by one run each round, so the inner maximisation compiles once per run count. That cost is paid once per budget and is small against a costly run, but it dominates a toy cost.

## References

Garnett, R. (2023). *Bayesian Optimization*. Cambridge University Press. doi:10.1017/9781108348973.
