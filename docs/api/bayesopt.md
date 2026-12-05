# Bayesian optimisation

Bayesian optimisation for a cost that is costly, has no gradient or is noisy: a surrogate with a predictive variance is fitted to the runs so far, and the next run is where an acquisition says improvement is most likely (Garnett 2023). The loop needs only the surrogate's mean and variance, so it takes any `Surrogate`; pyrox-gp's `surrogate_fit` gives a Gaussian process. The [guide](https://jejjohnson.github.io/argminax/bayesopt/) calibrates one parameter with it.

::: argminax.bayesopt
    options:
      show_root_heading: true
      show_root_full_path: false
