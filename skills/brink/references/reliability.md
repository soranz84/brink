# Reliability and probabilistic sampling

Keys: `brink schema reliability`.

Reliability (format 0.2): the model's values are the means; list the random
parameters with their coefficients of variation. brink runs FORM on the limit
state F - 1 = 0 of one method on the critical surface found at the means:
a circle or (format 0.6) a non-circular surface (a given polyline, block
search, path search, particle swarm). With a non-circular search the check
at the design point runs the whole search again (same settings and seed), up
to four times: expect several times the run time of the search alone.

```yaml
reliability:
  method: spencer            # must be among analysis.methods
  target_beta: 3.8
  variables:
    - {parameter: cohesion, material: soil, distribution: lognormal, cov: 0.3}
    - {parameter: tan_friction_angle, material: soil, distribution: lognormal, cov: 0.15}
    - {parameter: unit_weight, material: soil, distribution: normal, cov: 0.03}
    - {parameter: ru, distribution: normal, cov: 0.3}
  monte_carlo_samples: 0     # e.g. 2000 for a Monte Carlo check near beta = 0-2
  importance_samples: 0      # e.g. 1000: check of FORM around the design point (beta 3-5)
```

Report `reliability.beta`, `probability_of_failure`, `design_point`, `alpha`,
the `governing_surface` and the reliability `status`. brink searches the
critical surface again at the design point; when another surface fails there it
repeats FORM on that surface (`rounds`, `surface_updates`) and the lowest beta
governs. If `search_check_consistent` is false, beta is only an upper bound and
must not be reported as the reliability of the design. `meets_target` is true
only when beta reaches the target and the check is consistent; never claim a
target is met otherwise. For a design decision at beta around 3-5, add
`importance_samples` (e.g. 1000) and report its beta and 95% interval next to
FORM's; both are computed on the governing surface.

### Probabilistic sampling (format 0.6)

Format 0.6 adds variables as other programs define them, correlations and
sampling with a search of the critical surface for each sample (an "overall
slope" probabilistic analysis):

```yaml
reliability:
  method: bishop
  form: false                # sampling only (default true: FORM as above)
  seed: 1
  variables:
    - {parameter: cohesion, material: soil, distribution: lognormal,
       standard_deviation: 3, minimum: 1, maximum: 19}     # truncated
    - {parameter: friction_angle, material: soil, distribution: normal,
       standard_deviation: 3}                               # phi' in degrees
    - {parameter: unit_weight, material: soil, distribution: uniform,
       minimum: 18, maximum: 20}
  correlations:
    - {variables: [soil.cohesion, soil.friction_angle], coefficient: -0.5}
  sampling: {samples: 1000, scheme: latin_hypercube, surface: search}
```

- `friction_angle` samples phi' itself; `tan_friction_angle` samples tan phi'.
  A material takes one of the two.
- Normal and lognormal take `cov` or `standard_deviation`. With `minimum` and
  `maximum` they are truncated: the distribution is conditioned on the interval;
  the mean and standard deviation are those of the untruncated distribution.
  Slide2's "relative minimum/maximum" r gives minimum = mean − r and
  maximum = mean + r. `uniform` needs `minimum` and `maximum`. The model's
  nominal value must lie inside the bounds.
- Correlations act on the underlying standard normal variables (Nataf without
  adjustment). Say so when the user compares with another program, whose
  method may differ.
- `sampling.surface: search` runs the model's whole search for every sample:
  `samples` times the run time of one analysis. Use a coarse grid with
  `refine: true` (seconds per sample). Tell the user the expected time before
  starting; use brink_job_result to wait.
- Report `reliability.sampling`: `probability_of_failure` with
  `pf_95_interval`, `mean_factor_of_safety`, `sd_factor_of_safety`, `samples`
  and `evaluated`. Pass on `not_evaluated` and `search_warnings`. A few hundred
  samples resolve P_f of about 0.05–0.5. They do not resolve a small P_f: say
  that and use FORM or importance sampling for those.
- Checked against two of Rocscience's Response Surface examples (1 and 5,
  Tutorial 1 slope, Bishop, 1000 samples): P_f and mean F lie within the
  sampling scatter of Slide's 100-sample results (README). The other examples
  have no published model, so other cases (non-circular surfaces, loads, water)
  are not checked against an independent reference.
