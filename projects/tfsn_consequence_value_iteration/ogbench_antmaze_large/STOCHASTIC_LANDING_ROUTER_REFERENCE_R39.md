# R39 stochastic landing-distribution routing

R39 replaces R36's binary transition approximation with the endpoint
distribution predicted by the frozen reward-free consequence ensemble.  It
does not change the executor, preparation data, candidate commands, target
field, task budget, or pessimistic ensemble reduction.

For an action `e` from roadmap state `i`, member `m` predicts a spatial
mixture and conditional posture mixture.  Every spatial component mean is
aliased to the nearest roadmap state inside the declared computational
neighbourhood.  Conditional posture mass whose component-mean torso
orientation is inverted goes to an absorbing dead state with value zero.  If
`F(j)` is contact probability at endpoint `j`, the finite-horizon backup is

```text
U_r(j) = F(j) + (1 - F(j)) V_{r-1}(j)
V_r(i) = max_e min_m sum_j P_m(j | i,e) U_r(j).
```

This is a probability of first arrival, so the goal is absorbing and values
remain in `[0, 1]`.  A forward miss keeps the value of its actual landing; a
backward miss keeps the lower value of its actual landing.  Neither is
collapsed to "stay at the source."

Recorded actions retain the frozen recorded-transition reliability.  Their
transition is the reliability-weighted observed endpoint plus the remaining
mass from the consequence distribution.  Model bridges use the consequence
distribution directly.

Online correction has the same distributional semantics.  Similar executed
commands add point mass at the endpoint actually observed:

```text
P_t(j | i,e) =
  (P_model(j | i,e) + sum_k lambda_k 1[j = alias(s'_k)])
  / (1 + sum_k lambda_k).
```

The prior weight `1` and the continuous link-similarity kernel are inherited
unchanged.  Binary destination-arrival outcomes are retained only as reported
diagnostics; they are not the correction target.

## Computational declaration

The exact frozen five-component spatial quadrature is used for every ensemble
member.  A component mean is eligible for roadmap aliasing inside
`3 * landing_sigma`, using the already-declared global computational
`situation_density_truncation_sigmas = 3`.  Mass outside that neighbourhood is
sent to zero and is measured separately from predicted flip mass.  Preparation
must report its mean and maximum; it may not be silently renormalized.  Before
outcomes are seen, "negligible" is defined as mean dropped mass no larger than
the machine epsilon of the stored float32 transition probabilities.

The same sparse landing backup is the target-reachability primitive for
supplied-goal routing, return routing, and hub reachability.  Maze walls and
the benchmark success radius are not planner inputs.

## Evidence status and gate

R39 is post-sealed development.  It is gated on the exact frozen R37 five-task
long-route panel, with five paired episodes per task.  The predeclared gate is
success at least the direct CRL controller's frozen `0.88`, progress per 100
steps no lower than direct CRL, bounded values, and reported starting-value
calibration.  After the gate, landing-distribution calibration is reported on
the commands R39 selected; it is not used to tune the policy.
