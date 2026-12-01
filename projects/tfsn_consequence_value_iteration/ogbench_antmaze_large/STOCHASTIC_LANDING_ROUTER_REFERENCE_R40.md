# R40 explicit-unsupported stochastic landing routing

R40 retains R39's full mixture-component landing backup and changes only the
meaning of probability mass whose predicted endpoint has no roadmap state
inside the already-declared alias neighbourhood.

R39 predeclared that this mass had to be no larger on average than float32
machine epsilon.  The completed transition artifact falsified that statement:
the combined mean was `0.00012574945867527276` and the maximum for one bridge
was `0.9484950304031372`.  R39 therefore remains a failed preflight and is not
evaluated.

## Transition semantics

For each ensemble member, an action distributes probability among three
disjoint outcome classes:

1. represented, controllable endpoint modes, aliased to roadmap nodes;
2. inverted endpoint modes, assigned to an absorbing dead state of value zero;
3. endpoints outside the roadmap alias neighbourhood, assigned to an explicit
   absorbing **unsupported** state of value zero.

The third value is deliberately conservative, not a claim that the ant ceases
to exist.  TF-SN has no learned continuation value for that endpoint.  Giving
it zero is consistent with the pessimistic ensemble minimum and avoids
inventing a continuation by projecting it to a remote roadmap node.  No mass
is renormalized.  Unsupported and inverted masses remain separately reported.

The Bellman equation remains

```text
U_r(j) = F(j) + (1 - F(j)) V_{r-1}(j)
V_r(i) = max_e min_m sum_{j in represented} P_m(j | i,e) U_r(j),
```

with the omitted terms explicitly equal to zero because their states are
absorbing zero-value outcomes.  Supplied-goal routing, return, and hub
reachability use this same first-arrival backup.

Online correction retains R39's endpoint semantics: similar observations add
point mass at the endpoint actually reached, with the model distribution
counting as one prior observation.  Binary destination arrival is diagnostic
only.

## Fixed diagnostics

The R39 arrays are reused byte-for-byte.  R40 records their hashes and audits
the twenty bridges with greatest ensemble-mean unsupported mass.  Maze wall
geometry is used only after preparation to report whether their commanded
straight line crosses a wall; it is never a planner or training input.

Every selected R40 command reports unsupported mass by ensemble member, its
mean, and its maximum.  The gate summarizes these values.  Significant mass
on selected commands is interpreted as inadequate roadmap coverage, not as a
reason to change the alias radius.

## Gate

R40 uses the exact frozen R37 five-task, five-episode long-route panel and its
reset seeds.  The fixed comparison is R38 direct XY: `22/25 = 0.88` success
and `8.909379090728017` metres of geodesic progress per 100 primitive steps.
R40 must match or exceed both, keep all values in `[0, 1]`, and report starting
value calibration.  Selected-command landing and unsupported-mass calibration
are post-selection diagnostics and do not tune the gate.

