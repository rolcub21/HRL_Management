# FetchPush paired three-preparation-seed confirmation (R38)

R38 evaluates TF-SN preparation seeds 0, 1, and 2 on one new paired
FetchPush panel.  The panel, evaluation budget, stopping rule, and aggregation
are frozen after all preparations completed but before any R38 goal coordinate
or outcome is accessed.  R38 changes no executor, preparation, model, graph,
mobility artifact, bridge artifact, planner rule, or task-time update rule.

The earlier R34 single-preparation confirmation and outcome-selected R36 miss
diagnostic are known when R38 is designed.  They remain unchanged and are not
included in the R38 aggregate.  R38 uses a new deterministic goal-seed block
and a new reset-seed block, with exact-coordinate disjointness from both the
development panel and the R34 panel checked at panel freeze.  The canonical
hash of the nine generated coordinates is then recorded in the protocol before
any evaluation episode is run.

## Paired panel and one-shot evaluation

The panel contains nine native FetchPush goals and eight 200-step episodes per
goal.  Every preparation seed receives the same goals and the same reset row
for each goal/episode cell.  The hidden goal is visible only to the evaluator
and task-contact mechanism.  It is not an input to the planner, learned
executor, consequence model, mobility model, or bridge construction.

Each preparation seed receives one evaluation attempt: 9 x 8 x 200 = 14,400
primitive steps.  A start marker is written exclusively before its first
episode.  Automatic reruns are forbidden.  All three prespecified seeds are
required; there is no early stopping, seed exclusion, or seed replacement.
Inference is frozen to CUDA for all three evaluations.
Evaluation interactions are reported separately from the primary comparison
budget, and task-time gradient updates remain zero.

## Frozen estimands and aggregation

For each preparation seed, R38 reports:

- acquisition by episodes 1, 5, and 8;
- final acquired goals out of nine;
- mean end-to-end success over the 72 goal/episode cells;
- task-mean conditional return after first acquisition, together with its
  number of contributing goals.

The preparation seed is the replication unit.  The headline estimand is the
arithmetic mean of the three seed-level final acquisition rates.  Secondary
estimands are the equal-seed means of acquisition at episodes 1 and 5, mean
end-to-end success, and task-mean conditional return.  Every mean is reported
with the three individual seed values, sample standard deviation, minimum,
and maximum.  With only three seeds, R38 declares no asymptotic confidence
interval or hypothesis test.  The raw acquired goal/seed cells out of 27 are
descriptive only and do not replace equal-seed aggregation.

Conditional return is defined per goal only when at least one episode remains
after first acquisition.  A seed-level conditional-return value is the mean
over its defined goal-level values; its denominator is reported.  The
cross-seed mean includes every seed with a defined seed-level value and reports
that denominator explicitly.

## Executor scope and budget

All three preparations use the same accepted one-million-step R31 TQC+HER
executor checkpoint.  R38 therefore measures preparation-seed robustness, not
executor-training-seed robustness.  Per preparation seed, the comparison
budget remains:

```text
1,000,000 learned-executor training steps
+ 3,600,000 downstream-hidden-task-reward-free TF-SN preparation steps
+ 0 task-time gradient updates
= 4,600,000 primary environment steps
```

The executor checkpoint is shared rather than retrained three times.  Across
the physical experiment, the three preparations contain 10.8M preparation
steps and the shared executor contains 1M training steps.  R38 makes no
FetchPush efficiency claim.

## R37 execution-validation accounting correction

R37 predeclared four bootstrap replay samples and derived an 800-step
validation count by assuming two commands per sample.  The deterministic
sampler did select four samples, but the fourth was the one-command tail of a
75-command task.  The realized bootstrap replay was therefore seven commands,
or 700 steps.  Acquisition and return alignment replay checks each added four
commands, or 400 steps.  Actual execution-validation overhead was 1,500 steps
per new preparation seed and is diagnostic-only.

All replay comparisons passed bitwise.  The serial 75-command anchor remains
part of each seed's primary 3.6M preparation.  No continuation is required and
no additional validation steps are authorized.  This correction changes only
diagnostic accounting, not preparation data, artifacts, or the primary budget.
