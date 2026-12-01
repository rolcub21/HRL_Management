# FetchPush R39: official MEGA baseline port

## Purpose

R39 is a prospective three-seed MEGA baseline for the learned-executor
FetchPush result.  It asks the same downstream question as TF-SN: can a system
find an evaluator-hidden goal and then return to the achieved location without
task-time gradient updates?  FetchPush is not presented as MEGA's hard-
exploration benchmark.  The MEGA authors note that ordinary HER already solves
Push; this comparison instead tests hidden-goal search with a competent learned
goal-conditioned controller.

The implementation is the official `spitis/mrl` source at commit
`97b3b638d338473ee5e2c12ed5b6a58a0ae9e095`.  The byte-identical local vendor
is `/home/ai_diagnosis/SG/sn/third_party/mega`; its `SHA256SUMS` covers all 45
selected upstream files.  The upstream training entry point is
`experiments/mega/train_mega.py`, and the published Fetch Pick-and-Place MEGA
commands are lines 107--111 of `experiments/mega/commands_for_experiments.txt`.

## Training recipe

Each of the three primary seeds (111, 222, and 333, the first three published
Pick-and-Place seeds) receives exactly 4,600,000 `FetchPush-v4` environment
steps.  This equals TF-SN's reported executor training plus reward-free
consequence preparation budget: 1,000,000 + 3,600,000 steps.  The official
MEGA configuration is used with DDPG, a 512-512-512 GELU/LayerNorm actor and
critic, Gaussian action noise 0.1, epsilon exploration 0.1, gamma 0.98, batch
size 2000, MEGA `minkde`, 100 achieved-goal candidates, normalized Gaussian
KDE bandwidth 0.1 with 10,000 fit samples, dynamic Q cutoff, and HER mode
`rfaab_1_5_2_1_1`.  The published Pick-and-Place setting of one optimization
call per four environment steps is retained.  Episodes contain 50 primitive
steps and the replay/archive capacity is the full 4.6M-step budget.

Training consumes only the generic `FetchPush-v4` reset-goal distribution and
the environment's sparse self-goal signal, including hindsight relabeling.  It
never sees the downstream panel coordinates or hidden-task rewards.  This is
reward-free with respect to the downstream hidden task, not reward-free with
respect to executor learning.

## Declared deviations from the published Pick-and-Place command

These deviations are fixed before any R39 MEGA training or panel outcome:

1. `FetchPush-v4` replaces the legacy custom hard Pick-and-Place task.  The
   version change gives MEGA the same MuJoCo physics and 25/3/4 observation,
   goal, and action interface used by the TF-SN FetchPush result.
2. The budget is 4.6M instead of 5M, solely to match TF-SN's primary interaction
   total.
3. Ten training environments are fixed rather than selecting the host CPU
   count at runtime.  This changes wall-clock parallelism, not the counted
   environment steps or update ratio.
4. Periodic reward evaluation and embedding visualization are omitted.  They
   do not feed training.  Rotating replay-inclusive checkpoints are added for
   interruption recovery and do not alter learning.
5. The training environment uses the modern Gymnasium API through a thin
   legacy API adapter.  Sparse reward remains exactly -1 outside the 5 cm goal
   radius and 0 inside it.  Standard goal environments remain non-terminating
   for HER, matching the upstream runner.

No hyperparameter is selected from R39 outcome data.

## Hidden-goal evaluation

The paired panel contains nine fresh `FetchPush-v4` goals, eight 200-step
episodes per goal, and identical reset rows for all three TF-SN preparations
and all three MEGA seeds.  Panel coordinates are generated and hashed only
after this design and aggregation rule are frozen, and before any R39 outcome
is evaluated.  Each 200-step episode is four consecutive native 50-step MEGA
segments.

Before reward contact, MEGA uses its official exploration mechanism: sample
100 candidates from the achieved-goal archive, score them using the current
KDE and frozen critic/Q cutoff, select the lowest score, and execute the frozen
actor with the official Gaussian and epsilon/Go-Explore action exploration.
The evaluator alone observes whether the block enters the hidden 5 cm reward
ball.  On first contact it latches the *achieved block position*, never the
evaluator's target coordinate.  The frozen deterministic actor uses that
latched achieved position for the remaining return trials.

MEGA's non-gradient task memory remains active.  After every 50-step segment,
all newly achieved block positions are appended to a task-local archive and
the Gaussian KDE is refit with the frozen 10,000-sample rule.  This archive and
KDE persist across the eight episodes for that hidden goal.  They reset to the
seed's training archive at the next hidden goal, so panel order cannot leak one
task's search history into another.  Actor, critic, target networks, state
normalizer, optimizer state, and Q cutoff are frozen; replay/HER training and
all gradient steps are forbidden.  Tensor and normalizer hashes are checked
before and after every evaluation.

The same hidden-goal MEGA policy--task-local archive/KDE updates allowed, zero
task-time gradient updates--is required for the later OGBench comparison so
the two domain columns have the same meaning.

## Estimands and reporting

The replication unit is the independent training/preparation seed.  The
headline for each method is the equal-seed arithmetic mean of final acquisition
rate (ever contacted by episode 8).  Acquisition by episodes 1 and 5,
conditional post-acquisition return, and end-to-end episode success are
secondary.  End-to-end success is not called method capacity because it counts
the deliberately unsuccessful pre-acquisition search episodes.

The paired descriptive contrast is TF-SN minus MEGA for each paired seed index
(TF-SN 0/1/2 paired with MEGA 111/222/333), followed by the equal-weight mean.
With only three seeds, no confidence interval or hypothesis test is reported.
All prescribed seeds are required; no exclusion, replacement, early stopping,
or automatic outcome rerun is permitted.
