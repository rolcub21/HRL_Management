# FetchPush TF-SN preparation seeds 1 and 2 (R37)

R37 extends the completed R33 FetchPush preparation to two independent
preparation seeds.  It does not change the executor, task space, command
duration, preparation allocation, consequence model, planner, or accounting.
The exact R31 TQC+HER checkpoint adopted by the passing R32 screen remains the
executor for every preparation seed.

This is preparation-seed replication, not executor-training-seed replication.
The executor's one-million-step training cost `E` and its checkpoint SHA-256
remain fixed.  Each preparation seed independently collects and fits the full
TF-SN state:

- bootstrap: 320 tasks x 75 commands = 24,000 commands;
- alignment acquisition: 80 x 75 = 6,000 commands;
- alignment return: 80 x 75 = 6,000 commands;
- total: 36,000 commands x 100 primitive steps = 3,600,000 interactions.

## Seed contract

R33 is preparation seed 0.  R37 authorizes only preparation seeds 1 and 2.
Every existing R33 stochastic stream is shifted by the preparation-seed index,
which preserves seed 0 byte-for-byte:

- environment resets and collection choices use the R33 task seed plus the
  preparation seed;
- the grouped train/validation split uses `17031 + preparation_seed`;
- spatial and physical consequence heads use `17041 + preparation_seed` and
  `17042 + preparation_seed`;
- mobility training uses `17051 + preparation_seed`;
- planner stochasticity uses `17061 + preparation_seed`.

Outputs are isolated below
`results/fetchpush/rl_zoo_tqc_her_R31_checkpoint_multiseed_r37/seedN/full`.
No R33 shard, fitted model, graph, mobility artifact, bridge artifact, or
evaluation result is reused.

## Exact parallel execution

The execution-only R33 parallel collector is reused through an R37 adapter.
For a fresh seed, bootstrap task 0 is first collected serially using the exact
frozen stream.  Its 75 commands are primary preparation interactions.  A
bitwise replay of four physical episodes then gates parallel collection; those
800 validation interactions are development execution checks and are reported
separately.  Remaining bootstrap episodes preserve the serial target-index
dependency order, and alignment remains parallel only across whole tasks.
Executor inference stays on CPU and is not batched.  GPU use is limited to
fitting the consequence and mobility models after collection.

## Information boundary and accounting

Preparation consumes no hidden evaluation goal, task reward, environment
reward, confirmation result, or success radius.  It performs zero task-time
gradient updates.  For each completed preparation seed, the primary comparison
budget remains:

```text
executor training                                 E = 1,000,000 steps
downstream-hidden-task-reward-free TF-SN preparation  3,600,000 steps
task-time gradient updates                                     0
total primary interaction                              4,600,000 steps
```

The two newly collected preparation data sets total 7.2M new preparation
interactions.  The executor is not retrained and must not be counted twice when
reporting the physical work performed by this R37 extension.  Screening and
parallel exact-replay validation interactions remain separate diagnostics.

R37 prepares artifacts only.  It does not authorize hidden-goal evaluation or
alter the prospective R34 result.  A later evaluation protocol must declare
its panel and aggregation before inspecting seed-1 or seed-2 outcomes.
