# FetchPush learned-executor replacement

This document freezes the interpretation and ordering of the learned FetchPush
executor experiment before executor training begins.  It does not alter or
overwrite the scripted-controller R17 evidence.

## Training signal and task boundary

The executor is a TD3 policy trained with a hindsight experience replay buffer.
It receives generic goals sampled by unmodified `FetchPush-v4` resets.  Its
learning signal asks whether the block reached the generic goal assigned in
that training episode.  Hindsight goals are future achieved block positions
from those same generic training episodes; they are not imported from any
evaluation panel.

This is **not reward-free in the literal no-learning-signal sense**.  It is
reward-free only with respect to the downstream hidden task: executor training
never reads the frozen development goals, a confirmation panel, a hidden task
goal, or any task-time reward stream.  The generic training distribution is
the environment's native reset distribution over the table.  No goal set may
be selected or filtered to cover the evaluation goals.

## Frozen executor training

The implementation and every hyperparameter are recorded in
`LEARNED_EXECUTOR_PROTOCOL.json`.  Training is from scratch for exactly
3,000,000 primitive environment steps.  The final checkpoint is the only
checkpoint eligible for the chained screen; screening is not used to choose
among checkpoints.  Every attempt has a persistent step counter.  The budget
quantity `E` is the sum of all executor-training environment interactions,
including any interrupted or restarted attempt; it is 3,000,000 only for an
uninterrupted first attempt.  The executor record reports `E`, final-checkpoint
steps, gradient batches, checkpoint hash, library versions, and the
generic-goal contract.

Fetch training is scientifically independent of the AntMaze Large fine-tuning
decision and may run in parallel with it.  AntMaze artifacts are never inputs
to Fetch executor training, screening, TF-SN preparation, or evaluation.  This
parallel scheduling rule replaces the sequencing-only lock in the superseded
R20 executor protocol; it does not change any Fetch training signal, budget,
screening threshold, or downstream-task boundary.

## Frozen chained-command screen

The screen contains 256 independently reset chains and two consecutive
commands per chain.  Every command runs for exactly 100 primitive steps.  The
second command begins from the full physical state left by the first; success,
failure, or contact never causes an early reset or handoff.

Start seeds and command goals are drawn from disjoint, predeclared generic
seed ranges.  Physical starts are stored as complete simulator snapshots.
Command goals are native `FetchPush-v4` desired goals sampled without reading
any evaluation-goal artifact.  The bank is frozen and hashed before executor
training.

The gate is fixed as follows:

1. First-command native 5 cm contact rate must be at least 0.80.  This absolute
   floor prevents an executor with two equally bad commands from passing the
   relative controllability check.
2. Second-command contact rate must be no lower than first-command contact
   rate on the same bank.
3. At most 5% of chains may suffer a catastrophic outcome.

A chain is catastrophic if either condition occurs:

- **lost block:** block height ever falls at least 5 cm below the assigned
  native goal plane;
- **stuck against the gripper:** a command ends outside the native 5 cm goal
  radius, object/gripper contact is present on all final ten steps, and block
  motion over those final ten steps is at most 1 cm.  Motion is the maximum
  pairwise Euclidean block displacement within that window.

These definitions are screening rules for the executor, not planner inputs.
If the final executor fails, no TF-SN preparation or hidden-goal evaluation is
run.  Changing the gate or extending training requires a new protocol revision.

## TF-SN handoff

Only a passing gate may create the R21 executor binding.  The binding includes
the executor checkpoint and gate hashes.  The complete 36,000-command,
3,600,000-primitive-step preparation is then recollected into a new result
directory.  No R17 trajectory, consequence model, graph, mobility model,
bridge, reach statistic, hub, or task-time evidence may be reused.

The executor and every TF-SN artifact remain frozen during hidden-goal
evaluation.  Task-time gradient updates are exactly zero.

## Comparison budget and claim

For an uninterrupted first attempt, the primary FetchPush accounting is:

```text
executor training                         3,000,000 environment steps
reward-free TF-SN preparation             3,600,000 environment steps
task-time gradient updates                0
total training plus preparation           6,600,000 environment steps
```

The general accounting is `E + 3,600,000`, where `E` includes every
executor-training attempt.  The three components are always reported
separately; task-time gradient updates remain zero.

The 51,200 primitive steps in the frozen executor screen are disclosed
separately as validation interaction and are never called training or TF-SN
preparation.  MEGA receives the same actual `E + 3,600,000` primary interaction
budget in the FetchPush comparison.  FetchPush supports a cross-domain
applicability claim only; no sample-efficiency claim is permitted.
