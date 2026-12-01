# TF-SN FetchPush transfer with the R32-bound learned executor (R33)

R33 is the first TF-SN preparation revision authorized to use the learned
FetchPush executor.  It binds the exact R31 one-million-step TQC+HER
checkpoint through the independently recorded, passing R32 fresh-bank gate.
R31 itself remains failed; R32 is the adoption event.

## Bound executor evidence

The following bytes are immutable inputs to R33:

- R32 protocol SHA-256:
  `065809267ed0b59cdb773b28cb7e466a19617d9c98f7476b4e1dd55b56bb2c88`;
- R32 passing gate SHA-256:
  `01035830d2856f6a817c4a528f3e39ace4618dbedbca954a374dfc9544af85d3`;
- R32 fresh screen SHA-256:
  `875acc2e7016e0b21ce653d7d6fe2f33a44f5c51da8091100168fb322508f704`;
- R31 executor-record SHA-256:
  `6c8b23846e0b98019b7cbcb6e1959ac24f45f1fd3cbeb6a1ed6a1b8ad5f96f77`;
- learned checkpoint SHA-256:
  `80243e11c5de63738469a3a82028bf5de036e16f276ba7c1c48213b2a04c6fd9`.

The R32 screen produced 255/256 first-command successes, 248/256
second-command successes, 7/256 lost-block chains, and no stuck chains.  Its
second-command shortfall was 7, within the predeclared maximum of 12; its
catastrophe count was 7, within the unchanged maximum of 25.  All persisted
integrity checks passed.  R32 therefore binds the checkpoint's one million
training interactions as primary executor cost `E` without rewriting R31's
failed result.

## TF-SN preparation

R33 retains the FetchPush point-1 task-space adapter and the frozen TF-SN
method constants.  The task coordinate is block `(x,y)` in the learned
executor's native goal space.  Goal-hidden physical features remain in the
consequence state.  Euclidean distance in executor-goal coordinates is used;
reach-normalized distance remains disabled.  The command duration is exactly
100 primitive steps, and the 200-step episode contract gives a two-command
horizon.

The full schedule is unchanged:

- bootstrap: 320 tasks x 75 commands = 24,000 commands;
- alignment acquisition: 80 x 75 = 6,000 commands;
- alignment return: 80 x 75 = 6,000 commands;
- total: 36,000 commands x 100 primitive steps = 3,600,000 interactions.

Preparation collects new R33 shards in a new result directory.  It reuses no
scripted-R17 trajectories, consequence models, graphs, mobility models,
runtime artifacts, or preparation results.  Each task shard is written
atomically, so an interrupted preparation can resume without rerunning
completed shards.  The completed data set and preparation summary must contain
exactly 36,000 command rows before downstream evaluation is permitted.

Native desired goals, downstream hidden evaluation goals, task rewards, and
environment rewards are not consumed by preparation.  TQC+HER executor
training was not literally reward-free—it used generic goal-reaching feedback
and hindsight relabeling—but both executor training and TF-SN preparation are
reward-free with respect to the downstream hidden task.

## Accounting and claims

The primary FetchPush comparison is:

```text
executor training                                 E = 1,000,000 steps
downstream-hidden-task-reward-free TF-SN preparation  3,600,000 steps
task-time gradient updates                                     0
total primary interaction                              4,600,000 steps
```

The failed R22 and R28 training runs are appendix development attempts, not
part of the final executor's `E`.  R30's scripted screen, R31's learned screen,
R32's learned screen, and the public-recipe diagnostic evaluation are reported
separately from primary interaction.  MEGA receives the same 4.6M primary
environment-step budget.  FetchPush supports a cross-domain applicability
claim, not a sample-efficiency claim.

R33 preparation does not access the frozen development goal panel.  Hidden-
goal evaluation is a later, separately launched command and is prohibited
until the full preparation summary exists and its executor binding matches the
hashes above.
