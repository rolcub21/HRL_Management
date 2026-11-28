# FetchPush RL Zoo TQC+HER executor (R26)

R26 replaces, but does not erase, the failed hand-assembled R22 TD3+HER
development attempt.  It uses the public RL Baselines3 Zoo v2.7.0 FetchPush
TQC+HER recipe through the actual `rl_zoo3` training entry point.  The source
is tag `v2.7.0`, commit
`ab4aadb57c6c42abcf1016318c2bebe35c4c1270`, file
`hyperparams/tqc.yml`, whose complete-file SHA-256 is
`e77a67e387c0267a41a9f4537630da6929121f96e40b5aa1fafefdad94909032`.

## Exact recipe and declared diff

The extracted source mapping is copied to
`RL_ZOO_TQC_FETCHPUSH_V4.yml`.  Its only semantic difference from the public
`FetchPush-v1` mapping is the environment key:

```text
FetchPush-v1 -> FetchPush-v4
```

No hyperparameter is added, removed, or changed.  In particular, the public
FetchPush mapping does **not** request `normalize`; R26 therefore does not use
`VecNormalize`.  Values absent from the mapping retain the defaults of the
pinned SB3-Contrib TQC v2.7.1 implementation.  R26 uses the native v4 episode
horizon of 50 steps during training.  It does not impose R22's 100-step
training horizon.

The training seed, output directory, device, and final-only eligibility rule
are experiment controls rather than recipe hyperparameters.  RL Zoo's default
25,000-step diagnostic evaluation cadence, five episodes, one evaluation
environment, dummy vector environment, and no periodic checkpoint cadence are
made explicit.  These evaluations use fresh native generic FetchPush goals,
cannot select the eligible checkpoint, and their environment interactions are
reported separately.  Only the final checkpoint after exactly 1,000,000
training interactions is eligible for the frozen screen.

## Learning signal and downstream-task boundary

TQC learns from FetchPush's generic sparse goal-achievement signal and HER
future-goal relabelling.  This is not reward-free in the literal sense.  It is
reward-free with respect to the downstream hidden task: training and RL Zoo's
diagnostic evaluations never access the downstream development goals,
confirmation goals, hidden-task reward, or any goal set designed to cover
them.  All executor goals come from unmodified native FetchPush resets or
future achieved goals from those generic episodes.

## Frozen independent screen and positive control

Before training, R26 freezes a newly seeded bank of 256 chains.  Each chain
contains two consecutive 100-step commands with no reset between commands.
The scripted R17 pushing controller runs on the same bank as a positive
control before executor training.  Its predeclared sanity conditions are at
least 80% success on each command position and at most 5% catastrophic chains.
Failure stops the run; the bank is not redrawn under R26.

The final learned executor then runs once on that bank.  It passes only if:

1. first-command native 5 cm goal success is at least 80%;
2. second-command success is no lower than first-command success; and
3. at most 5% of chains lose the block or end stuck against the gripper under
   the frozen R22 definitions.

The scripted result is a labelled control, never a substitute learned result.
Neither screen is used to tune R26 or select a checkpoint.  Failure stops all
R27 TF-SN preparation and hidden-goal evaluation.

## Budget and reporting convention

The primary executor budget `E` is the training interaction count of the final
executor actually used by TF-SN.  For an uninterrupted passing R26 run,
`E = 1,000,000`.  Interrupted R26 runs and superseded executor designs are
development attempts and are disclosed separately, consistently with the
AntMaze accounting convention; they are not added to the final executor's
primary `E`.

If R26 passes, the primary FetchPush comparison is reported as:

```text
final RL Zoo executor training             E = 1,000,000 environment steps
downstream-hidden-task-reward-free TF-SN       3,600,000 environment steps
task-time gradient updates                                 0
```

Thus the clean primary total is 4,600,000 interactions.  RL Zoo diagnostic
evaluation, the 51,200-step scripted control, and the 51,200-step learned
screen are disclosed separately.  MEGA receives the same `E + 3,600,000`
primary budget.  FetchPush supports a cross-domain-applicability claim, not a
sample-efficiency claim.
