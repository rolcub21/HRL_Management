# FetchPush RL Zoo TQC+HER executor (R28)

R28 is a new protocol after R26 stopped at its pre-training positive-control
gate.  R26's unmodified scripted R17 controller succeeded on the first and
second command positions at rates 1.0000 and 0.8789, but lost the block in
0.2070 of its 256 chains.  No R26 learned-executor training was started and
its frozen bank is never redrawn or reused as R28 evidence.

Before R28 was frozen, one development-only diagnostic tested a
success-latched version of the scripted controller on the already observed
R26 bank.  It consumed 51,200 screen interactions and obtained first-command
success 1.0000, second-command success 0.9766, and catastrophic-chain rate
0.0391.  This result justified the control definition below, but is not R28
evidence and is reported separately from the primary executor budget.

## Exact public training recipe

The learned executor uses the public RL Baselines3 Zoo v2.7.0 FetchPush
TQC+HER recipe through the actual `rl_zoo3` training entry point.  The source
is tag `v2.7.0`, commit
`ab4aadb57c6c42abcf1016318c2bebe35c4c1270`, file
`hyperparams/tqc.yml`, whose complete-file SHA-256 is
`e77a67e387c0267a41a9f4537630da6929121f96e40b5aa1fafefdad94909032`.
The extracted mapping in `RL_ZOO_TQC_FETCHPUSH_V4.yml` changes only the
environment key from `FetchPush-v1` to `FetchPush-v4`.  No hyperparameter is
added, removed, or changed.  In particular, the public mapping has no
`normalize` key, so R28 does not use `VecNormalize` or add action noise.

Training uses the native v4 50-step episode horizon.  Only the final
checkpoint after exactly 1,000,000 training interactions is eligible.  RL
Zoo diagnostic evaluations use fresh native FetchPush goals, cannot select
the checkpoint, and are reported separately.

TQC learns from FetchPush's generic sparse goal-achievement signal and HER
future-goal relabelling.  This is not literally reward-free.  It is
reward-free with respect to the downstream hidden task: neither training nor
screening accesses its evaluation goals or reward.

## Fresh chained screen and control definition

R28 uses fresh reset and goal seeds to freeze a new bank of 256 chains before
training.  Each chain has two consecutive 100-step commands and no reset
between commands.

The positive control wraps the unchanged scripted R17 pushing controller.
For each command, it starts unlatched.  At the first action request whose
current achieved block position lies within the native 5 cm radius of that
command's assigned goal, it latches and returns the all-zero action for that
and every remaining action request in the command.  The simulator continues
for all 100 primitive steps, every step is counted, and the second command
starts from the complete final simulator state of the first.  Setting the
second target clears the latch.  This prevents a controller that has already
demonstrated goal reachability from continuing to push the block off the
table solely because the screen deliberately exceeds the controller's native
termination behavior.

The control must pass before training with at least 80% success in each
command position and at most 5% catastrophic chains.  It is a labelled
sanity control, never a substitute learned result.

The final learned executor is not success-latched.  It acts deterministically
for every one of the 200 primitive steps.  Its unchanged gate requires:

1. first-command native 5 cm goal success of at least 80%;
2. second-command success no lower than first-command success; and
3. at most 5% of chains losing the block or ending stuck against the gripper.

Neither result is used to tune R28 or select a checkpoint.  Failure stops all
R29 TF-SN preparation and downstream hidden-goal evaluation.

## Budget and reporting

For a passing R28 executor, primary `E` is its 1,000,000 training
interactions.  The primary FetchPush comparison is:

```text
final RL Zoo executor training             E = 1,000,000 environment steps
downstream-hidden-task-reward-free TF-SN       3,600,000 environment steps
task-time gradient updates                                 0
```

The total is 4,600,000 primary interactions.  The R22 3,000,000-step failed
training run, R26 control screens, any interrupted R28 attempts, RL Zoo
diagnostic evaluation, the R28 control screen, and the R28 learned screen are
development or validation costs disclosed separately.  MEGA receives the
same 4,600,000 primary budget.  FetchPush supports a cross-domain
applicability claim, not a sample-efficiency claim.
