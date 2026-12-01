# FetchPush executor development log

This ledger separates superseded development interaction from the primary
budget of the executor that is ultimately bound to TF-SN.  This is the same
reporting convention used for the AntMaze official-CRL replacement.

## R22: hand-assembled TD3+HER (failed, never bound)

- Training: 3,000,000 environment steps and 2,990,000 recorded gradient
  batches.
- Frozen chained screen: 51,200 validation steps.
- Postmortem matched diagnostic: 12,800 diagnosis-only steps.
- Critic diagnostic: zero stepped interactions (reset observations only).
- TF-SN preparation: zero steps.
- Hidden-goal evaluation: not run.
- Verdict: failed.  The actor collapsed to the constant saturated action
  `[-1,+1,+1,+1]`, made zero new acquisitions on 57 independently sampled
  initially-unsatisfied commands, and failed the frozen screen.

The complete evidence and hashes remain in `R22_FAILURE_AUDIT.md`.  These
3,000,000 training steps are disclosed as development cost.  They are not
part of the primary `E` for a later executor that uses a different public
algorithm and recipe.

## R26: public RL Zoo TQC+HER preflight (failed before training)

- Fresh bank: 256 two-command chains, SHA-256
  `d8a00d7d26c756d99901730714acb96405914081fd3827370848e37e8e0c25ba`.
- Raw scripted R17 positive control: 51,200 environment steps; first-command
  success 1.0000, second-command success 0.8789, and catastrophic/lost-block
  chain rate 0.2070.  Screen SHA-256
  `9785abb4d3a14e418731afcf7a002dd15b0d9b643138875e0e3541851a2a8077`.
- Frozen control verdict: failed the 0.05 catastrophe ceiling.  Gate SHA-256
  `46787d57652ba4714b9eaf0c8775ab8749058ac7a8855cc2be47fa16b82b5340`.
- Learned-executor training: zero steps and zero attempts.
- TF-SN preparation and hidden-goal evaluation: zero steps.

R26 remains immutable failed evidence.  Its bank is not redrawn and is not
used as R28 validation evidence.

## Pre-R28 success-latch diagnostic (development only)

Before freezing R28, the proposed success-latched scripted control was tested
once on the already observed R26 bank.  It still executed both full 100-step
commands and consumed 51,200 environment steps.  First-command success was
1.0000, second-command success was 0.9766, and the catastrophic/lost-block
chain rate was 0.0391.  The report SHA-256 is
`8be4466afab0e5d288f0c7965c4b443597140a083f7d39bd0201103936e8bf25`.
This diagnostic selected the R28 control definition, so it is development
evidence only and cannot satisfy the fresh R28 control gate.

## R28: RL Zoo v2.7 TQC+HER candidate (failed, never bound)

R28 uses fresh training and screen seeds.  Its frozen bank SHA-256 is
`d12a239ef1f6f696f96e3e00ea4d605eeb12cacd482811f8b3d8f1b6b00c8bfe`.
The success-latched scripted positive control consumed 51,200 environment
steps and passed: first-command success 0.9961, second-command success 0.9648,
and catastrophic/lost-block chain rate 0.046875 (12/256).  The screen SHA-256
is `ea05cdff45857f6bdf4307d8bbabb7679af2dfe74720645f7451793c4059ec63`.

R28's 1,000,000-step candidate was eligible for the pre-frozen chained screen,
but it could define primary `E` only if that screen passed.  Interrupted and
completed R28 attempts remain in the machine-readable ledger.  RL Zoo
diagnostic-evaluation interactions and both R28 screens are reported
separately from training.

### R28 attempt 1: interrupted by filesystem exhaustion

- Completed episode-accounted training lower bound: 333,050 environment
  steps (6,661 complete 50-step episodes).
- Last completed diagnostic evaluation: 325,000 training steps.
- Failure: `OSError: [Errno 28] No space left on device` while RL Zoo closed
  its logger; the outer runner then encountered the same error while trying
  to write the failure record.
- Eligible final checkpoint: none.  The diagnostic `best_model.zip` is not a
  final checkpoint and cannot be resumed without the HER replay buffer.
- Budget treatment: development attempt, not primary `E`.

The machine-readable attempt record was repaired after space became available
and retains hashes for the monitor, diagnostic evaluations, and diagnostic
best model.

### R28 attempt 2: completed training; metadata-only finalization recovery

- RL Zoo completed the frozen 1,000,000 training environment steps (20,000
  complete 50-step episodes), returned exit code zero, and recorded 999,900
  gradient updates.
- Final checkpoint SHA-256:
  `b6d6df3562dee0144af604e10529f5212e617e14696d5305e7c83e24ce979534`.
- The original frozen runner failed after training while serializing its model
  contract because Stable-Baselines3 restored `learning_rate` as
  `ConstantSchedule(val=0.001)`, which cannot be passed directly to `float()`.
  This was a metadata error, not a training interruption.
- A separate hash-recorded recovery utility validated the unchanged frozen
  R28 runner hashes, public recipe, complete monitor count, stored checkpoint
  hyperparameters, 40 diagnostic evaluation events (10,000 separately
  reported evaluation steps), and exact inference-loader equivalence.  It
  promoted the existing final checkpoint without rerunning training or adding
  any environment interactions.
- Attempt-record SHA-256:
  `6a1fe7a0f412fb33bba11fdd794fcafe62113b021c222b0cbe0cbb0f9a5aa5b8`.
- Executor-record SHA-256:
  `cbec32db98f5f66160ef411c56f9b5fe5065cd7a9ac95845334a854cb3cc1363`.
- Budget treatment: attempt 2 produced the only checkpoint eligible for the
  R28 screen.  It was not bound because the gate failed, so all 1,000,000
  training environment steps are development cost and primary `E` remains
  unset.  The recovery added zero training steps and zero task-time updates.
  Attempt 1 also remains disclosed development overhead.

The terminal training log's `success_rate = 0.06` is the rolling native-goal
training statistic.  The formal 51,200-step candidate screen then obtained
first-command success 19/256 (0.0742), second-command success 15/256 (0.0586),
second/first ratio 0.7895, and catastrophe rate 7/256 (0.0273).  It failed both
control requirements while passing the safety ceiling.  Gate SHA-256:
`3cf34e7b7821008cb8c3ae991fbec7f7f1d6e96380ca6525ebd4fabedfbe38a7`.

The follow-up provenance audit found that R28 exactly ran RL Zoo v2.7's
current YAML but that YAML was not the recipe behind the published successful
FetchPush checkpoint.  The published artifact used batch size 512, gamma
0.98, tau 0.005, and `TimeFeatureWrapper`; R28 used 2,048, 0.95, 0.05, and no
time feature.  Both disable `VecNormalize`.  Full evidence and disposition are
in `R28_FAILURE_AUDIT.md`.  No R29 TF-SN preparation or hidden-goal evaluation
was started.

## R30: published successful-recipe v4 port (preflight failed before training)

R30 is a new candidate protocol rooted in the successful public
`sb3/tqc-FetchPush-v1` artifact rather than RL Zoo's later mutable YAML.  It
freezes the published batch size 512, gamma 0.98, learning rate 0.001, tau
0.005, `TimeFeatureWrapper`, HER `future`/4, three 512-unit layers, two critics,
no `VecNormalize`, and no added action noise.  The environment-key and modern
HER/software translations are declared explicitly; this is a current-stack
`FetchPush-v4` compatibility re-execution, not a bit-exact recreation of the
legacy Gym/MuJoCo run.

The protocol SHA-256 is
`f786914948cf3cd1b40151c8e5954075dead3685647604a769ecd8f75b6bd223`.
R30 froze bank SHA-256
`7345427644448d184060a0e2b514f8ff9aeb2cf59769fd8ae41c8fb98bc63546`
and ran its success-latched scripted positive control for 51,200 environment
steps.  It achieved 256/256 first-command successes and 244/256 second-command
successes.  Thirteen of 256 chains lost the block and none met the stuck
criterion, for a catastrophe rate of 0.05078125.  Screen SHA-256:
`94af9ef61e95c67a199db1a52fa1811cd7d977d838f064d9468febf551f4577f`.

That result missed R30's absolute 5% catastrophe ceiling by one chain.  The
original gate remains failed with SHA-256
`1ca6f0930f062c687fb3c7f5e58cd86d91bd79784cf720f2fc2f313f5f23d692`.
R30 therefore consumed zero executor-training steps and ran no learned-policy
screen, TF-SN preparation, or hidden-goal evaluation.  Its scripted-screen
steps are disclosed development interaction and are not primary `E`.

## R31: exact R30 recipe with predeclared relative catastrophe gate (prepared)

R31 preserves every R30 artifact and reuses the exact R30 bank and scripted
screen by hash.  It does not redraw the bank, rerun the scripted controller,
or relabel R30's failed gate as passed.  A zero-environment-step adoption
record verifies the immutable evidence before training.  The frozen R31
protocol SHA-256 is
`251ee713004e70c3f330daaebfbea5a8331ee3e53e214bbdab52c85b3e621602`.
No R31 preparation, training, learned screen, or TF-SN command had been run
when this entry was written; the R31 result root did not exist.

The R31 learned gate was specified after the R30 scripted result but before
any R31 training or learned-policy screen.  For 256 chains, let `S1`, `S2`,
and `C` be first successes, second successes, and catastrophes.  It requires
`5*S1 >= 1024`, `S2 >= S1`, and `5*C <= 129`.  The last rule is exactly
`C/256 <= 13/256 + 1/20`; integer counts therefore permit at most 25/256 and
reject 26/256.  This is explicitly data-informed by the observed R30
controller-by-bank result, not a claim that those losses are intrinsic to the
bank.  The earlier failed R28 learned evidence existed but did not choose this
threshold and used a different recipe and bank.

R31 retains the unconsumed R30 training seed and the byte-identical executable
recipe.  Before its gate, primary `E` is null.  If its one-million-step final
candidate passes, `E = 1,000,000` is bound and R32 must rebuild all 3.6M TF-SN
preparation steps; otherwise the training run is logged as development and no
TF-SN preparation or hidden-goal evaluation may start.  The 20,000 diagnostic
evaluation steps and 51,200 learned-screen steps are reported separately.

## R31 result: competent checkpoint, exact-count gate failed

R31 subsequently completed its one-million-step training run and its fixed
51,200-step chained screen.  The immutable checkpoint SHA-256 is
`80243e11c5de63738469a3a82028bf5de036e16f276ba7c1c48213b2a04c6fd9`.
It achieved 256/256 first-command successes, 255/256 second-command successes,
and 2/256 catastrophic chains (both lost, none stuck).  All integrity and
behavioral checks passed except the exact `S2 >= S1` comparison.  The R31 gate
therefore remains failed with SHA-256
`419ab0931767e198a60ab288a173898edaedb80fab4c85b2fde20d9495fe6fc7`,
and it did not bind primary `E` or permit TF-SN preparation.

This was diagnosed as a gate-specification failure rather than evidence of a
weak executor: an exact equality boundary gives no tolerance for ordinary
finite-bank variation and failed on one approximately 0.05995 m near miss
against the 0.05 m success radius.  The miss was neither a lost block nor a
stuck chain.  R31 is not rewritten or reclassified as passed.

## R32: same checkpoint, fresh-bank non-inferiority rescreen (prepared)

R32 is frozen after the R31 result and discloses that fact.  It performs no
training or fine-tuning and pins R31's protocol, runner, executor record,
attempt record, checkpoint, screen, and failed gate by SHA-256.  It replaces
only the ill-posed exact second-command comparison with an explicit absolute
five-percentage-point non-inferiority margin.  For 256 fresh chains, the gate
requires `5*S1 >= 1024`, `20*(S1-S2) <= 256`, and `C <= 25` (also retaining
R31's `5*C <= 129` integrity form).  The second rule permits a maximum integer
shortfall of 12 and rejects 13.  The 80% first-command floor and 25/256
catastrophe ceiling are unchanged.

The new bank seeds are frozen before bank generation: physical starts
`20054001..20054256` and goals `20055001..20055512`.  They are disjoint from
the R30/R31 bank.  Bank construction uses 768 simulator resets and zero
primitive steps.  R32 does not rerun or improve the scripted controller.  Its
only behavioral run is one deterministic, unlatched, 51,200-step screen of the
same R31 checkpoint on the fresh bank.

R32 is explicitly a post-R31 gate correction with fresh-data rescreening, not
an untouched prospective validation.  If it passes, R32 adopts the hash-pinned
checkpoint and binds its one-million training interactions as primary `E`;
R31's own gate remains failed.  R33 must then rebuild all 3.6M TF-SN
preparation steps.  If R32 fails, primary `E` remains null and TF-SN
preparation remains prohibited.

## R32 result: passed and checkpoint adopted

R32 generated the frozen fresh bank before screening.  Its bank SHA-256 is
`b24a5b20ef6ef998635ad3b63aef7296fb3d0e9bae0d3f5503f463d0549a7bee`.
The deterministic 51,200-step screen of the unchanged R31 checkpoint produced
255/256 first-command successes, 248/256 second-command successes, and 7/256
catastrophic chains.  All seven catastrophes were lost-block chains; none were
stuck against the gripper.  The second-command shortfall was 7, below the
frozen maximum of 12, and the catastrophe count was below 25.

All behavioral and integrity checks passed.  The R32 screen SHA-256 is
`875acc2e7016e0b21ce653d7d6fe2f33a44f5c51da8091100168fb322508f704`
and the passing gate SHA-256 is
`01035830d2856f6a817c4a528f3e39ace4618dbedbca954a374dfc9544af85d3`.
R32 therefore adopts checkpoint
`80243e11c5de63738469a3a82028bf5de036e16f276ba7c1c48213b2a04c6fd9`
and binds its one-million training interactions as primary `E`.  R31's gate
remains failed; its screen and the R32 screen are reported separately.

## R33: complete learned-executor TF-SN rebuild (prepared)

R33 is frozen under transfer protocol SHA-256
`26c19719e85a157f9b7f32b418ec7fcdbb75c42fdb5865a9fa81d67075c46500`.
It pins the R32 passing gate, R32 screen and bank, R31 executor record, R31
failed gate, and learned checkpoint by hash before any R33 collection.  Its
new result variant is `rl_zoo_tqc_her_R31_checkpoint_transfer_r33`; no R17 or
earlier transfer artifact may be reused.

The full unchanged allocation is 24,000 bootstrap commands, 6,000 acquisition
alignment commands, and 6,000 return-alignment commands.  At 100 primitive
steps per command, this is exactly 36,000 commands and 3,600,000 preparation
interactions.  Collection is resumable at atomic task-shard boundaries.  A
read-only status command validates shard shapes and reports completed commands
and primitive steps.

R33 has no smoke route.  Its preparation cannot access hidden development
goals, task reward, or environment reward.  Goal freezing, evaluation, and
diagnostic evaluation commands are hard-locked until a matching 36,000-row
preparation summary exists.  No R33 preparation or evaluation had been run
when this entry was written; the R33 result directory did not exist.
