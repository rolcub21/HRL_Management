# FetchPush R22 learned-executor failure audit

Date: 2026-11-28

## Verdict

R22 failed because its TD3 actor collapsed to one saturated, goal-insensitive
action, `[-1, +1, +1, +1]`.  It did not learn a pushing controller.  Its
reported successes were almost entirely accidental cases in which the block
already began inside the 5 cm goal radius.

This is an optimization/configuration failure, not a corrupt checkpoint, an
inference-loader error, an unreachable command horizon, a catastrophic object
failure, or a TF-SN failure.  The 3.6M-step TF-SN preparation correctly did not
start.

The proximal failure mechanism is established.  A unique upstream optimizer
cause cannot be proved from a single final checkpoint because R22 did not
persist its learning curve, replay buffer, periodic diagnostic evaluations, or
intermediate diagnostic checkpoints.

## Evidence integrity

The audit reverified the frozen hashes before diagnosis:

- executor protocol: `207d2ba3...c4bf991`
- executor record: `42437097...426673ac`
- final checkpoint: `f7e5bdfa...36f723c3`
- frozen screen bank: `457b0c16...356ddd1`
- frozen screen report: `1ffa86a8...5228041`

The saved model contains exactly 3,000,000 environment steps and 2,990,000
gradient batches.  Its saved algorithm settings match the R22 protocol.  All
policy parameters are finite.  The R24 inference repair is exactly
action-equivalent to loading with a real FetchPush environment, so it did not
cause the failure.

## Frozen-screen postmortem

| Measurement | First command | Second command |
|---|---:|---:|
| Frozen successes | 26/256 (10.16%) | 21/256 (8.20%) |
| Already inside 5 cm before acting | 25 | 21 |
| Successes not already inside 5 cm | 1 | 0 |
| Block moved at most 1 mm | 97.27% | 100% |
| Block moved over 2 cm | 1.56% | 0% |
| Best distance improved over 1 cm | 0.39% | 0% |
| Mean endpoint goal progress | -1.49 mm | 0 mm |

Thus the nominal 10.16% first-command rate is not evidence of a weak pushing
skill.  Twenty-five of 26 successes were present at the start.  Every second
command left the block at exactly the first-command endpoint.

The safety half of the gate passed: no chain lost the block or met the frozen
stuck-against-gripper definition.  The policy was safe mainly because it almost
never interacted with the block.

## Independent matched diagnostic

The audit used 64 independent native `FetchPush-v4` resets, seeds
`20024001..20024064`.  The frozen learned actor and the unchanged scripted
positive control each received the same starts and native goals for 100 steps.
These 12,800 steps are diagnosis-only interaction: they are not training, the
frozen screen, TF-SN preparation, or task-time evaluation.

| Measurement | R22 learned actor | Scripted positive control |
|---|---:|---:|
| Any-time success | 7/64 (10.94%) | 63/64 (98.44%) |
| Starts already successful | 7/64 | 7/64 |
| New acquisitions | 0/57 initially failing | 56/57 initially failing |
| Ever contacted object | 3.13% | 93.75% |
| Median block displacement | 0.082 mm | 204.8 mm |
| Mean goal improvement | 0 mm | 158.8 mm |
| Median minimum gripper-object distance | 119.7 mm | 38.0 mm |
| Mean maximum gripper displacement | 1.464 m | 0.239 m |

The positive control rules out the environment, native goal distribution, and
100-step horizon as primary explanations.  The learned actor simply drives the
gripper away from useful interaction.

## Actor and critic diagnosis

Across all 64 independent initial states:

- the deterministic actor action was exactly `[-1, +1, +1, +1]`;
- changing the assigned goal to its reflected native-table counterpart changed
  the action by exactly `0.0`;
- mean pre-tanh action logits were approximately
  `[-17.53, +49.51, +18.47, +27.94]`, far into tanh saturation;
- the critic's mean Q1 was `-18.079` for the actor action, `-18.075` for the
  scripted first action, and `-18.078` for zero action;
- the critic ranked the actor action above the scripted action on only 20.31%
  of starts.

The critic therefore learned very little useful action discrimination at
native goals.  The actor saturated even though its chosen action was not
reliably preferred by its own critic.  Once saturated, the behavior policy's
Gaussian noise remained centered on the same action-space corner, producing
almost no object contact and no recovery signal.

## Likely upstream causes

These are evidence-supported contributors, not individually proven causes:

1. **The recipe was not a validated FetchPush recipe.**  R22 combined TD3 and
   HER with batch size 256, target-update coefficient 0.005, and three
   256-unit layers.  The official RL Zoo's published FetchPush HER recipe uses
   TQC, batch size 2048, target-update coefficient 0.05, and three 512-unit
   layers.  The Zoo explicitly treats HER batch size as important.  R22 was a
   plausible configuration, but it was not benchmark-parity configuration.

2. **Missing input normalization and action regularization made saturation
   easier.**  The original OpenAI HER implementation normalizes observations
   and goals and includes an actor action-L2 penalty.  R22 used raw absolute
   robot/table coordinates and no action penalty.  Stable-Baselines3's own
   guidance says normalization is critical for continuous-control algorithms.

3. **Exploration had no persistent random-action component.**  The original
   HER behavior policy combines Gaussian noise with an epsilon probability of
   fully random actions.  R22 used 10,000 initial random steps and then only
   Gaussian noise around the actor.  After the actor reached a corner, that
   exploration was poorly positioned to rediscover object contact.

4. **HER can reinforce stationary achieved goals when manipulation never
   bootstraps.**  Future-goal relabeling is correct, but if most trajectories
   leave the block stationary, many relabeled goals describe the same stationary
   block.  That supplies little information about how actions cause pushing.
   R22's action-flat critic and near-zero contact rate are consistent with this
   bootstrap failure.

5. **The experiment lacked observability needed for recovery.**  Stdout showed
   a roughly 4% terminal success rate late in training, but it was not persisted.
   The final-only checkpoint rule was valid for selection hygiene, yet periodic
   non-selective diagnostics and telemetry should still have been saved.  Their
   absence prevents identifying when saturation began.

Relevant primary references:

- [Stable-Baselines3 RL guidance](https://github.com/DLR-RM/stable-baselines3/blob/master/docs/guide/rl_tips.md)
- [RL Zoo FetchPush HER/TQC configuration](https://github.com/DLR-RM/rl-baselines3-zoo/blob/master/hyperparams/tqc.yml)
- [OpenAI HER actor, normalization, and action penalty implementation](https://github.com/openai/baselines/blob/master/baselines/her/ddpg.py)
- [OpenAI HER behavior-policy noise and random-action configuration](https://github.com/openai/baselines/blob/master/baselines/her/README.md)
- [Original HER paper](https://proceedings.neurips.cc/paper_files/paper/2017/file/453fadbd8a1a3af50a9df4df899537b5-Paper.pdf)

## What is ruled out

- **Not checkpoint corruption:** hashes and finite parameters passed.
- **Not the R24 loader repair:** policy tensors and deterministic actions were
  exactly equal before and after the repair.
- **Not insufficient command duration:** the matched scripted controller
  acquired 56 of 57 initially unsatisfied goals within the same 100 steps.
- **Not an overly strict 80% threshold:** R22 achieved zero new acquisitions in
  the independent diagnostic.
- **Not block-loss instability:** catastrophic-chain rate was zero.
- **Not TF-SN:** preparation never began.

## Budget and disposition

R22 is disclosed as a failed development attempt and is not part of the
primary training budget `E` of a later executor that uses a different public
algorithm and recipe.  This is the same reporting rule used for the failed
AntMaze development attempts before binding the official CRL executor:

```text
failed R22 executor training                3,000,000 steps (development log)
frozen R22 chained screen                      51,200 steps (validation)
postmortem matched diagnostic                  12,800 steps (diagnosis)
postmortem critic diagnostic                        0 steps (resets only)
TF-SN preparation                                   0 steps
task-time gradient updates                           0
```

R22 must not be extended or passed into TF-SN preparation.  A replacement must
be a new protocol revision and must use a newly seeded screen because the R22
screen has now been observed.  The primary `E` is the training budget of the
final executor actually used; R22 remains visible in the appendix development
ledger rather than being charged to that executor.

Before another full run, the new protocol should use a validated goal-conditioned
recipe (preferably the intended CRL implementation or an official benchmark
HER recipe) and freeze generic, non-evaluation health diagnostics for contact,
new acquisition, goal sensitivity, and action saturation.  Periodic telemetry
may be recorded for diagnosis, while the final checkpoint remains the only
checkpoint eligible for the independently frozen chained screen.

## Reproducible audit artifacts

- `audit_r22_failure.py`
- `audit_r22_critic.py`
- `results/fetchpush/learned_executor_r22/audit/failure_audit.json`
- `results/fetchpush/learned_executor_r22/audit/critic_audit.json`
