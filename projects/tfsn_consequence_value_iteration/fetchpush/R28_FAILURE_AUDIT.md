# FetchPush R28 RL-Zoo-executor failure audit

Date: 2026-11-29

## Verdict

R28 failed its frozen chained-command gate and must never be passed into TF-SN
preparation.  The final 1,000,000-step candidate obtained first- and
second-command success rates of only 7.42% and 5.86%.  Its second-command rate
was lower than its first-command rate.  It passed only the safety half of the
gate, with 2.73% catastrophic chains.

The training run itself faithfully executed the configuration frozen in R28.
The audit found no missing normalization flag, incorrect HER settings,
checkpoint corruption, inference-loader error, or metadata-recovery change to
the learned policy.  The setup error was instead one of provenance: R28 copied
the RL Zoo v2.7.0 `tqc.yml` mapping, but that mapping is not the recipe that
produced RL Zoo's published high-performing FetchPush checkpoint.

The published checkpoint used a materially different 2021 recipe: batch size
512, gamma 0.98, tau 0.005, and `TimeFeatureWrapper`.  R28 used batch size
2,048, gamma 0.95, tau 0.05, and no time feature.  Both disable
`VecNormalize`, so adding observation normalization would be a new recipe, not
a correction to R28.

## Frozen-screen result

The requested formal screen ran all 256 two-command chains and exactly 51,200
environment steps on the pre-frozen bank.

| Measurement | R28 result | Frozen requirement | Verdict |
|---|---:|---:|---|
| First-command success | 19/256 (0.07421875) | at least 0.80 | fail |
| Second-command success | 15/256 (0.05859375) | no lower than first | fail |
| Second/first ratio | 0.78947368 | at least 1.0 | fail |
| Lost-block chains | 7/256 (0.02734375) | included below | pass |
| Stuck-against-gripper chains | 0/256 | included below | pass |
| Catastrophic chains | 7/256 (0.02734375) | at most 0.05 | pass |

The gate's terminal action is
`stop_without_TF_SN_preparation_or_hidden_goal_evaluation`.  The scripted
positive control had already passed on the same bank, so the result is not
explained by an unreachable bank or the 100-step command duration.

Evidence hashes:

- R28 protocol: `a44170c97fc6e677ec6cf1f272a4b0e9da30806890dcb6429e675ab700871dcd`
- final candidate checkpoint: `b6d6df3562dee0144af604e10529f5212e617e14696d5305e7c83e24ce979534`
- recovered executor record: `cbec32db98f5f66160ef411c56f9b5fe5065cd7a9ac95845334a854cb3cc1363`
- chained screen: `4aa8871f713d2ab8d9f59c475e0511599e0d27e871d7152128e5ffe4a85988f9`
- failed gate: `3cf34e7b7821008cb8c3ae991fbec7f7f1d6e96380ca6525ebd4fabedfbe38a7`

## What R28 actually ran

The saved RL Zoo config, launch arguments, and final checkpoint agree on:

- `FetchPush-v4`, native 50-step episodes, 1,000,000 training steps;
- `MultiInputPolicy`, TQC, replay capacity 1,000,000;
- batch size 2,048, gamma 0.95, learning rate 0.001, tau 0.05;
- `HerReplayBuffer`, `future` goal selection, four sampled goals;
- three 512-unit layers and two critics;
- no `VecNormalize`, no added action noise;
- 999,900 gradient updates and 20,000 complete training episodes.

These values are field-for-field equal to the RL Zoo v2.7.0 FetchPush mapping,
apart from the declared environment key change from v1 to v4.  RL Zoo defaults
normalization to false and its FetchPush mapping has no `normalize` entry.
The nearby FetchReach mapping does enable it, which likely caused the initial
normalization assumption.

The 1,000,000-step checkpoint genuinely contains the poor policy.  Its final
five-episode diagnostic evaluation was 0/5; the best of 40 diagnostic events
was 2/5 at 175,000 training steps.  Metadata recovery did not retrain, select,
or alter the checkpoint, and the two inference-loading paths produced exactly
identical policy tensors and deterministic actions.

## Published-result provenance mismatch

The official [Hugging Face FetchPush artifact](https://huggingface.co/sb3/tqc-FetchPush-v1/blob/main/config.yml)
records the recipe that produced the published policy:

- batch size 512;
- gamma 0.98;
- tau 0.005;
- `TimeFeatureWrapper`, giving a 26-dimensional observation rather than R28's
  25-dimensional raw observation;
- HER `future` selection with four relabelled goals;
- no `VecNormalize`.

The artifact traces to RL Zoo commit
[`66e473b1`](https://github.com/DLR-RM/rl-baselines3-zoo/commit/66e473b1e6e5d5a66a0f7b37d5a5afaf3ac9223f)
and trained-agent snapshot
[`5c827bfb`](https://github.com/DLR-RM/rl-trained-agents/commit/5c827bfb6fa8260279f86cf04de4db48acc53929).
Its historical training monitor reaches 1.00 success over the last 100
episodes and 0.99 over the last 500.  The official benchmark reports the
associated 1M-step FetchPush-v1 result, while also warning that its entries are
single runs rather than quantitative multi-seed benchmarks.

RL Zoo's later mutable `tqc.yml` changed the FetchPush recipe but retained the
older successful checkpoint and benchmark entry.  Therefore copying the
v2.7.0 YAML was an exact copy of a public configuration file, but it was not a
reproduction of the empirically validated recipe that motivated R28.

## Environment-version finding

`FetchPush-v1` and `FetchPush-v4` both have a 50-step horizon and the same task
contract, goal distribution, sparse reward, action scale, and success radius.
They are not aliases: v1 uses legacy `mujoco_py`, while v4 uses the native
MuJoCo bindings and includes reset/initial-state fixes.  The validated public
run used Gym 0.18.0 and MuJoCo 1.50.1.0; R28 used the vendored Gymnasium
Robotics commit `5fb0abd17eee741a903c52baddda77498c864209` and MuJoCo 3.1.6.

This makes v1-to-v4 a scientifically material simulator transfer, especially
for contact dynamics.  It does not uniquely explain the collapse: v4 was
specifically designed to restore the intended older Fetch initial state.  The
audit therefore records the version transfer as a plausible contributor, not
as a proven sole cause.

## Corrective action

R28 remains immutable failed evidence.  A single new revision may train a
modern-v4 port of the actual published artifact recipe.  It must freeze in
advance:

1. all published explicit hyperparameters and changed historical defaults,
   including the time feature and shared feature extractor;
2. the unavoidable current-HER semantic translations for the obsolete
   `online_sampling` and `max_episode_length` arguments;
3. the internal 50-step time-feature clock used when a learned executor is
   screened under each 100-step command;
4. fresh training, screen-start, and screen-goal seeds;
5. the unchanged 80%/second-no-worse/5% chained gate.

This is a declared current-stack port, not a bit-exact recreation of the 2021
Gym/MuJoCo/SB3 stack.  It receives a new protocol, bank, artifact root, and
eventual TF-SN transfer revision.  No checkpoint may become primary executor
budget `E` until it passes its own frozen chained gate.

## Budget and disposition

R28's 1,000,000 training steps are development cost.  The 51,200-step learned
screen and 10,000 diagnostic-evaluation steps are validation/diagnostic costs
reported separately.  R28 contributes zero steps to the primary executor
budget, zero TF-SN preparation steps, and zero task-time updates:

```text
failed R28 executor training                1,000,000 steps (development log)
R28 diagnostic evaluation                     10,000 steps (diagnosis)
frozen R28 learned chained screen              51,200 steps (validation)
TF-SN preparation                                   0 steps
task-time gradient updates                           0
primary executor E                                  unset
```

The `final_used_executor_training_environment_steps_E` label in the recovered
pre-screen executor record is superseded by the failed candidate gate.  It
describes the only checkpoint eligible for screening, not an executor bound to
TF-SN.  The frozen record is not rewritten; this audit and the terminal gate
provide the disposition.
