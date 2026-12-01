# FetchPush published-recipe TQC+HER executor (R30)

R30 replaces the failed R28 candidate without changing or reinterpreting any
R28 artifact.  R28 remains a failed development attempt: its frozen protocol,
checkpoint, chained screen, and failed gate have SHA-256 values
`a44170c97fc6e677ec6cf1f272a4b0e9da30806890dcb6429e675ab700871dcd`,
`b6d6df3562dee0144af604e10529f5212e617e14696d5305e7c83e24ce979534`,
`4aa8871f713d2ab8d9f59c475e0511599e0d27e871d7152128e5ffe4a85988f9`,
and `3cf34e7b7821008cb8c3ae991fbec7f7f1d6e96380ca6525ebd4fabedfbe38a7`,
respectively.  Its one million training interactions are development cost, not
R30's executor budget.

## Published recipe and declared translations

The source of R30 is the published `sb3/tqc-FetchPush-v1` Hugging Face agent at
commit `64d8aad399c4e5760b5b7f04893c9410810d6a37`, trained from RL Baselines3 Zoo
commit `66e473b1e6e5d5a66a0f7b37d5a5afaf3ac9223f` (trained-agent snapshot
`5c827bfb6fa8260279f86cf04de4db48acc53929`).  The published saved configuration
and arguments have SHA-256 values
`71897f6079b1173733cbaf528c88f7aac9057f27afc1fe585da3680ca52c5571` and
`6084dbca9fc36e9567369817d5847d188ac59395530f2b760c88d4affb2e6934`.

The published effective fields are preserved: one million interactions,
TQC, a goal-conditioned policy, replay capacity one million, batch size 512,
discount 0.98, learning rate 0.001, target smoothing 0.005, the
`TimeFeatureWrapper`, HER future-goal selection with four relabelled goals,
three 512-unit layers, and two critics.  Observation normalization and added
action noise are disabled.

The historical run used seed `54473545`, Gym 0.18.0 and MuJoCo 1.50.1.0.
Its training checkpoint reports Stable-Baselines3 1.1.0a11 (the hosted
repackage reports 1.5.1a8), with SB3-Contrib 1.1.0a11 inferred from the
source snapshot.  R30 deliberately uses the pinned modern stack and fresh
seed `20050001`; the modern MuJoCo runtime is explicitly pinned to 3.1.6, so
this is not a binary replay of that software environment.
The published `args.yml` also fixes evaluation frequency 50,000, 20 episodes
per event, five evaluation environments, dummy vectorization, no periodic
checkpoint save, log interval -1, and two CPU threads.  R30 preserves those
controls; its 20,000 diagnostic evaluation interactions are auxiliary and
cannot select the candidate checkpoint.

`RL_ZOO_TQC_FETCHPUSH_V4_HF_R30.yml` is an executable mapping for the pinned
modern stack.  It makes all otherwise implicit modern defaults explicit:
learning starts at 100, train frequency and gradient steps are one, entropy is
automatic, target update interval is one, target entropy is automatic, two
top quantiles are dropped per critic, state-dependent exploration is off, and
one-step returns are used.  The effective policy contract is also explicit:
each critic has 25 quantiles and actor/critic feature extraction is shared.
The latter is a compatibility value, not the pinned modern policy's default
(which is `false`).  The following compatibility translations are material
and are not hidden:

1. the environment key changes from `FetchPush-v1` to `FetchPush-v4`;
2. the legacy HER algorithm fields become modern `HerReplayBuffer` plus
   `goal_selection_strategy='future'` and `n_sampled_goal=4`;
3. the legacy `online_sampling=true` field is omitted because modern SB3 HER
   implements online relabelling only;
4. the legacy source-only `max_episode_length=100` argument is not accepted by
   modern `HerReplayBuffer`; episode boundaries come from the native v4
   50-step `TimeLimit` instead;
5. the legacy goal-strategy serialization is canonicalized to the modern
   literal `future`; and
6. the old model-class selection is made by the frozen `--algo tqc` runner,
   while dict goal observations require `MultiInputPolicy` in modern SB3.

Two further semantic differences matter.  The historical run predates the
later SB3 HER future-goal-selection correction, so corrected modern
`HerReplayBuffer` sampling is not bit-equivalent to its replay.  Also, the
legacy buffer combined nominal capacity 1,000,000 with
`max_episode_length=100` while FetchPush episodes actually lasted 50 steps;
the old episode-slot layout therefore provided roughly 500,000 valid
transition slots.  Modern `HerReplayBuffer` has an effective one-million
transition capacity.  R30 preserves the published nominal `buffer_size` but
declares this effective-capacity change.

This is a published-recipe compatibility re-execution, not a claim that the
legacy v1 and modern v4 physics or software stacks are identical.

## Time feature during chained commands

Training uses the published `TimeFeatureWrapper` on native 50-step episodes.
The learned policy therefore receives a 26th observation component before
each action.  Its values are 1.00, 0.98, ..., 0.02 across a native episode.

The screen and any later 100-step command preserve that trained input
distribution with a command-local modulo-50 clock:

```text
time_feature(i) = 1 - ((i mod 50) / 50), i = 0, ..., 99
```

The controller counter resets when a command target is set.  It also wraps
internally at primitive 50, producing the same 1.00 through 0.02 sequence a
second time.  This internal clock wrap is not a physical environment reset;
the complete simulator state continues uninterrupted into primitive 50 and
between the two commands.

## Frozen screen and binding rule

R30 owns fresh training, start, goal, and inference-audit seeds.  Its bank has
256 independent chains.  Each chain contains two consecutive 100-step
commands with no simulator reset between them.  The success-latched scripted
R17 controller is again a labelled positive control and must pass before
training.  The learned candidate is deterministic, never success-latched,
and executes all 200 primitive actions.

Because R28 encountered an out-of-space failure, R30 also freezes a storage
preflight: at least 5,000,000,000 free bytes must remain on the artifact
filesystem before a training attempt directory is created.  The measured
capacity and decision are written to a new immutable record under
`training/storage_preflights/` for every launch preflight.

The learned gate is fixed before training:

1. first-command native 5 cm goal success is at least 80%;
2. second-command success is no lower than first-command success; and
3. no more than 5% of chains lose the block or finish stuck against the
   gripper.

The final one-million-step training checkpoint is only a *candidate* before
this gate.  Its primary executor budget `E` is null while screening is
pending.  A passing gate binds `E = 1,000,000`; a failed gate sends the entire
run to the development log and forbids R31 TF-SN preparation and hidden-task
evaluation.

## Reward and budget language

TQC+HER uses the generic FetchPush goal-achievement signal and hindsight
goals.  It is not literally reward-free.  It is reward-free with respect to
the downstream hidden task because neither training nor screening accesses
the evaluation goals or hidden-task reward.

Only if R30 passes is the primary FetchPush comparison:

```text
bound R30 executor training                 E = 1,000,000 environment steps
downstream-hidden-task-reward-free TF-SN        3,600,000 environment steps
task-time gradient updates                                  0
```

MEGA receives the same total primary budget.  FetchPush supports a
cross-domain applicability claim, not a sample-efficiency claim.
