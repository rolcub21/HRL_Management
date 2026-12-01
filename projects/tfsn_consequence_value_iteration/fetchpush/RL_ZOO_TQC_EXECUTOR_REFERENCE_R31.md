# FetchPush published-recipe TQC+HER executor with a relative loss gate (R31)

R31 leaves every R30 file and result unchanged.  It reuses the exact R30
screen bank and the exact R30 success-latched scripted-controller screen as
pre-training reference evidence.  It does not claim that R30's original
positive-control gate passed: that gate remains failed because 13 of 256
chains were catastrophic, one chain above its fixed 5% limit.

The observation supports a narrower conclusion than "the bank intrinsically
causes losses."  On this particular frozen controller-by-bank measurement,
the competent scripted controller succeeded on 256/256 first commands and
244/256 second commands, while losing the block on 13/256 chains.  This shows
that the screen discriminates a working pusher, and that an absolute 5% loss
limit lies at the measured positive-control boundary.  It does not establish
that every controller must lose those same chains.

R31 was frozen after that scripted-control evidence but before any R31
executor training or learned-executor screen.  R30 performed zero executor-
training steps and produced no learned candidate, so R31 retains training seed
`20050001`.  Reusing the R30 bank is intentional: the learned candidate never
accesses its starts or goals during training and is screened exactly once
after training.

## Executor recipe

The executor recipe is byte-for-byte the frozen R30 executable YAML, whose
SHA-256 is
`6b0ce692b38c289d2c5465573e9e46d074fb49ecf57d6ca2a64d60cf41870e04`.
It is the declared modern-stack port of the published
`sb3/tqc-FetchPush-v1` recipe: TQC with `MultiInputPolicy`, modern online HER
with four future goals, a one-million-transition replay buffer, batch size
512, discount 0.98, learning rate 0.001, target smoothing 0.005, three
512-unit layers, two critics, 25 quantiles, shared feature extraction, and the
native 50-step `TimeFeatureWrapper`.  Observation normalization and added
action noise are disabled.  Training is one million FetchPush-v4 interactions
with the same declared legacy-to-modern translations and auxiliary 20,000
evaluation interactions as R30.  Evaluation never selects the final
checkpoint.

During each 100-step chained command, the time feature repeats the native
50-step sequence without a physical reset:

```text
time_feature(i) = 1 - ((i mod 50) / 50), i = 0, ..., 99.
```

## Immutable R30 reference evidence

R31 pins these R30 files before training:

- protocol: `f786914948cf3cd1b40151c8e5954075dead3685647604a769ecd8f75b6bd223`;
- bank manifest: `eb0815d253426172a8cabe2e05b52fa2aa790dcc9cb0b04bbfa4531561ddfa67`;
- bank: `7345427644448d184060a0e2b514f8ff9aeb2cf59769fd8ae41c8fb98bc63546`;
- scripted-control screen: `94af9ef61e95c67a199db1a52fa1811cd7d977d838f064d9468febf551f4577f`;
- original failed gate: `1ca6f0930f062c687fb3c7f5e58cd86d91bd79784cf720f2fc2f313f5f23d692`.

The R31 adoption record is a zero-environment-step integrity record.  It must
preserve the original gate's `passed: false`, the exact 13/256 catastrophe
count, and the exact success counts.  It does not rerun or improve the
scripted controller and does not redraw the bank.

## Gate frozen before R31 candidate-policy evidence

Let `S1`, `S2`, and `C` be integer counts among 256 chains: first-command
successes, second-command successes, and catastrophic chains.  The R31 gate
is evaluated with integer arithmetic:

1. first-command success is at least 80%: `5*S1 >= 1024`, hence `S1 >= 205`;
2. second-command control is no worse: `S2 >= S1`; and
3. the candidate catastrophe rate is at most the observed positive-control
   rate plus a fixed absolute 5 percentage-point margin:
   `C/256 <= 13/256 + 1/20 = 129/1280`, equivalently `5*C <= 129`.

Because `C` is integral, the third rule permits at most 25 catastrophic
chains (`25/256 = 0.09765625`) and rejects 26.  Both the 13/256 reference and
the 1/20 margin are explicitly data-informed choices made from R30 scripted
evidence.  No R31 learned-policy behavior was available when they were fixed.

The learned executor is deterministic, is not success-latched, executes all
200 primitive actions, and is screened once on the reused bank.  Its final
one-million-step checkpoint remains a candidate with primary `E = null` until
all three rules and the artifact-integrity checks pass.  Failure places the
run in the development log and prohibits TF-SN preparation and hidden-goal
evaluation.  Passing binds `E = 1,000,000` and hands off to R32, which must
rebuild all 36,000 consequence commands (3.6M primitive environment steps).

## Reward and comparison accounting

TQC+HER uses generic FetchPush goal-achievement feedback and hindsight goals;
it is not literally reward-free.  It is reward-free with respect to the
downstream hidden task because neither executor training nor screening uses
the downstream evaluation goals or hidden-task reward.

If the R31 gate passes, the primary FetchPush accounting is:

```text
executor training                                 E = 1,000,000 steps
downstream-hidden-task-reward-free TF-SN preparation  3,600,000 steps
task-time gradient updates                                     0
```

The R30 scripted screen, R31 learned screen, and RL Zoo diagnostic evaluation
interactions are reported separately.  R22 and R28 training remain
development attempts; R30 used zero executor-training steps.  MEGA receives
the same 4.6M primary environment-step budget.  FetchPush supports a
cross-domain applicability claim, not a sample-efficiency claim.
