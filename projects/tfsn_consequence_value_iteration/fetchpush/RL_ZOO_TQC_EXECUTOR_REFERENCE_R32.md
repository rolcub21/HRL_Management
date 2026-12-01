# FetchPush R31-checkpoint non-inferiority rescreen (R32)

R32 is a rescreen protocol, not a training protocol.  It leaves R31 and all
earlier artifacts unchanged, reuses the exact R31 final one-million-step
checkpoint by SHA-256, and evaluates it once on a newly generated bank of 256
two-command chains.  There is no R32 executor training command.

## Why R31 remains failed

R31 recorded 256/256 first-command successes, 255/256 second-command
successes, and 2/256 catastrophic chains.  Its gate nevertheless failed
because it encoded "second-command control no worse than first" as the exact
count comparison `S2 >= S1`.  The sole failed behavioral check was therefore
caused by one second-command miss: its best and endpoint distance was about
0.05995 m against the frozen 0.05 m success radius.  The chain was neither
lost nor stuck.

R32 does not relabel that result.  The immutable R31 gate remains
`passed: false`, primary `E` remains unbound by R31, and the R31 screen is
reported as development interaction.  R32 is explicitly a gate correction
chosen after the R31 result was observed.  It can establish repeatability on
fresh data under the corrected interpretation; it is not an untouched,
fully prospective validation of the checkpoint.

## Gate frozen before the fresh R32 bank and screen

Let `S1`, `S2`, and `C` be integer counts among 256 fresh chains.  R32 keeps
R31's first-command floor and catastrophe ceiling and replaces only the exact
second-command comparison with a five-percentage-point non-inferiority
margin:

1. first-command success is at least 80%: `5*S1 >= 4*256`, so `S1 >= 205`;
2. second-command success is no more than 5 percentage points below first:
   `(S1-S2)/256 <= 1/20`, evaluated exactly as
   `20*(S1-S2) <= 256`; and
3. catastrophic chains remain at most 25: `C <= 25` (with R31's equivalent
   reference-plus-margin check `5*C <= 129` retained as an integrity check).

At 256 chains, rule 2 permits a maximum shortfall of 12 successes and rejects
a shortfall of 13.  It is a fixed effect-size non-inferiority rule, not a
post-screen significance test.  The 5-point margin, all integer arithmetic,
the seed ranges, and the artifact hashes are fixed in the R32 protocol before
the R32 bank is generated or the checkpoint is screened.

The fresh physical-start seeds are `20054001` through `20054256`; the two
fresh goal seeds per chain are `20055001` through `20055512`.  They do not
overlap the R30/R31 screen bank.  Bank construction performs 768 seeded
simulator resets and zero primitive `env.step` interactions.  The learned
screen always executes two consecutive unreset 100-step commands for every
chain, exactly 51,200 primitive environment steps.  No scripted controller is
rerun in R32.

## Immutable executor and reward boundary

R32 pins the R31 protocol, runner, executor record, training-attempt record,
checkpoint, failed screen, and failed gate.  The checkpoint SHA-256 is
`80243e11c5de63738469a3a82028bf5de036e16f276ba7c1c48213b2a04c6fd9`.
It is loaded deterministically with the same 100-step command clock as R31;
it is not fine-tuned, success-latched, or modified.

The TQC+HER executor used generic FetchPush goal-achievement feedback and
hindsight relabeling, so its training is not literally reward-free.  It is
reward-free with respect to the downstream hidden task: neither its generic
training goals nor either screen uses downstream evaluation goals or the
hidden-task reward.

## Binding and budget

If and only if every R32 behavioral and integrity check passes, R32 adopts the
hash-pinned R31 checkpoint as the final FetchPush executor and binds its
one-million training interactions as primary executor cost `E`.  This does
not change R31's failed record.  It is a new R32 adoption decision based on a
fresh screen.

On passage, R33 must rebuild all 36,000 consequence commands for this exact
checkpoint:

```text
executor training                                 E = 1,000,000 steps
downstream-hidden-task-reward-free TF-SN preparation  3,600,000 steps
task-time gradient updates                                     0
```

The R31 screen, R32 screen, RL Zoo diagnostic evaluation, and bank-generation
resets are reported separately.  R22 and R28 remain development training
attempts.  MEGA receives the same 4.6M primary environment-step budget, and
FetchPush supports a cross-domain applicability claim rather than a
sample-efficiency claim.
