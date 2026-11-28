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

## R28: public RL Zoo TQC+HER replacement

R28 uses fresh training and screen seeds.  Its frozen bank SHA-256 is
`d12a239ef1f6f696f96e3e00ea4d605eeb12cacd482811f8b3d8f1b6b00c8bfe`.
The success-latched scripted positive control consumed 51,200 environment
steps and passed: first-command success 0.9961, second-command success 0.9648,
and catastrophic/lost-block chain rate 0.046875 (12/256).  The screen SHA-256
is `ea05cdff45857f6bdf4307d8bbabb7679af2dfe74720645f7451793c4059ec63`.

The final used executor's 1,000,000 training interactions define primary `E`.
Any interrupted or non-final R28 attempt is appended to its machine-readable
attempt ledger as development overhead and is not silently folded into `E`.
RL Zoo diagnostic-evaluation interactions and both R28 screens are reported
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
