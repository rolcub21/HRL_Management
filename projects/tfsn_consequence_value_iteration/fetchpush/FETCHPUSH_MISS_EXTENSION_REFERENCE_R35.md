# FetchPush post-hoc miss extension (R35)

R35 does not replace or extend the prospective R34 confirmation claim. The
R34 result remains 7/9 acquired goals from one fresh nine-goal confirmation
attempt. R35 selects confirmation goal indices 5 and 6 because they were the
two R34 misses, so all R35 evidence is outcome-selected and diagnostic only.

## Frozen question

Does a four-times-larger hidden-goal search budget acquire either R34 miss?
Each selected goal receives 32 fresh episodes, two 100-step commands per
episode, from a new reset-seed block. The planner and executor do not receive
the hidden goal. The evaluator alone uses it to record contact and distance.
The planner starts with empty task memory for each goal and retains its normal
within-goal memory across that goal's 32 episodes.

The interpretation is frozen before R35 behavior is observed:

- acquisition under 32 episodes is evidence that additional hidden search
  budget can resolve that particular miss;
- continued non-acquisition is evidence of a persistent acquisition problem
  under four times the episode budget, but does not alone distinguish search,
  routing, and local execution.

## Diagnostic telemetry

R35 records every achieved block path and action in a hash-pinned NPZ artifact.
Its JSON report records each command target, endpoint, closest hidden-goal
distance, selected-hub diagnostics, block-loss flag, and stuck-against-gripper
flag. Catastrophe definitions are the same ones used by the executor screen.

R35 performs no training, fine-tuning, consequence preparation, or task-time
gradient update. Its 12,800 evaluation interactions are reported separately.
The primary comparison budget remains 1M executor-training plus 3.6M TF-SN
preparation plus zero task-time updates, and the R34 confirmation number remains
unchanged regardless of R35's outcome.
