# R28 exact hindsight residual correction

R28 preserves R27's sequential objective, frozen CRL base actor, feasible-goal
bank, curriculum, and frozen R21 gate. It changes only the action recorded for
the hindsight replay copy.

R27 reused the residual sampled under the original goal after changing the
goal. Because the frozen CRL base action is goal-conditioned, that residual no
longer represented the action that generated the transition. R28 records
`executed_action - CRL_base(state, relabeled_goal)`. The derived residual range
is `[-2, 2]`, which covers the difference between any two actions in `[-1, 1]`.
Every hindsight transition asserts exact action reconstruction.

R27 remains preserved as failed evidence. R28 starts again from the official
CRL checkpoint and does not resume R27's model or replay.
