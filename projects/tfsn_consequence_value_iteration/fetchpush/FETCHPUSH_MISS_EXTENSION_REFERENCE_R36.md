# FetchPush miss-extension launcher repair (R36)

R35 wrote its exclusive attempt marker and then raised a `ValueError` while
initializing telemetry lists. The failure occurred after environment
construction but before any reset, primitive environment step, goal attempt,
or behavioral observation. R35 is preserved as a failed zero-step
pre-execution attempt.

R36 changes no scientific setting from R35. It uses the same outcome-selected
R34 goal indices 5 and 6, the same 32 episodes per goal, the same fresh reset
seeds, the same frozen R33 planner and executor, and zero task-time updates.
The repair only corrects the malformed telemetry-list assignment. It also
moves the exclusive attempt marker until after model, environment, executor,
configuration, and telemetry preflight have completed.

R36 remains a post-hoc diagnostic. Its 12,800 interactions are reported
separately and cannot replace the prospective R34 result of 7/9 acquired
goals. The hidden goal is used only by the evaluator; it is not supplied to
the planner, executor, or learned models.
