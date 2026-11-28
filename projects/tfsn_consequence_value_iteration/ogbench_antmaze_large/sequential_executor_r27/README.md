# R27 sequential executor

R27 tests sequence-level goal-conditioned executor adaptation without altering
TF-SN or accessing the native OGBench evaluation tasks. The frozen official CRL
actor supplies the initial gait. A zero-initialized SAC residual receives the
current command and normalized time-to-boundary and optimizes sparse arrival
rewards across physical command boundaries.

The official CRL loss itself is not used for adaptation: it ignores scalar
rewards and therefore cannot optimize the declared sequence-return objective.
The exported Torch actor is checked numerically against 128 frozen JAX outputs
before training.

The curriculum is `2, 4, 8, 10, 20` commands, one 500k-step stage each. Every
stage is audited on the unchanged frozen R21 bank. Results are executor-only
development evidence.

Protocol v2 corrects a fail-closed startup defect in v1: v1 pointed training at
R24's empty from-scratch reach bank. No v1 checkpoint was produced. v2 freezes
all exact 100-step source-to-endpoint pairs in the reward-free OGBench training
split and retrieves the endpoint of the exact nearest recorded native state,
without a cutoff, shortlist, task reward, or maze geometry.
