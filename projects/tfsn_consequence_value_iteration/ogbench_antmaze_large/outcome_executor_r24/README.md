# R24 outcome-aligned chained executor

R24 is executor development evidence only. It does not access OGBench native
evaluation goals and it does not change the frozen TF-SN planner.

The executor receives a new command every 100 primitive steps without a
physical reset. Command `i` is labeled only after command `i+1` ends:

`arrival_i within sigma * next-command displacement above sigma`.

All intermediate rewards are zero. One exact hindsight copy replaces the
target with command `i`'s achieved endpoint. The final command of each physical
chain is censored because it has no successor from which mobility can be
observed. The policy input is the native 29D observation, relative XY command,
and normalized command time remaining.

The command target bank starts empty. A worker with no positive-mass target
uses random actions and contributes a hindsight-only source/endpoint pair.
Thereafter every target comes from a 100-step transition executed by this
walker; new transitions are appended continuously. Both realized and currently
requested advance are weighted continuously at sigma, so a previously moving
transition cannot turn into a no-op command. The OGBench reward-free dataset
supplies reset support and coordinate normalization only, so an older walker
cannot dominate the reach curriculum.

`sigma` is not hand-set and no TF-SN preparation artifact is required. Before
R24 training, the official 1M CRL reference executor is executed afresh on the
pre-existing frozen R21 adaptive-reach support, using a new seed schedule that
was declared before execution. The resulting endpoint-minus-command residuals
are fit with the exact mixture settings frozen by TF-SN: three ensemble members,
five components, 3x256 hidden layers, 200 epochs, batch 256, learning rate
0.0003, 10% validation, and a 1e-4 standard-deviation floor.

For each ensemble member, the landing mode is the component whose mean residual
has minimum squared Euclidean norm. No minimum weight or separation is required.
An exact tie is resolved by `(squared norm, mean x, mean y, original component
index)`. Sigma is the mean radial scale of those three selected components. It
therefore measures precision conditional on landing instead of averaging wall,
stall, and navigation-failure modes into the threshold. This reference threshold
stays fixed through every R24 checkpoint. Later TF-SN preparation independently
measures the selected R24 executor's own landing scale.

The reference calibration uses many distinct held-out state-command pairs.
Exact repetition is deliberately not used: the reference policy is deployed
deterministically in deterministic MuJoCo dynamics, so exact repeats would have
zero spread. The calibration bank, executor hash, estimator, and numerical
settings are frozen in `SIGMA_CALIBRATION_PROTOCOL_V3.json` before the residual
artifact is produced.

The rejected v2 unconditional-mixture record and residual artifact remain on
disk as diagnosis evidence. V3 uses distinct artifact paths and cannot consume
them.

No expensive command is launched automatically. R24 is independent of R23:

```bash
bash projects/tfsn_consequence_value_iteration/ogbench_antmaze_large/outcome_executor_r24/run.sh compile
bash projects/tfsn_consequence_value_iteration/ogbench_antmaze_large/outcome_executor_r24/run.sh status
```

```bash
bash projects/tfsn_consequence_value_iteration/ogbench_antmaze_large/outcome_executor_r24/run.sh freeze-sigma
bash projects/tfsn_consequence_value_iteration/ogbench_antmaze_large/outcome_executor_r24/run.sh verify
bash projects/tfsn_consequence_value_iteration/ogbench_antmaze_large/outcome_executor_r24/run.sh train-500k
bash projects/tfsn_consequence_value_iteration/ogbench_antmaze_large/outcome_executor_r24/run.sh audit-500k
```

The 500k request is saved at 512k, the first full 16-environment physical-chain
boundary. Continue only if the frozen R21 gate fails:

```bash
bash projects/tfsn_consequence_value_iteration/ogbench_antmaze_large/outcome_executor_r24/run.sh resume-1m
bash projects/tfsn_consequence_value_iteration/ogbench_antmaze_large/outcome_executor_r24/run.sh audit-1m
```

The same enforced stopping rule controls the 2M and 5M modes.
