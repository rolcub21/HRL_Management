# R42 native OGBench AntMaze Large result

This record preserves the headline result of the post-sealed revised-method
evaluation declared by `NATIVE_R40_PROTOCOL_R42.json`.

- Method: frozen R40 stochastic first-arrival router with explicit unsupported
  endpoint mass assigned conservative value zero.
- Preparation seed: 0.
- Native tasks: OGBench AntMaze Large tasks 1 through 5.
- Evaluation: 50 independent episodes per task, 1,000 primitive steps per
  episode, online corrections reset before every episode.
- Success event: any post-step state within the evaluator-only 0.5 m radius.
- Success: 190 / 250 = 0.760.
- Per-task success: task 1, 0.90; task 2, 0.66; task 3, 0.84; task 4, 0.64;
  task 5, 0.76.
- Original R31 TF-SN result: 0.268.
- Direct CRL result on identical reset seeds: 0.780.
- Paired outcomes versus direct CRL: 152 both succeed, 38 R40 only, 43 direct
  only, and 17 both fail. The exact two-sided McNemar p-value is approximately
  0.657.
- The sealed hidden-goal panel was not loaded.

Evidence status: this is post-sealed revised-method evidence, not a prospective
sealed result. The native panel and its R31/R32 outcomes had already been
accessed before R40 was developed.

The complete local summary is stored at:

`projects/tfsn_consequence_value_iteration/results/ogbench_antmaze_large_r18/native_r40_seed0_r42/summary.json`

SHA-256 of that complete summary:

`9db22fce6fd309da587c0e785efe5a1b9c4d31aa14f6255a6f8cd43882d85d0b`
