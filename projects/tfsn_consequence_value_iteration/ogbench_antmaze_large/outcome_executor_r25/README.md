# R25: potential-shaped outcome-aligned executor

R25 is a new from-scratch executor revision. It does not resume R24. It keeps
R24's chained command collection, empirical reach targets, hindsight copies,
terminal arrival-times-mobility outcome, SAC configuration, sigma, checkpoint
schedule, and frozen R21 audit gate.

Its only algorithmic change is the potential-based primitive reward

`F(s, s') = gamma * Phi(s') - Phi(s)`, where
`Phi(s) = -||xy(s) - goal|| / sigma`.

Each command is stored as one replay episode. The final transition therefore
uses the potential of an absorbing terminal state, exactly zero. Consequently,
the discounted shaping return over a command is always `-Phi(s_0)`, independent
of the actions. Shaping changes temporal credit assignment without changing
which policy maximizes R24's terminal outcome.

Run preflight and tests with:

```bash
bash projects/tfsn_consequence_value_iteration/ogbench_antmaze_large/outcome_executor_r25/run.sh verify
```

Start the separate 500k development run with:

```bash
bash projects/tfsn_consequence_value_iteration/ogbench_antmaze_large/outcome_executor_r25/run.sh train-500k
```

Then audit it on the unchanged frozen bank:

```bash
bash projects/tfsn_consequence_value_iteration/ogbench_antmaze_large/outcome_executor_r25/run.sh audit-500k
```
