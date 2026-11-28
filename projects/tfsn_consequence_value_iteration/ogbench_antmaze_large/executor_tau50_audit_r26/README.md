# R26 official-CRL tau=50 counterfactual

This is an executor-only audit, not a TF-SN method revision. It compares the
official 1M OGBench CRL checkpoint under two equal-primitive-budget chained
contracts:

- R21: 10 commands x 100 steps = 1000 steps.
- R26: 20 commands x 50 steps = 1000 steps.

The R26 command bank contains every exact 50-step held-out transition and uses
the same adaptive source matching as R21. The output reports command contact,
chain contact, and chain inversion beside the immutable R21 result. It does not
invent an automatic tradeoff threshold or authorize a preparation rebuild.

Run:

```bash
bash projects/tfsn_consequence_value_iteration/ogbench_antmaze_large/executor_tau50_audit_r26/run.sh run
```
