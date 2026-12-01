# R36 first-arrival routing revision

## Scope

R36 changes only the supplied-goal and post-contact routing objective.  The
executor, reward-free preparation, recorded graph, model bridges, candidate
commands, pessimistic ensemble reduction, online destination-arrival
correction, command duration, and episode horizon are unchanged.

The deployed predecessor assigned a route the additive score

\[
F(x') + V_{h-1}(x'),
\]

where `F` is the goal landing field.  That quantity can exceed one and can
increase when a route repeatedly visits the same valuable region.  It is not
a probability of reaching the supplied goal.

## First-arrival value

R36 uses the probability of contacting the goal for the first time within the
remaining commands.  Conditional on arriving at an edge destination, its
backup is

\[
A(F,V) = F + (1-F)V.
\]

For an edge with connection probability `p`, failure retains the source-state
continuation, matching the reachability backup already used for acquisition
hubs:

\[
Q_h(s,e)=p_e A(F(s'),V_{h-1}(s'))
          +(1-p_e)V_{h-1}(s).
\]

The boundary condition is `V_0 = 0`, and the action reduction is an exact
maximum over the same candidates as before.  Every layer is therefore in
`[0,1]`.  The live candidate calculation uses the identical equation.  R51's
online posterior changes only `p_e`; it does not change the objective.

The same equation applies to direct positive-evidence candidates after hidden
goal contact.  Hidden-goal acquisition and its hub selection are not changed
by this component revision.

## Isolation contract

R36 must preserve all of the following:

- official OGBench CRL 1M seed-0 executor and checkpoint hash;
- R23 seed-0 reward-free preparation and artifact hashes;
- recorded and modeled link candidates, with no target shortcut added;
- pessimistic minimum across consequence-model members;
- sigma-generalized destination-arrival correction and its declared prior;
- `tau = 100`, `T = 1000`, and `H = T / tau = 10`;
- evaluator-only 0.5 m benchmark success radius.

No maze geometry, wall test, native task row, reward, or success radius is a
planner input.  Wall geometry remains diagnostic only.

## Development test

The first test reuses the already consumed R29 five-task development panel so
that only the backup changes.  It is not a fresh or sealed result.  The
predeclared regression gate is:

1. all five tasks remain successful in episode 1; and
2. every graph value and selected route score lies in `[0,1]`.

Passing this gate establishes isolation and preservation on the short
development routes.  It does not by itself establish improvement on the
already opened native OGBench panel.

