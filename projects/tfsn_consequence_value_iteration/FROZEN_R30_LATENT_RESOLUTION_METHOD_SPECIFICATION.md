# Frozen TF-SN latent-resolution specification

This file freezes method revision `tfsn_frozen_latent_resolution_r30_v1`.
It is a complete specification by composition: all definitions in
`FROZEN_R74_METHOD_SPECIFICATION.md` remain normative except for the two
replacements below.  The frozen SHA-256 of that base specification is
`32e1da229df4b2bf2e3c1c0a85411272766e0c50a0ed282a536212582fb54f69`.
The development addendum from which these replacements were tested is
`R30_LATENT_RESOLUTION_METHOD_SPECIFICATION.md`, frozen at SHA-256
`bf089d0400d87640f07acd5a3f367108e066e72c7f827458934eae6b25ae87e0`.

## Replacement 1: lower endpoint of the latent contact-radius prior

Replace `rho_min = sigma` in section 4 of the R74 specification by

```text
rho_min = 0.5 median_t ||phi(s_(t+1)) - phi(s_t)||_2.
```

The median is evaluated over every adjacent primitive transition in the
reward-free preparation for that preparation seed.  There is no movement
mask, positive-displacement filter, benchmark success radius, task reward,
environment-specific floor, or fallback.  A non-positive result invalidates
the preparation.  `rho_max` remains the exact Euclidean diameter of recorded
reachable support and the conditional radius prior remains log-uniform.

## Replacement 2: landing-integrated hub coverage

Replace point evaluation of hub coverage in section 4 by

```text
C_t(h) = sum_g p_t(g)
         E_(x ~ N(h, sigma^2 I))[
           P(rho >= ||g-x||_2 | g, history)
         ].
```

The expectation uses the spherical-radial cubature rule.  In executor goal
dimension `D`, its `2D` equally weighted offsets are
`+/- sqrt(D) sigma e_i`.  Thus its size is derived from the executor goal
space; it is not a numerical setting selected per environment.  Hubs remain
one recorded node per occupied `sigma` cell, and every primitive state still
updates the exact interval posterior.

## Unchanged preparation and control definitions

The reward-free collection law, consequence model, graph, bridges, reach
covariance, exact hub argmax, supplied-goal router, link correction,
reach-scale route correction, command duration `tau = 100`, and horizon
formula `H = T/tau` are unchanged.  In particular, aligned collection keeps
the frozen R74 all-negative acquisition controller used by OGBench seed 0;
the two replacements above govern deployed hidden-goal inference and do not
retroactively change the collection policy across preparation seeds.

No hidden goal, maze geometry, benchmark success radius, native task row,
oracle route, or task gradient is a planner or preparation input.  The
executor goal space remains the domain adapter's only task-space definition.

## Evidence boundary

The five held-out-validation OGBench goals evaluated under R30 are consumed
development evidence.  They are not confirmation evidence.  The five native
OGBench tasks and the prospective hidden-goal comparison panel remain sealed
until their separately frozen evaluation protocols are executed.

The settings freeze does not assert completion of the PointMaze 24-goal and
Gymnasium AntMaze nine-goal regressions.  Those remain separately reportable
development regressions and cannot be silently inferred from this freeze.
