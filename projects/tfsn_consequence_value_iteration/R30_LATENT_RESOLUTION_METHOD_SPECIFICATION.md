# TF-SN R30 latent-resolution revision

R30 changes two acquisition definitions in frozen R74.  Every other R74
component—goal space, recorded graph, bridge construction, exact hub argmax,
link correction, reach-scale route correction, return controller, command
duration, and horizon formula—remains unchanged.

## Radius prior

Landing precision and reward observability are different quantities.  R30
therefore does not set the lower endpoint of the latent detection-radius prior
to the landing scale.  Given reward-free preparation trajectories in the
executor goal space \(\phi\), it computes

\[
\rho_{\min}=\frac{1}{2}\operatorname{median}_{t}
\lVert\phi(s_{t+1})-\phi(s_t)\rVert_2.
\]

The median includes every adjacent primitive transition.  There is no movement
mask, positive-displacement filter, task reward, benchmark success radius, or
environment-specific floor.  If this declared estimator is zero, the revision
is undefined for that preparation and fails rather than substituting another
scale.  The upper endpoint remains the exact diameter of recorded reachable
support.  The conditional prior remains log-uniform and the interval posterior
updates remain exact.

This is an operational observation-resolution prior, not a theorem that a
smaller reward region is physically impossible to detect.  The benchmark's
success radius remains evaluator-only.

## Landing-integrated hub coverage

Hubs remain one recorded node per occupied landing-scale cell; they are not
refined below the executor's measured landing precision \(\sigma\).  A hub is
valued over where an execution can land rather than as an exact point:

\[
\widetilde C_t(h)=\sum_g p_t(g)\,
\mathbb E_{x\sim\mathcal N(h,\sigma^2 I)}
\left[P(\rho\geq\lVert g-x\rVert_2\mid g,\mathcal D_t)\right].
\]

The Gaussian is the declared simple landing model.  Its expectation is
evaluated by the spherical-radial cubature rule: in a \(D\)-dimensional
executor goal space, the \(2D\) offsets are
\(\pm\sqrt D\,\sigma e_i\), each with weight \(1/(2D)\).  This rule reproduces
the Gaussian mean and covariance and introduces no quadrature count or
environment-specific setting.

Every primitive state still updates the latent posterior.  Landing integration
changes hub valuation only; it does not coarsen the evidence stream.

## Conformance and regression

R30 is a method revision.  It is adopted only if the exposed development
regressions are run on PointMaze's 24 goals and Gymnasium AntMaze's nine goals,
with acquisition reported by episode.  OGBench AntMaze Large hidden-goal
development uses freshly drawn held-out-validation goals; the five native
evaluation goals remain sealed.

No maze geometry, wall test, benchmark success radius, hidden goal, task
reward, or per-environment numerical threshold is an input to the planner.
