# FetchPush R38 reporting freeze

This is a post-result semantic clarification.  It does not alter the frozen
R38 protocol, panel, seed summaries, aggregate, estimands, or hashes, and it
does not create a new confirmatory endpoint.

The field stored as `mean_end_to_end_success` averages all 72 goal/episode
cells within each preparation seed.  It therefore includes the unsuccessful
search episodes that precede first acquisition.  In the paper it must be
labelled **mean per-episode success during acquisition**.  Its equal-seed mean
is 54.6% with a sample standard deviation of 9.5 percentage points.  It is an
anytime-performance and acquisition-latency statistic, not TF-SN's capacity
after a goal has been learned.

The frozen confirmatory headline remains **final acquisition coverage**:
6/9, 7/9, and 8/9 for preparation seeds 0, 1, and 2, respectively.  The
equal-seed mean is 77.8%, with a sample standard deviation of 11.1 percentage
points.  The last-episode success rates happen to have the same three values;
that terminal view is descriptive and does not replace the frozen headline.

The appropriate learned-return statistic is **return reliability after
acquisition**.  Its seed-level task means are 100.0%, 96.4%, and 98.0%, giving
an equal-seed mean of 98.1% and sample standard deviation of 1.8 percentage
points.  This statistic is conditional, not an unconditional capacity claim.
It is defined for 18 of the 21 acquired goal-seed cells.  Three goals were
first acquired in episode eight and therefore had no later return episode.

The permitted concise summary is:

> Across three TF-SN preparation seeds, final acquisition coverage was 77.8%
> (sample SD 11.1 percentage points). Return reliability after acquisition was
> 98.1% (sample SD 1.8 points) over seed-level task means, with 18 of 21
> acquired goal-seed cells eligible for a later return trial. Mean per-episode
> success during the full acquisition window was 54.6% (sample SD 9.5 points)
> and is an anytime acquisition statistic, not a capacity measure.

With only three preparation seeds, no confidence interval or hypothesis test
is reported.  All three preparations share one executor checkpoint, so this
is preparation-seed robustness rather than executor-training-seed robustness.
