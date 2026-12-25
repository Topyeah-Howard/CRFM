# Selective confirmation after a return

Use TRUSTED.md and DELAYED.md caches. In Scenes export PYTHONPATH=../../.. and OPENBLAS_NUM_THREADS=1, then run python pending.py and python pending.py --frozen. The latter keeps initial scores and candidate order while still checking visual track survival. This is an experimental frontend evaluation, not a production state store.

Reuse the immediate leave-one-video-out ranker and nested reliability model. AR projections and IDs define query events, gallery coordinates, labels and scoring. Future trajectories use images only. The top candidate wins an initial claim if its score reaches 0.5 and a stronger query has not claimed it. Keep confirmed identities locked. Defer other queries with scores at least 0.1 and leave lower scores unknown.

For pending queries require the same winner at two consecutive horizons among +5, +10, +15 and +30 frames. The candidate must have been in the original top five and must still be tracked. Require both scores to clear the tested threshold and keep the winning assignment unique. Each horizon averages accumulated features, so successive decisions are correlated. The scorer was fitted for immediate input. Scores are not calibrated probabilities. A track with no future frames cannot earn confirmation.

For each threshold the time row includes original and additional decisions. Each delay tuple lists frames, additions and correct additions. Instant rows show the same cutoff without waiting. The same-budget diagnostic selects as many additional claims from eligible pending queries by initial score alone, pooled across videos. It is a retrospective comparison, not an online threshold.

In 509 shared-gallery tests remove one true candidate before ranking and rerun decisions. FalseAccept counts forced or mistaken acceptance of the missing identity. Collateral events count trials where at least one other originally correct match is no longer correct. Losses include abstentions. These are different risks. No estimate of real absence prevalence, semantic occlusion, or optical flow accuracy is possible from this test. Repeated pilot data and exploratory thresholds limit generalization.
