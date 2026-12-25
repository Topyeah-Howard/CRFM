# Multi-candidate delayed confirmation

Use the six Objectron cup clips and local return_space.py caches from RETURN_SPACE.md. From Scenes export PYTHONPATH=../../.. and OPENBLAS_NUM_THREADS=1. Run delayed_cache.py, delayed_rank.py and delayed_reject.py in order. Keep the derived event caches local.

The previous appearance and position ranker is reproduced first. Additional immediate features compare the returning candidate to the last query via a direct frame-to-frame homography and a round-trip-checked reverse LK trajectory. They use no frames after candidate generation. The immediate ranker shortlists up to five candidates. Later views are sampled every five native frames up to +30. All candidates are tracked for reuse in training and absence tests, but decisions cannot promote anyone outside the original shortlist. The associated AR coordinates and identifiers from future observations are not used to continue trajectories. The benchmark still uses AR points to define events, query and gallery coordinates, and answer labels.

Each horizon averages log-scaled appearance and motion evidence across observed views. A failed track uses its initial feature vector. Events without enough remaining frames keep the immediate decision. Weights are fitted separately per horizon using five other clips. The fixed weights diagnostic applies the immediate fit at every horizon. Columns are previous baseline, new immediate model, then delays of 5, 10, 15 and 30 frames. Rescues and losses are relative to the new immediate decision. A separate row includes only events with the complete 30-frame window. Clip counts are correlated observations on prior development data, not independent trials.

The separate missing-candidate check uses three training videos and two calibration videos per held-out clip. Remove the true candidate before shortlisting and set the rejection threshold at the 95th percentile of absent score gaps on the calibration split. The log lists pairs for immediate and +5 decisions for total accepted with truth present, correct accepted, and false accepts with truth absent. This models missing matches, not a known physical occlusion.

No change to deployed tracking or CR-Loop.

delayed_pool.py reports cumulative correct candidate inclusion at each shortlist size for the immediate model. Inclusion is an upper bound, not achieved identification accuracy.
