# Counting errors on the held-out development videos

Table 4 and Figure 4 compare the first uniform report with the four-report archived MAMC prediction for the 103 held-out MLVU development questions. Both use the same reference counts. A correction changes a wrong first answer to a correct one. An introduced error changes a correct first answer to a wrong one. The final error direction compares the aggregated count with the reference count.

The script applies the original grid and split from the package's `reproduce.py`. It sorts the 206 video filenames lexicographically and permutes them with NumPy generator seed zero. It selects the parameters on the first 103 indices, preserving the original grid order on ties, and verifies the recomputed left-to-right binary64 predictions against all 206 archived counts. All reported errors and strata in this folder use the remaining 103 indices. The original all-development statistics remain in the top-level replay.

Run from the repository root with Python and NumPy.

```sh
python -B held_out_errors/analyze.py --csv data/action_count.csv --out-dir held_out_replay
cmp held_out_replay/results.json held_out_errors/results.json
cmp held_out_replay/items.csv held_out_errors/items.csv
cmp held_out_replay/direction_audit.json held_out_errors/direction_audit.json
```

`results.json` gives the overall and stratified rates, paired transitions, exact two-sided McNemar test, bootstrap difference interval and figure bar heights. The default percentile interval resamples 103 paired outcomes with replacement in each of 200,000 draws using seed zero. `items.csv` records all 103 questions, their four reports, the aggregate, error direction and absolute error. The `difference` fields subtract the first-call metric from the archived four-report metric. Accuracy and undercount and overcount rate differences are in percentage points.

`direction_audit.json` groups Figure 4 errors by the four reported counts. In five of 16 undercounts every report fell below the reference, in one the reports fell on both sides without matching it, and in ten at least one report matched it. Of five overcounts, two had four reports above the reference and three had a matching report. These categories use reported counts. Identifying a missed action occurrence would require event-level predictions.

The audit also joins all 103 videos by ID to the [fixed-candidate replay](../exact_stopping/items.csv). It checks the early and full integer decisions for each video. Both give 20 undercounts, 79 correct counts and four overcounts. Figure 4 uses the archived floating-point decoder; its totals above summarize that separate estimator.
