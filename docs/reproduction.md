# Reproduction guide

Run the commands below from the repository root with Python 3.11 or later.

## Offline replay

```sh
python -m pip install -r requirements.txt
python -B verify_all.py
```

The verifier checks the release hashes, recomputes study results with the bundled observations and compares its temporary outputs with the stored results. To inspect a single analysis, run its command below.

| Question | Command | Expected result |
| --- | --- | --- |
| Does each rival need its own bound? | `python -B stopping_comparison/bound_ablation.py --package .` | On all 60 DeepSeek test videos with fixed count candidates, a shared bound uses 229 reports and the per-rival bound uses 180. Both preserve the full output. |
| Which score weights give the same decision? | `python -B exact_stopping/weight_sensitivity.py` | With equal distance penalties, the three tested match bonuses give identical winners and stopping prefixes across the 42 observed option sets. |
| Can voting stop early on image questions? | `python -B mmbench_vote/replay.py` | For each model, all 924 winners match the four-rotation vote. Replay uses 2,653 LLaVA reports and 2,524 InternVL reports. |
| How did the development estimators compare? | `python -B reproduce.py --out metrics.json` | Reconstructs the parameter search, paired estimates, sampling controls and original predictions for all 206 development items. |
| Where did the six published baseline scores come from? | `python -B published_baselines/verify.py --package .` | Checks the six development and three available test scores against the source index. |

## Interpreting the cohorts

- **MLVU Action Count development.** The score was fitted on 103 of 206 development videos. On the other 103, the clipped first report and fixed integer MAMC each missed 24 counts, with 15 errors in common. The archived floating-point estimator uses a different tie behavior. [Fit and scoring details](../provenance/analysis_notes.md) · [Held-out errors](../held_out_errors/README.md)
- **MLVU Action Count test.** Each of the 60 videos has four recorded DeepSeek reports. A blank consumes a call. The fixed decoder scores counts 1 through 5. With the offered choices, it can also select 0 or 6 on questions that list them. The test script records both domains. [Test records](../external_eval/README.md) · [Policy comparisons](../stopping_comparison/README.md)
- **Frame selection.** On the same 200 development videos, the archived aggregate reached 78.5% against the best primary slot's 73.5%. For seeded draws those accuracies were 67.0% and 64.0%. The paired comparison between the two aggregates had 33 gains and 10 losses. Separate experiments collected matched fourth calls, repeated identical requests, and sampled six groups of four draws on 32 held-out videos. [Fourth-call control](../fourth_call/README.md) · [Repeatability](../repeatability/README.md) · [DeepSeek sampling groups](../seed_replication/README.md) · [Qwen sampling groups](../open_weight_seed/README.md)
- **MMBench English development.** The replay uses questions with four rotations and four distinct answer options. It restores the original option order before voting. The bundled histograms suffice for offline verification. Use `python -B mmbench_vote/replay.py --refetch` to rebuild them from the pinned public prediction workbooks. [Replay design and dataset sources](../mmbench_vote/README.md)

## Reconstruct an input or run inference

Install the optional client and video-decoding dependencies, then point the sampler at the development annotations and the matching MLVU video. This example prints the selected frame indices.

```sh
python -m pip install -r requirements-inference.txt
python inference_protocol.py --run full206_change --item count_0 \
  --annotations /path/to/4_count.json --video /path/to/count_0.mp4
```

Adding `--write-request payload.json` saves the reconstructed request, including its sampled images. To send one new request, set `MAMC_API_URL` to a compatible HTTPS chat-completions endpoint, set `MAMC_API_KEY` in your environment and add `--submit`. The command sends the question, options and sampled frames to the configured service and can incur charges. The original API used the `deepseek-flash` alias. For the 4-bit Qwen experiments, the study directories record the Apple Silicon MLX environment and checkpoint revision. [Data sources](data_sources.md) · [DeepSeek test protocol](../external_eval/README.md) · [Qwen test protocol](../open_weight_test/README.md)
