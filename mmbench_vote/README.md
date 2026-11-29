# Voting over four MMBench option rotations

This post hoc image question answering experiment tests exact stopping on four reports from the same model. MMBench's CircularEval rotates the displayed options and requires the model to answer correctly in every rotation. Our endpoint is the winner of a four-report vote over the underlying answer options. The call totals measure reports consumed in replay. [MMBench, ECCV 2024](https://doi.org/10.1007/978-3-031-72658-3_13) · [Official evaluation protocol](https://github.com/open-compass/MMBench)

## Predictions and question selection

The model responses come from VLMEvalKit's public English MMBench evaluation records. We used the original LLaVA-v1.5-7B entry and the InternVL-Chat-V1-5 entry. Both workbooks are pinned to revision `c29391cf912cae8dd2a7579e02ba1f7cd7ed9e8a`; `replay.py` checks each file's SHA-256 before parsing. [LLaVA-v1.5, CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/html/Liu_Improved_Baselines_with_Visual_Instruction_Tuning_CVPR_2024_paper.html) · [LLaVA workbook](https://huggingface.co/datasets/VLMEval/OpenVLMRecords/blob/c29391cf912cae8dd2a7579e02ba1f7cd7ed9e8a/mmeval/llava_v1.5_7b/llava_v1.5_7b_MMBench.xlsx) · [InternVL workbook](https://huggingface.co/datasets/VLMEval/OpenVLMRecords/blob/c29391cf912cae8dd2a7579e02ba1f7cd7ed9e8a/mmeval/InternVL-Chat-V1-5/InternVL-Chat-V1-5_MMBench_DEV_EN.xlsx)

1. Use the 4,329 English development rows per model. Group by the archive index modulo 1,000,000. The quotient orders the rotations. There are 89 two-pass groups, 149 three-pass groups and 926 four-pass groups. Select all four-pass groups. Two have duplicate answer texts, making text-based matching ambiguous. The remaining 924 questions form the common cohort.
2. Confirm that the item ID and question agree across the four passes, each option list rotates the original list right by the pass index, and the annotated correct answer text stays the same. Map each predicted letter to its displayed option text, then to that text's position A through D in the first pass. The SHA-256 digest of the ordered IDs, questions, original options and gold texts must agree between models.
3. Count one vote per valid report, with ties resolved in original option order. Treat a missing response or any string other than a single A, B, C or D after stripping whitespace as a blank. Four blanks yield abstention. Every selected report was parseable.
4. After each pass, subtract the number of remaining reports from the leader's vote margin against each rival. Stop when this margin is positive for every rival preferred on ties and nonnegative for every other rival. Gold labels enter only the final accuracy and integrity checks. The offline verifier checks the stopping rule at all 781 prefixes, including the empty prefix, by enumerating every completion in A, B, C, D and blank.

## Results

| Archive model | Questions | Full reports | Early reports | Unchanged winners | Correct, full and early |
|---|---:|---:|---:|---:|---:|
| LLaVA-v1.5-7B | 924 | 3,696 | 2,653 | 924 | 719 |
| InternVL-Chat-V1-5 | 924 | 3,696 | 2,524 | 924 | 808 |

## Reproduction

Run the following command from the repository root.

```sh
python3 -B mmbench_vote/replay.py
```

The default run needs only the Python standard library. It checks all legal prefixes and recomputes the cohort totals, stopping stages, decision matches and accuracy in `results.json` from `histograms.json`. For each four-character report sequence, the four histogram entries count questions with canonical gold A, B, C and D.

Add `--refetch` to download the two pinned public workbooks into memory, check their hashes and reconstruct the aggregates directly from the archived predictions. The bundled histograms record aggregate frequencies for each report sequence and gold option.
