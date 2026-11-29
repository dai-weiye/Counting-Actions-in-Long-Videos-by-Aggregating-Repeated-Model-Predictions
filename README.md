# Counting Actions in Long Videos by Aggregating Repeated Model Predictions

MAMC combines repeated counts from a video model. After each call, it checks how much each rival count could gain from the remaining reports. It stops as soon as every legal completion gives the same decision. On 60 MLVU Action Count test videos, replay used **180 of 240 DeepSeek calls** and recovered all 59 counts and the one abstention from the full protocol.

## Reproduce the experiments

Use Python 3.11 or later. From the repository root, run

```sh
python -m pip install -r requirements.txt
python -B verify_all.py
```

After dependency installation the verifier runs offline on CPU. It reads the bundled records, checks their hashes and replays the experiments. A successful run ends with `All offline checks passed.` For individual experiments and fresh inference, see the [reproduction guide](docs/reproduction.md).

## Try one video

On MLVU test item `AC_8`, the first two reports are both 3. The four-call rule could still return 1 or 3. The third report, 4, settles the count at 3 regardless of the fourth report.

```python
from exact_stopping.replay import count_sequential

options = [1, 5, 4, 3, 6, 0]
count, calls = count_sequential(options, [3, 3, 4], candidates=range(1, 6))
print(count, calls)  # 3 3
```

Pass a callable in place of the list to obtain each report on demand. It receives the slot name and returns a count or `None` for a missing answer. The fixed decoder scores counts 1 through 5 and breaks ties toward the smaller count. Pass `candidates=options` to score the question's listed choices. [Stopping rule and exhaustive check](exact_stopping/README.md)

## Replay results

| Dataset and scoring rule | Full budget | Reports used | Full-budget decisions recovered |
| --- | ---: | ---: | ---: |
| MLVU Action Count test, DeepSeek, distance score with a shared bound | 240 | 229 | 60/60 |
| MLVU Action Count test, DeepSeek, distance score with a bound for each rival | 240 | 180 | 60/60 |
| MMBench English development, LLaVA-v1.5-7B, vote across option rotations | 3,696 | 2,653 | 924/924 |
| MMBench English development, InternVL-Chat-V1-5, vote across option rotations | 3,696 | 2,524 | 924/924 |

Agreement measures whether stopping early preserves the full protocol's answer. On MLVU, full-budget and exact MAMC each counted 33 of 60 videos correctly. The MMBench replay measures agreement with a four-rotation vote using a fixed tie order. [MLVU bound comparison](stopping_comparison/bound_ablation.json) · [MMBench protocol and results](mmbench_vote/README.md)

The [data source guide](docs/data_sources.md) identifies the numeric records, dataset revisions and model checkpoints. Original project code is available under the [MIT license](LICENSE). [Third-party notices](THIRD_PARTY_NOTICES.md)
