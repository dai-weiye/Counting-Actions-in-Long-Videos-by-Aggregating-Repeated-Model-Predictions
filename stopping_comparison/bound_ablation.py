"""Compare matched global and pair-specific safe margins on archived MAMC reports."""

import argparse
import csv
import json
from pathlib import Path
import sys

from compare import SOURCE, file_digest, load_items

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))
from exact_stopping import replay as rule


def global_stop(reports, options, candidates):
    # The score range for one report is its largest possible advantage for
    # any candidate over any other. Take the largest such range, including blank.
    ranges = []
    for report in (*options, None):
        scores = [rule.score(report, c) for c in candidates]
        ranges.append(max(scores) - min(scores))
    decrement = max(ranges)
    totals = dict.fromkeys(candidates, 0)
    seen = False
    for slot, report in enumerate(reports, 1):
        if report is not None:
            seen = True
            for c in candidates:
                totals[c] += rule.score(report, c)
        if seen:
            leader = max(candidates, key=totals.get)
            worst_loss = (len(reports) - slot) * decrement
            if all(totals[leader] - totals[c] >= worst_loss + int(c < leader)
                   for c in candidates if c != leader):
                return leader, slot
    if seen:
        raise AssertionError("A valid report must give a winner at the final slot")
    return None, len(reports)


def run(package):
    inputs = load_items(package, rule.SLOTS)
    split_sizes = {"dev_held_out": 103, "test": 60, "open_weight_held_out": 32, "open_weight_test": 60}
    sources = set(SOURCE.values()) | {"open_weight_test/official_counts.json",
              "exact_stopping/replay.py", "stopping_comparison/compare.py",
              "stopping_comparison/bound_ablation.py"}
    by_domain = {}
    for domain, suffix in (("fixed", ""), ("offered", "_offered")):
        source = f"exact_stopping/items{suffix}.csv"
        sources.add(source)
        with (package / source).open() as f:
            archived = {(r["split"], r["item_id"]): r for r in csv.DictReader(f)}
        summaries = {s: dict(n=0, global_calls=0, pairwise_calls=0,
                             pairwise_earlier=0, matches_four=0) for s in split_sizes}
        for split, item, options, _, reports in inputs:
            if split not in summaries:
                continue
            candidates = rule.ordered_counts(rule.CANDIDATES if domain == "fixed" else options)
            decision = rule.aggregate(reports, candidates)
            global_decision, global_calls = global_stop(reports, options, candidates)
            pair_decision, pair_calls = rule.count_sequential(options, reports, candidates)
            row = archived[split, item]
            expected = int(row["four_slot_count"]) if row["four_slot_count"] else None
            if not (global_decision == pair_decision == decision == expected
                    and int(row["used_calls"]) == pair_calls <= global_calls):
                raise AssertionError(f"Output or stopping slot mismatch for {domain}/{split}/{item}")
            summary = summaries[split]
            summary["n"] += 1
            summary["global_calls"] += global_calls
            summary["pairwise_calls"] += pair_calls
            summary["pairwise_earlier"] += int(pair_calls < global_calls)
            summary["matches_four"] += 1
        if {s: r["n"] for s, r in summaries.items()} != split_sizes:
            raise AssertionError("Incomplete cohort")
        by_domain[domain] = summaries
    return {"source_sha256": {p: file_digest(package / p) for p in sorted(sources)},
            "by_domain": by_domain}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, default=PACKAGE)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    payload = json.dumps(run(args.package), indent=2) + "\n"
    if args.out:
        args.out.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")
