"""Replay the earliest exact vote and distance decisions on saved four-call traces."""

import argparse
from collections import Counter
from functools import partial
from itertools import product
import json
from pathlib import Path
import sys

from compare import GROUPS, load_items

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))
from exact_stopping import replay as distance


def vote(reports, candidates, first_seen):
    counts = Counter(report for report in reports if report is not None)
    if not counts:
        return None
    if first_seen:
        # All reports are offered options. Counter retains encounter order on ties.
        return counts.most_common(1)[0][0]
    # A numeric report outside the fixed range casts zero votes for every candidate.
    # Candidates are in ascending order, including when all vote counts are zero.
    return max(candidates, key=lambda candidate: counts[candidate])


def exact_by_completion(reports, options, decide):
    """Return the first prefix for which all allowed suffixes give one decision."""
    alphabet = (*options, None)
    for used in range(1, len(reports) + 1):
        prefix = reports[:used]
        prediction = decide(prefix)
        remaining = product(alphabet, repeat=len(reports) - used)
        if all(decide(prefix + suffix) == prediction for suffix in remaining):
            if prediction != decide(reports):
                raise AssertionError("Certified decision differs from the full rule")
            return prediction, used
    raise AssertionError("A complete sequence has a unique decision")


def replay_item(options, reports):
    offered = tuple(sorted(options))
    results = {
        "vote_first_offered": exact_by_completion(
            reports, offered, partial(vote, candidates=offered, first_seen=True)
        )
    }
    for domain, candidates in (("fixed", distance.CANDIDATES), ("offered", offered)):
        results[f"vote_lower_{domain}"] = exact_by_completion(
            reports, offered, partial(vote, candidates=candidates, first_seen=False)
        )
        decision = distance.count_sequential(offered, reports, candidates)
        enumerated = exact_by_completion(
            reports, offered, partial(distance.aggregate, candidates=candidates)
        )
        if decision != enumerated:
            raise AssertionError("Distance certificate disagrees with suffix enumeration")
        results[f"distance_{domain}"] = decision
    return results


def summarize(items):
    policies = {}
    for name in items[0]["rules"]:
        results = [row["rules"][name] for row in items]
        policies[name] = {
            "calls": sum(used for _, used in results),
            "answered": sum(prediction is not None for prediction, _ in results),
            "correct": sum(result[0] == row["gold"] for result, row in zip(results, items)),
        }
    comparisons = {}
    for voter, reference in (
        ("vote_first_offered", "distance_fixed"),
        ("vote_lower_fixed", "distance_fixed"),
        ("vote_lower_offered", "distance_offered"),
    ):
        pairs = [(row["rules"][voter], row["rules"][reference]) for row in items]
        comparisons[f"{voter}_vs_{reference}"] = {
            "different_decisions": sum(v[0] != d[0] for v, d in pairs),
            "different_stops": sum(v[1] != d[1] for v, d in pairs),
        }
    return {"n": len(items), "policies": policies, "paired": comparisons}


def audit_errors(items):
    first = {r["id"] for r in items if r["fixed_one"] != r["gold"]}
    four = {r["id"] for r in items if r["fixed_four"] != r["gold"]}
    early = {r["id"] for r in items if r["rules"]["distance_fixed"][0] != r["gold"]}
    if early != four:
        raise AssertionError("The exact-stop error list differs from the four-call list")
    return {
        "n": len(items),
        "fixed_one_errors": len(first),
        "fixed_four_errors": len(four),
        "shared_errors": len(first & four),
        "only_fixed_four": sorted(four - first),
        "only_fixed_one": sorted(first - four),
        "exact_stop_matches_entire_four_call_error_list": True,
    }


def run(package):
    rows = []
    for split, item, options, gold, reports in load_items(package, distance.SLOTS):
        if gold not in options or any(r is not None and r not in options for r in reports):
            raise ValueError(f"Unlisted count for {split}/{item}")
        rows.append({
            "split": split, "id": item, "gold": gold,
            "fixed_one": distance.aggregate(reports[:1]),
            "fixed_four": distance.aggregate(reports),
            "rules": replay_item(options, reports),
        })
    return {
        "slot_order": distance.SLOTS,
        "cohorts": {
            name: summarize([r for r in rows if r["split"] in splits])
            for name, splits in GROUPS.items()
        },
        "held_out_error_audit": audit_errors([r for r in rows if r["split"] == "dev_held_out"]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, default=PACKAGE, help="extracted release directory")
    parser.add_argument("--out", type=Path, help="optional output JSON, default stdout")
    args = parser.parse_args()
    payload = json.dumps(run(args.package), indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")
