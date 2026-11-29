"""Check how the exact-match bonus affects winners and earliest safe stops."""

import argparse
import json
from collections import defaultdict
from functools import lru_cache
from itertools import product
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULT_PATH = Path(__file__).with_suffix(".json")
BONUSES = (1, 2, 3)
DISTANCE_COST = 4
BUDGET = 4


def option_sets():
    choices = set()
    for path, key in (("fourth_call/options.json", "candidates"),
                      ("open_weight_test/cohort.json", "options")):
        rows = json.loads((ROOT / path).read_text())
        for row in rows:
            options = row.get(key) or row["candidates"]
            choices.add(tuple(sorted(map(int, options))))
    return sorted(choices)


@lru_cache(maxsize=None)
def winners(reports, candidates):
    """Return winners for three bonus values, with smaller counts first on ties."""
    if not reports:
        return (None,) * len(BONUSES)
    distances = [sum(abs(r - c) for r in reports) for c in candidates]
    hits = [reports.count(c) for c in candidates]
    return tuple(
        candidates[max(range(len(candidates)),
                       key=lambda i: -DISTANCE_COST * distances[i] + bonus * hits[i])]
        for bonus in BONUSES
    )


def observed(sequence):
    # Symmetric additive scores ignore the order of the nonblank reports.
    return tuple(sorted(r for r in sequence if r is not None))


def audit_domain(sets, domain):
    totals = dict(option_sets=len(sets), full_sequences=0, nonempty_prefixes=0,
                  full_winner_disagreements=0, prefix_winner_disagreements=0,
                  completion_set_disagreements=0, earliest_stop_disagreements=0)
    for options in sets:
        candidates = tuple(range(1, 6)) if domain == "fixed" else options
        outcomes = options + (None,)
        completions = defaultdict(lambda: tuple(set() for _ in BONUSES))
        for sequence in product(outcomes, repeat=BUDGET):
            result = winners(observed(sequence), candidates)
            totals["full_sequences"] += 1
            totals["full_winner_disagreements"] += len(set(result)) > 1
            for t in range(1, BUDGET + 1):
                for possible, winner in zip(completions[sequence[:t]], result):
                    possible.add(winner)
        totals["nonempty_prefixes"] += len(completions)
        for prefix, possible in completions.items():
            totals["prefix_winner_disagreements"] += (
                len(set(winners(observed(prefix), candidates))) > 1
            )
            totals["completion_set_disagreements"] += any(s != possible[0] for s in possible)
        for sequence in product(outcomes, repeat=BUDGET):
            stops = [next(t for t in range(1, BUDGET + 1)
                          if len(completions[sequence[:t]][i]) == 1)
                     for i in range(len(BONUSES))]
            totals["earliest_stop_disagreements"] += len(set(stops)) > 1
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="regenerate the checked-in result")
    args = parser.parse_args()
    sets = option_sets()
    results = {
        "four_call_budget": BUDGET,
        "symmetric_distance_cost": DISTANCE_COST,
        "exact_match_bonuses": list(BONUSES),
        "tie_priority": "smaller count",
        "by_domain": {domain: audit_domain(sets, domain) for domain in ("fixed", "offered")},
    }
    serialized = json.dumps(results, indent=2, sort_keys=True) + "\n"
    if args.write:
        RESULT_PATH.write_text(serialized)
    elif RESULT_PATH.read_text() != serialized:
        raise SystemExit("Stored weight-sensitivity results differ from the exhaustive replay")
    print(serialized, end="")


if __name__ == "__main__":
    main()
