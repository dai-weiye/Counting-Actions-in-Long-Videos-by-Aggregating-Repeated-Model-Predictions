"""Measure four-report accuracy under fixed and uniformly random tie priorities."""

import argparse
from collections import Counter
from fractions import Fraction
from functools import cache
from importlib.util import module_from_spec, spec_from_file_location
from itertools import permutations
import json
from pathlib import Path

from compare import GROUPS, SOURCE, file_digest, load_items


PACKAGE = Path(__file__).resolve().parents[1]


def exact_maximizers(rule, reports, candidates):
    candidates = rule.ordered_counts(candidates)
    scores = {c: sum(rule.score(r, c) for r in reports) for c in candidates}
    if all(r is None for r in reports):
        return (), scores
    best = max(scores.values())
    return tuple(c for c in candidates if scores[c] == best), scores


def correctness_probability(maxima, gold):
    return Fraction(int(gold in maxima), len(maxima)) if maxima else Fraction(0)


def fraction_record(value):
    return {"fraction": str(value), "value": float(value)}


@cache
def check_uniform_priority(candidates, maxima):
    """Independently enumerate priority orders, never model reports or API calls."""
    winners = Counter(next(c for c in order if c in maxima) for order in permutations(candidates))
    total = sum(winners.values())
    if set(winners) != set(maxima) or any(Fraction(n, total) != Fraction(1, len(maxima)) for n in winners.values()):
        raise AssertionError("Uniform candidate priorities do not give uniform tied winners")


def summarize(rows):
    n = len(rows)
    answered = sum(bool(r["maximizers"]) for r in rows)
    tied = [r for r in rows if len(r["maximizers"]) > 1]
    unique = [r for r in rows if len(r["maximizers"]) == 1]
    lower = sum(r["smallest"] == r["gold"] for r in rows)
    upper = sum(r["largest"] == r["gold"] for r in rows)
    unique_correct = sum(r["smallest"] == r["gold"] for r in unique)
    expected = sum((correctness_probability(r["maximizers"], r["gold"]) for r in rows), Fraction(0))
    tied_correct_possible = sum(r["gold"] in r["maximizers"] for r in tied)
    if not unique_correct <= expected <= unique_correct + tied_correct_possible <= answered <= n:
        raise AssertionError("Expected correctness lies outside the attainable itemwise bounds")
    if lower != unique_correct + sum(r["smallest"] == r["gold"] for r in tied):
        raise AssertionError("Lower-priority differences extend beyond ties")
    if upper != unique_correct + sum(r["largest"] == r["gold"] for r in tied):
        raise AssertionError("Upper-priority differences extend beyond ties")
    return {
        "n": n,
        "answered": answered,
        "abstentions": n - answered,
        "unique_maximum_items": len(unique),
        "unique_maximum_correct": unique_correct,
        "tied_items": len(tied),
        "tied_items_with_gold_among_maxima": tied_correct_possible,
        "smallest": {"correct": lower, "accuracy_pct_all_items": 100 * lower / n},
        "largest": {"correct": upper, "accuracy_pct_all_items": 100 * upper / n},
        "uniform_random": {
            "expected_correct": fraction_record(expected),
            "expected_accuracy_pct_all_items": float(100 * expected / n),
        },
    }


def check_boundaries(rule):
    # Blanks abstain, a singleton candidate is deterministic, and a flat score
    # over several in-range candidates can have an interior gold maximizer.
    maxima, scores = exact_maximizers(rule, (None,) * 4, range(1, 6))
    if maxima or any(scores.values()) or correctness_probability(maxima, 3):
        raise AssertionError("Blank-only records must abstain with zero correctness")
    maxima, _ = exact_maximizers(rule, (6, None, None, None), (3,))
    if maxima != (3,) or correctness_probability(maxima, 3) != 1:
        raise AssertionError("Singleton candidates must have one maximizer")
    maxima, _ = exact_maximizers(rule, (0, 0, 6, 6), range(1, 6))
    if maxima != (1, 2, 3, 4, 5) or correctness_probability(maxima, 3) != Fraction(1, 5):
        raise AssertionError("Interior tied gold counts require their own probability")


def run(package):
    spec = spec_from_file_location("tie_audit_distance", package / "exact_stopping/replay.py")
    rule = module_from_spec(spec)
    spec.loader.exec_module(rule)
    check_boundaries(rule)
    inputs = load_items(package, rule.SLOTS)
    by_domain = {}
    for domain in ("fixed", "offered"):
        rows = []
        for split, item, options, gold, reports in inputs:
            if gold not in options or any(r is not None and (type(r) is not int or r not in options) for r in reports):
                raise ValueError(f"Unlisted count for {split}/{item}")
            candidates = rule.ordered_counts(rule.CANDIDATES if domain == "fixed" else options)
            maxima, scores = exact_maximizers(rule, reports, candidates)
            lower, upper = (maxima[0], maxima[-1]) if maxima else (None, None)
            if lower != rule.aggregate(reports, candidates):
                raise AssertionError("Smallest maximizer differs from the released scorer")
            if maxima:
                check_uniform_priority(candidates, maxima)
            if len(maxima) == 1 and not (lower == upper and correctness_probability(maxima, gold) == int(lower == gold)):
                raise AssertionError("Tie priorities changed a unique maximum")
            rows.append({
                "split": split, "item_id": item, "gold": gold,
                "reports": reports, "candidates": candidates,
                "scores": {str(c): value for c, value in scores.items()},
                "maximizers": maxima, "smallest": lower, "largest": upper,
                "uniform_correct_probability": fraction_record(correctness_probability(maxima, gold)),
            })
        cohorts = {name: summarize([r for r in rows if r["split"] in splits]) for name, splits in GROUPS.items()}
        for name, split in (("official_test_four_usable", "test"), ("open_weight_official_test_four_usable", "open_weight_test")):
            cohorts[name] = summarize([r for r in rows if r["split"] == split and all(v is not None for v in r["reports"])])
        frozen = json.loads((package / "stopping_comparison/results.json").read_text())
        for name in GROUPS:
            reference = frozen["by_domain"][domain][name]["fixed_4"]
            if (cohorts[name]["n"], cohorts[name]["answered"], cohorts[name]["smallest"]["correct"]) != (reference["n"], reference["answered"], reference["correct"]):
                raise AssertionError("Four-report decisions disagree with the frozen comparison")
        by_domain[domain] = {
            "cohorts": cohorts,
            "tied_items": [r for r in rows if len(r["maximizers"]) > 1],
            "abstaining_items": [{"split": r["split"], "item_id": r["item_id"]} for r in rows if not r["maximizers"]],
        }
    sources = set(SOURCE.values()) | {
        "open_weight_test/official_counts.json", "exact_stopping/replay.py",
        "stopping_comparison/compare.py", "stopping_comparison/results.json",
        "stopping_comparison/tie_sensitivity.py",
    }
    return {
        "source_sha256": {rel: file_digest(package / rel) for rel in sorted(sources)},
        "slot_order": rule.SLOTS,
        "record_count": len(inputs),
        "uniform_random_definition": "Uniformly permute candidate priority before inference and hold that order fixed across prefixes; each final maximizer then has probability 1 / number_of_maximizers.",
        "estimand": "Expected four-report accuracy over random priorities, computed analytically with rational arithmetic; no stopping-cost measurement or new model inference.",
        "by_domain": by_domain,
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
