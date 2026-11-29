"""Replay canonical four-option voting on published MMBench model outputs."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import io
import itertools
import json
from pathlib import Path
import urllib.request
import xml.etree.ElementTree as ET
import zipfile


ROOT = Path(__file__).resolve().parent
CHOICES = "ABCD"
BLANK = "-"
REVISION = "c29391cf912cae8dd2a7579e02ba1f7cd7ed9e8a"
BASE = f"https://huggingface.co/datasets/VLMEval/OpenVLMRecords/resolve/{REVISION}/mmeval/"
SOURCES = {
    "llava_v1.5_7b": (
        "llava_v1.5_7b/llava_v1.5_7b_MMBench.xlsx",
        "146f7aba8ea62c196eb148d08e74865ccec3c534b2f5d8f62283a0653d0c1609",
    ),
    "InternVL-Chat-V1-5": (
        "InternVL-Chat-V1-5/InternVL-Chat-V1-5_MMBench_DEV_EN.xlsx",
        "8526933eaf9b23dc1214d7bd7d472c6e8f50fbdc20396986b6b5ffb51f8a5a08",
    ),
}
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def sheet_rows(workbook):
    with zipfile.ZipFile(io.BytesIO(workbook)) as z:
        strings = ["".join(item.itertext()) for item in ET.fromstring(z.read("xl/sharedStrings.xml"))]
        sheet = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
    header = None
    for row in sheet.iter(NS + "row"):
        decoded = {}
        for cell in row.iter(NS + "c"):
            col = cell.attrib["r"].rstrip("0123456789")
            val = cell.findtext(NS + "v", default="")
            decoded[col] = strings[int(val)] if cell.get("t") == "s" else val
        if header is None:
            header = decoded
        else:
            yield {header[k]: val for k, val in decoded.items()}


def from_workbook(model, workbook):
    if hashlib.sha256(workbook).hexdigest() != SOURCES[model][1]:
        raise ValueError(f"{model}: source checksum mismatch")
    groups = defaultdict(dict)
    for row in sheet_rows(workbook):
        if row["split"] != "dev":
            continue
        turn, item = divmod(int(row["index"]), 1_000_000)
        if turn in groups[item]:
            raise ValueError(f"Repeated item/rotation: {item}, {turn}")
        groups[item][turn] = row

    hist = defaultdict(lambda: [0] * 4)
    cohort = hashlib.sha256()
    duplicate_options = 0
    group_sizes = Counter(map(len, groups.values()))
    for item, group in sorted(groups.items()):
        if len(group) != 4:
            continue
        if set(group) != {0, 1, 2, 3}:
            raise ValueError(f"Incomplete four-rotation group: {item}")
        first = group[0]
        original = tuple(first[k] for k in CHOICES)
        if any(not option.strip() for option in original):
            raise ValueError(f"Empty option: {item}")
        if len(set(original)) != 4:
            duplicate_options += 1
            continue
        label = first[first["answer"]]
        sequence = ""
        for t in range(4):
            row = group[t]
            options = tuple(row[k] for k in CHOICES)
            if row["question"] != first["question"] or options != original[-t:] + original[:-t]:
                raise ValueError(f"Inconsistent question or circular rotation: {item}")
            if row[row["answer"]] != label:
                raise ValueError(f"Inconsistent canonical gold option: {item}")
            answer = row.get("prediction", "").strip()
            sequence += CHOICES[original.index(row[answer])] if answer in tuple(CHOICES) else BLANK
        cohort.update((json.dumps([item, first["question"], original, label], ensure_ascii=False) + "\n").encode())
        hist[sequence][original.index(label)] += 1
    return {
        "dev_rows": sum(k * v for k, v in group_sizes.items()),
        "groups_by_number_of_rotations": {str(k): n for k, n in sorted(group_sizes.items())},
        "four_choice_groups_with_duplicate_options": duplicate_options,
        "eligible_cohort_sha256": cohort.hexdigest(),
        "by_reports_and_gold": dict(sorted(hist.items())),
    }


def winner(reports):
    if not any(c in CHOICES for c in reports):
        return BLANK
    return max(CHOICES, key=reports.count)


@lru_cache(maxsize=None)
def settled(prefix):
    leader = winner(prefix)
    remaining = 4 - len(prefix)
    if leader == BLANK:
        return remaining == 0
    for rival in CHOICES:
        if rival == leader:
            continue
        worst_lead = prefix.count(leader) - prefix.count(rival) - remaining
        if worst_lead < 0 or (worst_lead == 0 and rival < leader):
            return False
    return True


def check_bound():
    alphabet = CHOICES + BLANK
    for t in range(5):
        for chars in itertools.product(alphabet, repeat=t):
            prefix = "".join(chars)
            possible = {winner(prefix + "".join(s)) for s in itertools.product(alphabet, repeat=4-t)}
            if settled(prefix) != (possible == {winner(prefix)}):
                raise ValueError(f"Exhaustive certificate mismatch at {prefix!r}")


def results(entry):
    stops = Counter()
    total = matched = first_correct = four_correct = exact_correct = blank_reports = abstentions = 0
    for seq, gold in entry["by_reports_and_gold"].items():
        if len(seq) != 4 or set(seq) - set(CHOICES + BLANK) or len(gold) != 4:
            raise ValueError("Invalid histogram entry")
        n = sum(gold)
        t = next(t for t in range(1, 5) if settled(seq[:t]))
        fixed, early = winner(seq), winner(seq[:t])
        stops[t] += n
        total += n
        matched += n * (fixed == early)
        first_correct += gold[CHOICES.index(seq[0])] if seq[0] in CHOICES else 0
        four_correct += gold[CHOICES.index(fixed)] if fixed in CHOICES else 0
        exact_correct += gold[CHOICES.index(early)] if early in CHOICES else 0
        blank_reports += n * seq.count(BLANK)
        abstentions += n * (fixed == BLANK)
    if matched != total or total != entry["groups_by_number_of_rotations"]["4"] - entry["four_choice_groups_with_duplicate_options"]:
        raise ValueError("Cohort or decision reconciliation failed")
    return {
        "questions": total, "matched_full_vote": matched,
        "fixed_reports": total * 4, "exact_reports": sum(t * n for t, n in stops.items()),
        "stops_after_report": {str(t): stops[t] for t in range(1, 5)},
        "first_correct": first_correct, "full_vote_correct": four_correct,
        "exact_vote_correct": exact_correct, "unparsed_reports": blank_reports,
        "full_vote_abstentions": abstentions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--refetch", action="store_true", help="also verify the histogram from both pinned public source workbooks")
    mode.add_argument("--rebuild", action="store_true", help="regenerate the two derived JSON files from the pinned sources")
    args = parser.parse_args()
    hist_path, metrics_path = ROOT / "histograms.json", ROOT / "results.json"
    check_bound()
    if args.refetch or args.rebuild:
        hist = {}
        for model, (path, _) in SOURCES.items():
            with urllib.request.urlopen(BASE + path, timeout=40) as response:
                hist[model] = from_workbook(model, response.read())
    else:
        hist = json.loads(hist_path.read_text())
    if set(hist) != set(SOURCES) or len({v["eligible_cohort_sha256"] for v in hist.values()}) != 1:
        raise ValueError("Model coverage or common question, options and gold mismatch")
    metrics = {model: results(entry) for model, entry in hist.items()}
    if args.rebuild:
        for path, obj in [(hist_path, hist), (metrics_path, metrics)]:
            path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    else:
        if hist != json.loads(hist_path.read_text()) or metrics != json.loads(metrics_path.read_text()):
            raise ValueError("Released and recomputed aggregates differ")
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
