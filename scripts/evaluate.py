#!/usr/bin/env python3
"""Compare saved predictions with gold labels. No model requests are made."""

import argparse
import csv
import json
from pathlib import Path
import re

from prepare_paragraphs import FRAMES


# Only these two explicitly approved aliases are normalized. No fuzzy matching.
LABEL_ALIASES = {
    "Economics": "Economic",
    "Criminal_and_punishment": "Crime_and_punishment",
}


def evaluation_labels(record, normalize=False):
    """Return labels and an audit event without modifying the prediction log."""
    original = record.get("labels")
    recovered = False
    if record.get("status") != "ok":
        # Only recover a complete response rejected solely for its label names.
        # Truncated responses, connection failures, and malformed JSON stay failed.
        if not normalize or not str(record.get("error", "")).startswith("Unknown labels:"):
            return None, None
        choices = (record.get("response") or {}).get("choices", [])
        if not choices or choices[0].get("finish_reason") != "stop":
            return None, None
        content = record.get("raw_output")
        if not isinstance(content, str):
            return None, None
        text = content.strip()
        fenced = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n```", text, flags=re.DOTALL | re.IGNORECASE)
        if fenced:
            text = fenced.group(1).strip()
        try:
            value = json.loads(text)
        except ValueError:
            return None, None
        if not isinstance(value, dict) or set(value) != {"labels"}:
            return None, None
        original = value["labels"]
        recovered = True
    if not isinstance(original, list) or not all(isinstance(x, str) for x in original):
        raise ValueError(f"Invalid labels for {record['id']}")
    if len(original) != len(set(original)):
        raise ValueError(f"Duplicate labels for {record['id']}")
    mapped = [LABEL_ALIASES.get(x, x) if normalize else x for x in original]
    if set(mapped) - set(FRAMES):
        if recovered:
            return None, None
        raise ValueError(f"Unknown predicted label for {record['id']}")
    event = None
    if mapped != original:
        event = {"id": record["id"], "original_labels": original,
                 "normalized_labels": sorted(set(mapped)),
                 "original_status": record["status"], "recovered_failure": recovered}
    return set(mapped), event


def load(path):
    """Latest record per ID wins, supporting resumed prediction attempt logs."""
    return {r["id"]: r for r in (
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )}


def divide(a, b):
    return a / b if b else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--paragraphs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True,
                        help="New report directory; must not exist")
    parser.add_argument("--normalize-labels", action="store_true",
                        help="Apply the two documented aliases during evaluation only")
    args = parser.parse_args()
    predictions, gold, paragraphs = map(load, (args.predictions, args.gold, args.paragraphs))
    if args.output.exists():
        parser.error("Report directory already exists; choose a new --output")
    if set(predictions) - set(gold):
        parser.error("Predictions include IDs without gold labels")
    if set(predictions) - set(paragraphs):
        parser.error("Predictions include IDs without paragraph text")

    # Score only successful predictions. Explicit coverage prevents a short
    # smoke test from being mistaken for a complete benchmark.
    rows, counts = [], {f: [0, 0, 0] for f in FRAMES}
    sections, exact, successful, normalization_events = [], 0, 0, []
    for number, (identifier, record) in enumerate(predictions.items(), 1):
        expected = set(gold[identifier]["labels"])
        if expected - set(FRAMES):
            parser.error(f"Unknown gold label: {identifier}")
        predicted, event = evaluation_labels(record, args.normalize_labels)
        usable = predicted is not None
        status = "normalized_ok" if event else record["status"]
        if event:
            normalization_events.append(event)
        correct = extra = missed = set()
        if usable:
            successful += 1
            correct, extra, missed = predicted & expected, predicted - expected, expected - predicted
            exact += predicted == expected
            for frame in FRAMES:
                counts[frame][0] += frame in correct
                counts[frame][1] += frame in extra
                counts[frame][2] += frame in missed
        names = lambda values: ", ".join(sorted(values)) or "(none)"
        rows.append({
            "id": identifier, "status": status, "original_status": record["status"],
            "normalization_applied": event is not None,
            "paragraph": paragraphs[identifier]["paragraph"],
            "gold": names(expected),
            "predicted": names(predicted) if usable else "ERROR",
            "correct": names(correct), "extra": names(extra), "missed": names(missed),
            "exact_match": usable and predicted == expected,
        })
        sections.append(
            f"## Paragraph {number}\n\nID: `{identifier}`\n\n"
            f"{paragraphs[identifier]['paragraph']}\n\n"
            f"- Status: {status} (original: {record['status']})\n- Gold: {names(expected)}\n"
            f"- Predicted: {rows[-1]['predicted']}\n"
            f"- Correct frames: {names(correct)}\n- Extra frames: {names(extra)}\n"
            f"- Missed frames: {names(missed)}\n"
        )
    tp, fp, fn = (sum(v[i] for v in counts.values()) for i in range(3))
    metrics = {
        "gold_paragraphs": len(gold), "attempted_unique": len(predictions),
        "successful": successful, "failed": len(predictions) - successful,
        "not_attempted": len(set(gold) - set(predictions)),
        "coverage": divide(successful, len(gold)), "exact_matches": exact,
        "exact_match_accuracy": divide(exact, successful),
        "true_positives": tp, "false_positives": fp, "false_negatives": fn,
        "micro_precision": divide(tp, tp + fp), "micro_recall": divide(tp, tp + fn),
        "micro_f1": divide(2 * tp, 2 * tp + fp + fn),
        "label_aliases": LABEL_ALIASES if args.normalize_labels else {},
        "normalized_paragraphs": len(normalization_events),
        "recovered_failures": sum(e["recovered_failure"] for e in normalization_events),
        "scope": "Successful predictions only; failures and unattempted gold IDs excluded from scores",
    }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    if args.normalize_labels:
        (args.output / "normalization_audit.json").write_text(
            json.dumps({"aliases": LABEL_ALIASES, "changes": normalization_events}, indent=2) + "\n",
            encoding="utf-8",
        )
    if rows:
        with (args.output / "comparison.csv").open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    report = (
        f"# Prediction comparison\n\nSuccessful: {successful}/{len(gold)} gold paragraphs; "
        f"attempted: {len(predictions)}.\n\n"
        f"Exact matches: {exact}/{successful}. Micro precision: {metrics['micro_precision']:.1%}; "
        f"recall: {metrics['micro_recall']:.1%}; F1: {metrics['micro_f1']:.1%}.\n\n"
        "Scores cover successful predictions only. Failures and unattempted paragraphs "
        "are excluded. A small initial sample is not an overall benchmark.\n\n"
        f"Label normalization: {'enabled' if args.normalize_labels else 'disabled'}; "
        f"{len(normalization_events)} paragraphs changed. Raw predictions are unchanged.\n\n"
    )
    (args.output / "comparison.md").write_text(report + "\n".join(sections), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"Readable report: {args.output / 'comparison.md'}")


if __name__ == "__main__":
    main()
