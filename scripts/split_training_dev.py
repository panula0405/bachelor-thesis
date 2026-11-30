#!/usr/bin/env python3
"""Copy English ST1 releases 1 and 2 into a reproducible article-level split."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import shutil

from prepare_paragraphs import FRAMES, fields, read_exact


def digest(text):
    # Normalize only for duplicate detection, never for the copied document.
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def balanced_split(groups, vectors, ratio, seed, attempts):
    """Search article-group assignments for matching paragraph label prevalence."""
    hashes = sorted(groups)
    totals = [sum(v[i] for v in vectors.values()) for i in range(len(FRAMES) + 2)]
    count = max(1, min(len(hashes) - 1, round(len(hashes) * ratio)))
    rng = random.Random(seed)

    def score(values):
        # Match each frame's allocation, NONE, and paragraph count to the ratio.
        return sum(
            (value - total * ratio) ** 2 / max(total * ratio * (1 - ratio), 1)
            for value, total in zip(values, totals)
        )

    best = None
    for _ in range(10):
        order = hashes[:]
        rng.shuffle(order)
        dev, train = order[:count], order[count:]
        values = [sum(vectors[h][i] for h in dev) for i in range(len(totals))]
        current = score(values)
        for _ in range(attempts):
            d, t = rng.randrange(len(dev)), rng.randrange(len(train))
            candidate = [
                value - old + new
                for value, old, new in zip(values, vectors[dev[d]], vectors[train[t]])
            ]
            candidate_score = score(candidate)
            if candidate_score < current:
                dev[d], train[t] = train[t], dev[d]
                values, current = candidate, candidate_score
        if best is None or current < best[0]:
            best = current, set(dev), values
    return best[1], best[2], totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True,
                        help="Dataset root with numbered release 1 and 2 folders")
    parser.add_argument("--train-output", type=Path, required=True)
    parser.add_argument("--dev-output", type=Path, required=True)
    parser.add_argument("--dev-ratio", type=float, default=0.5,
                        help="Target dev fraction (default: 0.5 for a half/half split)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--search-steps", type=int, default=10000,
                        help="Swap attempts per restart; 10 seeded restarts")
    parser.add_argument("--max-gap-pp", type=float, default=2.0,
                        help="Maximum train/dev frame prevalence gap in percentage points")
    parser.add_argument("--ratio-tolerance-pp", type=float, default=2.0,
                        help="Maximum deviation from requested dev paragraph percentage")
    args = parser.parse_args()
    source = args.source.resolve()
    outputs = {"train": args.train_output.resolve(), "dev": args.dev_output.resolve()}
    if not source.is_dir():
        parser.error(f"Source directory missing: {source}")
    if not 0 < args.dev_ratio < 1:
        parser.error("--dev-ratio must be between 0 and 1, exclusive")
    if args.search_steps < 1 or args.max_gap_pp < 0 or args.ratio_tolerance_pp < 0:
        parser.error("Search steps must be positive and tolerances nonnegative")
    for output in outputs.values():
        if output.exists():
            parser.error(f"Output already exists: {output}")
        if output == source or source in output.parents or output in source.parents:
            parser.error("Outputs must be outside and separate from the source")
    train_output, dev_output = outputs["train"], outputs["dev"]
    if (train_output == dev_output or train_output in dev_output.parents
            or dev_output in train_output.parents):
        parser.error("Train and dev outputs must be separate, non-nested folders")

    releases = sorted(
        p for p in source.iterdir()
        if p.is_dir() and p.name.startswith(("1_", "2_"))
    )
    if not all(any(p.name.startswith(f"{n}_") for p in releases) for n in (1, 2)):
        parser.error("Expected numbered folders starting with 1_ and 2_")

    groups, datasets, records, vectors = {}, [], [], {}
    for release in releases:
        english_folders = sorted(p for p in release.rglob("EN") if p.is_dir())
        if not english_folders:
            parser.error(f"No EN folder in {release}")
        for english in english_folders:
            annotation = english / "subtask-1-annotations.txt"
            if not annotation.is_file():
                parser.error(f"Missing labeled ST1 file: {annotation}")
            lines = read_exact(annotation).splitlines(keepends=True)
            paragraphs = {}
            for line in lines:
                if not line.strip():
                    continue
                parts = fields(line.rstrip("\r\n"))
                if len(parts) < 3 or Path(parts[0]).name != parts[0]:
                    raise ValueError(f"Malformed annotation row in {annotation}")
                labels = {p.strip() for p in parts[3:] if p.strip()} - {"-", "NONE"}
                if labels - set(FRAMES):
                    raise ValueError(f"Unknown labels in {annotation}: {labels - set(FRAMES)}")
                key = (parts[0], int(parts[1]), int(parts[2]))
                paragraphs.setdefault(key, set()).update(labels)
            documents = {key[0] for key in paragraphs}
            if not documents:
                parser.error(f"No annotated documents in {annotation}")
            datasets.append((english, documents))
            for document in sorted(documents):
                path = english / "raw-documents" / document
                content_hash = digest(read_exact(path))
                key = (english.relative_to(source) / document).as_posix()
                groups.setdefault(content_hash, []).append(key)
                vector = vectors.setdefault(content_hash, [0] * (len(FRAMES) + 2))
                for (name, start, end), labels in paragraphs.items():
                    if name != document:
                        continue
                    for i, frame in enumerate(FRAMES):
                        vector[i] += frame in labels
                    vector[-2] += not labels
                    vector[-1] += 1
                records.append({"document_id": key, "content_sha256": content_hash})

    if len(groups) < 2:
        parser.error("Need at least two distinct article groups to split")
    dev_hashes, dev_values, totals = balanced_split(
        groups, vectors, args.dev_ratio, args.seed, args.search_steps
    )
    dev_count = len(dev_hashes)
    report = []
    for i, frame in enumerate((*FRAMES, "NONE")):
        dev_n, train_n = dev_values[i], totals[i] - dev_values[i]
        dev_percent = 100 * dev_n / dev_values[-1]
        train_percent = 100 * train_n / (totals[-1] - dev_values[-1])
        report.append({
            "frame": frame, "train_count": train_n, "dev_count": dev_n,
            "train_percent": train_percent, "dev_percent": dev_percent,
            "gap_percentage_points": abs(train_percent - dev_percent),
        })
    actual_ratio = dev_values[-1] / totals[-1]
    failures = [
        f"{r['frame']}: {r['gap_percentage_points']:.3f} pp"
        for r in report if r["gap_percentage_points"] > args.max_gap_pp
    ]
    if abs(actual_ratio - args.dev_ratio) * 100 > args.ratio_tolerance_pp:
        failures.append(f"dev paragraph share: {actual_ratio:.2%}")
    if failures:
        parser.error(
            "No files written: candidate split exceeds tolerances: " + "; ".join(failures)
            + ". Increase --search-steps or review tolerances; exact balance may be impossible."
        )
    assignments = {
        key: "dev" if content_hash in dev_hashes else "train"
        for content_hash, keys in groups.items() for key in keys
    }
    for record in records:
        record["partition"] = assignments[record["document_id"]]

    # Build and validate the copy plan before creating any output directories.
    copies, filtered = [], []
    for english, documents in datasets:
        relative = english.relative_to(source)
        for partition in ("train", "dev"):
            chosen = {
                doc for doc in documents
                if assignments[(relative / doc).as_posix()] == partition
            }
            if not chosen:
                continue
            target = outputs[partition] / relative
            for document in sorted(chosen):
                copies.append((english / "raw-documents" / document,
                               target / "raw-documents" / document))
                individual = english / "annotations-st1" / document
                if individual.is_file():
                    copies.append((individual, target / "annotations-st1" / document))
            for name in ("subtask-1-annotations.txt",
                         "subtask-1-annotations-with-paragraphs.txt"):
                original = english / name
                if original.is_file():
                    selected_lines = []
                    for line in read_exact(original).splitlines(keepends=True):
                        if not line.strip():
                            continue
                        document = fields(line.rstrip("\r\n"))[0]
                        if document not in documents:
                            raise ValueError(f"Unrecognized document {document} in {original}")
                        if document in chosen:
                            selected_lines.append(line)
                    filtered.append((target / name, "".join(selected_lines)))

    for output in outputs.values():
        output.mkdir(parents=True, exist_ok=False)
    for original, target in copies:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original, target)
    for target, text in filtered:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("x", encoding="utf-8", newline="") as handle:
            handle.write(text)
    manifest = {
        "source": str(source), "seed": args.seed,
        "requested_dev_group_ratio": args.dev_ratio,
        "actual_dev_paragraph_ratio": actual_ratio,
        "max_gap_pp": args.max_gap_pp,
        "ratio_tolerance_pp": args.ratio_tolerance_pp,
        "search_steps_per_restart": args.search_steps,
        "frame_distribution": report,
        "article_groups": len(groups), "dev_article_groups": dev_count,
        "duplicate_groups": sum(len(keys) > 1 for keys in groups.values()),
        "document_counts": {
            partition: sum(r["partition"] == partition for r in records)
            for partition in ("train", "dev")
        },
        "method": "Multi-label article-group balance search; duplicates kept together",
        "notes": [
            "Only annotated English documents from releases 1 and 2 are included.",
            "Optimizes frame, NONE, and paragraph allocation toward the dev ratio.",
            "Frame prevalence is percent of paragraphs carrying that frame; labels overlap.",
            "Tolerance checks apply overall, not separately within each release.",
            "Near duplicates/shared paragraphs are not detected.",
            "Gold annotations are filtered by article and retained in both partitions.",
            "Official competition development release is excluded.",
        ],
        "documents": records,
    }
    for partition, output in outputs.items():
        (output / "split_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        with (output / "frame_distribution.csv").open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(report[0]))
            writer.writeheader()
            writer.writerows(report)
        print(f"Created {partition}: {output} ({manifest['document_counts'][partition]} documents)")


if __name__ == "__main__":
    main()
