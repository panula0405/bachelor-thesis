#!/usr/bin/env python3
"""Prepare separate English ST1 paragraph and gold JSONL files. No model calls."""

import argparse
import hashlib
import json
from pathlib import Path
import warnings


FRAMES = (
    "Economic", "Capacity_and_resources", "Morality", "Fairness_and_equality",
    "Legality_Constitutionality_and_jurisprudence",
    "Policy_prescription_and_evaluation", "Crime_and_punishment",
    "Security_and_defense", "Health_and_safety", "Quality_of_life",
    "Cultural_identity", "Public_opinion", "Political",
    "External_regulation_and_reputation",
)


def read_exact(path):
    # CRLF must remain two characters: offsets refer to the original text.
    with path.open(encoding="utf-8", newline="") as handle:
        return handle.read()


def fields(line):
    # These releases use literal backslash-t; also accept genuine TSV files.
    return line.split("\t") if "\t" in line else line.split(r"\t")


def comparison_text(text):
    """Reference exports flatten line breaks and trim whitespace; compare only."""
    return " ".join(text.split())


def extract_span(text, start, end, unit):
    """Preserve raw text while respecting the source annotation offset unit."""
    if unit == "utf16":
        encoded = text.encode("utf-16-le")
        if not 0 <= start < end <= len(encoded) // 2:
            raise ValueError("UTF-16 offsets outside document")
        return encoded[2 * start:2 * end].decode("utf-16-le")
    if not 0 <= start < end <= len(text):
        raise ValueError("Character offsets outside document")
    return text[start:end]


def load_release(english, source):
    """Extract one EN release using supplied offsets and separately collect gold."""
    annotation = english / "subtask-1-annotations.txt"
    labeled = annotation.is_file()
    if not labeled:
        annotation = english / "subtask-1-participant.txt"
    if not annotation.is_file():
        raise ValueError(f"Missing ST1 annotations/participant file: {english}")

    # Aggregate repeated rows for the same paragraph, if present.
    rows = {}
    for number, line in enumerate(read_exact(annotation).splitlines(), 1):
        if not line.strip():
            continue
        parts = fields(line)
        if len(parts) < 3 or (not labeled and len(parts) != 3):
            raise ValueError(f"Malformed row {annotation}:{number}")
        document, start, end = parts[:3]
        if Path(document).name != document:
            raise ValueError(f"Invalid document name: {document}")
        start, end = int(start), int(end)
        labels = {value.strip() for value in parts[3:] if value.strip()}
        labels -= {"-", "NONE"}
        unknown = labels - set(FRAMES)
        if unknown:
            raise ValueError(f"Unknown frames in {annotation}:{number}: {unknown}")
        rows.setdefault((document, start, end), set()).update(labels)

    # References help identify the actual offset convention per document. Some
    # files use UTF-16 units (an emoji can occupy two units, unlike Python's one).
    reference = english / "subtask-1-annotations-with-paragraphs.txt"
    references = {}
    if reference.is_file():
        for line in read_exact(reference).splitlines():
            if not line.strip():
                continue
            parts = fields(line)
            if len(parts) < 5:
                raise ValueError(f"Malformed paragraph reference: {reference}")
            key = (parts[0], int(parts[1]), int(parts[2]))
            if key in references and references[key] != parts[-1]:
                raise ValueError(f"Conflicting paragraph references: {key}")
            references[key] = parts[-1]
        if set(references) != set(rows):
            raise ValueError(f"Incomplete or unexpected paragraph references: {reference}")

    documents, units = {}, {}
    for document in sorted({key[0] for key in rows}):
        text = read_exact(english / "raw-documents" / document)
        documents[document] = text
        scores = {}
        for unit in ("unicode", "utf16"):
            scores[unit] = 0
            for (name, start, end), expected in references.items():
                if name != document:
                    continue
                try:
                    actual = extract_span(text, start, end, unit)
                except (ValueError, UnicodeDecodeError):
                    continue
                scores[unit] += comparison_text(actual) == comparison_text(expected)
        # Ties use Unicode characters; in ordinary BMP text both interpretations
        # are identical. Without references, retain the original Unicode policy.
        units[document] = "utf16" if scores["utf16"] > scores["unicode"] else "unicode"

    paragraphs, gold = [], []
    release_path = (
        english.relative_to(source).as_posix() if english != source else english.name
    )
    for (document, start, end), labels in sorted(rows.items()):
        text = documents[document]
        # Both conventions use an exclusive end. Never normalize the source text.
        try:
            paragraph = extract_span(text, start, end, units[document])
        except (ValueError, UnicodeDecodeError) as error:
            raise ValueError(
                f"Invalid {units[document]} offsets: {release_path}/{document}:{start}:{end}"
            ) from error
        if not paragraph.strip():
            raise ValueError(f"Empty paragraph: {document}:{start}:{end}")
        identifier = f"{release_path}/{document}:{start}:{end}"
        expected = references.get((document, start, end))
        reference_status = "unavailable"
        if expected is not None:
            reference_status = (
                "exact" if paragraph == expected else
                "whitespace_only" if comparison_text(paragraph) == comparison_text(expected)
                else "text_difference"
            )
            if reference_status == "text_difference":
                warnings.warn(
                    f"Reference text differs from raw span; retaining raw text: {identifier}",
                    stacklevel=2,
                )
        paragraphs.append({
            "id": identifier,
            "document_id": f"{release_path}/{document}",
            "source_release": release_path.split("/")[0],
            "source_partition": "train" if labeled else "dev",
            "start": start, "end": end, "paragraph": paragraph,
            "offset_unit": units[document],
            "reference_status": reference_status,
        })
        # Gold labels go into a separate record with the same stable ID. The
        # inference script reads only the paragraph records, never these labels.
        if labeled:
            gold.append({"id": identifier, "labels": sorted(labels)})

    return paragraphs, gold, annotation


def write_jsonl(path, records):
    with path.open("x", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    # Required paths make the same parser usable for either local split folder.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, required=True,
        help="Selected English ST1 dataset root containing release folders, or an EN folder",
    )
    parser.add_argument(
        "--output", type=Path, required=True,
        help="New directory for prepared files (must not already exist)",
    )
    parser.add_argument(
        "--partition", choices=("train", "dev"),
        help="Assign all selected records to your own train or dev partition",
    )
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if not source.is_dir():
        parser.error(f"Source directory missing: {source}")
    if output.exists():
        parser.error(f"Output already exists: {output}")
    if output == source or source in output.parents:
        parser.error("Output must be outside the source directory")

    paragraphs, gold, inputs = [], [], []
    english_folders = (
        [source] if source.name == "EN" else
        sorted(p for p in source.rglob("EN") if p.is_dir())
    )
    skipped = [
        release.name for release in sorted(source.iterdir())
        if release.is_dir() and source.name != "EN"
        and not any(english == release or release in english.parents
                    for english in english_folders)
    ]
    for english in english_folders:
        records, labels, annotation = load_release(english, source)
        if args.partition:
            # Labeled source articles can belong to our own dev set. Having gold
            # annotations does not automatically make them training examples.
            for record in records:
                record["source_partition"] = args.partition
        paragraphs.extend(records)
        gold.extend(labels)
        inputs.append({
            "annotation": annotation.relative_to(source).as_posix(),
            "annotation_sha256": hashlib.sha256(annotation.read_bytes()).hexdigest(),
            "paragraphs": len(records), "gold_records": len(labels),
        })
    if not paragraphs:
        parser.error("No English ST1 paragraphs found")
    if len({p["id"] for p in paragraphs}) != len(paragraphs):
        raise ValueError("Duplicate paragraph IDs")

    # All parsing and validation finish before output files are created.
    output.mkdir(parents=True, exist_ok=False)
    for partition in ("train", "dev"):
        # Write parallel paragraph/gold files, linked by ID rather than row order.
        partition_records = [
            p for p in paragraphs if p["source_partition"] == partition
        ]
        if not partition_records:
            continue
        write_jsonl(output / f"{partition}_paragraphs.jsonl", partition_records)
        partition_ids = {p["id"] for p in partition_records}
        partition_gold = [g for g in gold if g["id"] in partition_ids]
        if partition_gold:
            write_jsonl(output / f"{partition}_gold.jsonl", partition_gold)
    gold_ids = {g["id"] for g in gold}
    manifest = {
        "source": str(source), "subtask": 1, "language": "EN",
        "inputs": inputs, "skipped_releases": skipped,
        "frames": list(FRAMES),
        "offsets": "Per-document Unicode or UTF-16 units; end exclusive; see offset_unit",
        "offset_detection": "Most whitespace-normalized reference matches; Unicode on ties or no reference",
        "reference_text_differences": [
            p["id"] for p in paragraphs if p["reference_status"] == "text_difference"
        ],
        "newline_policy": "preserve original line endings",
        "none_representation": [],
        "partition_override": args.partition,
        "dev_gold_available": any(
            p["source_partition"] == "dev" and p["id"] in gold_ids
            for p in paragraphs
        ),
        "note": "No evaluation split or deduplication performed during paragraph preparation.",
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Wrote {len(paragraphs)} paragraphs and {len(gold)} gold records to {output}")


if __name__ == "__main__":
    main()
