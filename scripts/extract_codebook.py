#!/usr/bin/env python3
"""Extract two reviewable versions of the supplied Policy Frames Codebook.

Requires pdfplumber. No LLM calls. The source PDF is never changed.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
# Codebook numbering differs from the task label ordering; map explicitly.
LABELS = (
    "Economic", "Capacity_and_resources", "Morality", "Fairness_and_equality",
    "Legality_Constitutionality_and_jurisprudence", "Crime_and_punishment",
    "Security_and_defense", "Health_and_safety", "Quality_of_life",
    "Cultural_identity", "Public_opinion", "Political",
    "Policy_prescription_and_evaluation", "External_regulation_and_reputation", None,
)


def normalize(text):
    return " ".join(text.split())


def extract(source, selections):
    import pdfplumber

    with pdfplumber.open(source) as pdf:
        if len(pdf.pages) != 45:
            raise ValueError("Expected the supplied 45-page July 2020 codebook")
        pages = []
        for i in range(4, 21):
            text = pdf.pages[i].extract_text()
            if not text:
                raise ValueError(f"No text on PDF page {i + 1}")
            # Remove printed footers, but keep all section text across page breaks.
            pages.append(re.sub(r"(?m)^\d+ of 45\s*$", "", text).strip())
    text = "\n".join(pages)
    headings = list(re.finditer(r"(?m)^(\d+)\) (.+)$", text))
    if [int(m[1]) for m in headings] != list(range(1, 16)):
        raise ValueError("Could not identify all 15 numbered codebook dimensions")
    without, with_examples = [], []
    for i, heading in enumerate(headings):
        number = i + 1
        end = headings[i + 1].start() if i + 1 < len(headings) else len(text)
        body = text[heading.end():end].strip()
        before, marker, examples = body.partition("Examples:")
        if not marker:
            raise ValueError(f"Missing Examples section for frame {number}")
        compact = normalize(before)
        # Each frame begins with a short definition sentence. Remaining prose
        # includes explanatory/coding notes, sometimes with embedded examples.
        match = re.match(r"(.+?\.)(?:\s|$)", compact)
        if not match:
            raise ValueError(f"Missing definition for frame {number}")
        definition = match[1]
        selected = selections[str(number)]
        for note in selected:
            if normalize(note) not in compact:
                raise ValueError(f"Selected source note not found in frame {number}: {note}")
        info = {
            "codebook_number": number,
            "codebook_name": heading[2].removesuffix(" frame signals"),
            "task_label": LABELS[i],
            "in_task_taxonomy": LABELS[i] is not None,
            "definition": definition,
        }
        # A curated, exact-source selection avoids leaving inline illustrations
        # behind merely because they appeared outside the Examples heading.
        without.append({**info, "notes": selected})
        remainder = compact[len(definition):].strip()
        with_examples.append({
            **info, "notes": remainder,
            "examples": examples.strip(),
        })
    return without, with_examples


def markdown(frames, include_examples):
    parts = ["# Policy frame definitions and notes\n",
             "Source: Boydstun, Card, Gross, Resnik, and Smith. The Policy Frames Codebook (2020).\n",
             "Codebook Other is included for completeness, but is not an allowed task label.\n"]
    if not include_examples:
        parts.append("Notes are an abridged selection of verbatim non-illustrative source passages; examples and illustrative prose are omitted.\n")
    for frame in frames:
        parts.append(f"## {frame['codebook_number']}. {frame['codebook_name']}\n")
        parts.append(f"Task label: `{frame['task_label']}`\n" if frame["task_label"] else "Task label: not applicable\n")
        parts.append(f"### Definition\n\n{frame['definition']}\n")
        notes = frame["notes"]
        note_text = "\n".join(f"- {n}" for n in notes) if isinstance(notes, list) else notes
        parts.append(f"### Notes\n\n{note_text or '(No additional notes.)'}\n")
        if include_examples:
            parts.append(f"### Examples\n\n{frame['examples']}\n")
    return "\n".join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "prompts/Policy_Frames_Codebook-2.pdf")
    parser.add_argument("--notes", type=Path, default=ROOT / "configs/codebook_note_selections.json")
    parser.add_argument("--output", type=Path, required=True, help="New extraction directory")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists; choose a new directory")
    without, with_examples = extract(args.source, json.loads(args.notes.read_text(encoding="utf-8")))
    provenance = {
        "source": str(args.source.resolve()),
        "source_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
        "source_pages": "5-21", "edition": "July 2020",
        "citation": "Boydstun, Amber E., Dallas Card, Justin H. Gross, Philip Resnik, and Noah A. Smith. The Policy Frames Codebook. 2020.",
        "excluded_sections": "Troubleshooting, issue-specific rules, tone, and Twitter guidance",
    }
    args.output.mkdir(parents=True, exist_ok=False)
    for name, frames, examples in (("without_examples", without, False), ("with_examples", with_examples, True)):
        result = {**provenance, "includes_examples": examples,
                  "notes_policy": "full source prose" if examples else "abridged verbatim non-illustrative selections",
                  "frames": frames}
        (args.output / f"{name}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (args.output / f"{name}.md").write_text(markdown(frames, examples), encoding="utf-8")
    print(f"Wrote both versions (JSON and Markdown) to {args.output}")


if __name__ == "__main__":
    main()
