#!/usr/bin/env python3
"""Preview or run names-only paragraph classification against local LM Studio.

No network or output writes without --execute. Uses Python standard library only.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, build_opener, ProxyHandler

from prepare_paragraphs import FRAMES


# Default config/prompt paths are relative to this project, even when the command
# is launched elsewhere. Explicit --input and --run-dir paths use the shell's cwd.
ROOT = Path(__file__).resolve().parents[1]


def sha256(data):
    """Fingerprint file contents so a resumed run cannot silently change inputs."""
    return hashlib.sha256(data).hexdigest()


def parse_labels(content):
    """Accept only valid taxonomy labels; keep malformed answers as errors.

    An empty list is a valid NONE prediction. An invalid response must never
    become an empty list, because that would distort the later evaluation.
    """
    # Gemma sometimes wraps valid JSON in a Markdown code block. Remove only a
    # complete outer fence; never guess labels or extract JSON from extra prose.
    text = content.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()
    value = json.loads(text)
    if not isinstance(value, dict) or set(value) != {"labels"}:
        raise ValueError('Expected an object containing only "labels"')
    labels = value["labels"]
    if not isinstance(labels, list) or not all(isinstance(x, str) for x in labels):
        raise ValueError("labels must be a list of strings")
    if len(labels) != len(set(labels)):
        raise ValueError("Duplicate labels")
    if set(labels) - set(FRAMES):
        raise ValueError(f"Unknown labels: {sorted(set(labels) - set(FRAMES))}")
    return sorted(labels)


def main():
    # 1. Read command-line options. --execute is the explicit switch that permits
    # network requests and output writes; otherwise this command only previews.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True,
                        help="Prepared dev_paragraphs.jsonl, never a gold file")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/baseline_lmstudio.json")
    parser.add_argument("--prompt", type=Path, default=ROOT / "prompts/baseline_names_only.txt")
    parser.add_argument("--limit", type=int, help="Maximum pending requests for this invocation")
    parser.add_argument("--execute", action="store_true", help="Send requests and save results")
    parser.add_argument("--resume", action="store_true",
                        help="Resume same run; skip successes and retry failed/missing IDs")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    # Check local files before attempting inference. Splitting articles produces
    # raw folders; prepare_paragraphs.py must then produce the JSONL input file.
    if not args.input.is_file():
        parser.error(
            f"Prepared paragraph file not found: {args.input.resolve()}\n"
            "The baseline needs a prepared JSONL file, not the raw split folder.\n"
            "For the local dev split, run this preparation command first:\n"
            "python3 scripts/prepare_paragraphs.py "
            "--source data/subtask1_english_training_dev "
            "--output data/prepared/subtask1_english_training_dev --partition dev\n"
            "Then use the generated dev_paragraphs.jsonl as --input. "
            "If you prepared another location, pass that file's path instead."
        )
    for description, path in (("Configuration", args.config), ("Prompt", args.prompt)):
        if not path.is_file():
            parser.error(f"{description} file not found: {path.resolve()}")

    # 2. Build the local chat endpoint from the reviewed model configuration.
    config = json.loads(args.config.read_text(encoding="utf-8"))
    base = config["base_url"].rstrip("/")
    url = urlparse(base)
    if url.scheme != "http" or url.hostname not in {"127.0.0.1", "localhost", "::1"}:
        parser.error("This runner requires a local HTTP LM Studio server")
    if url.path not in {"", "/v1"} or url.query or url.fragment or url.username:
        parser.error("base_url must be the local server root or /v1 URL")
    endpoint = base + ("/chat/completions" if url.path == "/v1" else "/v1/chat/completions")
    if not isinstance(config["model"], str) or not config["model"].strip():
        parser.error("model must be a nonempty identifier")
    if config["max_tokens"] < 1 or config["timeout_seconds"] <= 0:
        parser.error("max_tokens and timeout_seconds must be positive")

    # 3. Insert only the taxonomy names into the prompt. Paragraph text is inserted
    # separately for each request; no definitions or labeled examples are added.
    template = args.prompt.read_text(encoding="utf-8")
    if template.count("{{FRAME_NAMES}}") != 1 or template.count("{{PARAGRAPH}}") != 1:
        parser.error("Prompt must contain each template placeholder exactly once")
    prefix = template.replace("{{FRAME_NAMES}}", "\n".join(FRAMES))
    input_bytes = args.input.read_bytes()
    # Read JSONL (one JSON object per line). Retain only IDs and paragraphs here;
    # metadata is never sent to the model and the gold file is never opened.
    records, identifiers = [], set()
    for number, line in enumerate(input_bytes.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        if "labels" in record or "gold" in record:
            parser.error(f"Input row {number} contains gold labels")
        identifier, paragraph = record.get("id"), record.get("paragraph")
        if not isinstance(identifier, str) or not identifier or identifier in identifiers:
            parser.error(f"Invalid/duplicate ID on row {number}")
        if not isinstance(paragraph, str) or not paragraph.strip():
            parser.error(f"Missing paragraph on row {number}")
        records.append({"id": identifier, "paragraph": paragraph})
        identifiers.add(identifier)
    if not records:
        parser.error("No paragraphs found")

    # 4. Record everything needed to identify this experiment. Resume requires
    # exactly the same model config, input bytes, prompt, taxonomy, and runner.
    metadata = {
        "config": config, "endpoint": endpoint,
        "input_sha256": sha256(input_bytes), "prompt_template": template,
        "frames": list(FRAMES),
        "runner_sha256": sha256(Path(__file__).read_bytes()),
        "output_policy": "Accept bare JSON or one outer JSON code fence; strict label validation",
    }
    run_dir = args.run_dir.resolve()
    prediction_path = run_dir / "predictions.jsonl"
    # Predictions are an attempt log. If an ID has several attempts, its latest
    # record is authoritative. Successful IDs are skipped; errors may be retried.
    latest = {}
    if run_dir.exists():
        if not args.resume:
            parser.error("Run directory exists; choose a new directory or --resume")
        previous = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
        if previous != metadata:
            parser.error("Resume config, input, prompt, or runner differs from saved run")
        if prediction_path.exists():
            for line in prediction_path.read_text(encoding="utf-8").splitlines():
                item = json.loads(line)
                if item["id"] not in identifiers:
                    parser.error("Saved predictions contain an unknown ID")
                latest[item["id"]] = item
    elif args.resume:
        parser.error("Cannot resume: run directory does not exist")

    # --limit caps requests for this invocation; it does not change the dataset.
    pending = [r for r in records if latest.get(r["id"], {}).get("status") != "ok"]
    if args.limit:
        pending = pending[:args.limit]
    print(f"Endpoint: {endpoint}\nModel: {config['model']}")
    print(f"Input: {len(records)} paragraphs; pending this invocation: {len(pending)}")
    # Stop here in preview mode: everything above is local file reading only.
    if not args.execute:
        if pending:
            print("\nFirst pending prompt:\n" + prefix.replace("{{PARAGRAPH}}", pending[0]["paragraph"]))
        print("\nPreview only: no requests or output writes. Add --execute to run.")
        return

    # 5. Save the reviewed settings before sending the first request.
    if not run_dir.exists():
        run_dir.mkdir(parents=True, exist_ok=False)
        (run_dir / "run_config.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    # Bypass environment proxies: requests go directly to the configured local server.
    opener = build_opener(ProxyHandler({}))
    with prediction_path.open("a", encoding="utf-8") as output:
        for index, record in enumerate(pending, 1):
            # A fresh one-message conversation prevents earlier paragraphs or
            # model answers from influencing the next paragraph's prediction.
            prompt = prefix.replace("{{PARAGRAPH}}", record["paragraph"])
            payload = {
                "model": config["model"], "messages": [{"role": "user", "content": prompt}],
                "temperature": config["temperature"], "max_tokens": config["max_tokens"],
                "stream": False,
            }
            # None means failure/missing prediction; [] means a valid NONE answer.
            result = {
                "id": record["id"], "status": "error", "labels": None,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "response": None, "raw_output": None, "error": None,
            }
            start, network_failed = time.monotonic(), False
            try:
                request = Request(endpoint, data=json.dumps(payload).encode("utf-8"),
                                  headers={"Content-Type": "application/json"}, method="POST")
                # This is the actual inference call to the local LM Studio server.
                with opener.open(request, timeout=config["timeout_seconds"]) as response:
                    response_text = response.read().decode("utf-8")
                result["response_text"] = response_text
                body = json.loads(response_text)
                result["response"] = body
                choice = body["choices"][0]
                content = choice["message"]["content"]
                result["raw_output"] = content
                # Token-limited output may be incomplete even if it looks like JSON.
                if choice.get("finish_reason") != "stop":
                    raise ValueError(f"Incomplete/unexpected finish: {choice.get('finish_reason')}")
                if not isinstance(content, str):
                    raise ValueError("Model response content is not text")
                result["labels"] = parse_labels(content)
                result["status"] = "ok"
            # Connection/server errors stop the run after saving the failed attempt.
            # Model formatting errors are saved and the next paragraph is attempted.
            except HTTPError as error:
                result["error"] = f"HTTP {error.code}: {error.read().decode('utf-8', errors='replace')}"
                network_failed = True
            except (URLError, TimeoutError, OSError) as error:
                result["error"] = str(error)
                network_failed = True
            except (ValueError, KeyError, IndexError, TypeError) as error:
                result["error"] = str(error)
            result["seconds"] = time.monotonic() - start
            # Save each result immediately so a later interruption loses less work.
            output.write(json.dumps(result, ensure_ascii=False) + "\n")
            output.flush()
            print(f"{index}/{len(pending)} {result['status']}: {record['id']}", flush=True)
            if result["error"]:
                print(f"  Reason: {result['error']}", flush=True)
            if network_failed:
                raise SystemExit("Stopped after server/connection error; details saved. Use --resume after fixing it.")
    print(f"Saved {prediction_path}. On resume, the latest record per ID is authoritative.")


if __name__ == "__main__":
    # Importing helper functions from this module does not launch an experiment.
    main()
