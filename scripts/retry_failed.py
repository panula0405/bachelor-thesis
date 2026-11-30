#!/usr/bin/env python3
"""Retry only saved failed LM Studio attempts with a larger output-token limit.

Defaults to preview. No model requests or file writes without --execute.
Keeps the original run config intact; each retry records its own overrides.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, build_opener, ProxyHandler

from run_baseline import parse_labels


def load_latest(path):
    latest = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            latest[record["id"]] = record
    return latest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True,
                        help="Same prepared paragraph file as the original run")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.max_tokens < 1 or args.timeout <= 0 or (args.limit is not None and args.limit < 1):
        parser.error("Token limit, timeout, and request limit must be positive")
    manifest = json.loads((args.run_dir / "run_config.json").read_text(encoding="utf-8"))
    input_bytes = args.input.read_bytes()
    if hashlib.sha256(input_bytes).hexdigest() != manifest["input_sha256"]:
        parser.error("Input differs from the original run; use the original paragraph file")
    records = [json.loads(line) for line in input_bytes.decode("utf-8").splitlines() if line.strip()]
    paragraphs = {r["id"]: r["paragraph"] for r in records}
    if len(paragraphs) != len(records):
        parser.error("Input contains duplicate IDs")
    prediction_path = args.run_dir / "predictions.jsonl"
    latest = load_latest(prediction_path)
    if set(latest) - set(paragraphs):
        parser.error("Saved predictions contain IDs absent from the input")
    # Missing/unattempted IDs are deliberately excluded: this is failed-only.
    failed = [r for r in records if r["id"] in latest and latest[r["id"]]["status"] != "ok"]
    if args.limit:
        failed = failed[:args.limit]
    endpoint = manifest["endpoint"]
    url = urlparse(endpoint)
    if url.scheme != "http" or url.hostname not in {"127.0.0.1", "localhost", "::1"}:
        parser.error("Only a local HTTP LM Studio server is supported")
    config = manifest["config"]
    template = manifest["prompt_template"]
    if template.count("{{FRAME_NAMES}}") != 1 or template.count("{{PARAGRAPH}}") != 1:
        parser.error("Unexpected saved prompt template")
    prefix = template.replace("{{FRAME_NAMES}}", "\n".join(manifest["frames"]))
    settings = {
        "model": config["model"], "temperature": config["temperature"],
        "max_tokens": args.max_tokens, "stream": False,
    }
    print(f"Failed IDs selected: {len(failed)}; model: {config['model']}")
    print(f"Output token budget: {args.max_tokens}; timeout: {args.timeout}s")
    if not args.execute:
        print("Preview only. Add --execute to retry and append results to the original attempt log.")
        return

    # An independent conversation per retry preserves the original prompt design.
    opener = build_opener(ProxyHandler({}))
    with prediction_path.open("a", encoding="utf-8") as handle:
        for index, record in enumerate(failed, 1):
            payload = {**settings, "messages": [{
                "role": "user", "content": prefix.replace("{{PARAGRAPH}}", record["paragraph"])
            }]}
            result = {
                "id": record["id"], "status": "error", "labels": None,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "retry": True, "previous_error": latest[record["id"]].get("error"),
                "request_parameters": settings, "timeout_seconds": args.timeout,
                "retry_runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "raw_output": None, "response": None, "error": None,
            }
            start, connection_failed = time.monotonic(), False
            try:
                request = Request(endpoint, data=json.dumps(payload).encode("utf-8"),
                                  headers={"Content-Type": "application/json"}, method="POST")
                with opener.open(request, timeout=args.timeout) as response:
                    result["response_text"] = response.read().decode("utf-8")
                body = json.loads(result["response_text"])
                result["response"] = body
                choice = body["choices"][0]
                content = choice["message"]["content"]
                result["raw_output"] = content
                if choice.get("finish_reason") != "stop":
                    raise ValueError(f"Incomplete/unexpected finish: {choice.get('finish_reason')}")
                if not isinstance(content, str):
                    raise ValueError("Model response content is not text")
                result["labels"] = parse_labels(content)
                result["status"] = "ok"
            except HTTPError as error:
                result["error"] = f"HTTP {error.code}: {error.read().decode('utf-8', errors='replace')}"
                connection_failed = True
            except (URLError, TimeoutError, OSError) as error:
                result["error"] = str(error)
                connection_failed = True
            except (ValueError, TypeError, KeyError, IndexError) as error:
                result["error"] = str(error)
            result["seconds"] = time.monotonic() - start
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            handle.flush()
            print(f"{index}/{len(failed)} {result['status']}: {record['id']}", flush=True)
            if result["error"]:
                print(f"  Reason: {result['error']}", flush=True)
            if connection_failed:
                raise SystemExit("Connection/server error saved; stopped. Rerun this command after fixing it.")
    print("Retry attempts appended. Re-evaluate into a new output directory; latest attempt per ID wins.")


if __name__ == "__main__":
    main()
