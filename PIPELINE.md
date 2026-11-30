# English Subtask 1 experiment pipeline

Status: preparation and local baseline code provided for review. The baseline
has not been executed by the assistant; no model requests have been made by the
assistant. The evaluation script is planned, not implemented.

## 1. Split labeled training releases into local train and dev

The intended split is 50/50, with similar frame prevalence in both halves.
Examples use fresh `_50` directories to preserve the earlier 80/20 split and
prepared files. Changing the script default does not change existing datasets.
Whole article groups are split in half (rounded for odd totals); paragraph
counts are targeted near half within the configured tolerance, not guaranteed
identical because articles are kept intact.

Review and run this first:

```sh
python3 scripts/split_training_dev.py --source data/subtask1_english --train-output data/subtask1_english_training_50 --dev-output data/subtask1_english_training_dev_50 --dev-ratio 0.5 --seed 42
```

The source must contain the numbered `1_` and `2_` release folders. It can also
be `data/original`; only English labeled ST1 documents from those two releases
are selected. The official competition dev release and Russian release are
excluded. This script has not been executed by the assistant.

The new output contains:

```text
subtask1_english_training_50/
    <original release paths>/EN/...
    split_manifest.json
    frame_distribution.csv
subtask1_english_training_dev_50/
    <original release paths>/EN/...
    split_manifest.json
    frame_distribution.csv
```

Both partitions retain their own filtered gold annotations and raw article
files. Whole articles stay together. Identical articles (after line-ending
normalization and trimming for duplicate detection only) are grouped together
across releases. Source text is copied unchanged. A seeded multi-label balance
search uses ten restarts and article-group swaps to target 50% of paragraph and
frame counts for dev. It balances the combined releases, not each release
separately. The default acceptance limit is a 2 percentage point difference in
train/dev prevalence for every frame and NONE, and a 2 percentage point deviation
from the requested dev paragraph share. If a candidate fails either check, the
script stops before creating output. Increase `--search-steps` to search longer;
`--max-gap-pp` and `--ratio-tolerance-pp` explicitly configure acceptance limits.
The heuristic does not guarantee finding the globally best split.

Prevalence means paragraphs with a frame divided by all paragraphs in that
partition: for example, Security in 17% of train paragraphs should be close to
17% of dev paragraphs. Multi-label percentages can sum above 100%. The CSV in
both output folders reports counts, percentages, and gaps for every frame and
NONE. Exact equality may be impossible with whole articles, rare labels, and
overlapping frames. Near duplicates and shared paragraphs are not detected.

The manifest saves the assignments, content hashes, settings, and counts. Keep
it and the split fixed across experiments. Existing output folders are refused.
Only text and ST1 annotation files needed for preparation are copied; combined
JSON/ZIP annotation bundles are omitted to avoid retaining unsplit annotations.

## 2. Prepare paragraphs and separate gold labels

Run manually from the project directory after reviewing the script:

```sh
python3 scripts/prepare_paragraphs.py --source data/subtask1_english_training_dev_50 --output data/prepared/subtask1_english_training_dev_50 --partition dev
```

This prepares the new labeled local dev set for baseline inference and scoring.
When training/retrieval data is needed later, prepare it separately:

```sh
python3 scripts/prepare_paragraphs.py --source data/subtask1_english_training_50 --output data/prepared/subtask1_english_training_50 --partition train
```

Both input (`--source`) and output (`--output`) are required; neither folder is
hardcoded. Choose any dataset root containing the same numbered release folders
and their nested `EN` folders. A single release folder or an `EN` folder itself
also works. Folder names above the releases can change without code changes.
The script refuses to overwrite an existing output directory. Source files
remain unchanged.

This parser implements Subtask 1 only. A future `data/subtask2_english` selection
can use the same folder convention, but will need its own task-specific parser
and evaluation rules. Passing Subtask 2 files through a paragraph/frame parser
would not make a valid Subtask 2 experiment. Input/output configuration and run
management can be shared between tasks.

Outputs:

- `train_paragraphs.jsonl`: IDs, document IDs, provenance, offsets, and paragraph
  text from the labeled training releases. No gold labels or annotation text.
- `train_gold.jsonl`: the same paragraph IDs and their gold label lists only.
- `dev_paragraphs.jsonl`: IDs, provenance, offsets, and text for development.
- `dev_gold.jsonl`: gold labels for the new local dev set. Gold files are written
  only where labels are actually available. The official competition dev inputs
  still lack ST1 gold labels.
- `manifest.json`: source annotation hashes, counts, frame names, and conventions.

Each ID includes the release, language path, document name, and start/end offsets.
IDs are relative to the chosen source root; use the same root convention across
experiments to keep IDs consistent. For a directly selected `EN` folder, IDs
start with `EN/`; its parent release name is not included.
Empty label lists mean no annotated frame, rather than missing gold. Missing
gold is represented by absence of a gold record. Only annotated/provided spans
are extracted; unannotated text is not turned into negative examples.

The parser handles literal backslash-t separators and genuine tabs and preserves
original line endings. Per document, it compares Unicode-character and UTF-16
offset interpretations against supplied reference paragraphs, using the one
with more matches after whitespace normalization for comparison only. Ties and
files without references use Unicode characters. Each record saves `offset_unit`
and `reference_status`. Invalid labels/offsets or incomplete references stop
preparation. Whitespace differences are marked; other reference differences
produce warnings and are listed in `manifest.json` for review. Raw document text
is retained, not replaced with the edited/flattened reference text. Review any
`reference_text_differences` before running the benchmark.

Only files for the selected partition are written. `--partition` tells the parser
that labeled training-source articles have been assigned to local dev or train;
without it, annotation files are treated as train and participant files as dev.

The fourth release contains Russian data only and is skipped. The initial
release lacks negative/NONE instances, so report results by source release as
well as overall. Paragraph preparation does not split or deduplicate further.

## Evaluation policy

An already trained LLM can be evaluated on the supplied training data without
fitting model weights. Call this evaluation on the supplied training release,
rather than an official test result. Once examples are used to adjust prompts
or choose models, they become development examples.

Use the local dev partition above for the initial benchmark, and train for
future retrieval or classifier fitting. If local dev results guide prompt/model
choices, call it a development benchmark; reserve a further untouched test set
later if an independent final evaluation is needed. Do not use local dev labels
in model prompts or retrieve labeled examples from local dev. The official dev
inputs can receive predictions, but cannot be scored locally with the currently
supplied ST1 participant file.

## 3. Local LM Studio baseline

Configured in `configs/baseline_lmstudio.json`: model `google/gemma-4-e4b`,
server `http://127.0.0.1:1234`, temperature 0, maximum 1024 output tokens,
and a 180-second timeout. Record exact model file/quantization, LM Studio version,
and relevant server settings in `model_file_notes` before the benchmark.
Temperature 0 does not guarantee identical results across hardware/runtimes.
The code uses Python's standard library and makes no OpenAI-hosted requests.

Load the specified model and start the server in LM Studio yourself. The runner
uses LM Studio's documented local `POST /v1/chat/completions` endpoint:
https://lmstudio.ai/docs/developer/openai-compat

Review the prompt in `prompts/baseline_names_only.txt`. Preview without network
requests or output writes:

```sh
python3 scripts/run_baseline.py --input data/prepared/subtask1_english_training_dev_50/dev_paragraphs.jsonl --run-dir runs/gemma_names_only_50
```

Run a three-paragraph connection/output check manually:

```sh
python3 scripts/run_baseline.py --input data/prepared/subtask1_english_training_dev_50/dev_paragraphs.jsonl --run-dir runs/gemma_names_only_50 --limit 3 --execute
```

After reviewing those results, continue the same run:

```sh
python3 scripts/run_baseline.py --input data/prepared/subtask1_english_training_dev_50/dev_paragraphs.jsonl --run-dir runs/gemma_names_only_50 --resume --execute
```

If the prompt or config changes after the check, use a new run directory. Resume
requires unchanged input contents, configuration, prompt, frame list, and runner.
The script reads only the paragraph file; it does not open the gold file.

Baseline: zero-shot classification using the allowed frame names only, without
frame definitions, labeled examples, retrieval, TF-IDF, or embeddings. The names
are needed to specify the target taxonomy. Use one independent request per
paragraph and send only paragraph text plus the fixed classification prompt.
Do not send IDs, provenance, or gold records to the model.

Proposed prompt (draft for review):

```text
Identify all frames expressed in the paragraph.
Select only from the allowed frame names listed below.
Return only a JSON object with a "labels" array containing the selected names.
If none apply, return {"labels": []}.

Allowed frame names:
<the 14 frame names from the preparation manifest, without definitions>

Paragraph:
<paragraph text>
```

`scripts/run_baseline.py` saves `run_config.json` and `predictions.jsonl` in the
chosen run directory. Results contain paragraph IDs, timestamps, raw responses,
parsed label lists, timings, and errors. Requests are independent, with no chat
history. No definitions, examples, or grammar constraints are applied. The parser
accepts bare JSON or JSON inside one complete Markdown code fence, without
changing the predicted labels. Truncated responses, extra prose, duplicate labels, and
unknown names are recorded as errors with `labels: null`, never as NONE.

Resume skips successful IDs and retries failed/missing IDs. The output is an
append-only attempt log: use the latest record per ID for evaluation. A server
error is saved and stops the run; malformed model output is saved and processing
continues. An interrupted/incomplete JSONL line causes resume to fail for manual
inspection rather than silently discarding data. Endpoint/model availability
and real generation have not yet been tested by the assistant.

## 4. Shared evaluation

The evaluator should accept gold and prediction files, match by stable ID, and
report missing/failed predictions separately. Save per-frame true positives,
false positives, false negatives, precision, recall, F1, and support in CSV;
micro/macro-F1 and exact label-set accuracy in JSON; a readable report in Markdown.
Report evaluation coverage and use one explicit failure policy across methods.

## 5. Extend the prediction method

Keep preparation, saved evaluation IDs, prediction format, and evaluation shared.
Use separate prediction methods rather than forcing every experiment through
TF-IDF, embeddings, and an LLM in sequence:

```text
Shared prepared paragraphs and evaluation IDs
    -> local LLM, label names only             -> predictions
    -> local LLM, definitions                  -> predictions
    -> TF-IDF or embedding retrieval + LLM     -> predictions
    -> TF-IDF + trained multi-label classifier -> predictions
    -> embeddings + trained classifier        -> predictions
    -> fine-tuned transformer classifier       -> predictions
All prediction files -> the same evaluator
```

Future fitted methods and retrieval indexes must use only the designated
training pool. TF-IDF and embeddings are optional representations/retrieval
methods, not prerequisites for the first baseline.
