# PROJECT_CONTEXT.md

> Read this entire file before writing any code. This is the authoritative spec — do not deviate from file paths, schema fields, or interfaces defined here without flagging the conflict first. If a requirement here is ambiguous, prefer the interpretation that keeps stages independently runnable and testable in isolation.

---

## 0. What you are building

A Gen-AI **email suggested-response system** for customer support tickets, plus a **system that measures how accurate the suggested replies are**. The accuracy-measurement system is the primary deliverable — weight code quality and completeness there over the reply-generation code.

**Core design decision (do not deviate):** "trained on a dataset" is implemented as **retrieval-augmented few-shot prompting**, not fine-tuning. There is no training loop, no gradient updates, no GPU job. "Training" = the dataset is built once, then used at inference time as a retrieval pool for few-shot examples in a prompt. State this decision explicitly in the README; do not attempt to fine-tune a model.

---

## 1. Repository structure — create exactly this layout

```
project/
├── PROJECT_CONTEXT.md
├── README.md
├── requirements.txt
├── config.py
├── data/
│   ├── schema.json
│   ├── dataset.json
│   └── validate_dataset.py
├── src/
│   ├── generate_dataset.py
│   ├── retrieval.py
│   ├── generate_reply.py
│   └── run_pipeline.py
├── eval/
│   ├── metrics.py
│   ├── llm_judge.py
│   └── run_eval.py
└── outputs/
    ├── predictions.json
    └── eval_report.json
```

**Hard rule:** each script in `src/` and `eval/` is invokable standalone from the command line and communicates with other stages *only* by reading/writing the JSON files listed above. Never import functions across stage boundaries (e.g. `run_eval.py` must not import from `generate_reply.py`). No shared in-memory state. No hidden execution order beyond what's in the README.

---

## 2. `data/dataset.json` — schema contract (already generated, do not regenerate)

The dataset already exists at `data/dataset.json` with **100 records**: **70 `train` / 30 `test`**. Do not create a validate/dev split. Treat this file as fixed input — `generate_dataset.py` should exist for documentation/reproducibility purposes but must not be run to overwrite the existing file without explicit instruction.

Record shape:

```json
{
  "id": "tk_0007",
  "split": "train",
  "intent": "refund_request",
  "customer_email": {
    "subject": "string",
    "body": "string",
    "tone": "angry|neutral|polite|confused|frustrated"
  },
  "agent_reply": "string",
  "meta": {
    "generated_by": "synthetic",
    "difficulty": "easy|medium|hard"
  }
}
```

Fixed intent taxonomy (do not add/rename without updating `schema.json` and `metrics.py` together):
```
refund_request, shipping_delay, login_issue, billing_dispute,
feature_request, cancellation, complaint, praise
```

`data/schema.json` must be a JSON Schema file validating every field/enum above. `data/validate_dataset.py` loads `dataset.json`, validates every record against `schema.json`, and on any failure prints the offending record's `id` and exits non-zero. Never fail silently or skip a bad record.

**Critical invariant — enforce in code, not just docs:** `retrieval.py` must only ever read/search records where `split == "train"`. Never let retrieval or few-shot example selection touch `split == "test"` records. Add an assertion for this, don't just rely on filtering logic being correct by convention.

---

## 3. Pipeline — build in this order

### `src/retrieval.py`
- Input: a query email (`subject`, `body`).
- Load `data/dataset.json`, filter to `split == "train"` only.
- Embed the query and all train `customer_email.body` (+ subject) text using `sentence-transformers` (`all-MiniLM-L6-v2` or similar small model) — CPU only, no GPU required or expected.
- If `sentence-transformers` is unavailable or too slow to set up, fall back to `sklearn` `TfidfVectorizer` + cosine similarity. Either is acceptable; do not attempt fine-tuning an embedding model.
- Return top-`k` (default `k=4`, configurable in `config.py`) most similar train records, each with their `agent_reply` and `intent`.
- Expose one function: `retrieve(query_email: dict, k: int = None) -> list[dict]`.

### `src/generate_reply.py`
- Input: a query email + the retrieved train records from `retrieval.py`.
- Construct a single prompt: system instructions + the `k` retrieved (email → reply) pairs as few-shot examples + the new query email.
- Call the LLM API **once per email** — inference only, no fine-tuning.
- Return plain text suggested reply.
- Expose one function: `generate_reply(query_email: dict, retrieved: list[dict]) -> str`.

### `src/run_pipeline.py`
- CLI entry point: `python src/run_pipeline.py "<subject>" "<body>"` (or reads a JSON file path — either is fine, document whichever you pick in README).
- Calls `retrieve()` then `generate_reply()`, prints the suggested reply to stdout.
- Also supports a batch mode: `python src/run_pipeline.py --test-set` which runs every `split == "test"` record through the pipeline and writes `outputs/predictions.json` in this shape:

```json
[
  { "id": "tk_0071", "suggested_reply": "string", "retrieved_ids": ["tk_0001", "tk_0009"] }
]
```

---

## 4. Evaluation — the graded core, build this thoroughly

### `eval/metrics.py`
Implement each as an independent function taking `(gold_reply: str, predicted_reply: str, gold_record: dict)` where relevant:
- `rouge_l_score(gold, pred) -> float`
- `semantic_similarity(gold, pred) -> float` (cosine similarity of embeddings, reuse the same embedding approach as retrieval)
- `intent_match(gold_record, predicted_reply) -> bool` (rule/keyword-based check that the reply addresses the record's `intent`)
- `safety_check(predicted_reply) -> dict` (flags: does it promise unverifiable things like guaranteed refunds/dates; simple rule-based keyword flags are fine)

### `eval/llm_judge.py`
- One function: `judge(customer_email: dict, gold_reply: str, predicted_reply: str) -> dict`
- Single LLM call per example with a fixed rubric prompt scoring 1–5 on: correctness, completeness, tone appropriateness, hallucination risk.
- Return structured JSON (parse and validate the LLM's output; if parsing fails, retry once, then fail loudly with the record id — do not silently default to a score).

### `eval/run_eval.py`
- Reads **only** `data/dataset.json` (filtered to `split == "test"`) and `outputs/predictions.json`. Takes no other input. Must be runnable independently of how predictions were generated.
- For each test record, joins gold + prediction by `id`, runs all `metrics.py` functions + `llm_judge.judge()`.
- Writes `outputs/eval_report.json`:

```json
{
  "per_example": [
    {
      "id": "tk_0071",
      "rouge_l": 0.0,
      "semantic_similarity": 0.0,
      "intent_match": true,
      "safety_flags": [],
      "llm_judge": { "correctness": 0, "completeness": 0, "tone": 0, "hallucination_risk": 0 }
    }
  ],
  "aggregate": {
    "rouge_l_mean": 0.0,
    "semantic_similarity_mean": 0.0,
    "intent_match_rate": 0.0,
    "llm_judge_means": { "correctness": 0.0, "completeness": 0.0, "tone": 0.0, "hallucination_risk": 0.0 }
  },
  "disagreement_analysis": [
    {
      "id": "tk_0071",
      "note": "one-line explanation of why automatic metrics and LLM judge disagreed on this example"
    }
  ]
}
```
- `disagreement_analysis`: programmatically flag cases where `rouge_l` is low (e.g. bottom third) but `llm_judge.correctness` is high (e.g. top third), or vice versa. Include a short generated note per flagged case. This section is not optional — it is the main differentiator being graded.

---

## 5. Coding conventions

- Python 3.10+, single `requirements.txt`, no unpinned exotic dependencies.
- All config (model name/version, `k`, file paths, API model string) lives in `config.py` only — never hardcoded inline in more than one place.
- Fail loudly everywhere: validate inputs at the top of every script, raise with the offending record's `id` on any malformed data, never `except: pass`.
- No global mutable state shared between stages.
- Every script must run standalone via `python <path>` with no undocumented setup steps.

---

## 6. Compute & deployment — do not deviate from this scope

- **No fine-tuning, no training loop, no GPU required.** Embedding ~100 short records and cosine similarity runs on CPU in milliseconds.
- Deployment = **runnable locally, not hosted.** Deliverable is the CLI (`run_pipeline.py`). A thin FastAPI wrapper is optional and only worth building if the eval harness above is already fully complete. Do not deploy to external infra (Render, HF Spaces, etc.).

---

## 7. README.md must explicitly state

- Why retrieval + few-shot was chosen over fine-tuning (time constraint).
- Dataset is synthetic (100 records, 70/30 split) — what would change at scale (real tickets, human-labeled gold replies, inter-annotator agreement).
- Named weaknesses of each metric (ROUGE penalizes valid paraphrase; LLM-judge can favor its own writing style; embedding similarity can miss factual errors).
- Explicit confirmation that retrieval only ever draws from `train`, never `test`.
- What "deployment" means here and why (CLI/local-only).

---

## 8. Build order for the agent to follow

1. `data/schema.json` + `data/validate_dataset.py` → run validation against existing `data/dataset.json`, confirm it passes.
2. `config.py`.
3. `src/retrieval.py` → test it returns sensible top-k for a sample query, confirm it never touches `test` records.
4. `src/generate_reply.py` → test on one sample email.
5. `src/run_pipeline.py` (single-email mode, then `--test-set` batch mode) → produces `outputs/predictions.json` for all 30 test records.
6. `eval/metrics.py`, `eval/llm_judge.py`, `eval/run_eval.py` → produces `outputs/eval_report.json` including `disagreement_analysis`.
7. `README.md` covering section 7 above.

Do not skip ahead to eval before the pipeline produces valid `predictions.json` for all 30 test records — `run_eval.py` has nothing to score without it.
