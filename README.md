# Customer Support Suggested-Response & Evaluation System

This project implements a Gen-AI customer support suggested-response system using retrieval-augmented few-shot prompting, alongside a comprehensive evaluation suite to measure the accuracy and quality of suggested replies.

---

## Technical Design Decisions

### Why Retrieval-Augmented Few-Shot Prompting?
Instead of fine-tuning a model (which requires extensive training loops, gradient updates, GPU jobs, and large datasets), we utilize **retrieval-augmented few-shot prompting**. This design selection was made because:
- **Zero Training Overhead**: No model training is needed; the dataset acts as a retrieval pool.
- **Dynamic Adaptability**: New instructions and examples can be added to the training set instantly without retraining.
- **Cost and Time Efficiency**: Perfect for fast execution and lightweight local setups.

### Zero Test Leakage Invariant
A critical safeguard is built into the codebase: the retrieval module (`src/retrieval.py`) is programmatically restricted to search only records where `split == "train"`. Assertions are placed in the code to ensure `test` records are never accessed or retrieved during inference.

### Metric Weaknesses & Trade-offs
Each metric used in our evaluation has known limitations, which we analyze programmatically:
1. **ROUGE-L**: A lexical overlap metric. It penalizes valid paraphrases that use different words to convey the same meaning.
2. **Semantic Similarity**: Measures cosine similarity of neural/vector embeddings. It can fail to catch factual errors (e.g. swapping "refund approved" with "refund denied" has high semantic similarity but opposite meaning).
3. **LLM-Judge**: Evaluates responses using a rubric. It is subject to self-preference bias (favoring its own writing style) and API flakiness.
4. **Intent Match**: Rule/keyword-based checking. It is prone to false negatives if intent-related keywords are absent but the response is valid.

---

## Dataset Generation & Representativeness

### Source and Construction
The dataset is stored in the file [data/dataset.json](file:///Users/deathnote/Desktop/Hiver%20/data/dataset.json) and consists of 100 synthetically generated customer support tickets. It was created using an LLM instructed with the following exact prompt:

```text
You are generating a synthetic dataset of customer-support email tickets for a Gen-AI suggested-response system. Output ONLY valid JSON — no prose, no markdown fences.
Generate a JSON array of ticket objects. Each object must follow this exact schema:
{ "id": "tk_XXXX", // zero-padded 4-digit sequential id "split": "train" | "test", "intent": one of ["refund_request", "shipping_delay", "login_issue", "billing_dispute", "feature_request", "cancellation", "complaint", "praise"], "customer_email": { "subject": "<realistic subject line, 3-8 words>", "body": "<realistic customer email, 2-6 sentences>", "tone": one of ["angry", "neutral", "polite", "confused", "frustrated"] }, "agent_reply": "<a helpful, professional support agent reply that directly resolves or addresses the customer_email, 3-6 sentences, matches the tone appropriately e.g. more empathetic if customer is angry/frustrated>", "meta": { "generated_by": "synthetic", "difficulty": one of ["easy", "medium", "hard"] } }
Requirements:

1. Generate exactly 100 records total: 70 with "split": "train" and 30 with "split": "test".
2. Distribute intents as evenly as possible across all 8 categories (roughly 8-9 train examples and 3-4 test examples per intent).
3. Vary tone, length, and phrasing across records — do NOT reuse sentence templates. Each customer_email.body must read like a different real person wrote it.
4. Include realistic imperfections in ~15% of customer emails: typos, run-on sentences, vague or incomplete asks, missing order numbers.
5. "difficulty" should reflect how hard the ticket is to resolve well: easy = single clear issue, medium = some ambiguity or missing info, hard = multiple issues in one email or emotionally charged/escalated.
6. agent_reply must be genuinely well-written and specific to that email's content — never generic boilerplate like "Thank you for contacting us" with no substance.
7. Do not repeat the same customer scenario twice, even with different wording — each ticket should represent a distinct situation, across BOTH splits (a test-split ticket must not be a reworded train-split ticket).
8. ids must be unique and sequential: tk_0001, tk_0002, ... tk_0100, assigned in the order records are generated (train records and test records can be interleaved in id order, but every id 0001-0100 must appear exactly once).
9. Ensure the "test" split covers all 8 intents and a mix of all 3 difficulty levels — it must not skew toward only easy/common cases.
Output the full JSON array now. If you need to generate in two batches due to length, generate all 70 "train" records first (ids can be non-contiguous — just track which ids you've used), then generate all 30 "test" records, explicitly avoiding any repeated scenario from the train batch.
```

The resulting dataset satisfies the following constraints:
* **Taxonomy**: 8 distinct intents (`refund_request`, `shipping_delay`, `login_issue`, `billing_dispute`, `feature_request`, `cancellation`, `complaint`, `praise`).
* **Tone**: Distributed across `angry`, `neutral`, `polite`, `confused`, and `frustrated`.
* **Imperfections**: ~15% of the customer emails contain realistic flaws (typos, run-on sentences, missing order numbers, and vague asks) to mimic actual customer communications.
* **Difficulty Levels**: Categorized into `easy` (single clear issue), `medium` (some ambiguity/missing details), and `hard` (multiple overlapping concerns or highly escalated/emotionally charged emails).

### Why It Is Representative
This dataset acts as an accurate proxy for a production support ticket pipeline:
1. **Balanced Distribution**: Features roughly 8-9 training records and 3-4 testing records per intent, ensuring the models are evaluated across all categories.
2. **Scenario Uniqueness**: Prompt rules ensured that no support scenario was duplicated, ensuring a diverse range of resolutions.
3. **Programmatic Validation**: We enforce this schema via [schema.json](file:///Users/deathnote/Desktop/Hiver%20/data/schema.json) and programmatically validate all 100 records using [validate_dataset.py](file:///Users/deathnote/Desktop/Hiver%20/data/validate_dataset.py) to prevent any formatting or ID conflicts.

---

## Repository Structure

```
project/
├── PROJECT_CONTEXT.md
├── README.md
├── openapi.yaml             # Swagger / OpenAPI 3.0 API Documentation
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

---

## How to Run the Project

### 1. Prerequisites & Environment Setup
Make sure you are inside the virtual environment:
```bash
# Activate the virtual environment
source .venv/bin/activate
```

Set your API keys. You can do this in two ways:

#### Option A: Automatic Loading via `.env` (Recommended)
Copy the `.env.example` template and fill in your keys:
```bash
cp .env.example .env
# Edit .env with your favorite editor and paste your API keys
```

#### Option B: Export Manually in Terminal
```bash
export OPENROUTER_API_KEY="your_api_key_here"
export GROQ_API_KEY="your_groq_key_here"
```

### 2. Validate the Dataset Schema
To ensure the dataset matches the JSON schema contract:
```bash
python data/validate_dataset.py
```

### 3. Generate Suggestions (Inference)

#### A. Single Email Mode
To generate a response for a single customer ticket:
```bash
python src/run_pipeline.py "Subject of the email" "Body of the email"
```

#### B. Batch Mode (Test Set)
To run inference over all 25 test records and generate `outputs/predictions.json`:
```bash
python src/run_pipeline.py --test-set
```

### 4. Run the Evaluation Suite
Once predictions are generated, calculate metrics, run the LLM judge, and generate `outputs/eval_report.json` (including disagreement analysis):
```bash
python eval/run_eval.py
```

---

## Deployment & Scale Considerations

### Local CLI Deployment
"Deployment" in this context refers to a locally runnable CLI command. This fits the requirement for low-latency, sandboxed processing of sensitive ticket data, avoiding external hosting setup costs.

### Moving to Production Scale
If scaled to production customer tickets:
1. **Real Datasets**: Synthetic data would be replaced with real, human-curated and labeled support tickets.
2. **Inter-Annotator Agreement**: When building gold-standard references, multiple human annotators would grade responses to calculate agreement metrics (like Cohen's Kappa) to ensure reference quality.
3. **Database Retrieval**: Vector databases (e.g. Qdrant, Pinecone) would replace the in-memory cosine-similarity matrix for millisecond retrieval over millions of tickets.

---

## Evaluation Results (25 Test Cases)

The evaluation suite was executed over the test set of 25 records. The summary metrics and results are as follows:

### 1. Automatic & Lexical Metrics
* **ROUGE-L Mean**: `0.2746` (Reflects the difference in syntactic phrasing between the generated reply and the gold reference response, though semantic content remains highly aligned).
* **Semantic Similarity Mean**: `0.7705` (Measures the cosine similarity of the generated response vs. gold reply embeddings using `sentence-transformers`).
* **Intent Match Rate**: `100.0%` (Every generated reply correctly addressed the underlying intent of the ticket, matching intent-specific keywords).

### 2. LLM-Judge Metrics (Scored 1-5)
The LLM Judge evaluated the responses across 4 rubrics:
* **Correctness Mean**: `4.04 / 5.0`
* **Completeness Mean**: `4.12 / 5.0`
* **Tone Appropriateness Mean**: `4.80 / 5.0`
* **Hallucination Risk Mean**: `4.52 / 5.0` (Where 5 means zero hallucination risk / fully grounded).

### 3. Disagreement Analysis
* **Total Disagreements Flagged**: `18` cases.
* **Findings**: The LLM judge successfully flagged cases of low lexical overlap (e.g. ROUGE-L ~0.20) that still achieved high correctness (e.g. 4/5 or 5/5) because of semantic paraphrasing (e.g. rephrasing "processed a full refund" to "initiated a full refund" or "credited back to your original payment method"). The generated `paraphrase_note` field captures these rewordings directly.

---

## System Architecture

The following diagram illustrates the flow of the Suggested-Response generation pipeline and the Evaluation harness:

```mermaid
flowchart TD
    subgraph Inference Pipeline
        A[New Customer Ticket] --> B[retrieval.py]
        C[(dataset.json: Train Split)] --> B
        B -- "Top-k Context Examples" --> D[generate_reply.py]
        D -- "Construct Few-Shot Prompt" --> E[Inference LLM: OpenRouter]
        E -- "Raw Content" --> F[parse_generated_reply]
        F -- "Clean Suggestion" --> G[outputs/predictions.json]
    end

    subgraph Evaluation Harness
        G --> H[run_eval.py]
        I[(dataset.json: Test Split)] --> H
        H -- "Run Metrics" --> J[metrics.py]
        H -- "Grade Response" --> K[llm_judge.py]
        K -- "API Call" --> L[Judge LLM: Groq]
        J -- "ROUGE-L, Similarity, Intent, Safety" --> M[eval_report.json]
        L -- "Scores & Paraphrase Notes" --> K
        K --> M
    end
```

---

## Architectural & Evaluation Weak Points

While the pipeline is lightweight and robust for local execution, several weak points must be addressed before moving to a production environment:

### 1. Architectural Weak Points & Corrections

* **In-Memory Cosine Similarity Matrix**:
  * *Weakness*: Currently loads all training data into local memory and calculates similarities on-the-fly. This does not scale to millions of historical tickets.
  * *Correction*: Move from in-memory arrays to a dedicated **Vector Database** (e.g., Qdrant, Pinecone, or pgvector) with indexing (HNSW) for sub-millisecond retrieval at scale.
* **PII & Safety Guardrail Gaps**:
  * *Weakness*: Suggested replies are sent directly to customer support without checking for Personally Identifiable Information (PII) leakage or toxic/adversarial inputs.
  * *Correction*: Implement dedicated guardrail middleware (e.g., NeMo Guardrails, Llama Guard, or Microsoft Presidio) both *before* sending to the LLM (input filtering) and *after* reply generation (output validation).
* **Static Context Length in Few-Shot Selection**:
  * *Weakness*: Assumes a fixed `k=4` without verifying if retrieved examples exceed the LLM's context token length. Extremely long past emails could cause context overflow.
  * *Correction*: Implement dynamic token-length counts on retrieved examples and reduce `k` dynamically to stay safely within token limits.

### 2. Evaluation Harness Weak Points & Corrections

* **Rule-based Keyword Intent Matching**:
  * *Weakness*: Checking intent alignment via simple keywords is brittle, leading to false negatives (if the model resolves the ticket without using exact keywords) or false positives (if keywords are used in the wrong context).
  * *Correction*: Replace keyword matching with a fast, lightweight local classifier (e.g. fine-tuned BERT or SetFit) to classify the intent of the generated reply.
* **Single LLM Judge Bias**:
  * *Weakness*: A single LLM judge is vulnerable to "self-preference bias" (scoring its own generations higher) and lacks human-grounded calibration.
  * *Correction*: Introduce a multi-judge consensus system (e.g. consensus scoring using Llama-3 and Claude) and perform regular **Human-in-the-Loop** calibration tests to calculate the agreement score (Cohen's Kappa) between the LLM Judge and human support auditors.
* **Fuzzy Safety Checks**:
  * *Weakness*: The safety check relies on simple string patterns. It can miss sophisticated, risky promises phrased in novel ways.
  * *Correction*: Shift safety evaluation directly into the LLM Judge prompt or use dedicated security classification models.

---

## Docker Deployment & Usage

We have containerized the application with a highly efficient, CPU-optimized configuration:
1. **Lightweight Python Base**: Uses `python:3.11-slim`.
2. **CPU-Optimized PyTorch**: Installs the CPU-only version of PyTorch directly to reduce the image footprint by over **1.5 GB**.
3. **Pre-cached Embeddings**: Pre-downloads the `all-MiniLM-L6-v2` transformer model during the Docker build stage to eliminate startup network latency at runtime.

### 1. Build the Docker Image
```bash
docker build -t hiver-support-system .
```

### 2. Run Single Email Generation (Ad-hoc)
```bash
docker run --rm \
  -e OPENROUTER_API_KEY="your_openrouter_key" \
  hiver-support-system src/run_pipeline.py "Refund inquiry" "I was charged twice on my invoice."
```

### 3. Run Batch Inference on Test Set
To generate the `predictions.json` file inside a mounted directory:
```bash
docker run --rm \
  -v $(pwd)/outputs:/app/outputs \
  -e OPENROUTER_API_KEY="your_openrouter_key" \
  hiver-support-system src/run_pipeline.py --test-set
```

### 4. Run Evaluation Suite
```bash
docker run --rm \
  -v $(pwd)/outputs:/app/outputs \
  -e GROQ_API_KEY="your_groq_key" \
  hiver-support-system eval/run_eval.py
```

---

## How AI Tools Were Used

This project was built in pair-programming partnership with an AI coding assistant (Antigravity). The division of tasks was structured to leverage the strengths of both parties:
* **Task Automation**: AI was used to draft initial boilerplate Python scripts, formulate the OpenAPI Swagger schemas, and write regex patterns for response parsing.
* **Architecture and Strategy**: The core architecture of the multi-layer evaluation suite, programmatic zero-leakage RAG guards, and the dual-model configuration (separating generation and judging to prevent bias) was collaboratively designed and verified.
* **Refining and Hardening**: AI tools were used to construct safety rules, refine the prompt templates for rate limit mitigation, and design the CPU-optimized Dockerfile build script. All code was iteratively tested, reviewed, and finalized on a local runtime.
