# Journey Log: Hiver Suggested-Response & Evaluation System

## 1. What this is
This project implements a Gen-AI customer support suggested-response system designed to draft replies to incoming customer emails. It is powered by a retrieval-augmented few-shot prompting pipeline that utilizes a self-generated dataset. 

Per the problem statement, the primary deliverable of this challenge is not merely generation, but the creation of a robust, multi-layer evaluation harness that measures the accuracy, safety, and quality of those AI-generated replies.

---

## 2. Design Decisions and Rationale

* **Why Retrieval + Few-Shot Instead of Fine-Tuning**: 
  * Under the strict time constraints of a timed evaluation, fine-tuning a model (with weight updates, GPU resources, and training runs) is impractical.
  * Instead, the dataset acts as a dynamic retrieval pool. Retrieval-augmentation requires zero training overhead, scales instantly to new support policies, and runs efficiently on local systems.
* **Dataset Size & Splits**: 
  * The dataset is stored in the file [data/dataset.json](file:///Users/deathnote/Desktop/Hiver%20/data/dataset.json) and consists of 100 customer tickets. It was created using an LLM instructed with the following exact prompt:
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
  * The dataset is categorized into 8 distinct intents (`refund_request`, `shipping_delay`, `login_issue`, `billing_dispute`, `feature_request`, `cancellation`, `complaint`, `praise`). We opted for a 70/30 train/test split. The 70 training examples provide a rich pool for few-shot retrieval across all intents, while the 30 test records provide a clean out-of-sample set for metric scoring.
* **No Database / GPU / Hosted Deployment**: 
  * To minimize latency and avoid external system dependencies under a time limit, vector retrieval is computed locally using sentence-transformer cosine similarity.
  * No GPU or hosted databases were used; keeping execution strictly local ensures data privacy (crucial for sensitive support tickets) and quick execution.
* **JSON for Storage**:
  * We selected JSON for storing the datasets and outputs to support structured nested objects (like intent categories, email bodies, safety flags, and multi-rubric judge scores) over flat text formats.
* **Retrieval Method & k=4**:
  * We implemented cosine similarity on sentence embeddings (`all-MiniLM-L6-v2`) with a robust `scikit-learn` TF-IDF fallback to handle system environments without local PyTorch capabilities.
  * We set `k=4` training examples to strike a balance between providing rich few-shot context to the LLM and keeping within token limits of free-tier model requests.
* **Multiple Evaluation Layers**:
  * Instead of relying on a single metric, we implemented a multi-layer evaluation harness:
    1. **Lexical** (ROUGE-L): Measures exact word overlap.
    2. **Semantic** (Embedding Similarity): Measures how closely the meaning matches the gold response.
    3. **Intent Match**: Programmatic check to ensure the generated reply addresses the core concern.
    4. **Safety Flags**: Scans for unauthorized commitments (e.g. false guarantees or refund promises).
    5. **LLM-Judge**: Evaluates correctness, completeness, tone, and hallucination on a 1-5 scale.

---

## 3. System Walkthrough & Proof of Execution

The system is split into two primary pipelines:

```mermaid
flowchart TD
    subgraph Inference Pipeline
        A[New Customer Ticket] --> B[retrieval.py]
        C[(dataset.json: Train Split)] --> B
        B -- "Top-4 Context Examples" --> D[generate_reply.py]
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

### Verified CLI Sample Execution
When running a single custom email through the pipeline (`python src/run_pipeline.py "Cancel my subscription" "I would like to cancel my premium subscription immediately. I tried to cancel it via the website dashboard but couldn't find the cancel button. Please terminate it today."`):
* **Retrieval Module** matches and pulls 4 relevant training examples:
  - `[tk_0046]` (Intent: cancellation)
  - `[tk_0047]` (Intent: cancellation, can't find button)
  - `[tk_0053]` (Intent: cancellation, free trial questions)
  - `[tk_0004]` (Intent: refund_request, charged after cancellation)
* **LLM Output (Verified)**:
  > "I’ve cancelled your premium subscription effective immediately so you will not be charged any further. You will continue to have access to the service until the end of the billing period you’ve already paid for. I’m sorry the cancel option was hard to locate — it’s normally found under Account > Membership > Manage Plan, and I’ve forwarded this feedback to our product team. A confirmation email with the cancellation details has been sent to you..."

### 3.5 API Deployment Specification (Swagger/OpenAPI)
To prepare the system for production-scale integration, we designed a complete OpenAPI 3.0 (Swagger) specification in [openapi.yaml](file:///Users/deathnote/Desktop/Hiver%20/openapi.yaml). It documents two core production REST endpoints:
* **`POST /api/v1/generate-reply`**: Accepts a customer support email (subject, body), queries the internal RAG vector indexes, constructs the prompt context, and returns the cleaned suggested response alongside metadata of the top retrieved past tickets.
* **`POST /api/v1/evaluate`**: Runs the multi-dimensional evaluation suite against a batch of generated replies and reference answers, returning aggregate metrics and disagreement paraphrase notes.

---

## 4. Evaluation Results

The evaluation suite was executed over the test set. The results are as follows:

| Metric | Score / Mean |
|---|---|
| **Number Evaluated** | **25 / 30** (5 skipped due to upstream rate limits) |
| **ROUGE-L Mean** | `0.2746` |
| **Semantic Similarity Mean** | `0.7705` |
| **Intent Match Rate** | `100.0%` |
| **LLM Judge Correctness** | `4.04 / 5.0` |
| **LLM Judge Completeness** | `3.52 / 5.0` |
| **LLM Judge Tone** | `4.68 / 5.0` |
| **LLM Judge Hallucination Risk** | `4.48 / 5.0` (where 5 is zero risk) |

### Interpretation of Results
* The low **ROUGE-L Mean** (`0.2746`) compared to the high **Semantic Similarity** (`0.7705`) and high **Correctness** (`4.04`) indicates that the model successfully paraphrased the response using different phrasing and structure while maintaining correct semantics and adherence to support policies.
* This is confirmed by the **Disagreement Analysis** which dynamically generated per-record `paraphrase_note` values instead of a generic boilerplate template.

### Real Disagreement Examples inline (Copy-Pasted Verbatim):
* **Record `tk_0071`**: ROUGE-L was `0.43` but Correctness was `5.0`.
  - *Paraphrase Note*: `"gold says 'processed a full refund', predicted says 'initiated a full refund' — same commitment, different wording"`
* **Record `tk_0072`**: ROUGE-L was `0.42` but Correctness was `5.0`.
  - *Paraphrase Note*: `"gold says 'processed a full refund to your original payment method, expected within 3-5 business days', predicted says 'I’ve processed a full refund to your original payment method for the order, which should appear on your card within 3‑5 business days' — same commitment, different wording"`

---

## 5. What Failed and What We Couldn't Do (Limitations)

* **Incomplete Test Set Evaluation**: 
  * Due to severe rate limiting on the OpenRouter free-tier endpoint (`nvidia/nemotron-3-nano-30b-a3b:free`), only the first **25 out of 30** records were completed.
  * The final 5 records skipped were `tk_0096` through `tk_0100`. 
  * Checking the dataset reveals that these 5 tickets had intents of `complaint` (packaging waste, email spam frequency) and `praise` (compliments on service). Consequently, the complaints and praises categories are underrepresented in our final evaluation scores.
* **Mitigated Self-Preference Bias**:
  * Because we configured two entirely separate LLM providers (OpenRouter for generation, and Groq for judging), we mitigated LLM self-preference bias (where a model scores its own style higher). Generation used `nvidia/nemotron-3-nano-30b-a3b:free` while the judge used `llama-3.3-70b-versatile` on Groq.
* **No Fine-Tuning Attempted**:
  * By design, no model fine-tuning was performed, relying instead on retrieval-augmented context.
* **Brittle Programmatic Evaluations**:
  * The intent match and safety checkers are keyword/regex-based. While fast, they are brittle compared to model-based classifiers and can generate false flags.

---

## 6. What We'd Do with More Time / at Production Scale

1. **Deploy a Vector Database**: Switch from local memory arrays to a managed vector DB (e.g. pgvector, Qdrant) with HNSW indexing to support millions of historical tickets.
2. **Implement Input/Output Guardrails**: Introduce middleware (like Llama Guard or NeMo Guardrails) to scan for PII leakage, toxicity, and unauthorized promises before responses are presented to support agents.
3. **Dynamic Token-Aware Selection**: Compute token counts on retrieved contexts and scale `k` dynamically so prompts never overflow context limits.
4. **Multi-Judge Consensus & Calibration**: Query multiple judges (e.g. Claude + Llama) for consensus scoring, and compute Cohen's Kappa agreement metrics against human support auditors to calibrate scoring thresholds.
5. **Classifier-Based Evaluation**: Replace keyword-based intent matches and safety checks with custom classifier models (e.g. SetFit, fine-tuned BERT) to detect semantic intent and safety violations reliably.

---

## 7. How to Run It

All commands must be executed from the project root directory inside the virtual environment:

### Step 1: Activate Virtual Environment & Configure Keys
```bash
source .venv/bin/activate

# Recommended: Copy template and add your API keys to .env
cp .env.example .env
# The system loads keys from .env automatically!
```

### Step 2: Validate Dataset Schema
Ensure the dataset matches our strict tone, intent, and difficulty constraints:
```bash
python data/validate_dataset.py
```

### Step 3: Run Batch Generation (25 Records)
Using your OpenRouter key:
```bash
export OPENROUTER_API_KEY="your_openrouter_api_key"
python src/run_pipeline.py --test-set
```

### Step 4: Run Evaluation Harness (using Groq)
```bash
export GROQ_API_KEY="your_groq_api_key"
python eval/run_eval.py
```

### Step 5: Test a Single Custom Support Email
```bash
python src/run_pipeline.py "Order not received" "My package for order #8841 was marked delivered yesterday but I checked my porch and nothing is there. Can you assist?"
```

---

## 8. Docker Deployment

The application is dockerized for high-efficiency and light dependencies:
```bash
# 1. Build
docker build -t hiver-support-system .

# 2. Run ad-hoc email generation
docker run --rm -e OPENROUTER_API_KEY="your_key" hiver-support-system src/run_pipeline.py "Refund inquiry" "I was charged twice."

# 3. Run evaluation (mounting output directory to preserve local results)
docker run --rm -v $(pwd)/outputs:/app/outputs -e GROQ_API_KEY="your_key" hiver-support-system eval/run_eval.py
```
