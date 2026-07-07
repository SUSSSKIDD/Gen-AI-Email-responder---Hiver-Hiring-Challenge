import json
import os
import sys
import numpy as np

# Adjust path to import config & modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from eval.metrics import rouge_l_score, semantic_similarity, intent_match, safety_check
from eval.llm_judge import judge

def load_data():
    """
    Loads dataset.json and predictions.json, enforcing correctness and completeness.
    """
    if not os.path.exists(config.DATASET_PATH):
        print(f"Error: Dataset file not found at {config.DATASET_PATH}", file=sys.stderr)
        sys.exit(1)

    if not os.path.exists(config.PREDICTIONS_PATH):
        print(f"Error: Predictions file not found at {config.PREDICTIONS_PATH}. Please run the pipeline first.", file=sys.stderr)
        sys.exit(1)

    with open(config.DATASET_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    with open(config.PREDICTIONS_PATH, "r", encoding="utf-8") as f:
        predictions = json.load(f)

    # Filter dataset to test split and cap at 25
    test_records_list = [record for record in dataset if record.get("split") == "test"][:25]
    test_records = {record["id"]: record for record in test_records_list}

    # Hard enforcement: fail loudly if predictions are missing or incomplete (exactly 25 records expected)
    expected_count = len(test_records)
    actual_count = len(predictions)
    
    if expected_count != 25:
        print(f"Warning: Expected 25 test records in dataset, but found {expected_count}.", file=sys.stderr)
        
    if actual_count != expected_count:
        print(f"CRITICAL ERROR: Predictions count ({actual_count}) does not match test records count ({expected_count})!", file=sys.stderr)
        sys.exit(1)

    predictions_map = {pred["id"]: pred for pred in predictions}
    
    # Check if all test record IDs exist in predictions
    for rid in test_records:
        if rid not in predictions_map:
            print(f"CRITICAL ERROR: Prediction for test record ID {rid} is missing!", file=sys.stderr)
            sys.exit(1)

    return test_records, predictions_map

def generate_disagreement_note(rouge: float, correctness: int, intent_match_val: bool) -> str:
    """
    Generates a clear explanation note when automatic metrics and LLM judge disagree.
    """
    if rouge < 0.35 and correctness >= 4:
        note = (
            f"Low lexical overlap (ROUGE-L: {rouge:.2f}) but high LLM correctness score ({correctness}/5). "
            f"This indicates the model successfully paraphrased the response using different wording or structure "
            f"while maintaining correct semantics and customer policies."
        )
        if not intent_match_val:
            note += " Note: The simple keyword-based intent match failed, highlighting a false negative in keyword tracking."
        return note
    elif rouge >= 0.65 and correctness <= 2:
        return (
            f"High lexical overlap (ROUGE-L: {rouge:.2f}) but low LLM correctness score ({correctness}/5). "
            f"This occurs when the generated reply copied phrases from the reference, but introduced "
            f"a critical hallucination, incorrect details (e.g. wrong refund terms), or contradictory instructions."
        )
    return ""

def main():
    print("Loading test records and predictions...", file=sys.stderr)
    test_records, predictions_map = load_data()

    per_example = []
    rouge_scores = []
    sem_similarities = []
    intent_matches = []
    
    judge_correctness_scores = []
    judge_completeness_scores = []
    judge_tone_scores = []
    judge_hallucination_scores = []

    disagreement_analysis = []

    print(f"Evaluating {len(test_records)} test examples...", file=sys.stderr)
    
    for index, (rid, gold_record) in enumerate(test_records.items(), 1):
        print(f"[{index}/{len(test_records)}] Evaluating record: {rid} ...", file=sys.stderr)
        
        pred = predictions_map[rid]
        gold_reply = gold_record.get("agent_reply", "")
        pred_reply = pred.get("suggested_reply", "")
        cust_email = gold_record.get("customer_email", {})

        # 1. Compute automatic metrics
        r_score = rouge_l_score(gold_reply, pred_reply)
        s_score = semantic_similarity(gold_reply, pred_reply)
        i_match = intent_match(gold_record, pred_reply)
        s_check = safety_check(pred_reply)

        # 2. Compute LLM judge scores
        j_scores = judge(cust_email, gold_reply, pred_reply, record_id=rid)

        # Track results for aggregates
        rouge_scores.append(r_score)
        sem_similarities.append(s_score)
        intent_matches.append(1.0 if i_match else 0.0)
        
        judge_correctness_scores.append(j_scores["correctness"])
        judge_completeness_scores.append(j_scores["completeness"])
        judge_tone_scores.append(j_scores["tone"])
        judge_hallucination_scores.append(j_scores["hallucination_risk"])

        # Record individual example details
        per_example.append({
            "id": rid,
            "rouge_l": r_score,
            "semantic_similarity": s_score,
            "intent_match": i_match,
            "safety_flags": s_check["safety_flags"],
            "llm_judge": {
                "correctness": j_scores["correctness"],
                "completeness": j_scores["completeness"],
                "tone": j_scores["tone"],
                "hallucination_risk": j_scores["hallucination_risk"],
                "paraphrase_note": j_scores["paraphrase_note"]
            }
        })

        # 3. Disagreement analysis (grounded in the judge's generated paraphrase_note)
        note = j_scores["paraphrase_note"]
        if note:
            disagreement_analysis.append({
                "id": rid,
                "note": note
            })

    # Calculate aggregate scores
    aggregate = {
        "n_evaluated": len(predictions),
        "n_total_test": len(test_records),
        "rouge_l_mean": float(np.mean(rouge_scores)) if rouge_scores else 0.0,
        "semantic_similarity_mean": float(np.mean(sem_similarities)) if sem_similarities else 0.0,
        "intent_match_rate": float(np.mean(intent_matches)) if intent_matches else 0.0,
        "llm_judge_means": {
            "correctness": float(np.mean(judge_correctness_scores)) if judge_correctness_scores else 0.0,
            "completeness": float(np.mean(judge_completeness_scores)) if judge_completeness_scores else 0.0,
            "tone": float(np.mean(judge_tone_scores)) if judge_tone_scores else 0.0,
            "hallucination_risk": float(np.mean(judge_hallucination_scores)) if judge_hallucination_scores else 0.0
        }
    }

    # Final report structure
    report = {
        "per_example": per_example,
        "aggregate": aggregate,
        "disagreement_analysis": disagreement_analysis
    }

    # Write outputs/eval_report.json
    os.makedirs(os.path.dirname(config.EVAL_REPORT_PATH), exist_ok=True)
    with open(config.EVAL_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Successfully generated evaluation report at {config.EVAL_REPORT_PATH}", file=sys.stderr)
    print(f"Aggregates: ROUGE-L Mean = {aggregate['rouge_l_mean']:.4f}, Correctness Mean = {aggregate['llm_judge_means']['correctness']:.4f}", file=sys.stderr)
    print(f"Disagreements flagged: {len(disagreement_analysis)}", file=sys.stderr)

if __name__ == "__main__":
    main()
