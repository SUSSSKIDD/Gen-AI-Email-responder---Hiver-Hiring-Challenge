import json
import os
import sys
import argparse

# Adjust path to import config & modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.retrieval import retrieve
from src.generate_reply import generate_reply

def run_single(subject: str, body: str):
    """
    Runs retrieval and reply generation for a single input email.
    """
    if not subject.strip() and not body.strip():
        print("Error: Subject and Body cannot both be empty.", file=sys.stderr)
        sys.exit(1)
        
    query_email = {"subject": subject, "body": body}
    print("Retrieving relevant training examples...", file=sys.stderr)
    retrieved = retrieve(query_email)
    
    print(f"Retrieved {len(retrieved)} train examples.", file=sys.stderr)
    for r in retrieved:
        print(f"  - [{r['id']}] (Intent: {r['intent']}): {r['customer_email']['subject']}", file=sys.stderr)
        
    print("Generating suggested response...", file=sys.stderr)
    reply = generate_reply(query_email, retrieved)
    print("\n--- SUGGESTED REPLY ---")
    print(reply)
    print("-----------------------")

def run_batch():
    """
    Runs batch mode over all test records (split == "test") and saves outputs/predictions.json.
    """
    if not os.path.exists(config.DATASET_PATH):
        print(f"Error: Dataset not found at {config.DATASET_PATH}", file=sys.stderr)
        sys.exit(1)

    with open(config.DATASET_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    test_records = [record for record in dataset if record.get("split") == "test"][:25]
    print(f"Loaded {len(test_records)} test records from dataset (capped at 25).", file=sys.stderr)

    predictions = []
    for index, record in enumerate(test_records, 1):
        record_id = record.get("id")
        cust_email = record.get("customer_email", {})
        print(f"[{index}/{len(test_records)}] Processing record: {record_id} ...", file=sys.stderr)

        try:
            # 1. Retrieve
            retrieved = retrieve(cust_email)
            retrieved_ids = [r["id"] for r in retrieved]

            # 2. Generate Reply
            suggested_reply = generate_reply(cust_email, retrieved)

            # Record prediction
            predictions.append({
                "id": record_id,
                "suggested_reply": suggested_reply,
                "retrieved_ids": retrieved_ids
            })
        except Exception as e:
            print(f"Error processing record ID {record_id}: {e}", file=sys.stderr)
            sys.exit(1) # Fail loudly on pipeline error

    # Write output predictions.json
    os.makedirs(os.path.dirname(config.PREDICTIONS_PATH), exist_ok=True)
    with open(config.PREDICTIONS_PATH, "w", encoding="utf-8") as f:
        json.dump(predictions, f, indent=2)

    print(f"Successfully wrote {len(predictions)} predictions to {config.PREDICTIONS_PATH}", file=sys.stderr)

def main():
    parser = argparse.ArgumentParser(description="Gen-AI email suggested-response pipeline")
    parser.add_argument("subject", nargs="?", default=None, help="Subject of the customer email")
    parser.add_argument("body", nargs="?", default=None, help="Body of the customer email")
    parser.add_argument("--test-set", action="store_true", help="Run in batch mode over all test records")

    args = parser.parse_args()

    if args.test_set:
        run_batch()
    else:
        if args.subject is None or args.body is None:
            parser.print_help()
            print("\nError: Please provide both '<subject>' and '<body>' or use '--test-set' for batch mode.", file=sys.stderr)
            sys.exit(1)
        run_single(args.subject, args.body)

if __name__ == "__main__":
    main()
