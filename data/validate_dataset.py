import json
import sys
import os
from jsonschema import validate, ValidationError

def main():
    schema_path = os.path.join(os.path.dirname(__file__), "schema.json")
    dataset_path = os.path.join(os.path.dirname(__file__), "dataset.json")

    if not os.path.exists(schema_path):
        print(f"Error: Schema file not found at {schema_path}", file=sys.stderr)
        sys.exit(1)
    if not os.path.exists(dataset_path):
        print(f"Error: Dataset file not found at {dataset_path}", file=sys.stderr)
        sys.exit(1)

    with open(schema_path, "r", encoding="utf-8") as f:
        schema = json.load(f)

    with open(dataset_path, "r", encoding="utf-8") as f:
        try:
            dataset = json.load(f)
        except json.JSONDecodeError as e:
            print(f"Error decoding JSON dataset: {e}", file=sys.stderr)
            sys.exit(1)

    if not isinstance(dataset, list):
        print("Error: Dataset must be a JSON array at top level.", file=sys.stderr)
        sys.exit(1)

    # We validate record by record to pinpoint the exact record id on error
    # schema['items'] represents the single record schema
    record_schema = schema.get("items", {})

    print(f"Validating {len(dataset)} records against schema.json...")
    for index, record in enumerate(dataset):
        record_id = record.get("id", f"index_{index}")
        try:
            validate(instance=record, schema=record_schema)
        except ValidationError as e:
            print(f"Validation failed for record ID: {record_id}", file=sys.stderr)
            print(f"Error Details: {e.message}", file=sys.stderr)
            print(f"Offending Record: {json.dumps(record, indent=2)}", file=sys.stderr)
            sys.exit(1)

    print("All records validated successfully!")
    sys.exit(0)

if __name__ == "__main__":
    main()
