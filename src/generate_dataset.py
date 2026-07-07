import json
import os
import sys

# Adjust path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

def main():
    print("=========================================================================")
    print("generate_dataset.py - Dataset Generation & Reproduction Documentation")
    print("=========================================================================")
    print("This script is for documentation and reproducibility purposes only.")
    print("The existing dataset at 'data/dataset.json' contains 100 curated records")
    print("(70 train / 30 test) and MUST NOT be overwritten without explicit instructions.")
    print("=========================================================================")
    print(f"Dataset path: {config.DATASET_PATH}")
    
    if os.path.exists(config.DATASET_PATH):
        with open(config.DATASET_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        train_count = sum(1 for r in data if r.get("split") == "train")
        test_count = sum(1 for r in data if r.get("split") == "test")
        print(f"Current dataset status: OK")
        print(f"Total records found: {len(data)}")
        print(f"  - Train split: {train_count}")
        print(f"  - Test split: {test_count}")
    else:
        print("Warning: dataset.json not found! Please copy data.json to data/dataset.json.")
        
if __name__ == "__main__":
    main()
