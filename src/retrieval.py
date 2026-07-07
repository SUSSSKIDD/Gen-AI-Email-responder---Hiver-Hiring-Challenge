import json
import os
import sys
import numpy as np

# Adjust path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# Global variables for caching models/embeddings to avoid rebuilding on every call
_EMBEDDING_MODEL_INST = None
_TFIDF_VECTORIZER = None
_TRAIN_EMBEDDINGS = None
_TRAIN_RECORDS = []

def load_train_records():
    global _TRAIN_RECORDS
    if _TRAIN_RECORDS:
        return _TRAIN_RECORDS

    if not os.path.exists(config.DATASET_PATH):
        raise FileNotFoundError(f"Dataset file not found at {config.DATASET_PATH}")

    with open(config.DATASET_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Filter to split == 'train'
    train_data = [record for record in data if record.get("split") == "train"]

    # Hard invariant assertion:
    for record in train_data:
        assert record.get("split") == "train", f"LEAKAGE DETECTED: Record {record.get('id')} has split '{record.get('split')}' but was included in train pool!"

    _TRAIN_RECORDS = train_data
    return _TRAIN_RECORDS

def get_email_text(record):
    customer_email = record.get("customer_email", {})
    subject = customer_email.get("subject", "")
    body = customer_email.get("body", "")
    # Combine subject and body for richer textual representations
    return f"Subject: {subject}\nBody: {body}"

def initialize_retriever():
    global _EMBEDDING_MODEL_INST, _TFIDF_VECTORIZER, _TRAIN_EMBEDDINGS, _TRAIN_RECORDS
    
    train_records = load_train_records()
    texts = [get_email_text(r) for r in train_records]

    if config.USE_SENTENCE_TRANSFORMERS:
        try:
            from sentence_transformers import SentenceTransformer
            global _EMBEDDING_MODEL_INST
            if _EMBEDDING_MODEL_INST is None:
                _EMBEDDING_MODEL_INST = SentenceTransformer(config.EMBEDDING_MODEL)
            
            # Embed all train records
            _TRAIN_EMBEDDINGS = _EMBEDDING_MODEL_INST.encode(texts, show_progress_bar=False)
            return
        except Exception as e:
            print(f"Warning: Failed to initialize sentence-transformers ({e}). Falling back to TF-IDF.", file=sys.stderr)
            # Fall back to TF-IDF

    # TF-IDF Fallback
    from sklearn.feature_extraction.text import TfidfVectorizer
    global _TFIDF_VECTORIZER
    if _TFIDF_VECTORIZER is None:
        _TFIDF_VECTORIZER = TfidfVectorizer()
    _TRAIN_EMBEDDINGS = _TFIDF_VECTORIZER.fit_transform(texts)

def retrieve(query_email: dict, k: int = None) -> list[dict]:
    """
    Retrieves top-k similar train records for the given query_email.
    query_email format: {"subject": "...", "body": "..."}
    """
    if k is None:
        k = config.RETRIEVAL_K

    train_records = load_train_records()
    if not train_records:
        return []

    # Initialize models/embeddings if not already done
    if _TRAIN_EMBEDDINGS is None:
        initialize_retriever()

    query_text = f"Subject: {query_email.get('subject', '')}\nBody: {query_email.get('body', '')}"

    if config.USE_SENTENCE_TRANSFORMERS and _EMBEDDING_MODEL_INST is not None:
        # Sentence Transformers cosine similarity
        query_emb = _EMBEDDING_MODEL_INST.encode([query_text], show_progress_bar=False)[0]
        # Calculate cosine similarity: dot product of normalized vectors
        norm_train = np.linalg.norm(_TRAIN_EMBEDDINGS, axis=1)
        norm_query = np.linalg.norm(query_emb)
        # Avoid division by zero
        norm_train[norm_train == 0] = 1e-10
        if norm_query == 0:
            norm_query = 1e-10
        
        similarities = np.dot(_TRAIN_EMBEDDINGS, query_emb) / (norm_train * norm_query)
        top_indices = np.argsort(similarities)[::-1][:k]
    else:
        # TF-IDF cosine similarity
        from sklearn.metrics.pairwise import cosine_similarity
        query_vec = _TFIDF_VECTORIZER.transform([query_text])
        similarities = cosine_similarity(query_vec, _TRAIN_EMBEDDINGS).flatten()
        top_indices = np.argsort(similarities)[::-1][:k]

    results = []
    for idx in top_indices:
        record = train_records[idx]
        # Extra safety enforcement: Ensure we never return a test record!
        assert record.get("split") == "train", f"CRITICAL: Retrieved record {record.get('id')} has split '{record.get('split')}' which is not 'train'!"
        results.append(record)

    return results

if __name__ == "__main__":
    # Small local test when run directly
    sample_query = {
        "subject": "refund",
        "body": "I need a refund for my damaged item."
    }
    try:
        retrieved = retrieve(sample_query, k=2)
        print("Success! Retrieved items:")
        for r in retrieved:
            print(f"- ID: {r['id']}, Split: {r['split']}, Intent: {r['intent']}, Subject: {r['customer_email']['subject']}")
    except Exception as e:
        print(f"Error during retrieval test: {e}", file=sys.stderr)
