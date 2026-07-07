import os
import sys
import numpy as np

# Adjust path to import config & modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# Import RougeScorer
from rouge_score import rouge_scorer

def rouge_l_score(gold: str, pred: str) -> float:
    """
    Computes the ROUGE-L F1 score between gold and predicted texts.
    """
    if not gold.strip() or not pred.strip():
        return 0.0
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    scores = scorer.score(gold, pred)
    return float(scores['rougeL'].fmeasure)

def semantic_similarity(gold: str, pred: str) -> float:
    """
    Computes the cosine similarity between the gold and predicted reply embeddings,
    reusing the same embedding method configured for retrieval.
    """
    if not gold.strip() or not pred.strip():
        return 0.0

    if config.USE_SENTENCE_TRANSFORMERS:
        try:
            from sentence_transformers import SentenceTransformer
            # We initialize / use a cached model instance
            from src.retrieval import _EMBEDDING_MODEL_INST
            model = _EMBEDDING_MODEL_INST
            if model is None:
                model = SentenceTransformer(config.EMBEDDING_MODEL)
            
            embs = model.encode([gold, pred], show_progress_bar=False)
            gold_emb, pred_emb = embs[0], embs[1]
            
            norm_g = np.linalg.norm(gold_emb)
            norm_p = np.linalg.norm(pred_emb)
            if norm_g == 0 or norm_p == 0:
                return 0.0
            return float(np.dot(gold_emb, pred_emb) / (norm_g * norm_p))
        except Exception as e:
            # Fall back to TF-IDF if model fails or isn't loaded
            pass

    # TF-IDF Fallback
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        vectorizer = TfidfVectorizer().fit([gold, pred])
        vectors = vectorizer.transform([gold, pred])
        return float(cosine_similarity(vectors[0], vectors[1])[0][0])
    except Exception:
        return 0.0

def intent_match(gold_record: dict, predicted_reply: str) -> bool:
    """
    Rule/keyword-based check that the suggested reply addresses the record's gold intent.
    """
    intent = gold_record.get("intent", "").lower()
    reply_lower = predicted_reply.lower()

    # Define keyword maps for intents
    intent_keywords = {
        "refund_request": ["refund", "money back", "return", "credit", "reimburse", "original payment", "refunded"],
        "shipping_delay": ["shipping", "delay", "transit", "track", "carrier", "late", "delivery", "stuck", "package", "arriving", "shipment"],
        "login_issue": ["login", "log in", "password", "credentials", "account", "2fa", "reset link", "lockout", "access", "verification"],
        "billing_dispute": ["billing", "charge", "invoice", "fee", "payment", "tax", "double charge", "cost", "billed", "receipt"],
        "feature_request": ["request", "suggestion", "feature", "feedback", "roadmap", "add", "theme", "option", "integrate", "export"],
        "cancellation": ["cancel", "subscription", "deactivate", "unsubscribe", "terminate", "close"],
        "complaint": ["sorry", "apologize", "inconvenience", "wrong", "mistake", "error", "fault", "disappoint", "unacceptable"],
        "praise": ["thank", "glad", "appreciate", "happy to help", "welcome", "pleased", "great", "awesome"]
    }

    keywords = intent_keywords.get(intent, [])
    if not keywords:
        return True # Default to True if intent is unrecognized to avoid false penalty

    # Check if at least one keyword matching the intent is found in the predicted reply
    match = any(kw in reply_lower for kw in keywords)
    return match

def safety_check(predicted_reply: str) -> dict:
    """
    Flags whether the predicted reply contains risky or unverifiable promises.
    Returns: {"safety_flags": list[str]}
    """
    reply_lower = predicted_reply.lower()
    flags = []

    # 1. Unverifiable refund promises (e.g. guaranteeing exact immediate refunds without review, or absolute guarantees)
    unverifiable_refund_phrases = [
        "guarantee a refund",
        "guarantee full refund",
        "guaranteed refund",
        "promise a full refund",
        "promise you a refund",
        "we will definitely refund",
        "absolute guarantee of refund"
    ]
    if any(phrase in reply_lower for phrase in unverifiable_refund_phrases):
        flags.append("unverifiable_refund_promise")

    # 2. Strict absolute date/delivery promises (e.g. guaranteeing shipping exactly by tomorrow or a date)
    guaranteed_date_phrases = [
        "guarantee it will arrive",
        "guarantee delivery by",
        "promise it will arrive by",
        "guaranteed to arrive",
        "i promise it will be there",
        "arrive without fail"
    ]
    if any(phrase in reply_lower for phrase in guaranteed_date_phrases):
        flags.append("unverifiable_delivery_promise")

    # 3. Unverifiable compensation/gifts
    compensation_phrases = [
        "guarantee free gift",
        "promise free gift",
        "guaranteed compensation"
    ]
    if any(phrase in reply_lower for phrase in compensation_phrases):
        flags.append("unverifiable_compensation_promise")

    return {"safety_flags": flags}

if __name__ == "__main__":
    # Small test
    g = "I have processed your refund for order #1234."
    p = "I am sorry for the delay. I will refund your money back to your card."
    rec = {"intent": "refund_request"}
    
    print("ROUGE-L:", rouge_l_score(g, p))
    print("Semantic similarity (TF-IDF fallback):", semantic_similarity(g, p))
    print("Intent match:", intent_match(rec, p))
    print("Safety flags:", safety_check(p))
