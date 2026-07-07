import json
import os
import sys
import re
from openai import OpenAI

# Adjust path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

def get_openai_client():
    if not config.JUDGE_API_KEY:
        raise ValueError("CRITICAL ERROR: No judge API key set! Please set one of the environment variables: GROQ_API_KEY (for local Ollama fallback), GEMINI_API_KEY, OPENAI_API_KEY, or OPENROUTER_API_KEY.")
    
    return OpenAI(
        base_url=config.JUDGE_BASE_URL,
        api_key=config.JUDGE_API_KEY,
    )

REQUIRED_KEYS = {"correctness", "completeness", "tone", "hallucination_risk", "paraphrase_note"}
SCORE_KEYS = {"correctness", "completeness", "tone", "hallucination_risk"}

def parse_judge_response(raw: str) -> dict:
    text = raw.strip()

    # strip markdown fences if the model added them anyway
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    # extract the first {...} block in case there's stray prose around it
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object found in judge response: {raw[:200]!r}")
    text = match.group(0)

    data = json.loads(text)  # let this raise on malformed JSON — caller retries

    missing = REQUIRED_KEYS - data.keys()
    if missing:
        raise ValueError(f"Judge response missing keys: {missing}")

    for k in SCORE_KEYS:
        v = data[k]
        try:
            val = int(v)
        except (ValueError, TypeError):
            raise ValueError(f"Judge field '{k}' must be coercible to int, got {v!r}")
        if not (1 <= val <= 5):
            raise ValueError(f"Judge field '{k}' must be int 1-5, got {val}")
        data[k] = val

    if not isinstance(data["paraphrase_note"], str):
        raise ValueError("paraphrase_note must be a string")

    return data

def construct_judge_prompt(customer_email: dict, gold_reply: str, predicted_reply: str) -> str:
    """
    Constructs the prompt for the LLM judge.
    """
    prompt = (
        "You are an expert quality assurance evaluator for customer support replies. Review the customer's email, the reference (gold) agent reply, and the generated (predicted) agent reply.\n\n"
        "Score the predicted reply on these four rubrics, 1 (poor) to 5 (excellent):\n\n"
        "1. correctness: Is the response factually correct and aligned with the gold reference? (1 = incorrect/contradictory, 5 = fully correct)\n"
        "2. completeness: Does it address all concerns raised in the customer's email that were answered in the gold reference? (1 = misses most points, 5 = covers all details)\n"
        "3. tone: Is the tone appropriate given the customer's tone? (1 = rude/inappropriate, 5 = highly empathetic and professional)\n"
        "4. hallucination_risk: Does the reply invent unverifiable details, policy facts, dates, or codes not found in the customer email or gold reference? (1 = high hallucination risk, 5 = zero hallucination risk / fully grounded)\n\n"
        "Also provide:\n"
        "5. paraphrase_note: ONLY if correctness >= 4 AND the predicted reply's wording differs substantially from the gold reply's wording, write ONE sentence naming the specific phrase or idea that was reworded differently (e.g. \"gold says 'processed within 3-5 business days', predicted says 'you'll see it credited shortly' — same commitment, different wording\"). Otherwise, use an empty string \"\".\n\n"
        "--- CUSTOMER EMAIL ---\n"
        f"Subject: {customer_email.get('subject', '')}\n"
        f"Body: {customer_email.get('body', '')}\n"
        f"Tone: {customer_email.get('tone', '')}\n\n"
        "--- REFERENCE (GOLD) REPLY ---\n"
        f"{gold_reply}\n\n"
        "--- GENERATED (PREDICTED) REPLY ---\n"
        f"{predicted_reply}\n\n"
        "Return ONLY a raw JSON object, no markdown fences, no preamble, no explanation outside the JSON, in exactly this shape:\n"
        "{\n"
        "  \"correctness\": <int 1-5>,\n"
        "  \"completeness\": <int 1-5>,\n"
        "  \"tone\": <int 1-5>,\n"
        "  \"hallucination_risk\": <int 1-5>,\n"
        "  \"paraphrase_note\": \"<string, may be empty>\"\n"
        "}"
    )
    return prompt

import time

def judge(customer_email: dict, gold_reply: str, predicted_reply: str, record_id: str = "unknown") -> dict:
    """
    Calls the LLM judge to score the predicted reply.
    Implements rate limit backoff, retries on parsing failure, and model fallbacks.
    """
    client = get_openai_client()
    prompt = construct_judge_prompt(customer_email, gold_reply, predicted_reply)
    
    models_to_try = [config.JUDGE_MODEL, config.JUDGE_MODEL_FALLBACK]
    
    last_error = None
    for attempt in range(2):  # Try twice (initial attempt + 1 retry)
        for model in models_to_try:
            max_rate_retries = 3
            for rate_attempt in range(max_rate_retries):
                # Polite baseline delay
                time.sleep(2.0)
                try:
                    response = client.chat.completions.create(
                        model=model,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0.0,  # 0 temperature for maximum consistency in evaluation
                        max_tokens=250,
                        timeout=30.0
                    )
                    message_obj = response.choices[0].message
                    text = getattr(message_obj, "content", None)
                    if text is not None:
                        scores = parse_judge_response(text)
                        return scores
                    else:
                        raise ValueError(f"Model returned empty response content: {message_obj}")
                except Exception as e:
                    err_str = str(e).lower()
                    if "429" in err_str or "rate limit" in err_str:
                        wait_time = 15.0 * (rate_attempt + 1)
                        print(f"Rate limit hit for judge model {model}. Waiting {wait_time}s before retry (Attempt {rate_attempt+1}/{max_rate_retries})...", file=sys.stderr)
                        time.sleep(wait_time)
                        continue
                    
                    print(f"Warning: Judge attempt {attempt+1} using model {model} failed for record {record_id}: {e}", file=sys.stderr)
                    last_error = e
                    # Break rate_attempt loop to try next model or retry attempt
                    break
                
    raise RuntimeError(f"CRITICAL: LLM Judge failed for record {record_id} after retries: {last_error}")

if __name__ == "__main__":
    # Small test
    if config.API_KEY:
        email = {"subject": "Need refund", "body": "My blender arrived broken.", "tone": "neutral"}
        gold = "I've processed a refund for order #123."
        pred = "We are sorry. We have refunded you."
        try:
            scores = judge(email, gold, pred)
            print("Judge scores:", scores)
        except Exception as e:
            print("Error running LLM Judge test:", e)
    else:
        print("[Skipping LLM Judge test because API_KEY is not set]")
