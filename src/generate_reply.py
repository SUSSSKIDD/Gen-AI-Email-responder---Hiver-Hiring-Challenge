import os
import sys
from openai import OpenAI

# Adjust path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

def get_openai_client():
    if not config.GENERATION_API_KEY:
        raise ValueError("CRITICAL ERROR: No generation API key set! Please set one of the environment variables: GROQ_API_KEY, GEMINI_API_KEY, OPENAI_API_KEY, or OPENROUTER_API_KEY.")
    
    return OpenAI(
        base_url=config.GENERATION_BASE_URL,
        api_key=config.GENERATION_API_KEY,
    )

import re
import time

def parse_generated_reply(raw: str) -> str:
    text = raw.strip()

    # strip markdown code fences if present
    text = re.sub(r"^```(?:text|markdown)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    # strip common preamble labels the model might echo back
    text = re.sub(
        r"^(Suggested Agent Reply|Agent Reply|Reply)\s*:\s*",
        "", text, flags=re.IGNORECASE
    )

    # strip wrapping quotes if the whole reply is quoted
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        text = text[1:-1].strip()

    if not text:
        raise ValueError("Generated reply was empty after parsing/stripping")

    return text

def construct_few_shot_prompt(query_email: dict, retrieved: list[dict]) -> str:
    """
    Constructs the prompt containing instructions, few-shot examples, and the new query.
    """
    prompt = (
        "You are an expert customer support agent. Write ONE suggested reply to the NEW customer email below.\n\n"
        "Rules:\n"
        "1. Base your policies, tone, and phrasing style on the FEW-SHOT EXAMPLES, but write an ORIGINAL reply for the new email — do not copy any example's reply verbatim, even if that example seems very similar to the new email.\n"
        "2. Only state facts, dates, refund amounts, or policies that are either present in the new customer's email or consistent with patterns shown in the examples. Do not invent order numbers, dates, or amounts not given.\n"
        "3. Match the reply length and structure style of the examples (typically 3-6 sentences).\n"
        "4. Address every distinct issue raised in the new customer's email, not just the first one, if there are multiple.\n"
        "5. Output ONLY the reply text. No preamble like \"Here is a suggested reply:\", no markdown code fences, no labels, no quotation marks wrapping the whole reply.\n\n"
        "--- FEW-SHOT EXAMPLES ---\n"
    )
    
    for idx, record in enumerate(retrieved, 1):
        cust_email = record.get("customer_email", {})
        subj = cust_email.get("subject", "")
        body = cust_email.get("body", "")
        reply = record.get("agent_reply", "")
        
        prompt += f"Example {idx}:\n"
        prompt += f"Customer Subject: {subj}\n"
        prompt += f"Customer Body: {body}\n"
        prompt += f"Agent Reply: {reply}\n\n"
        
    prompt += "--- NEW CUSTOMER EMAIL ---\n"
    prompt += f"Subject: {query_email.get('subject', '')}\n"
    prompt += f"Body: {query_email.get('body', '')}\n\n"
    prompt += "--- YOUR REPLY (text only, nothing else) ---"
    
    return prompt

def generate_reply(query_email: dict, retrieved: list[dict]) -> str:
    """
    Calls the OpenRouter LLM API to generate a suggested reply.
    Implements rate limit backoff and fallback model logic.
    """
    client = get_openai_client()
    prompt = construct_few_shot_prompt(query_email, retrieved)
    
    models_to_try = [config.GENERATION_MODEL, config.GENERATION_MODEL_FALLBACK]
    
    last_error = None
    for model in models_to_try:
        max_retries = 3
        for attempt in range(max_retries):
            # Polite baseline delay between API requests
            time.sleep(2.0)
            try:
                # We call OpenRouter API
                response = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.3,  # Low temperature for consistency
                    max_tokens=500,
                    timeout=30.0  # Fail-safe timeout
                )
                message_obj = response.choices[0].message
                reply = getattr(message_obj, "content", None)
                if reply is not None:
                    parsed_reply = parse_generated_reply(reply)
                    return parsed_reply
                print(f"Warning: Model {model} returned empty content: {message_obj}", file=sys.stderr)
            except Exception as e:
                err_str = str(e).lower()
                if "429" in err_str or "rate limit" in err_str:
                    wait_time = 15.0 * (attempt + 1)
                    print(f"Rate limit hit for model {model}. Waiting {wait_time}s before retry (Attempt {attempt+1}/{max_retries})...", file=sys.stderr)
                    time.sleep(wait_time)
                    continue
                
                print(f"Warning: Model {model} failed with error: {e}. Trying next model...", file=sys.stderr)
                last_error = e
                break  # Fail out of retry loop to try the fallback model
            
    raise RuntimeError(f"CRITICAL: Failed to generate reply using any model. Last error: {last_error}")

if __name__ == "__main__":
    # Small local test when run directly
    sample_query = {
        "subject": "damaged blender",
        "body": "My blender arrived cracked. I want a refund."
    }
    sample_retrieved = [
        {
            "id": "tk_test",
            "split": "train",
            "customer_email": {
                "subject": "broken mixer",
                "body": "Mixer arrived broken. Refund please."
            },
            "agent_reply": "I am sorry it arrived broken. I have processed a full refund to your card. No return needed."
        }
    ]
    try:
        print("Constructed prompt preview:")
        print(construct_few_shot_prompt(sample_query, sample_retrieved))
        # Note: calling actual API requires API key, so we check if key exists first
        if config.OPENROUTER_API_KEY:
            reply = generate_reply(sample_query, sample_retrieved)
            print("\nGenerated Reply:")
            print(reply)
        else:
            print("\n[Skipping API call because OPENROUTER_API_KEY is not set]")
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
