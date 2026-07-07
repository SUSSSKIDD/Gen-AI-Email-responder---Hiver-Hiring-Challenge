import os

# File paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "data", "dataset.json")
SCHEMA_PATH = os.path.join(BASE_DIR, "data", "schema.json")
PREDICTIONS_PATH = os.path.join(BASE_DIR, "outputs", "predictions.json")
EVAL_REPORT_PATH = os.path.join(BASE_DIR, "outputs", "eval_report.json")

# Load .env file automatically if it exists (native implementation, zero-dependency)
dotenv_path = os.path.join(BASE_DIR, ".env")
if os.path.exists(dotenv_path):
    with open(dotenv_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, val = line.split("=", 1)
                # Strip optional quotes and surrounding spaces
                val = val.strip().strip("'\"")
                os.environ[key.strip()] = val

# Retrieval parameters
RETRIEVAL_K = 4
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
USE_SENTENCE_TRANSFORMERS = True  # If False, falls back to scikit-learn TF-IDF

# LLM Provider Detection & Configuration
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY")
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2")  # Default local Ollama model

# Redirect OpenRouter key in GEMINI_API_KEY if passed mistakenly
if GEMINI_API_KEY and GEMINI_API_KEY.startswith("AQ.Ab"):
    if not OPENROUTER_API_KEY:
        OPENROUTER_API_KEY = GEMINI_API_KEY
    GEMINI_API_KEY = None

# --- GENERATION CLIENT CONFIGURATION ---
# OpenRouter (Nvidia Nemotron) is prioritized for generation
if OPENROUTER_API_KEY:
    GENERATION_PROVIDER = "openrouter"
    GENERATION_API_KEY = OPENROUTER_API_KEY
    GENERATION_BASE_URL = "https://openrouter.ai/api/v1"
    GENERATION_MODEL = "nvidia/nemotron-3-nano-30b-a3b:free"
    GENERATION_MODEL_FALLBACK = "google/gemma-4-31b-it:free"
elif GEMINI_API_KEY:
    GENERATION_PROVIDER = "gemini"
    GENERATION_API_KEY = GEMINI_API_KEY
    GENERATION_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
    GENERATION_MODEL = "gemini-2.5-flash"
    GENERATION_MODEL_FALLBACK = "gemini-1.5-flash"
elif OPENAI_API_KEY:
    GENERATION_PROVIDER = "openai"
    GENERATION_API_KEY = OPENAI_API_KEY
    GENERATION_BASE_URL = None
    GENERATION_MODEL = "gpt-4o-mini"
    GENERATION_MODEL_FALLBACK = "gpt-3.5-turbo"
else:
    # Default fallback
    GENERATION_PROVIDER = "openrouter"
    GENERATION_API_KEY = OPENROUTER_API_KEY
    GENERATION_BASE_URL = "https://openrouter.ai/api/v1"
    GENERATION_MODEL = "nvidia/nemotron-3-nano-30b-a3b:free"
    GENERATION_MODEL_FALLBACK = "google/gemma-4-31b-it:free"

# --- JUDGE CLIENT CONFIGURATION ---
# Groq (Llama-3.3) is prioritized for the LLM judge
if GROQ_API_KEY:
    JUDGE_PROVIDER = "groq"
    JUDGE_API_KEY = GROQ_API_KEY
    JUDGE_BASE_URL = "https://api.groq.com/openai/v1"
    JUDGE_MODEL = "llama-3.3-70b-versatile"
    JUDGE_MODEL_FALLBACK = "llama-3.1-8b-instant"
elif GEMINI_API_KEY:
    JUDGE_PROVIDER = "gemini"
    JUDGE_API_KEY = GEMINI_API_KEY
    JUDGE_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
    JUDGE_MODEL = "gemini-2.5-flash"
    JUDGE_MODEL_FALLBACK = "gemini-1.5-flash"
elif OPENAI_API_KEY:
    JUDGE_PROVIDER = "openai"
    JUDGE_API_KEY = OPENAI_API_KEY
    JUDGE_BASE_URL = None
    JUDGE_MODEL = "gpt-4o-mini"
    JUDGE_MODEL_FALLBACK = "gpt-4o"
else:
    # Default fallback
    JUDGE_PROVIDER = "openrouter"
    JUDGE_API_KEY = OPENROUTER_API_KEY
    JUDGE_BASE_URL = "https://openrouter.ai/api/v1"
    JUDGE_MODEL = "google/gemma-4-31b-it:free"
    JUDGE_MODEL_FALLBACK = "nvidia/nemotron-3-nano-30b-a3b:free"


