"""Environment configuration, run presets and startup validation."""
import os

from dotenv import load_dotenv

load_dotenv()

# Keep CrewAI's anonymous telemetry off: fewer background calls, nothing leaves the machine.
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

APP_NAME = "Research AI"
APP_TAGLINE = "From research question to literature review"

# Hosted free-tier model by default. Any LiteLLM "provider/model" id works (see .env.example).
MODEL = os.getenv("MODEL", "gemini/gemini-3.5-flash-lite").strip()
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.2"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "20"))
# Free tiers limit requests per minute; CrewAI waits instead of failing. 0 turns the limit off.
MAX_RPM = int(os.getenv("MAX_RPM", "8"))

# Optional: identifies you to OpenAlex / Crossref ("polite pool") and raises Semantic Scholar limits.
CONTACT_EMAIL = os.getenv("CONTACT_EMAIL", "").strip()
SEMANTIC_SCHOLAR_API_KEY = os.getenv("SEMANTIC_SCHOLAR_API_KEY", "").strip()

# model prefix -> (environment variable holding the key, where to get one)
PROVIDERS = {
    "groq/": ("GROQ_API_KEY", "https://console.groq.com/keys"),
    "gemini/": ("GEMINI_API_KEY", "https://aistudio.google.com/apikey"),
    "cerebras/": ("CEREBRAS_API_KEY", "https://cloud.cerebras.ai"),
    "openrouter/": ("OPENROUTER_API_KEY", "https://openrouter.ai/keys"),
}

# Research depth presets: they set how much is searched, read and written.
DEPTHS = {
    "quick": {"label": "Quick", "description": "Fast overview, shorter outputs",
              "sources": "6 to 8", "words": 350, "writer_words": 700,
              "per_source": 4, "max_results": 12, "abstract_chars": 300, "pdf_chars": 6000},
    "standard": {"label": "Standard", "description": "Balanced depth and speed",
                 "sources": "10 to 12", "words": 600, "writer_words": 1200,
                 "per_source": 6, "max_results": 24, "abstract_chars": 600, "pdf_chars": 12000},
    "deep": {"label": "Deep", "description": "More sources, fuller review",
             "sources": "15 to 20", "words": 900, "writer_words": 2000,
             "per_source": 8, "max_results": 30, "abstract_chars": 800, "pdf_chars": 18000},
}
DEFAULT_DEPTH = "standard"

CITATION_STYLES = ["APA", "IEEE", "MLA", "Harvard"]
DEFAULT_STYLE = "APA"


def llm_kwargs() -> dict:
    """Extra arguments for the CrewAI LLM: retries for the rate limits of hosted free tiers."""
    return {"num_retries": 3}


def validate_llm_config():
    if not MODEL:
        raise RuntimeError('MODEL is empty. Set MODEL="gemini/gemini-3.5-flash-lite" in your .env file.')
    for prefix, (env_name, url) in PROVIDERS.items():
        if MODEL.startswith(prefix):
            key = os.getenv(env_name, "").strip()
            if not key or "replace_with" in key or "your_" in key:
                raise RuntimeError(f"{env_name} is missing. Add your free key to the .env file (get one at {url}).")
            return
    raise RuntimeError(
        f"Unsupported MODEL '{MODEL}'. Use one of: " + ", ".join(p + "<model>" for p in PROVIDERS) + ".")
