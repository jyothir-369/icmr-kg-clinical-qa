import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic_settings import BaseSettings

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    neo4j_uri: str = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    neo4j_user: str = os.getenv("NEO4J_USER", "neo4j")
    neo4j_password: str = os.getenv("NEO4J_PASSWORD", "")
    llm_provider: str = os.getenv("LLM_PROVIDER", "anthropic")
    llm_api_key: str = os.getenv("LLM_API_KEY", "")
    llm_model: str = os.getenv("LLM_MODEL", "")
    llm_base_url: str = os.getenv("LLM_BASE_URL", "")
    # G5: selected gold version (file stem under gold_dir; empty = frozen
    # gold_qa). A user-authored replacement is a NEW versioned file, never
    # an in-place edit of the frozen original. See src/eval/gold_lock.py.
    gold_version: str = os.getenv("GOLD_VERSION", "")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")

    api_url: str = os.getenv("API_URL", "http://localhost:8000")
    cors_origins_raw: str = os.getenv("CORS_ORIGINS", "http://localhost:8501,http://127.0.0.1:8501")

    @property
    def cors_origins(self):
        return [o.strip() for o in self.cors_origins_raw.split(",") if o.strip()]

    data_dir: Path = BASE_DIR / "data"
    raw_dir: Path = BASE_DIR / "data" / "raw"
    parsed_dir: Path = BASE_DIR / "data" / "parsed"
    extracted_dir: Path = BASE_DIR / "data" / "extracted"
    gold_dir: Path = BASE_DIR / "data" / "gold"
    # G5: explicitly-selected gold version (file stem under gold_dir).
    # Empty string = the frozen original gold_qa.jsonl (agent-authored,
    # pending human review). A user-authored replacement must be a NEW
    # versioned file (e.g. gold_qa_v2.jsonl) selected here, never an
    # in-place edit of the frozen original. GOLD_VERSION env overrides.
    gold_version: str = os.getenv("GOLD_VERSION", "")
    reports_dir: Path = BASE_DIR / "reports"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)


settings = Settings()


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(BASE_DIR / "app.log", encoding="utf-8")],
    )


setup_logging()
logger = logging.getLogger("icmr_kg")
