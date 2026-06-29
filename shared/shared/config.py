from pathlib import Path

from pydantic_settings import BaseSettings

_ENV_FILE = Path(__file__).parent.parent.parent / ".env"


class Config(BaseSettings):
    gemini_api_key: str = ""
    api_key: str = ""
    rate_limit_rpm: int = 60
    trusted_proxy: str = ""
    ingest_root: str = ""
    edgar_email: str = "contact@example.com"
    chroma_persist_dir: str = "./data/chroma"
    chunk_size: int = 800
    chunk_overlap: int = 150

    model_config = {"env_file": str(_ENV_FILE), "env_file_encoding": "utf-8", "extra": "ignore"}


settings = Config()
