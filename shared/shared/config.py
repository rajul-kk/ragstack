from pathlib import Path
from pydantic_settings import BaseSettings

_ENV_FILE = Path(__file__).parent.parent.parent / ".env"


class Config(BaseSettings):
    anthropic_api_key: str = ""
    chroma_persist_dir: str = "./data/chroma"
    chunk_size: int = 800
    chunk_overlap: int = 150

    model_config = {"env_file": str(_ENV_FILE), "env_file_encoding": "utf-8"}


settings = Config()
