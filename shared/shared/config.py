from pydantic_settings import BaseSettings


class Config(BaseSettings):
    anthropic_api_key: str = "unset"
    chroma_persist_dir: str = "./data/chroma"
    chunk_size: int = 800
    chunk_overlap: int = 150

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


settings = Config()
