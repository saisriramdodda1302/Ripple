import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _env(name, default=None):
    val = os.getenv(name)
    return default if val in (None, "") else val


@dataclass
class Settings:
    database_url: str = field(default_factory=lambda: _env(
        "DATABASE_URL", "postgresql://ripple:ripple@localhost:5433/ripple"))
    repos_dir: Path = field(default_factory=lambda: Path(_env("REPOS_DIR", "./repos")).resolve())

    embed_provider: str = field(default_factory=lambda: _env("EMBED_PROVIDER", "openai"))
    embed_model: str = field(default_factory=lambda: _env("EMBED_MODEL", "text-embedding-3-small"))
    embed_dim: int = field(default_factory=lambda: int(_env("EMBED_DIM", "1536")))
    ollama_base_url: str = field(default_factory=lambda: _env(
        "OLLAMA_BASE_URL", "http://localhost:11434"))

    chat_model: str = field(default_factory=lambda: _env("CHAT_MODEL", "openai:gpt-4o-mini"))
    github_webhook_secret: str = field(default_factory=lambda: _env("GITHUB_WEBHOOK_SECRET", ""))

    # chunk limits for function bodies going into the embedder
    max_embed_chars: int = 6000


settings = Settings()
