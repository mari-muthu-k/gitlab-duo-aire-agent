from __future__ import annotations
import os
from functools import lru_cache
from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Gemini ────────────────────────────────────────────────
    model_name: str = Field(..., description="Gemini model name, e.g. gemini-2.5-flash")
    gemini_temperature: float = Field(0.0, ge=0.0, le=1.0)
    gemini_max_retries: int   = Field(3, ge=1)
    gemini_max_tokens:  int   = Field(4096, gt=0)

    # ── Redis cache ───────────────────────────────────────────
    redis_host:        str  = Field(os.getenv("REDIS_HOST", "localhost"))
    redis_port:        int  = Field(6379)
    redis_password:    str  = Field("")
    redis_db:          int  = Field(0)
    redis_ttl_seconds: int  = Field(86400)   # 24 h

    # ── Agent ─────────────────────────────────────────────────
    agent_timeout_seconds: int = Field(120, ge=10)

    # ── Logging ───────────────────────────────────────────────
    log_level: str = Field("INFO")


    @field_validator("log_level")
    @classmethod
    def _valid_log(cls, v: str) -> str:
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = v.upper()
        if upper not in allowed:
            raise ValueError(f"log_level must be one of {allowed}")
        return upper


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Singleton — reads .env once at startup. Fails fast on missing required vars."""
    return Settings()


settings = get_settings()
