"""AI Model Explorer Backend - Configuration"""

from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # API Keys
    gemini_api_key: Optional[str] = None
    openrouter_api_key: Optional[str] = None
    hf_token: Optional[str] = None

    # Gemini
    gemini_model: str = "gemini-2.0-flash"
    
    # OpenRouter
    openrouter_model: str = "openai/gpt-oss-120b:free"

    # Cache
    cache_ttl: int = 3600  # 1 hour

    # CORS
    cors_origins: str = "http://localhost:3000,http://localhost:3001"

    # Server
    host: str = "0.0.0.0"
    port: int = 8000

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",")]

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


settings = Settings()
