"""Application settings with .env file support."""

from typing import Optional
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from functools import lru_cache


class AppSettings(BaseSettings):
    """Main application settings with all configuration options."""
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False
    )
    
    # Application metadata
    APP_NAME: str = Field(
        default="Job Postings LLM",
        description="Application name"
    )
    
    VERSION: str = Field(
        default="0.1.0",
        description="Application version"
    )
    
    ENVIRONMENT: str = Field(
        default="development",
        description="Application environment (development, staging, production)"
    )
    
    # Vector search settings
    SIMILARITY_THRESHOLD: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="Default similarity threshold for vector search (0.0-1.0)"
    )
    
    LIMIT: int = Field(
        default=10,
        ge=1,
        le=100,
        description="Default maximum number of results to return (1-100)"
    )
    
    EMBEDDING_DIMENSION: int = Field(
        default=1536,
        ge=1,
        description="Dimension of embedding vectors"
    )
    
    
    # Database URL (optional - can be constructed from components)
    DATABASE_URL: Optional[str] = Field(
        default=None,
        description="Complete database URL (overrides individual components if provided)"
    )
    
    # Individual database components
    DATABASE_HOST: str = Field(
        default="localhost",
        description="Database host"
    )
    
    DATABASE_PORT: int = Field(
        default=5432,
        ge=1,
        le=65535,
        description="Database port"
    )
    
    DATABASE_USER: str = Field(
        default="user",
        description="Database username"
    )
    
    DATABASE_PASSWORD: str = Field(
        default="password",
        description="Database password"
    )
    
    DATABASE_NAME: str = Field(
        default="job_postings_db",
        description="Database name"
    )
    
    DATABASE_ECHO: bool = Field(
        default=False,
        description="Enable SQL query logging"
    )
    
    DATABASE_POOL_SIZE: int = Field(
        default=5,
        ge=1,
        description="Database connection pool size"
    )
    
    DATABASE_MAX_OVERFLOW: int = Field(
        default=10,
        ge=0,
        description="Maximum overflow connections"
    )
    
    # LLM settings
    LLM_PROVIDER: str = Field(
        default="openai",
        description="LLM provider identifier (openai, ollama)"
    )
    LLM_MODEL: str = Field(
        default="gpt-3.5-turbo",
        description="Default LLM model to use for provider"
    )
    LLM_TEMPERATURE: float = Field(
        default=0.2,
        ge=0.0,
        le=2.0,
        description="Default generation temperature"
    )

    # Embeddings settings
    EMBEDDINGS_PROVIDER: str = Field(
        default="openai",
        description="Embeddings provider identifier (openai, ollama)"
    )
    EMBEDDINGS_MODEL: Optional[str] = Field(
        default=None,
        description="Embeddings model name (optional if provider has default)"
    )

    # Per-agent overrides (optional) - ModerationAgent
    MODERATION_AGENT_LLM_PROVIDER: Optional[str] = Field(
        default=None,
        description="Override LLM provider for ModerationAgent (openai, ollama)"
    )
    MODERATION_AGENT_LLM_MODEL: Optional[str] = Field(
        default=None,
        description="Override LLM model for ModerationAgent"
    )
    MODERATION_AGENT_LLM_TEMPERATURE: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=2.0,
        description="Override generation temperature for ModerationAgent"
    )

    # Per-agent overrides (optional) - QueryAgent
    QUERY_AGENT_LLM_PROVIDER: Optional[str] = Field(
        default=None,
        description="Override LLM provider for QueryAgent (openai, ollama)"
    )
    QUERY_AGENT_LLM_MODEL: Optional[str] = Field(
        default=None,
        description="Override LLM model for QueryAgent"
    )
    QUERY_AGENT_LLM_TEMPERATURE: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=2.0,
        description="Override generation temperature for QueryAgent"
    )
    QUERY_AGENT_EMBEDDINGS_PROVIDER: Optional[str] = Field(
        default=None,
        description="Override embeddings provider for QueryAgent (openai, ollama)"
    )
    QUERY_AGENT_EMBEDDINGS_MODEL: Optional[str] = Field(
        default=None,
        description="Override embeddings model for QueryAgent"
    )

    # Per-agent overrides (optional) - ParserAgent
    PARSER_AGENT_LLM_PROVIDER: Optional[str] = Field(
        default=None,
        description="Override LLM provider for ParserAgent (openai, ollama)"
    )
    PARSER_AGENT_LLM_MODEL: Optional[str] = Field(
        default=None,
        description="Override LLM model for ParserAgent"
    )
    PARSER_AGENT_LLM_TEMPERATURE: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=2.0,
        description="Override generation temperature for ParserAgent"
    )

    # Per-agent overrides (optional) - SQLAgent
    SQL_AGENT_LLM_PROVIDER: Optional[str] = Field(
        default=None,
        description="Override LLM provider for SQLAgent (openai, ollama)"
    )
    SQL_AGENT_LLM_MODEL: Optional[str] = Field(
        default=None,
        description="Override LLM model for SQLAgent"
    )
    SQL_AGENT_LLM_TEMPERATURE: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=2.0,
        description="Override generation temperature for SQLAgent"
    )

    # Ollama settings
    OLLAMA_BASE_URL: str = Field(
        default="http://localhost:11434",
        description="Base URL for local Ollama server"
    )
    OLLAMA_MODEL: str = Field(
        default="llama3.1:8b",
        description="Default Ollama chat model"
    )
    OLLAMA_EMBEDDINGS_MODEL: Optional[str] = Field(
        default=None,
        description="Optional Ollama embeddings model (defaults to OLLAMA_MODEL if not set)"
    )

    # API keys
    OPENAI_API_KEY: Optional[str] = Field(
        default=None,
        description="OpenAI API key"
    )
    
    # Application settings
    DEBUG: bool = Field(
        default=False,
        description="Enable debug mode"
    )
    
    LOG_LEVEL: str = Field(
        default="INFO",
        description="Logging level"
    )

    # Langfuse settings
    LANGFUSE_HOST: str = Field(
        default="http://localhost:3000",
        description="Langfuse host"
    )
    LANGFUSE_PUBLIC_KEY: str = Field(
        default="langfuse",
        description="Langfuse public key"
    )
    LANGFUSE_SECRET_KEY: str = Field(
        default="langfuse",
        description="Langfuse secret key"
    )

    PROMPTS_PATH: str = Field(
        description="Path to prompts"
    )
    
    @property
    def effective_database_url(self) -> str:
        """Get the effective database URL, either from DATABASE_URL or constructed from components."""
        if self.DATABASE_URL:
            return self.DATABASE_URL
        return f"postgresql://{self.DATABASE_USER}:{self.DATABASE_PASSWORD}@{self.DATABASE_HOST}:{self.DATABASE_PORT}/{self.DATABASE_NAME}"

@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    return AppSettings()

# Export a cached settings instance for convenient imports across the codebase
settings: AppSettings = get_settings()