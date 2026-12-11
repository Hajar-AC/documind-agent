from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    APP_NAME: str = "DocuMind-Agent"
    APP_VERSION: str = "1.0.0"

    # Base de données
    DATABASE_URL: str = "postgresql+psycopg://postgres:postgres@db:5432/documind"

    # Configuration LLM & Embeddings
    LLM_PROVIDER: str = "ollama"  # "ollama" ou "openai_compatible"
    OLLAMA_BASE_URL: str = "http://host.docker.internal:11434"
    LLM_MODEL: str = "qwen2.5:7b"
    EMBEDDING_MODEL: str = "nomic-embed-text"

    OPENAI_API_KEY: str = ""
    OPENAI_API_BASE: str = "https://api.groq.com/openai/v1"

    # Hyperparamètres RAG Hybride
    CHUNK_SIZE: int = 900
    CHUNK_OVERLAP: int = 180
    TOP_K_RETRIEVAL: int = 6
    VECTOR_WEIGHT: float = 0.65
    BM25_WEIGHT: float = 0.35
    SIMILARITY_THRESHOLD: float = 0.20

    # Sécurité & Limites
    MAX_FILE_SIZE_MB: int = 25
    UPLOAD_DIR: str = "/app/uploads"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
