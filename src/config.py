"""Central config loader. Import `settings` anywhere you need env values."""
import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass
class Settings:
    neo4j_uri: str = os.getenv("NEO4J_URI", "")
    neo4j_username: str = os.getenv("NEO4J_USERNAME", "neo4j")
    neo4j_password: str = os.getenv("NEO4J_PASSWORD", "")

    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    extraction_model: str = os.getenv("EXTRACTION_MODEL", "llama-3.1-70b-versatile")
    generation_model: str = os.getenv("GENERATION_MODEL", "llama-3.1-70b-versatile")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

    use_ollama_for_extraction: bool = os.getenv("USE_OLLAMA_FOR_EXTRACTION", "false").lower() == "true"
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.1")

    data_dir: str = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
    chroma_persist_dir: str = os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "data", "chroma_store"
    )


settings = Settings()
