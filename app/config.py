"""
Configuration settings for the Document Q&A System
"""
import os
from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    """Application settings loaded from environment variables"""
    
    # Weaviate Configuration
    weaviate_url: str = "http://localhost:8080"
    weaviate_api_key: str = ""
    
    # Ollama Configuration
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b"
    ollama_embed_model: str = "nomic-embed-text"
    
    # Application Settings
    upload_dir: str = "./uploads"
    chunk_size: int = 500  # Default for text documents
    chunk_overlap: int = 100
    top_k_results: int = 5  # Retrieve more, then rerank
    
    # Document-type specific chunking
    chunk_size_text: int = 600  # Prose documents
    chunk_size_table: int = 300  # Tables - smaller for precision
    chunk_size_image: int = 800  # Image descriptions
    
    # Reranking settings
    use_reranker: bool = True
    rerank_top_k: int = 3  # Final docs after reranking
    rerank_threshold: float = 0.25  # Lower threshold to keep more candidates
    use_llm_reranker: bool = False  # Use fast reranker by default
    
    # API Settings
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    
    # Collection name for Weaviate
    collection_name: str = "Documents"
    
    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8"
    }


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance"""
    return Settings()


settings = get_settings()
