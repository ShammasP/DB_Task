"""
Main entry point for the Document Q&A System
"""
import uvicorn
from app.config import settings


def main():
    """Run the FastAPI server"""
    print(f"""
╔══════════════════════════════════════════════════════════════╗
║           Document Q&A System - Starting Server              ║
╠══════════════════════════════════════════════════════════════╣
║  API Docs:     http://{settings.api_host}:{settings.api_port}/docs              ║
║  Health:       http://{settings.api_host}:{settings.api_port}/health            ║
║  Weaviate:     {settings.weaviate_url:<30}     ║
║  Ollama:       {settings.ollama_base_url:<30}     ║
╚══════════════════════════════════════════════════════════════╝
    """)
    
    uvicorn.run(
        "app.api:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=False
    )


if __name__ == "__main__":
    main()
