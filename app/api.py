"""
FastAPI Server Module
Exposes the Document Q&A system via REST API
"""
import os
import shutil
from pathlib import Path
from typing import Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import httpx

from app.config import settings
from app.models import (
    QueryRequest, QueryResponse,
    IngestRequest, IngestResponse,
    SearchRequest, SearchResponse,
    HealthResponse, CollectionStats,
    EvaluationRequest,
    RetrievedDocument
)
from app.vector_store import WeaviateVectorStore, get_vector_store
from app.ingestion import document_ingestion
from app.agent import DocumentQAAgent, create_agent


# Global instances
vector_store: Optional[WeaviateVectorStore] = None
qa_agent: Optional[DocumentQAAgent] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup/shutdown"""
    global vector_store, qa_agent
    
    # Startup
    print("Starting Document Q&A System...")
    
    # Create upload directory
    os.makedirs(settings.upload_dir, exist_ok=True)
    
    # Initialize vector store
    try:
        vector_store = get_vector_store()
        print("Vector store initialized")
    except Exception as e:
        print(f"Warning: Could not initialize vector store: {e}")
    
    # Initialize agent
    if vector_store:
        qa_agent = create_agent(vector_store)
        print("QA Agent initialized")
    
    yield
    
    # Shutdown
    print("Shutting down...")
    if vector_store:
        vector_store.close()


# Create FastAPI app
app = FastAPI(
    title="Document Q&A System",
    description="An agentic document question-answering system with RAG capabilities",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Get static files path
STATIC_DIR = Path(__file__).parent / "static"


# Serve frontend at root
@app.get("/", response_class=FileResponse)
async def serve_frontend():
    """Serve the main frontend page"""
    return FileResponse(STATIC_DIR / "index.html")


# Health Check Endpoints
@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Check the health of the system"""
    weaviate_connected = False
    ollama_available = False
    collection_stats = None
    
    # Check Weaviate
    if vector_store:
        try:
            stats = vector_store.get_collection_stats()
            if "error" not in stats:
                weaviate_connected = True
                collection_stats = CollectionStats(**stats)
        except Exception:
            pass
    
    # Check Ollama
    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(f"{settings.ollama_base_url}/api/tags", timeout=5)
            if response.status_code == 200:
                ollama_available = True
    except Exception:
        pass
    
    status = "healthy" if (weaviate_connected and ollama_available) else "degraded"
    
    return HealthResponse(
        status=status,
        weaviate_connected=weaviate_connected,
        ollama_available=ollama_available,
        collection_stats=collection_stats
    )


# Document Ingestion Endpoints
@app.post("/ingest/upload", response_model=IngestResponse)
async def upload_and_ingest(file: UploadFile = File(...)):
    """Upload and ingest a single file"""
    if not vector_store:
        raise HTTPException(status_code=503, detail="Vector store not available")
    
    try:
        # Save uploaded file
        file_path = os.path.join(settings.upload_dir, file.filename)
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Process the file
        documents = document_ingestion.process_file(file_path)
        
        # Add to vector store
        vector_store.add_documents(documents)
        
        # Count file types
        file_types = {}
        for doc in documents:
            ft = doc.metadata.get('file_type', 'unknown')
            file_types[ft] = file_types.get(ft, 0) + 1
        
        return IngestResponse(
            success=True,
            message=f"Successfully ingested {file.filename}",
            documents_ingested=len(documents),
            file_types=file_types
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest/path", response_model=IngestResponse)
async def ingest_from_path(request: IngestRequest):
    """Ingest documents from a file path or directory"""
    if not vector_store:
        raise HTTPException(status_code=503, detail="Vector store not available")
    
    try:
        documents = []
        file_types = {}
        
        if request.file_path:
            # Ingest single file
            documents = document_ingestion.process_file(request.file_path)
        elif request.directory_path:
            # Ingest directory
            documents = document_ingestion.process_directory(request.directory_path)
        else:
            raise HTTPException(
                status_code=400, 
                detail="Either file_path or directory_path must be provided"
            )
        
        # Add to vector store
        if documents:
            vector_store.add_documents(documents)
        
        # Count file types
        for doc in documents:
            ft = doc.metadata.get('file_type', 'unknown')
            file_types[ft] = file_types.get(ft, 0) + 1
        
        return IngestResponse(
            success=True,
            message=f"Successfully ingested {len(documents)} document chunks",
            documents_ingested=len(documents),
            file_types=file_types
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/clear")
async def clear_collection():
    """Clear all documents from the collection"""
    if not vector_store:
        raise HTTPException(status_code=503, detail="Vector store not available")
    
    try:
        vector_store.clear_collection()
        return {"success": True, "message": "Collection cleared"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Query Endpoints
@app.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """Query the document collection"""
    if not qa_agent:
        raise HTTPException(status_code=503, detail="QA Agent not available")
    
    try:
        result = qa_agent.query(
            request.question,
            use_decomposition=request.use_decomposition
        )
        
        return QueryResponse(
            question=result["question"],
            answer=result["answer"],
            sub_questions=result["sub_questions"],
            contexts=[
                RetrievedDocument(
                    content=ctx["content"],
                    metadata=ctx["metadata"]
                )
                for ctx in result["contexts"]
            ],
            used_decomposition=result["used_decomposition"]
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/search", response_model=SearchResponse)
async def search_documents(request: SearchRequest):
    """Search for similar documents"""
    if not vector_store:
        raise HTTPException(status_code=503, detail="Vector store not available")
    
    try:
        if request.use_hybrid:
            results = vector_store.hybrid_search(
                request.query,
                k=request.top_k
            )
        else:
            results = vector_store.similarity_search(
                request.query,
                k=request.top_k
            )
        
        return SearchResponse(
            query=request.query,
            results=[
                RetrievedDocument(
                    content=doc.page_content,
                    metadata=doc.metadata
                )
                for doc in results
            ],
            total_results=len(results)
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Collection Management Endpoints
@app.get("/collection/stats", response_model=CollectionStats)
async def get_collection_stats():
    """Get statistics about the document collection"""
    if not vector_store:
        raise HTTPException(status_code=503, detail="Vector store not available")
    
    try:
        stats = vector_store.get_collection_stats()
        if "error" in stats:
            raise HTTPException(status_code=500, detail=stats["error"])
        return CollectionStats(**stats)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/collection/clear")
async def clear_collection():
    """Clear all documents from the collection"""
    if not vector_store:
        raise HTTPException(status_code=503, detail="Vector store not available")
    
    try:
        vector_store.clear_collection()
        return {"message": "Collection cleared successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/collection/document")
async def delete_document(source: str):
    """Delete documents from a specific source"""
    if not vector_store:
        raise HTTPException(status_code=503, detail="Vector store not available")
    
    try:
        deleted = vector_store.delete_by_source(source)
        return {"message": f"Deleted {deleted} documents from {source}"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Evaluation Endpoint (Task 2)
@app.post("/evaluate")
async def run_evaluation(request: EvaluationRequest):
    """Run evaluation on the QA system using RAGAS"""
    if not qa_agent:
        raise HTTPException(status_code=503, detail="QA Agent not available")
    
    try:
        # Try RAGAS first, fall back to custom evaluator
        from app.evaluation import RAGASEvaluator, RAGEvaluator
        
        # Use RAGAS evaluator
        evaluator = RAGASEvaluator(qa_agent, vector_store)
        
        if request.test_dataset_path:
            metrics = evaluator.evaluate_from_file(
                request.test_dataset_path,
                num_samples=request.num_samples
            )
        else:
            # Generate synthetic test data if no dataset provided
            metrics = evaluator.evaluate_synthetic(num_samples=request.num_samples)
        
        return metrics
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/evaluate/custom")
async def run_custom_evaluation(request: EvaluationRequest):
    """Run evaluation using custom metrics (fallback)"""
    if not qa_agent:
        raise HTTPException(status_code=503, detail="QA Agent not available")
    
    try:
        from app.evaluation import RAGEvaluator
        
        evaluator = RAGEvaluator(qa_agent, vector_store)
        
        if request.test_dataset_path:
            metrics = evaluator.evaluate_from_file(
                request.test_dataset_path,
                num_samples=request.num_samples
            )
        else:
            metrics = evaluator.evaluate_synthetic(num_samples=request.num_samples)
        
        return metrics
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Main entry point
def run_server():
    """Run the FastAPI server"""
    import uvicorn
    uvicorn.run(
        "app.api:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True
    )


if __name__ == "__main__":
    run_server()
