"""
Pydantic Models for API Request/Response
"""
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field


# Request Models
class QueryRequest(BaseModel):
    """Request model for document queries"""
    question: str = Field(..., description="The question to answer")
    use_decomposition: Optional[bool] = Field(
        None, 
        description="Force query decomposition on/off. None for auto-detect"
    )


class IngestRequest(BaseModel):
    """Request model for document ingestion"""
    file_path: Optional[str] = Field(None, description="Path to a single file")
    directory_path: Optional[str] = Field(None, description="Path to a directory")


class EvaluationRequest(BaseModel):
    """Request model for running evaluation"""
    test_dataset_path: Optional[str] = Field(None, description="Path to test dataset")
    num_samples: Optional[int] = Field(10, description="Number of samples")


class SearchRequest(BaseModel):
    """Request model for similarity search"""
    query: str = Field(..., description="Search query")
    k: Optional[int] = Field(5, description="Number of results")
    use_hybrid: Optional[bool] = Field(False, description="Use hybrid search")


# Response Models
class RetrievedDocument(BaseModel):
    """A retrieved document with content and metadata"""
    content: str
    metadata: Dict[str, Any]


class QueryResponse(BaseModel):
    """Response model for document queries"""
    question: str
    answer: str
    sub_questions: List[str]
    contexts: List[RetrievedDocument]
    used_decomposition: bool


class IngestResponse(BaseModel):
    """Response model for document ingestion"""
    success: bool
    message: str
    documents_ingested: int
    file_types: Dict[str, int]


class SearchResponse(BaseModel):
    """Response model for similarity search"""
    query: str
    results: List[RetrievedDocument]
    total_results: int


class CollectionStats(BaseModel):
    """Statistics about the document collection"""
    collection_name: str
    total_documents: int


class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    weaviate_connected: bool
    ollama_available: bool
    collection_stats: Optional[CollectionStats] = None
