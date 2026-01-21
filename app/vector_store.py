"""
Weaviate Vector Store Module
Handles document embedding storage and retrieval using Weaviate
"""
import weaviate
from weaviate.classes.init import Auth
from weaviate.classes.config import Configure, Property, DataType
from weaviate.classes.query import MetadataQuery, Filter
from typing import List, Dict, Any, Optional
import json

from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

from app.config import settings


class WeaviateVectorStore:
    """
    Vector store implementation using Weaviate.
    Handles document storage, embedding, and retrieval.
    """
    
    def __init__(self):
        self.client = None
        self.embeddings = None
        self.collection_name = settings.collection_name
        self._initialize()
    
    def _initialize(self):
        """Initialize Weaviate client and embeddings model"""
        # Initialize embeddings
        self.embeddings = OllamaEmbeddings(
            base_url=settings.ollama_base_url,
            model=settings.ollama_embed_model
        )
        
        # Connect to Weaviate
        try:
            if settings.weaviate_api_key:
                self.client = weaviate.connect_to_custom(
                    http_host=settings.weaviate_url.replace("http://", "").replace("https://", "").split(":")[0],
                    http_port=int(settings.weaviate_url.split(":")[-1]) if ":" in settings.weaviate_url.split("//")[-1] else 8080,
                    http_secure=settings.weaviate_url.startswith("https"),
                    auth_credentials=Auth.api_key(settings.weaviate_api_key)
                )
            else:
                # Extract host and port from URL
                url_parts = settings.weaviate_url.replace("http://", "").replace("https://", "")
                if ":" in url_parts:
                    host, port = url_parts.split(":")
                    port = int(port)
                else:
                    host = url_parts
                    port = 8080
                
                self.client = weaviate.connect_to_local(
                    host=host,
                    port=port
                )
            
            # Create collection if it doesn't exist
            self._create_collection()
            
        except Exception as e:
            print(f"Warning: Could not connect to Weaviate: {e}")
            print("Vector store operations will fail until Weaviate is available.")
    
    def _create_collection(self):
        """Create the document collection with proper schema"""
        try:
            # Check if collection exists
            if self.client.collections.exists(self.collection_name):
                return
            
            # Create collection with vectorizer config
            self.client.collections.create(
                name=self.collection_name,
                properties=[
                    Property(name="content", data_type=DataType.TEXT),
                    Property(name="source", data_type=DataType.TEXT),
                    Property(name="file_type", data_type=DataType.TEXT),
                    Property(name="file_name", data_type=DataType.TEXT),
                    Property(name="metadata_json", data_type=DataType.TEXT),
                    Property(name="chunk_index", data_type=DataType.INT),
                ],
                # Use custom vectorizer (we'll provide vectors ourselves)
                vectorizer_config=Configure.Vectorizer.none()
            )
            print(f"Created collection: {self.collection_name}")
            
        except Exception as e:
            print(f"Error creating collection: {e}")
    
    def add_documents(self, documents: List[Document]) -> List[str]:
        """
        Add documents to the vector store.
        
        Args:
            documents: List of Document objects to add
            
        Returns:
            List of document IDs
        """
        if not self.client:
            raise RuntimeError("Weaviate client not initialized")
        
        collection = self.client.collections.get(self.collection_name)
        document_ids = []
        
        # Process documents in batches
        batch_size = 100
        for i in range(0, len(documents), batch_size):
            batch = documents[i:i + batch_size]
            
            # Generate embeddings for batch
            texts = [doc.page_content for doc in batch]
            embeddings = self.embeddings.embed_documents(texts)
            
            # Add to Weaviate
            with collection.batch.dynamic() as batch_obj:
                for doc, embedding in zip(batch, embeddings):
                    # Prepare metadata
                    metadata = doc.metadata.copy()
                    
                    # Extract standard fields
                    source = metadata.pop('source', '')
                    file_type = metadata.pop('file_type', '')
                    file_name = metadata.pop('file_name', '')
                    chunk_index = metadata.pop('chunk_index', 0)
                    
                    # Store remaining metadata as JSON
                    metadata_json = json.dumps(metadata)
                    
                    uuid = batch_obj.add_object(
                        properties={
                            "content": doc.page_content,
                            "source": source,
                            "file_type": file_type,
                            "file_name": file_name,
                            "metadata_json": metadata_json,
                            "chunk_index": chunk_index,
                        },
                        vector=embedding
                    )
                    document_ids.append(str(uuid))
        
        print(f"Added {len(documents)} documents to vector store")
        return document_ids
    
    def similarity_search(self, query: str, k: int = None, 
                         filter_dict: Optional[Dict] = None) -> List[Document]:
        """
        Perform similarity search in the vector store.
        
        Args:
            query: Query string
            k: Number of results to return
            filter_dict: Optional filter criteria
            
        Returns:
            List of relevant Document objects
        """
        if not self.client:
            raise RuntimeError("Weaviate client not initialized")
        
        k = k or settings.top_k_results
        collection = self.client.collections.get(self.collection_name)
        
        # Generate query embedding
        query_embedding = self.embeddings.embed_query(query)
        
        # Build filter if provided
        weaviate_filter = None
        if filter_dict:
            filters = []
            for key, value in filter_dict.items():
                filters.append(Filter.by_property(key).equal(value))
            if len(filters) == 1:
                weaviate_filter = filters[0]
            elif len(filters) > 1:
                weaviate_filter = Filter.all_of(filters)
        
        # Perform search
        results = collection.query.near_vector(
            near_vector=query_embedding,
            limit=k,
            filters=weaviate_filter,
            return_metadata=MetadataQuery(distance=True)
        )
        
        # Convert to Document objects
        documents = []
        for obj in results.objects:
            # Parse metadata JSON
            metadata = json.loads(obj.properties.get('metadata_json', '{}'))
            metadata.update({
                'source': obj.properties.get('source', ''),
                'file_type': obj.properties.get('file_type', ''),
                'file_name': obj.properties.get('file_name', ''),
                'chunk_index': obj.properties.get('chunk_index', 0),
                'distance': obj.metadata.distance if obj.metadata else None
            })
            
            documents.append(Document(
                page_content=obj.properties.get('content', ''),
                metadata=metadata
            ))
        
        return documents
    
    def hybrid_search(self, query: str, k: int = None,
                     alpha: float = 0.5) -> List[Document]:
        """
        Perform hybrid search combining vector and keyword search.
        
        Args:
            query: Query string
            k: Number of results to return
            alpha: Balance between vector (1) and keyword (0) search
            
        Returns:
            List of relevant Document objects
        """
        if not self.client:
            raise RuntimeError("Weaviate client not initialized")
        
        k = k or settings.top_k_results
        collection = self.client.collections.get(self.collection_name)
        
        # Generate query embedding
        query_embedding = self.embeddings.embed_query(query)
        
        # Perform hybrid search
        results = collection.query.hybrid(
            query=query,
            vector=query_embedding,
            alpha=alpha,
            limit=k,
            return_metadata=MetadataQuery(score=True)
        )
        
        # Convert to Document objects
        documents = []
        for obj in results.objects:
            metadata = json.loads(obj.properties.get('metadata_json', '{}'))
            metadata.update({
                'source': obj.properties.get('source', ''),
                'file_type': obj.properties.get('file_type', ''),
                'file_name': obj.properties.get('file_name', ''),
                'chunk_index': obj.properties.get('chunk_index', 0),
                'score': obj.metadata.score if obj.metadata else None
            })
            
            documents.append(Document(
                page_content=obj.properties.get('content', ''),
                metadata=metadata
            ))
        
        return documents
    
    def delete_by_source(self, source: str) -> int:
        """
        Delete all documents from a specific source file.
        
        Args:
            source: Source file path
            
        Returns:
            Number of deleted documents
        """
        if not self.client:
            raise RuntimeError("Weaviate client not initialized")
        
        collection = self.client.collections.get(self.collection_name)
        
        # Delete by filter
        result = collection.data.delete_many(
            where=Filter.by_property("source").equal(source)
        )
        
        return result.successful
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the collection"""
        if not self.client:
            return {"error": "Client not initialized"}
        
        try:
            collection = self.client.collections.get(self.collection_name)
            
            # Get aggregate info
            response = collection.aggregate.over_all(total_count=True)
            
            return {
                "collection_name": self.collection_name,
                "total_documents": response.total_count,
            }
        except Exception as e:
            return {"error": str(e)}
    
    def clear_collection(self):
        """Delete all documents in the collection"""
        if not self.client:
            raise RuntimeError("Weaviate client not initialized")
        
        try:
            self.client.collections.delete(self.collection_name)
            self._create_collection()
            print(f"Cleared collection: {self.collection_name}")
        except Exception as e:
            print(f"Error clearing collection: {e}")
    
    def close(self):
        """Close the Weaviate client connection"""
        if self.client:
            self.client.close()


# Factory function for creating vector store instance
def get_vector_store() -> WeaviateVectorStore:
    """Get a vector store instance"""
    return WeaviateVectorStore()
