"""
Reranker Module
Implements LLM-based reranking to improve retrieval precision
"""
from typing import List, Tuple
from langchain_core.documents import Document
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

from app.config import settings


class LLMReranker:
    """
    LLM-based reranker that scores document relevance to a query.
    Filters and reorders retrieved documents by relevance.
    """
    
    def __init__(self):
        self.llm = ChatOllama(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            temperature=0
        )
        
        self.scoring_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a relevance scoring assistant. Score how relevant a document is to answering a question.
Output ONLY a single number from 0-10:
- 0-2: Not relevant at all
- 3-4: Slightly relevant, mentions related topics
- 5-6: Moderately relevant, contains some useful info
- 7-8: Highly relevant, directly addresses the question
- 9-10: Perfect match, contains the exact answer

Output ONLY the number, nothing else."""),
            ("human", """Question: {question}

Document:
{document}

Relevance score (0-10):""")
        ])
    
    def score_document(self, query: str, document: Document) -> float:
        """Score a single document's relevance to the query"""
        try:
            chain = self.scoring_prompt | self.llm
            response = chain.invoke({
                "question": query,
                "document": document.page_content[:1500]  # Truncate long docs
            })
            
            # Extract score from response
            score_text = response.content.strip()
            # Handle various response formats
            for word in score_text.split():
                try:
                    score = float(word.replace(',', '.'))
                    if 0 <= score <= 10:
                        return score / 10.0  # Normalize to 0-1
                except ValueError:
                    continue
            return 0.5  # Default if parsing fails
            
        except Exception as e:
            print(f"Reranking error: {e}")
            return 0.5
    
    def rerank(self, query: str, documents: List[Document], 
               top_k: int = 3, threshold: float = 0.4) -> List[Document]:
        """
        Rerank documents by relevance and filter low-quality results.
        
        Args:
            query: The user's question
            documents: List of retrieved documents
            top_k: Maximum number of documents to return
            threshold: Minimum relevance score (0-1) to include
            
        Returns:
            Reranked and filtered list of documents
        """
        if not documents:
            return []
        
        # Score all documents
        scored_docs: List[Tuple[Document, float]] = []
        for doc in documents:
            score = self.score_document(query, doc)
            doc.metadata['relevance_score'] = score
            scored_docs.append((doc, score))
        
        # Sort by score descending
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        
        # Filter by threshold and limit
        filtered = [
            doc for doc, score in scored_docs 
            if score >= threshold
        ][:top_k]
        
        # If nothing passes threshold, return top result anyway
        if not filtered and scored_docs:
            filtered = [scored_docs[0][0]]
        
        return filtered


class FastReranker:
    """
    Fast reranker using embedding similarity boost.
    Less accurate than LLM but much faster.
    """
    
    def __init__(self):
        from langchain_ollama import OllamaEmbeddings
        self.embeddings = OllamaEmbeddings(
            base_url=settings.ollama_base_url,
            model=settings.ollama_embed_model
        )
    
    def rerank(self, query: str, documents: List[Document],
               top_k: int = 3, threshold: float = 0.25) -> List[Document]:
        """
        Rerank using keyword overlap and distance scores.
        """
        if not documents:
            return []
        
        # Extract key terms from query (more robust tokenization)
        query_lower = query.lower()
        query_words = set(query_lower.replace('?', '').replace('.', '').replace(',', '').split())
        # Also look for multi-word matches
        query_phrases = [query_lower]
        
        scored_docs = []
        
        for doc in documents:
            # Combine distance score with keyword overlap
            distance = doc.metadata.get('distance', 0.5)
            doc_content = doc.page_content.lower()
            doc_words = set(doc_content.replace('|', ' ').replace(':', ' ').split())
            
            # Calculate keyword overlap
            word_overlap = len(query_words & doc_words) / max(len(query_words), 1)
            
            # Check for phrase/substring matches (important for product names)
            phrase_match = 0.0
            for word in query_words:
                if len(word) > 3 and word in doc_content:
                    phrase_match += 0.2
            phrase_match = min(phrase_match, 0.5)  # Cap at 0.5
            
            # Boost for table rows containing query terms
            table_boost = 0.0
            if doc.metadata.get('file_type') == 'table' and 'product_name' in doc_content:
                # Check if this row matches a product being asked about
                for word in query_words:
                    if len(word) > 3 and word in doc_content:
                        table_boost += 0.15
                table_boost = min(table_boost, 0.4)
            
            # Combined score (lower distance = better)
            score = (1 - distance) * 0.5 + word_overlap * 0.2 + phrase_match + table_boost
            doc.metadata['relevance_score'] = score
            scored_docs.append((doc, score))
        
        # Sort by score descending
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        
        # Filter and limit
        filtered = [
            doc for doc, score in scored_docs
            if score >= threshold
        ][:top_k]
        
        if not filtered and scored_docs:
            filtered = [scored_docs[0][0]]
        
        return filtered


def get_reranker(use_llm: bool = False):
    """Factory function to get appropriate reranker"""
    if use_llm:
        return LLMReranker()
    return FastReranker()
