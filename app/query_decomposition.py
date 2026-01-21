"""
Query Decomposition Module (Task 3)
Implements query decomposition and answer synthesis for enhanced retrieval
"""
from typing import List, Dict, Any, TypedDict
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document

from app.config import settings


class SubQuestion(TypedDict):
    """A decomposed sub-question"""
    question: str
    reasoning: str


class QueryDecomposer:
    """
    Decomposes complex queries into atomic sub-questions
    and synthesizes answers from multiple retrievals.
    """
    
    def __init__(self, llm=None):
        self.llm = llm or ChatOllama(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            temperature=0
        )
        
        self.decomposition_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an expert at breaking down complex questions into simpler, atomic sub-questions.

Your task is to decompose the user's question into 2-5 smaller, focused sub-questions that:
1. Are self-contained and can be answered independently
2. Together cover all aspects of the original question
3. Are specific enough to enable targeted document retrieval

Return ONLY a numbered list of sub-questions, nothing else.
Format:
1. [First sub-question]
2. [Second sub-question]
...

If the question is already simple and atomic, return just that question as "1. [question]"
"""),
            ("human", "Original question: {question}")
        ])
        
        self.synthesis_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an expert at synthesizing information from multiple sources to answer questions.

You will be given:
1. An original question
2. Several sub-questions with their relevant context

Your task is to:
1. Analyze the context provided for each sub-question
2. Synthesize a comprehensive answer to the original question
3. Cite specific information from the contexts when relevant
4. Acknowledge if some information is missing or uncertain

Be accurate, comprehensive, and cite your sources when possible."""),
            ("human", """Original Question: {original_question}

Sub-questions and their contexts:
{sub_contexts}

Please provide a comprehensive answer to the original question based on the information above.""")
        ])
    
    def decompose_query(self, query: str) -> List[str]:
        """
        Decompose a complex query into atomic sub-questions.
        
        Args:
            query: The original user query
            
        Returns:
            List of sub-questions
        """
        chain = self.decomposition_prompt | self.llm
        
        response = chain.invoke({"question": query})
        
        # Parse the numbered list
        sub_questions = []
        for line in response.content.strip().split('\n'):
            line = line.strip()
            if line and line[0].isdigit():
                # Remove the number prefix (e.g., "1. ", "2. ")
                question = line.split('.', 1)[-1].strip()
                if question:
                    sub_questions.append(question)
        
        # If parsing failed, return original query
        if not sub_questions:
            sub_questions = [query]
        
        return sub_questions
    
    def synthesize_answer(self, original_question: str,
                         sub_questions: List[str],
                         sub_contexts: List[List[Document]]) -> str:
        """
        Synthesize a final answer from sub-question contexts.
        
        Args:
            original_question: The original user query
            sub_questions: List of sub-questions
            sub_contexts: List of context documents for each sub-question
            
        Returns:
            Synthesized answer string
        """
        # Format sub-questions and their contexts
        formatted_contexts = []
        for i, (sq, contexts) in enumerate(zip(sub_questions, sub_contexts), 1):
            context_text = "\n".join([
                f"  - {doc.page_content[:500]}..." 
                if len(doc.page_content) > 500 
                else f"  - {doc.page_content}"
                for doc in contexts
            ])
            formatted_contexts.append(
                f"Sub-question {i}: {sq}\nRelevant context:\n{context_text}"
            )
        
        sub_contexts_str = "\n\n".join(formatted_contexts)
        
        chain = self.synthesis_prompt | self.llm
        
        response = chain.invoke({
            "original_question": original_question,
            "sub_contexts": sub_contexts_str
        })
        
        return response.content
    
    def aggregate_contexts(self, sub_contexts: List[List[Document]],
                          deduplicate: bool = True) -> List[Document]:
        """
        Aggregate contexts from multiple sub-question retrievals.
        
        Args:
            sub_contexts: List of context documents for each sub-question
            deduplicate: Whether to remove duplicate documents
            
        Returns:
            Aggregated list of unique documents
        """
        all_docs = []
        seen_contents = set()
        
        for contexts in sub_contexts:
            for doc in contexts:
                if deduplicate:
                    # Use content hash for deduplication
                    content_hash = hash(doc.page_content)
                    if content_hash not in seen_contents:
                        seen_contents.add(content_hash)
                        all_docs.append(doc)
                else:
                    all_docs.append(doc)
        
        return all_docs


class EnhancedRetriever:
    """
    Enhanced retriever that uses query decomposition
    for improved retrieval performance.
    """
    
    def __init__(self, vector_store, llm=None):
        self.vector_store = vector_store
        self.decomposer = QueryDecomposer(llm)
        self.llm = llm or ChatOllama(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            temperature=0
        )
    
    def retrieve_with_decomposition(self, query: str,
                                    k_per_subquery: int = 3) -> Dict[str, Any]:
        """
        Retrieve documents using query decomposition.
        
        Args:
            query: The original user query
            k_per_subquery: Number of documents to retrieve per sub-question
            
        Returns:
            Dictionary containing sub-questions, contexts, and aggregated results
        """
        # Step 1: Decompose the query
        sub_questions = self.decomposer.decompose_query(query)
        
        # Step 2: Retrieve for each sub-question using hybrid search
        sub_contexts = []
        for sq in sub_questions:
            # Use hybrid search for better keyword matching
            contexts = self.vector_store.hybrid_search(sq, k=k_per_subquery, alpha=0.5)
            sub_contexts.append(contexts)
        
        # Step 3: Aggregate contexts
        aggregated_contexts = self.decomposer.aggregate_contexts(sub_contexts)
        
        return {
            "original_query": query,
            "sub_questions": sub_questions,
            "sub_contexts": sub_contexts,
            "aggregated_contexts": aggregated_contexts
        }
    
    def answer_with_decomposition(self, query: str,
                                  k_per_subquery: int = 3) -> Dict[str, Any]:
        """
        Answer a query using decomposition and synthesis.
        
        Args:
            query: The original user query
            k_per_subquery: Number of documents to retrieve per sub-question
            
        Returns:
            Dictionary containing the answer and retrieval details
        """
        # Retrieve with decomposition
        retrieval_result = self.retrieve_with_decomposition(query, k_per_subquery)
        
        # Synthesize answer
        answer = self.decomposer.synthesize_answer(
            query,
            retrieval_result["sub_questions"],
            retrieval_result["sub_contexts"]
        )
        
        return {
            "query": query,
            "sub_questions": retrieval_result["sub_questions"],
            "answer": answer,
            "contexts": retrieval_result["aggregated_contexts"],
            "sub_contexts": [
                [{"content": d.page_content, "metadata": d.metadata} for d in contexts]
                for contexts in retrieval_result["sub_contexts"]
            ]
        }
