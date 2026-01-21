"""
LangGraph Agent Module
Implements an agentic RAG system using LangGraph for document Q&A
"""
from typing import TypedDict, Annotated, Sequence, List, Dict, Any, Optional
from operator import add

from langchain_core.documents import Document
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage

from langgraph.graph import StateGraph, END

from app.config import settings
from app.vector_store import WeaviateVectorStore
from app.query_decomposition import EnhancedRetriever
from app.reranker import get_reranker


class AgentState(TypedDict):
    """State for the RAG agent"""
    messages: Annotated[Sequence[Any], add]
    query: str
    contexts: List[Document]
    sub_questions: List[str]
    answer: str
    needs_decomposition: bool
    retrieval_done: bool


class DocumentQAAgent:
    """
    Agentic RAG system using LangGraph.
    Handles document retrieval and question answering with
    optional query decomposition.
    """
    
    def __init__(self, vector_store: WeaviateVectorStore):
        self.vector_store = vector_store
        self.llm = ChatOllama(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            temperature=0
        )
        self.enhanced_retriever = EnhancedRetriever(vector_store, self.llm)
        self.reranker = get_reranker(use_llm=settings.use_llm_reranker) if settings.use_reranker else None
        self.graph = self._build_graph()
        
        # System prompt for the QA agent
        self.system_prompt = """You are a helpful document question-answering assistant. 
Your job is to answer questions based on the provided context from documents.

Guidelines:
1. Only answer based on the provided context
2. If the context doesn't contain enough information, say so
3. Cite relevant parts of the context in your answer
4. Be concise but comprehensive
5. If asked about data from tables, present it clearly
6. For image-related questions, describe what was found in the image descriptions

Always be helpful and accurate."""

    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow"""
        
        # Define the graph
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("analyze_query", self._analyze_query)
        workflow.add_node("simple_retrieve", self._simple_retrieve)
        workflow.add_node("decomposed_retrieve", self._decomposed_retrieve)
        workflow.add_node("generate_answer", self._generate_answer)
        
        # Set entry point
        workflow.set_entry_point("analyze_query")
        
        # Add conditional edges
        workflow.add_conditional_edges(
            "analyze_query",
            self._route_retrieval,
            {
                "simple": "simple_retrieve",
                "decompose": "decomposed_retrieve"
            }
        )
        
        # Add edges to answer generation
        workflow.add_edge("simple_retrieve", "generate_answer")
        workflow.add_edge("decomposed_retrieve", "generate_answer")
        workflow.add_edge("generate_answer", END)
        
        return workflow.compile()
    
    def _analyze_query(self, state: AgentState) -> AgentState:
        """Analyze the query to determine if decomposition is needed"""
        query = state["query"]
        
        # Use LLM to determine query complexity
        analysis_prompt = ChatPromptTemplate.from_messages([
            ("system", """Analyze the following question and determine if it's:
- SIMPLE: A straightforward question that can be answered with a single retrieval
- COMPLEX: A multi-part question or comparison that would benefit from decomposition

Respond with only "SIMPLE" or "COMPLEX"."""),
            ("human", "{query}")
        ])
        
        chain = analysis_prompt | self.llm
        response = chain.invoke({"query": query})
        
        is_complex = "COMPLEX" in response.content.upper()
        
        return {
            **state,
            "needs_decomposition": is_complex,
            "messages": state.get("messages", []) + [
                SystemMessage(content=f"Query analyzed: {'complex' if is_complex else 'simple'}")
            ]
        }
    
    def _route_retrieval(self, state: AgentState) -> str:
        """Route to appropriate retrieval method"""
        if state.get("needs_decomposition", False):
            return "decompose"
        return "simple"
    
    def _simple_retrieve(self, state: AgentState) -> AgentState:
        """Perform simple retrieval without decomposition"""
        query = state["query"]
        
        # Use hybrid search for better keyword matching (especially for table data)
        contexts = self.vector_store.hybrid_search(
            query, 
            k=settings.top_k_results,
            alpha=0.5  # Balance between vector and keyword search
        )
        
        # Apply reranking if enabled
        if self.reranker and contexts:
            contexts = self.reranker.rerank(
                query, 
                contexts,
                top_k=settings.rerank_top_k,
                threshold=settings.rerank_threshold
            )
        
        return {
            **state,
            "contexts": contexts,
            "sub_questions": [query],
            "retrieval_done": True,
            "messages": state.get("messages", []) + [
                SystemMessage(content=f"Retrieved {len(contexts)} documents")
            ]
        }
    
    def _decomposed_retrieve(self, state: AgentState) -> AgentState:
        """Perform retrieval with query decomposition"""
        query = state["query"]
        
        # Use enhanced retriever
        result = self.enhanced_retriever.retrieve_with_decomposition(
            query,
            k_per_subquery=3
        )
        
        contexts = result["aggregated_contexts"]
        
        # Apply reranking if enabled
        if self.reranker and contexts:
            contexts = self.reranker.rerank(
                query, 
                contexts,
                top_k=settings.rerank_top_k + 1,  # Allow one extra for multi-part questions
                threshold=settings.rerank_threshold
            )
        
        return {
            **state,
            "contexts": contexts,
            "sub_questions": result["sub_questions"],
            "retrieval_done": True,
            "messages": state.get("messages", []) + [
                SystemMessage(content=f"Decomposed into {len(result['sub_questions'])} sub-questions, retrieved {len(contexts)} documents")
            ]
        }
    
    def _generate_answer(self, state: AgentState) -> AgentState:
        """Generate the final answer"""
        query = state["query"]
        contexts = state["contexts"]
        
        # Format context for the prompt - simplified without document labels
        context_text = "\n\n---\n\n".join([
            doc.page_content for doc in contexts
        ])
        
        # Generate answer with improved prompt
        answer_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a helpful assistant that answers questions based ONLY on the provided context.
Rules:
1. Answer directly and concisely - do not mention "Document 1" or "the context"
2. Only use information from the context
3. If information isn't in the context, say "I don't have that information"
4. Be specific and factual"""),
            ("human", """Context:
{context}

Question: {query}

Answer:""")
        ])
        
        chain = answer_prompt | self.llm
        response = chain.invoke({
            "context": context_text,
            "query": query
        })
        
        return {
            **state,
            "answer": response.content,
            "messages": state.get("messages", []) + [
                AIMessage(content=response.content)
            ]
        }
    
    def query(self, question: str, use_decomposition: Optional[bool] = None) -> Dict[str, Any]:
        """
        Answer a question using the agent.
        
        Args:
            question: The user's question
            use_decomposition: Force decomposition on/off, or None for auto-detect
            
        Returns:
            Dictionary with answer, contexts, and metadata
        """
        # Initialize state
        initial_state = {
            "messages": [],
            "query": question,
            "contexts": [],
            "sub_questions": [],
            "answer": "",
            "needs_decomposition": use_decomposition if use_decomposition is not None else False,
            "retrieval_done": False
        }
        
        # If decomposition is explicitly requested, skip analysis
        if use_decomposition is not None:
            initial_state["needs_decomposition"] = use_decomposition
        
        # Run the graph
        result = self.graph.invoke(initial_state)
        
        return {
            "question": question,
            "answer": result["answer"],
            "sub_questions": result["sub_questions"],
            "contexts": [
                {
                    "content": doc.page_content,
                    "metadata": doc.metadata
                }
                for doc in result["contexts"]
            ],
            "used_decomposition": len(result["sub_questions"]) > 1
        }
    
    def stream_query(self, question: str, use_decomposition: Optional[bool] = None):
        """
        Stream the answer generation process.
        
        Args:
            question: The user's question
            use_decomposition: Force decomposition on/off, or None for auto-detect
            
        Yields:
            State updates as they happen
        """
        initial_state = {
            "messages": [],
            "query": question,
            "contexts": [],
            "sub_questions": [],
            "answer": "",
            "needs_decomposition": use_decomposition if use_decomposition is not None else False,
            "retrieval_done": False
        }
        
        for event in self.graph.stream(initial_state):
            yield event


def create_agent(vector_store: WeaviateVectorStore) -> DocumentQAAgent:
    """Factory function to create a DocumentQAAgent"""
    return DocumentQAAgent(vector_store)
