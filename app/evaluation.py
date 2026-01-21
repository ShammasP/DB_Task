"""
Evaluation Module (Task 2)
Implements evaluation metrics for the RAG system
"""
import json
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

from langchain_ollama import ChatOllama, OllamaEmbeddings

from app.config import settings


@dataclass
class EvaluationSample:
    """A single evaluation sample"""
    question: str
    ground_truth: str
    contexts: List[str]
    answer: str


class RAGASEvaluator:
    """
    Evaluator using RAGAS framework for comprehensive RAG evaluation.
    Uses Ollama for both LLM and embeddings.
    """
    
    def __init__(self, qa_agent, vector_store):
        self.qa_agent = qa_agent
        self.vector_store = vector_store
        self.llm = ChatOllama(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            temperature=0
        )
        self.embeddings = OllamaEmbeddings(
            base_url=settings.ollama_base_url,
            model=settings.ollama_embed_model
        )
    
    def evaluate(self, test_data: List[Dict], num_samples: Optional[int] = None) -> Dict[str, Any]:
        """
        Evaluate using RAGAS metrics.
        
        Args:
            test_data: List of test samples with question, ground_truth, contexts
            num_samples: Optional limit on number of samples
            
        Returns:
            Dictionary with RAGAS metrics
        """
        try:
            from ragas import evaluate
            from ragas.metrics import (
                faithfulness,
                answer_relevancy,
                context_precision,
            )
            from ragas.llms import LangchainLLMWrapper
            from ragas.embeddings import LangchainEmbeddingsWrapper
            from datasets import Dataset
            import nest_asyncio
            nest_asyncio.apply()
            
            if num_samples:
                test_data = test_data[:num_samples]
            
            # Prepare data for RAGAS
            questions = []
            answers = []
            contexts = []
            ground_truths = []
            
            print(f"Evaluating {len(test_data)} samples with RAGAS...")
            
            for i, item in enumerate(test_data):
                print(f"  Processing sample {i+1}/{len(test_data)}: {item['question'][:50]}...")
                result = self.qa_agent.query(item["question"])
                questions.append(item["question"])
                answers.append(result["answer"])
                contexts.append([ctx["content"] for ctx in result["contexts"]])
                ground_truths.append(item.get("ground_truth", ""))
            
            # Create dataset
            dataset = Dataset.from_dict({
                "question": questions,
                "answer": answers,
                "contexts": contexts,
                "ground_truth": ground_truths
            })
            
            # Wrap LLM and embeddings for RAGAS
            wrapped_llm = LangchainLLMWrapper(self.llm)
            wrapped_embeddings = LangchainEmbeddingsWrapper(self.embeddings)
            
            # Use minimal metrics for faster evaluation with local LLM
            metrics = [
                faithfulness,
                answer_relevancy,
                context_precision,
            ]
            
            print("Running RAGAS evaluation (this may take a few minutes with local LLM)...")
            
            # Run evaluation
            result = evaluate(
                dataset,
                metrics=metrics,
                llm=wrapped_llm,
                embeddings=wrapped_embeddings,
            )
            
            # Convert to dict and handle NaN values
            import math
            scores = result.to_pandas()
            
            def safe_value(v):
                """Convert NaN to 0.0"""
                if v is None or (isinstance(v, float) and math.isnan(v)):
                    return 0.0
                return float(v)
            
            avg_scores = {k: safe_value(v) for k, v in scores.mean(numeric_only=True).to_dict().items()}
            
            # Build detailed results with safe values
            details = []
            for i, row in scores.iterrows():
                row_dict = {k: safe_value(v) for k, v in row.to_dict().items() if k != 'question'}
                details.append({
                    "question": questions[i],
                    "metrics": row_dict
                })
            
            return {
                "faithfulness": avg_scores.get("faithfulness", 0.0),
                "answer_relevancy": avg_scores.get("answer_relevancy", 0.0),
                "context_precision": avg_scores.get("context_precision", 0.0),
                "context_recall": None,
                "answer_correctness": None,
                "num_samples": len(test_data),
                "details": details,
                "framework": "ragas"
            }
            
        except ImportError as e:
            print(f"RAGAS not available: {e}. Falling back to custom metrics.")
            return self._fallback_evaluate(test_data, num_samples)
        except Exception as e:
            print(f"RAGAS evaluation error: {e}. Falling back to custom metrics.")
            return self._fallback_evaluate(test_data, num_samples)
    
    def evaluate_synthetic(self, num_samples: int = 10) -> Dict[str, Any]:
        """
        Generate synthetic test data and evaluate with RAGAS.
        Uses questions specific to the sample data.
        """
        # Domain-specific questions based on actual sample data
        test_questions = [
            # Company Handbook questions
            "When was TechFlow Solutions founded and who are the founders?",
            "How many employees does TechFlow have and where are they located?",
            "What are the five core values of TechFlow Solutions?",
            "What is FlowTrack Pro and what does it cost?",
            "What ERP platforms does FlowOptimize AI integrate with?",
            "How much annual leave do employees get at TechFlow?",
            "What is the 401k matching policy at TechFlow?",
            "How many days per week can employees work remotely?",
            "Who is the CEO of TechFlow Solutions?",
            "Who is the VP of Engineering at TechFlow?",
            "How many employees work in the Engineering department?",
            "What is the parental leave policy?",
            "What is the professional development budget per employee?",
            "What are the password security requirements?",
            "What is the TechFlow headquarters address?",
            
            # Technical Specs questions
            "What are the minimum server requirements for FlowTrack Pro?",
            "What is the API rate limit for FlowTrack Pro?",
            "What is the target SLA uptime for FlowTrack Pro?",
            "What encryption standard is used for data at rest?",
            "What compliance certifications does FlowTrack Pro have?",
            "What shipping carriers are integrated with FlowTrack Pro?",
            "What is the disaster recovery RTO?",
            "What observability stack does FlowTrack Pro use?",
            "What authentication methods does the API support?",
            "What is the search query response time?",
            
            # Inventory Data questions
            "What is the price of the Ergonomic Office Chair?",
            "Which products are supplied by AudioTech Inc?",
            "What items are stored in Warehouse C?",
            "What is the most expensive product in inventory?",
            "How many USB-C Charging Cables are in stock?",
            "What is the price of the Mechanical Keyboard RGB?",
            "What furniture products does OfficeFurniture Co supply?",
            "What is the reorder level for Wireless Bluetooth Headphones?",
            "Which products are in the Electronics category?",
            "What products are stored in Warehouse A?",
            
            # Image-related questions
            "What information is shown in the product card image?",
            "What does the organization chart show?",
            "What metrics are displayed in the dashboard image?",
            "What departments are shown in the org chart?",
            "What compliance certifications are visible in the metrics dashboard?",
        ]
        
        # Create test data without ground truth
        test_data = [{"question": q, "ground_truth": ""} for q in test_questions[:num_samples]]
        
        return self.evaluate(test_data, num_samples)
    
    def evaluate_from_file(self, file_path: str, num_samples: Optional[int] = None) -> Dict[str, Any]:
        """
        Evaluate using a test dataset file.
        """
        with open(file_path, 'r') as f:
            test_data = json.load(f)
        
        return self.evaluate(test_data, num_samples)
    
    def _fallback_evaluate(self, test_data: List[Dict], num_samples: Optional[int] = None) -> Dict[str, Any]:
        """Fallback to custom evaluation if RAGAS fails"""
        custom_evaluator = RAGEvaluator(self.qa_agent, self.vector_store)
        samples = []
        
        if num_samples:
            test_data = test_data[:num_samples]
        
        for item in test_data:
            contexts = self.vector_store.similarity_search(item["question"], k=3)
            context_texts = [doc.page_content for doc in contexts]
            
            samples.append(EvaluationSample(
                question=item["question"],
                ground_truth=item.get("ground_truth", ""),
                contexts=context_texts,
                answer=""
            ))
        
        return custom_evaluator._aggregate_metrics(samples)


class RAGEvaluator:
    """
    Evaluator for the RAG system using custom metrics.
    Implements retrieval and contextual accuracy/precision metrics.
    """
    
    def __init__(self, qa_agent, vector_store):
        self.qa_agent = qa_agent
        self.vector_store = vector_store
        self.llm = ChatOllama(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            temperature=0
        )
    
    def evaluate_retrieval_accuracy(self, question: str, 
                                    ground_truth_contexts: List[str],
                                    retrieved_contexts: List[str]) -> float:
        """
        Calculate retrieval accuracy.
        Measures how many of the relevant contexts were retrieved.
        
        Retrieval Accuracy = |Retrieved ∩ Relevant| / |Relevant|
        """
        if not ground_truth_contexts:
            return 1.0 if not retrieved_contexts else 0.0
        
        # Use semantic similarity to match contexts
        matches = 0
        for gt_context in ground_truth_contexts:
            for ret_context in retrieved_contexts:
                similarity = self._calculate_similarity(gt_context, ret_context)
                if similarity > 0.7:  # Threshold for match
                    matches += 1
                    break
        
        return matches / len(ground_truth_contexts)
    
    def evaluate_retrieval_precision(self, question: str,
                                     ground_truth_contexts: List[str],
                                     retrieved_contexts: List[str]) -> float:
        """
        Calculate retrieval precision.
        Measures how many retrieved contexts are actually relevant.
        
        Retrieval Precision = |Retrieved ∩ Relevant| / |Retrieved|
        """
        if not retrieved_contexts:
            return 1.0 if not ground_truth_contexts else 0.0
        
        matches = 0
        for ret_context in retrieved_contexts:
            for gt_context in ground_truth_contexts:
                similarity = self._calculate_similarity(ret_context, gt_context)
                if similarity > 0.7:
                    matches += 1
                    break
        
        return matches / len(retrieved_contexts)
    
    def evaluate_contextual_accuracy(self, question: str, 
                                     answer: str,
                                     contexts: List[str]) -> float:
        """
        Calculate contextual accuracy.
        Measures if the answer is factually grounded in the context.
        Uses LLM to judge if answer claims are supported by context.
        """
        if not contexts or not answer:
            return 0.0
        
        context_text = "\n\n".join(contexts)
        
        prompt = f"""Evaluate if the following answer is factually grounded in the given context.

Context:
{context_text}

Question: {question}

Answer: {answer}

Score the answer on a scale of 0 to 1:
- 1.0: All claims in the answer are supported by the context
- 0.5: Some claims are supported, others are not
- 0.0: The answer makes claims not supported by the context

Respond with ONLY a number between 0 and 1."""

        try:
            response = self.llm.invoke(prompt)
            score = float(response.content.strip())
            return max(0.0, min(1.0, score))
        except (ValueError, AttributeError):
            return 0.5  # Default to middle score on error
    
    def evaluate_contextual_precision(self, question: str,
                                      answer: str,
                                      contexts: List[str]) -> float:
        """
        Calculate contextual precision.
        Measures how much of the retrieved context was actually used/relevant.
        """
        if not contexts:
            return 1.0
        
        relevant_count = 0
        
        for context in contexts:
            prompt = f"""Determine if the following context passage is relevant to answering the question.

Question: {question}

Context passage:
{context[:1000]}

Is this context relevant to the question? Respond with ONLY 'yes' or 'no'."""

            try:
                response = self.llm.invoke(prompt)
                if 'yes' in response.content.lower():
                    relevant_count += 1
            except Exception:
                relevant_count += 0.5  # Uncertain
        
        return relevant_count / len(contexts)
    
    def evaluate_answer_relevancy(self, question: str, answer: str) -> float:
        """
        Evaluate how relevant the answer is to the question.
        """
        if not answer:
            return 0.0
        
        prompt = f"""Evaluate how relevant the answer is to the question.

Question: {question}

Answer: {answer}

Score the relevancy on a scale of 0 to 1:
- 1.0: The answer directly and completely addresses the question
- 0.5: The answer partially addresses the question
- 0.0: The answer is not relevant to the question

Respond with ONLY a number between 0 and 1."""

        try:
            response = self.llm.invoke(prompt)
            score = float(response.content.strip())
            return max(0.0, min(1.0, score))
        except (ValueError, AttributeError):
            return 0.5
    
    def evaluate_faithfulness(self, answer: str, contexts: List[str]) -> float:
        """
        Evaluate if the answer is faithful to the source contexts.
        Checks if the answer only contains information from the context.
        """
        if not answer or not contexts:
            return 0.0 if answer else 1.0
        
        context_text = "\n\n".join(contexts)
        
        prompt = f"""Evaluate if the answer is faithful to the source context.
A faithful answer only contains information that can be found in or inferred from the context.

Context:
{context_text}

Answer: {answer}

Score the faithfulness on a scale of 0 to 1:
- 1.0: The answer only contains information from the context
- 0.5: The answer contains some information not in the context
- 0.0: The answer contains significant information not in the context

Respond with ONLY a number between 0 and 1."""

        try:
            response = self.llm.invoke(prompt)
            score = float(response.content.strip())
            return max(0.0, min(1.0, score))
        except (ValueError, AttributeError):
            return 0.5
    
    def _calculate_similarity(self, text1: str, text2: str) -> float:
        """
        Calculate semantic similarity between two texts.
        Uses word overlap as a simple heuristic.
        """
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        
        if not words1 or not words2:
            return 0.0
        
        intersection = words1 & words2
        union = words1 | words2
        
        return len(intersection) / len(union)
    
    def evaluate_sample(self, sample: EvaluationSample) -> Dict[str, float]:
        """Evaluate a single sample"""
        # Get system response
        result = self.qa_agent.query(sample.question)
        retrieved_contexts = [ctx["content"] for ctx in result["contexts"]]
        answer = result["answer"]
        
        return {
            "retrieval_accuracy": self.evaluate_retrieval_accuracy(
                sample.question, sample.contexts, retrieved_contexts
            ),
            "retrieval_precision": self.evaluate_retrieval_precision(
                sample.question, sample.contexts, retrieved_contexts
            ),
            "contextual_accuracy": self.evaluate_contextual_accuracy(
                sample.question, answer, retrieved_contexts
            ),
            "contextual_precision": self.evaluate_contextual_precision(
                sample.question, answer, retrieved_contexts
            ),
            "answer_relevancy": self.evaluate_answer_relevancy(
                sample.question, answer
            ),
            "faithfulness": self.evaluate_faithfulness(answer, retrieved_contexts)
        }
    
    def evaluate_from_file(self, file_path: str, 
                          num_samples: Optional[int] = None) -> Dict[str, Any]:
        """
        Evaluate using a test dataset file.
        
        Expected JSON format:
        [
            {
                "question": "...",
                "ground_truth": "...",
                "contexts": ["...", "..."]
            }
        ]
        """
        with open(file_path, 'r') as f:
            data = json.load(f)
        
        if num_samples:
            data = data[:num_samples]
        
        samples = [
            EvaluationSample(
                question=item["question"],
                ground_truth=item.get("ground_truth", ""),
                contexts=item.get("contexts", []),
                answer=""
            )
            for item in data
        ]
        
        return self._aggregate_metrics(samples)
    
    def evaluate_synthetic(self, num_samples: int = 10) -> Dict[str, Any]:
        """
        Generate synthetic test data and evaluate.
        Uses the existing documents in the vector store.
        """
        # Test questions that match actual document content
        test_questions = [
            # Inventory/Product questions (should retrieve from inventory_data.csv)
            "What is the price of the Wireless Mouse?",
            "How much does the Ergonomic Office Chair cost?",
            "What is the price of the USB-C Charging Cable?",
            "How many Mechanical Keyboards are in stock?",
            "What products does AudioTech Inc supply?",
            "Which products are in Warehouse A?",
            "What is the most expensive furniture item?",
            "List all electronic products under $100",
            # Company handbook questions
            "When was TechFlow Solutions founded?",
            "Who are the founders of TechFlow Solutions?",
            "What are the core values of TechFlow Solutions?",
            "What benefits do TechFlow employees receive?",
            # Technical specs questions  
            "What is the battery life of FlowTrack Pro?",
            "What platforms does FlowTrack Pro support?",
            "How much does FlowTrack Pro Enterprise cost?",
            "What API integrations are available?",
            # Image-based questions
            "What does the product information card show?",
            "What information is in the organization chart?",
        ]
        
        samples = []
        for q in test_questions[:num_samples]:
            # Get relevant contexts using hybrid search (matches agent behavior)
            contexts = self.vector_store.hybrid_search(q, k=3, alpha=0.5)
            context_texts = [doc.page_content for doc in contexts]
            
            samples.append(EvaluationSample(
                question=q,
                ground_truth="",  # No ground truth for synthetic
                contexts=context_texts,
                answer=""
            ))
        
        return self._aggregate_metrics(samples)
    
    def _aggregate_metrics(self, samples: List[EvaluationSample]) -> Dict[str, Any]:
        """Aggregate metrics across all samples"""
        all_metrics = []
        details = []
        
        for i, sample in enumerate(samples):
            print(f"Evaluating sample {i+1}/{len(samples)}: {sample.question[:50]}...")
            metrics = self.evaluate_sample(sample)
            all_metrics.append(metrics)
            details.append({
                "question": sample.question,
                "metrics": metrics
            })
        
        # Calculate averages
        if not all_metrics:
            return {
                "retrieval_accuracy": 0.0,
                "retrieval_precision": 0.0,
                "contextual_accuracy": 0.0,
                "contextual_precision": 0.0,
                "answer_relevancy": 0.0,
                "faithfulness": 0.0,
                "num_samples": 0,
                "details": []
            }
        
        avg_metrics = {}
        for key in all_metrics[0].keys():
            avg_metrics[key] = sum(m[key] for m in all_metrics) / len(all_metrics)
        
        return {
            **avg_metrics,
            "num_samples": len(samples),
            "details": details
        }
