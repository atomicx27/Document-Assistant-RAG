from typing import List, Dict, Any, Tuple, Optional, Iterator
from litellm import completion

from src import config
from src.retriever import DocumentRetriever
from src.generator import AnswerGenerator
from src.guardrails import (
    check_input_guardrails,
    check_output_guardrails,
    sanitize_retrieved_chunks,
)
from src.prompt_loader import load_prompt
from src.utils import logger, retry_with_backoff

class RAGChain:
    def __init__(self):
        self.retriever = DocumentRetriever()
        self.generator = AnswerGenerator()
        
    @retry_with_backoff(max_retries=2)
    def reformulate_query(self, query: str, history: List[Tuple[str, str]] = None, model: str = None) -> str:
        """
        Uses LLM to reformulate a user's question into a search query optimized for vector retrieval.
        For example: "how do I get my money back?" -> "refund policy return process"
        """
        active_model = model or config.LLM_MODEL
        if not config.ENABLE_QUERY_REFORMULATION or config.IS_MOCK_GENERATOR or active_model == "mock" or not history:
            return query
            
        default_system_prompt = (
            "You are a search query optimizer.\n"
            "Analyze the user's question (and context history if available) and output ONLY "
            "the keywords and search phrases that should be embedded and queried in a vector "
            "database. Do NOT add any conversational filler, explanations, or quotes. "
            "Output ONLY the optimized query keywords."
        )
        system_prompt = load_prompt("query_reformulation.txt", default_system_prompt)
        
        messages = [{"role": "system", "content": system_prompt}]
        if history:
            for user_msg, assistant_msg in history[-2:]:
                messages.append({"role": "user", "content": user_msg})
                messages.append({"role": "assistant", "content": assistant_msg})
                
        messages.append({"role": "user", "content": f"Optimize search keywords for this question: '{query}'"})
        
        try:
            logger.info(f"Optimizing query keywords using model {active_model}...")
            api_key = config.GROQ_API_KEY if "groq/" in active_model else config.GEMINI_API_KEY
            response = completion(
                model=active_model,
                messages=messages,
                api_key=api_key,
                temperature=0.0
            )
            optimized = response.choices[0].message.content.strip().strip('"\'')
            logger.info(f"Original: '{query}' | Reformulated: '{optimized}'")
            return optimized
        except Exception as e:
            if "rate_limit" in str(e).lower() or "429" in str(e):
                logger.warning(f"Query reformulation hit rate limit: {e}. Retrying...")
                raise e
            logger.warning(f"Query reformulation failed ({e}). Falling back to original query.")
            return query

    def _prepare_context(
        self,
        query: str,
        history: List[Tuple[str, str]] = None,
        top_k: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
        model: str = None,
        use_hybrid: Optional[bool] = None,
        source_filter: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Runs input guardrails, query reformulation, retrieval, and IPI sanitization."""
        is_safe_input, input_refusal_msg = check_input_guardrails(query)
        if not is_safe_input:
            return {
                "early_return": {
                    "answer": input_refusal_msg,
                    "sources": [],
                    "is_refusal": True,
                    "reformulated_query": query,
                    "ipi_flags": [],
                }
            }

        search_query = self.reformulate_query(query, history, model=model)

        lower_query = query.lower().strip("?. ")
        identity_keywords = [
            "who are you", "what are you", "your name", "what can you do",
            "how can you help", "what is your job", "what is your role", "your persona"
        ]
        is_identity_query = any(kw in lower_query for kw in identity_keywords)

        if is_identity_query:
            retrieved_chunks = []
        else:
            retrieved_chunks = self.retriever.retrieve(
                query=search_query,
                top_k=top_k,
                similarity_threshold=similarity_threshold,
                use_hybrid=use_hybrid,
                source_filter=source_filter,
            )

        ipi_flags: List[Dict[str, Any]] = []
        if retrieved_chunks and config.ENABLE_IPI_SCANNER:
            retrieved_chunks, ipi_flags = sanitize_retrieved_chunks(retrieved_chunks)

        if not retrieved_chunks and not is_identity_query:
            return {
                "early_return": {
                    "answer": "I could not find this information in the available documents.",
                    "sources": [],
                    "is_refusal": True,
                    "reformulated_query": search_query,
                    "ipi_flags": ipi_flags,
                }
            }

        return {
            "early_return": None,
            "search_query": search_query,
            "retrieved_chunks": retrieved_chunks,
            "ipi_flags": ipi_flags,
        }

    def _format_sources(self, retrieved_chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return [
            {
                "source": c["metadata"].get("source", "unknown"),
                "page": c["metadata"].get("page", 1),
                "section": c["metadata"].get("section"),
                "snippet": c["page_content"],
                "score": c["similarity"],
                "vector_score": c.get("vector_score", c["similarity"]),
                "bm25_score": c.get("bm25_score", 0.0),
                "rrf_score": c.get("rrf_score", c["similarity"]),
                "sanitized": c["metadata"].get("sanitized", False),
            }
            for c in retrieved_chunks
        ]
            
    def run(
        self, 
        query: str, 
        history: List[Tuple[str, str]] = None,
        top_k: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
        model: str = None,
        use_hybrid: Optional[bool] = None,
        source_filter: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Executes full RAG workflow:
        1. Checks input guardrails
        2. Reformulates query (if enabled)
        3. Retrieves chunks (hybrid or vector) and runs IPI chunk sanitization
        4. Invokes generator and checks output guardrails
        """
        prep = self._prepare_context(
            query=query,
            history=history,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
            model=model,
            use_hybrid=use_hybrid,
            source_filter=source_filter,
        )
        if prep["early_return"] is not None:
            return prep["early_return"]

        search_query = prep["search_query"]
        retrieved_chunks = prep["retrieved_chunks"]
        ipi_flags = prep["ipi_flags"]

        try:
            answer = self.generator.generate_answer(
                query=query,
                retrieved_chunks=retrieved_chunks,
                history=history,
                model=model
            )
            
            is_safe_output, output_fallback_msg = check_output_guardrails(answer)
            if not is_safe_output:
                answer = output_fallback_msg
                
            refusal_text = "I could not find this information in the available documents."
            is_refusal = refusal_text.lower() in answer.lower() or answer == refusal_text
            
            return {
                "answer": answer,
                "sources": self._format_sources(retrieved_chunks),
                "is_refusal": is_refusal,
                "reformulated_query": search_query,
                "ipi_flags": ipi_flags,
            }
        except Exception as e:
            logger.error(f"Error during generator invocation: {e}")
            return {
                "answer": f"Sorry, I encountered an error generating an answer: {e}",
                "sources": [],
                "is_refusal": True,
                "reformulated_query": search_query,
                "ipi_flags": ipi_flags,
            }

    def run_stream(
        self,
        query: str,
        history: List[Tuple[str, str]] = None,
        top_k: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
        model: str = None,
        use_hybrid: Optional[bool] = None,
        source_filter: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Prepares context synchronously and returns metadata plus a `token_stream` iterator
        for streaming responses in the UI.
        """
        prep = self._prepare_context(
            query=query,
            history=history,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
            model=model,
            use_hybrid=use_hybrid,
            source_filter=source_filter,
        )
        if prep["early_return"] is not None:
            early = prep["early_return"]
            def _single_msg() -> Iterator[str]:
                yield early["answer"]
            return {
                **early,
                "token_stream": _single_msg(),
            }

        search_query = prep["search_query"]
        retrieved_chunks = prep["retrieved_chunks"]
        ipi_flags = prep["ipi_flags"]

        return {
            "answer": None,
            "sources": self._format_sources(retrieved_chunks),
            "is_refusal": False,
            "reformulated_query": search_query,
            "ipi_flags": ipi_flags,
            "token_stream": self.generator.generate_answer_stream(
                query=query,
                retrieved_chunks=retrieved_chunks,
                history=history,
                model=model,
            ),
        }


