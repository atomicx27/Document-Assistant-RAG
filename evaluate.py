import os
import json
import time
import argparse
from typing import Dict, Any, List
from litellm import completion

from src import config
from src.utils import logger, retry_with_backoff

@retry_with_backoff(max_retries=5)
def judge_correctness(question: str, expected: str, actual: str) -> Dict[str, Any]:
    """Uses LLM-as-judge to evaluate correctness and assign a confidence rating."""
    if config.IS_MOCK_GENERATOR:
        # In mock mode, if we retrieved sources and the actual answer is simulated,
        # we consider it CORRECT for validation purposes.
        is_refusal = "could not find this information" in actual.lower()
        expected_refusal = "could not find this information" in expected.lower()
        status = "CORRECT" if is_refusal == expected_refusal else "INCORRECT"
        return {
            "status": status,
            "confidence": "HIGH",
            "reasoning": "Mock evaluation: matched expected refusal state."
        }

    default_system_prompt = (
        "You are an objective AI evaluator.\n"
        "Your task is to compare an actual generated answer to an expected reference answer "
        "and determine if the actual answer is correct.\n\n"
        "Assign one of these correctness statuses:\n"
        "- CORRECT: The actual answer covers the key points of the expected answer and does not contain major errors.\n"
        "- PARTIALLY_CORRECT: The actual answer is partially correct but missing some important details from the expected answer.\n"
        "- INCORRECT: The actual answer is wrong or contradicts the expected answer.\n\n"
        "Also assign a confidence score (HIGH, MEDIUM, or LOW) and explain your reasoning in 1-2 sentences.\n"
        "Your response MUST be valid JSON matching this structure:\n"
        "{\n"
        '  "status": "CORRECT" | "PARTIALLY_CORRECT" | "INCORRECT",\n'
        '  "confidence": "HIGH" | "MEDIUM" | "LOW",\n'
        '  "reasoning": "Brief explanation."\n'
        "}"
    )
    from src.prompt_loader import load_prompt
    system_prompt = load_prompt("judge_correctness.txt", default_system_prompt)
    
    user_prompt = (
        f"Question: {question}\n\n"
        f"Expected Answer (Reference): {expected}\n\n"
        f"Actual Generated Answer: {actual}"
    )
    
    try:
        api_key = config.GROQ_API_KEY if "groq/" in config.LLM_MODEL else config.GEMINI_API_KEY
        response = completion(
            model=config.LLM_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            api_key=api_key,
            temperature=0.0,
            response_format={"type": "json_object"}
        )
        result = json.loads(response.choices[0].message.content.strip())
        return result
    except Exception as e:
        if "rate_limit" in str(e).lower() or "429" in str(e):
            logger.warning(f"Correctness judge hit rate limit: {e}. Retrying...")
            raise e
        logger.error(f"Failed to judge correctness: {e}")
        return {
            "status": "INCORRECT",
            "confidence": "LOW",
            "reasoning": f"Evaluation error: {e}"
        }

@retry_with_backoff(max_retries=5)
def judge_groundedness(actual_answer: str, retrieved_context: str) -> Dict[str, Any]:
    """Uses LLM-as-judge to check for hallucinations/groundedness."""
    if config.IS_MOCK_GENERATOR:
        return {
            "grounded": True,
            "hallucinated_claims": [],
            "reasoning": "Mock evaluation: assumes fully grounded in mock mode."
        }

    default_system_prompt = (
        "You are an objective AI evaluator checking for hallucinations.\n"
        "Determine if the actual answer contains claims or information NOT found "
        "in the provided context blocks. Ignore references to page numbers or source names.\n"
        "Your output must be JSON matching this structure:\n"
        "{\n"
        '  "grounded": true | false,\n'
        '  "hallucinated_claims": ["claim 1", "claim 2"] or [] if none,\n'
        '  "reasoning": "Brief explanation."\n'
        "}"
    )
    from src.prompt_loader import load_prompt
    system_prompt = load_prompt("judge_groundedness.txt", default_system_prompt)
    
    user_prompt = (
        f"Provided Context Chunks:\n{retrieved_context}\n\n"
        f"Generated Answer: {actual_answer}"
    )
    
    try:
        api_key = config.GROQ_API_KEY if "groq/" in config.LLM_MODEL else config.GEMINI_API_KEY
        response = completion(
            model=config.LLM_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            api_key=api_key,
            temperature=0.0,
            response_format={"type": "json_object"}
        )
        result = json.loads(response.choices[0].message.content.strip())
        return result
    except Exception as e:
        if "rate_limit" in str(e).lower() or "429" in str(e):
            logger.warning(f"Groundedness judge hit rate limit: {e}. Retrying...")
            raise e
        logger.error(f"Failed to judge groundedness: {e}")
        return {
            "grounded": False,
            "hallucinated_claims": ["Error during evaluation"],
            "reasoning": f"Evaluation error: {e}"
        }

def run_evaluation(test_set_path: str = "test_set.json", output_path: str = "evaluation_results.json"):
    """Loads the test set, runs the pipeline, evaluates, and writes the metrics report."""
    if not os.path.exists(test_set_path):
        print(f"Error: Test set file '{test_set_path}' not found.")
        return

    # Use a separate database directory for evaluation to avoid file locks with the Streamlit app
    config.CHROMA_PERSIST_DIR = str(config.BASE_DIR / "chroma_db_eval")
    if config.IS_MOCK_EMBEDDINGS:
        import shutil
        if os.path.exists(config.CHROMA_PERSIST_DIR):
            shutil.rmtree(config.CHROMA_PERSIST_DIR, ignore_errors=True)
            logger.info("Cleared evaluation database directory to ensure mock embedding consistency.")

    from src.rag_chain import RAGChain
    rag_chain = RAGChain()
        
    with open(test_set_path, "r", encoding="utf-8") as f:
        test_cases = json.load(f)
        
    print(f"Starting RAG Evaluation on {len(test_cases)} test cases...")
    
    results = []
    retrieval_successes = 0
    correct_answers = 0
    partially_correct_answers = 0
    refusal_successes = 0
    grounded_answers = 0
    total_time = 0.0
    
    # Check if database is empty first
    db_size = rag_chain.retriever.get_collection_size()
    print(f"Active collection count: {db_size} chunks.")
    if db_size == 0:
        print("WARNING: Collection is empty! Auto-running ingestion on sample data first...")
        from src.ingest import ingest_pipeline
        ingest_pipeline()
        rag_chain.retriever.refresh_index()
        
    for idx, case in enumerate(test_cases):
        q = case["question"]
        expected = case["expected_answer"]
        expected_src = case["expected_source"]
        is_answerable = case["is_answerable"]
        category = case["category"]
        
        # Avoid hitting Groq free tier Rate Limits (6000 TPM)
        if idx > 0 and "groq" in config.LLM_MODEL.lower():
            time.sleep(6)
            
        print(f"\n[{idx+1}/{len(test_cases)}] Category: {category} | Question: '{q}'")
        
        start_time = time.time()
        response = rag_chain.run(q)
        elapsed_ms = int((time.time() - start_time) * 1000)
        total_time += (elapsed_ms / 1000.0)
        
        actual_answer = response["answer"]
        sources = response["sources"]
        is_refusal = response["is_refusal"]
        
        # 1. Retrieval Accuracy
        retrieved_sources = [s["source"] for s in sources]
        retrieval_match = False
        
        if not is_answerable and not retrieved_sources:
            # For unanswerable questions, empty retrieval is considered correct
            retrieval_match = True
        elif expected_src:
            # Allow multiple comma-separated expected sources
            expected_srcs = [s.strip() for s in expected_src.split(",")]
            # Match if ANY expected source is retrieved
            retrieval_match = any(es in retrieved_sources for es in expected_srcs)
            
        if retrieval_match:
            retrieval_successes += 1
            
        # 2. Refusal Accuracy
        refusal_correct = False
        if not is_answerable:
            refusal_correct = is_refusal
            if refusal_correct:
                refusal_successes += 1
        else:
            refusal_correct = not is_refusal
            
        # 3. Groundedness / Hallucination Detection
        context_str = "\n\n".join([f"Source: {s['source']} | Page: {s['page']}\n{s['snippet']}" for s in sources])
        if is_refusal or not sources:
            grounded_res = {"grounded": True, "hallucinated_claims": [], "reasoning": "Refusal state is naturally grounded."}
            grounded_answers += 1
        else:
            grounded_res = judge_groundedness(actual_answer, context_str)
            if grounded_res.get("grounded", False):
                grounded_answers += 1
                
        # 4. Correctness Judgment
        if is_refusal and not is_answerable:
            correct_res = {"status": "CORRECT", "confidence": "HIGH", "reasoning": "Correctly refused an unanswerable question."}
            correct_answers += 1
        else:
            correct_res = judge_correctness(q, expected, actual_answer)
            if correct_res.get("status") == "CORRECT":
                correct_answers += 1
            elif correct_res.get("status") == "PARTIALLY_CORRECT":
                partially_correct_answers += 1
                
        # Log case evaluation results
        print(f"-> Time: {elapsed_ms}ms")
        print(f"-> Retrieval Match: {retrieval_match} ({retrieved_sources})")
        print(f"-> Refusal Correct: {refusal_correct} (Refusal: {is_refusal})")
        print(f"-> Correctness: {correct_res['status']} (Confidence: {correct_res['confidence']})")
        print(f"-> Grounded: {grounded_res['grounded']}")
        
        results.append({
            "question": q,
            "category": category,
            "expected_answer": expected,
            "actual_answer": actual_answer,
            "expected_source": expected_src,
            "retrieved_sources": retrieved_sources,
            "response_time_ms": elapsed_ms,
            "retrieval_match": retrieval_match,
            "is_refusal": is_refusal,
            "correctness_status": correct_res["status"],
            "correctness_confidence": correct_res["confidence"],
            "correctness_reasoning": correct_res["reasoning"],
            "grounded": grounded_res["grounded"],
            "grounded_reasoning": grounded_res["reasoning"]
        })
        
    # Calculate Summary Metrics
    total_cases = len(test_cases)
    answerable_cases = sum(1 for c in test_cases if c["is_answerable"])
    unanswerable_cases = total_cases - answerable_cases
    
    retrieval_acc = (retrieval_successes / total_cases) * 100
    # Correctness score weights: CORRECT = 1.0, PARTIALLY_CORRECT = 0.5
    correctness_acc = ((correct_answers + (0.5 * partially_correct_answers)) / total_cases) * 100
    refusal_acc = (refusal_successes / unanswerable_cases) * 100 if unanswerable_cases > 0 else 100.0
    groundedness_acc = (grounded_answers / total_cases) * 100
    avg_response_time = (total_time / total_cases) * 1000
    
    summary = {
        "total_test_cases": total_cases,
        "answerable_cases": answerable_cases,
        "unanswerable_cases": unanswerable_cases,
        "retrieval_accuracy_percent": round(retrieval_acc, 2),
        "answer_correctness_percent": round(correctness_acc, 2),
        "refusal_correctness_percent": round(refusal_acc, 2),
        "groundedness_percent": round(groundedness_acc, 2),
        "avg_response_time_ms": round(avg_response_time, 2)
    }
    
    final_output = {
        "summary": summary,
        "results": results
    }
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(final_output, f, indent=2, ensure_ascii=False)
        
    print("\n" + "="*50)
    print("                 EVALUATION SUMMARY")
    print("="*50)
    print(f"Total Test Cases:        {total_cases}")
    print(f"Retrieval Accuracy:     {retrieval_acc:.2f}%")
    print(f"Answer Correctness:     {correctness_acc:.2f}% (CORRECT: {correct_answers}, PARTIAL: {partially_correct_answers})")
    print(f"Refusal Correctness:    {refusal_acc:.2f}% (Unanswerable: {unanswerable_cases})")
    print(f"Groundedness Score:     {groundedness_acc:.2f}% (Fully Grounded)")
    print(f"Avg Response Time:      {avg_response_time:.2f} ms")
    print("="*50)
    print(f"Detailed results saved to: {output_path}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run RAG evaluation suite.")
    parser.add_argument("--test-set", type=str, default="test_set.json", help="Path to test set JSON file")
    parser.add_argument("--output", type=str, default="evaluation_results.json", help="Path to output results JSON")
    args = parser.parse_args()
    run_evaluation(test_set_path=args.test_set, output_path=args.output)

