# Testing Framework

We implement a local evaluation suite (`evaluate.py`) that tests the system against 12 standard QA cases across four categories:
* `factual_single_doc`
* `multi_doc_synthesis`
* `unanswerable`
* `ambiguous`

---

## LLM-as-a-Judge Metrics
The evaluation runner calls LLM judges to compute three key metrics:
1. **Answer Correctness**: Verifies if the answer covers all key points of the expected answer.
2. **Refusal Correctness**: Verifies if the model correctly refuses questions that cannot be answered from the documents.
3. **Groundedness Score**: Confirms if the answer is fully grounded in the retrieved text, without hallucinations.

Run the test suite using:
```bash
python evaluate.py
```
Detailed results are stored in `evaluation_results.json`.
