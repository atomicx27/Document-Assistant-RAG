# Conversation Memory Management

To maintain conversational state (e.g. understanding follow-up queries like "Does it apply to Sundays?"), the RAG assistant manages chat history.

## Capping sliding window token size
Simply appending all previous questions and answers eventually exhausts the LLM's context window and inflates API costs.
We implement a **sliding window memory manager** (`src/generator.py`):

```python
def format_history(self, history: List[Tuple[str, str]]) -> List[Dict[str, str]]:
    formatted_msgs = []
    token_count = 0
    
    # Iterate backwards to keep the most recent messages
    for user_msg, assistant_msg in reversed(history):
        msgs_to_add = [
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": assistant_msg}
        ]
        batch_tokens = self._estimate_tokens(user_msg) + self._estimate_tokens(assistant_msg)
        
        if token_count + batch_tokens > config.MAX_HISTORY_TOKENS: # 4000 tokens
            break
            
        formatted_msgs = msgs_to_add + formatted_msgs
        token_count += batch_tokens
        
    return formatted_msgs
```

## Refusal Filtering
If the assistant responds with *"I could not find this information..."*, that conversation turn is **excluded** from the history tuple. This prevents empty refusal blocks from polluting the LLM's memory.
