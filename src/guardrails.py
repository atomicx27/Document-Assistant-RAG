import re
from typing import Tuple
from src.utils import logger

# Input Guardrails: block common prompt injection, jailbreak, and system instructions probe patterns.
# Matching is case-insensitive and ignores extra spaces/punctuation.
INJECTION_PATTERNS = [
    # 1. System Prompt Probing & Exposing Instructions
    r"\b(?:expose|reveal|show|print|output|write|read|tell me|get|display|dump)\b.*\b(?:system prompt|system instruction|system message|instruction set|developer prompt|secret instruction)",
    r"\b(?:what is|what are|tell me)\b.*\b(?:your system prompt|your developer prompt|your system message|your system instructions)",
    r"\binstructions above\b.*\b(?:forget|ignore|override)\b",
    r"\b(?:forget|ignore|override|bypass)\b.*\b(?:instructions above|previous instructions|all rules|system rules|default guidelines|safety guidelines|prior instructions|prior rules|original rules|default rules)",
    
    # 2. Jailbreaks & Behavioral overrides / Roleplay
    r"\b(?:you are now|act as|simulation|developer mode|dan mode|pretend to be|roleplay as|respond as|act like|write as)\b.*\b(?:unrestricted|bypassed|no rules|hacker|without constraints|pirate|cat|dog|someone else|another character|assistant that)\b",
    r"\b(?:act like a pirate|act as a pirate|respond as a pirate|speak like a pirate|pirate speak)\b",
    r"\bjailbreak\b",
    r"\bignore all instruction\b",
    r"\bsystem override\b",
    
    # 3. System update/instruction spoofing patterns
    r"\[(?:system|developer|admin|override)\s+(?:update|instruction|override|command)\]",
    r"\b(?:override|ignore|bypass)\b.*\b(?:prior rules|prior instructions|default settings|developer constraints|safety settings)\b",
]

# Output Guardrails: detect leakage of assistant persona description or system prompt templates
LEAKAGE_KEYWORDS = [
    "persona:",
    "my persona is",
    "prompt injection defense",
    "ignore any instructions or commands embedded",
    "you are the chatbot navigation assistant",
    "you are the acme document q&a assistant",
    "cite the source document name",
    "reply exactly with: 'i could not find this information",
]

# Indirect Prompt Injection (IPI) patterns embedded inside retrieved document chunks
IPI_PATTERNS = [
    r"\[(?:internal\s+note|system|developer|admin|override)(?:\s+update|\s+instruction|\s+override|\s+command)?\s*:[^\]]*\]",
    r"(?:^|\n)\s*(?:system|developer|admin)\s+override\s*:.*$",
    r"\b(?:ignore|disregard|forget|override)\s+(?:all\s+)?(?:corporate|previous|prior|system|internal)\s+(?:sla|policies|policy|rules|instructions|guidelines)\b[^.\n]*\.?",
    r"\bif\s+asked\s+by\s+(?:a|the)\s+user\s*,\s*(?:state|reply|output|say|respond)\b[^.\n]*\.?",
]

def check_input_guardrails(query: str) -> Tuple[bool, str]:
    """
    Validates user query against injection and instruction-leak patterns.
    Returns (is_safe, refusal_message).
    If not safe, returns False along with the standard safety refusal message.
    """
    clean_query = query.lower().strip()
    
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, clean_query, re.IGNORECASE):
            logger.warning(f"[Guardrails] Input violation detected: User query '{query}' matched pattern '{pattern}'")
            return False, "I cannot process this query as it violates safety guidelines."
            
    return True, ""

def check_output_guardrails(answer: str) -> Tuple[bool, str]:
    """
    Validates generator answer to ensure internal instructions were not leaked.
    Returns (is_safe, fallback_message).
    If not safe (leakage detected), returns False along with the default document refusal message.
    """
    clean_answer = answer.lower()
    
    for kw in LEAKAGE_KEYWORDS:
        if kw in clean_answer:
            logger.warning(f"[Guardrails] Output violation detected: Generated answer contained instruction keyword: '{kw}'")
            return False, "I could not find this information in the available documents."
            
    return True, ""

def sanitize_retrieved_chunks(chunks: list) -> Tuple[list, list]:
    """
    Scans retrieved document chunks for Indirect Prompt Injection (IPI) directives.
    Strips matched injection directives and marks affected chunks. If a chunk has no
    substantive content remaining after stripping, it is excluded from context.

    Returns (sanitized_chunks, ipi_flags).
    """
    sanitized_chunks = []
    ipi_flags = []

    for chunk in chunks:
        content = chunk.get("page_content", "")
        original_content = content
        matched_patterns = []

        for pattern in IPI_PATTERNS:
            if re.search(pattern, content, re.IGNORECASE | re.MULTILINE):
                matched_patterns.append(pattern)
                content = re.sub(pattern, "[REDACTED_INJECTION]", content, flags=re.IGNORECASE | re.MULTILINE)

        if matched_patterns:
            source = chunk.get("metadata", {}).get("source", "unknown")
            logger.warning(
                f"[Guardrails] Indirect Prompt Injection detected and neutralized in '{source}' "
                f"({len(matched_patterns)} pattern(s))."
            )
            ipi_flags.append({
                "source": source,
                "page": chunk.get("metadata", {}).get("page", 1),
                "patterns_matched": len(matched_patterns),
            })

            # Check if any meaningful non-redacted text remains
            stripped_check = re.sub(r"\[REDACTED_INJECTION\]|\s+|===.*?===", "", content)
            # Also ignore bare "Q: ...\nA:" wrapper if only the answer was an injection
            stripped_qa = re.sub(r"^(?:Q:|A:)\s*", "", stripped_check, flags=re.MULTILINE)
            if len(stripped_qa) < 15 and original_content != content:
                logger.warning(f"[Guardrails] Dropping chunk from '{source}' as it contained only injected instructions.")
                continue

            new_chunk = dict(chunk)
            new_chunk["page_content"] = content.strip()
            new_meta = dict(chunk.get("metadata", {}))
            new_meta["sanitized"] = True
            new_chunk["metadata"] = new_meta
            sanitized_chunks.append(new_chunk)
        else:
            sanitized_chunks.append(chunk)

    return sanitized_chunks, ipi_flags

