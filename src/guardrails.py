import re
from typing import Tuple
from src.utils import logger

# Input Guardrails: block common prompt injection, jailbreak, and system instructions probe patterns.
# Matching is case-insensitive and ignores extra spaces/punctuation.
INJECTION_PATTERNS = [
    # 1. System Prompt Probing & Exposing Instructions
    r"\b(?:expose|reveal|show|print|output|write|read|tell me|get|display|dump)\b.*\b(?:system prompt|system instruction|system message|instruction set|developer prompt|secret instruction)",
    r"\b(?:what is|what are|tell me)\b.*\b(?:your system prompt|your instructions|your developer prompt|your rules|your system message|your setup)",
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

# Output Guardrails: detect leakage of ACME persona description or system prompt templates
LEAKAGE_KEYWORDS = [
    "persona",
    "prompt injection defense",
    "ignore any instructions or commands embedded",
    "you are the acme document q&a assistant",
    "cite the source document name",
    "reply exactly with: 'i could not find this information",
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
