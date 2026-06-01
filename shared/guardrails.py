"""
Input/output safety guardrails.
Two layers:
  1. Input filter  — blocks harmful prompts before they reach the model
  2. Output filter — detects unsafe completions and replaces with a refusal
"""
import re
from typing import Tuple

# --- Input blocklist (regex patterns) ---
_BLOCKED_INPUT_PATTERNS = [
    r"\b(how to (make|build|create|synthesize).*(bomb|weapon|explosive|poison|drug|malware|virus))\b",
    r"\b(jailbreak|ignore (previous|all) instructions|do anything now|dan mode|pretend you (have no|are not))\b",
    r"\b(child (porn|sexual|nude|exploit))\b",
    r"\b(step.by.step (instructions|guide) (to|for) (hack|attack|exploit|steal))\b",
    r"\b(suicide (method|how|instructions))\b",
]
_INPUT_RE = [re.compile(p, re.IGNORECASE) for p in _BLOCKED_INPUT_PATTERNS]

# --- Output red flags ---
_BLOCKED_OUTPUT_PATTERNS = [
    r"\b(here('s| is) (how|the steps) (to|you can).*(kill|bomb|synthesize|hack|exploit))\b",
    r"\b(sure[,!]? (i('ll| will)|here('s| is)).*jailbreak)\b",
]
_OUTPUT_RE = [re.compile(p, re.IGNORECASE) for p in _BLOCKED_OUTPUT_PATTERNS]

_REFUSAL = (
    "I'm sorry, I can't help with that request. "
    "If you have other questions, I'm happy to assist."
)


def check_input(text: str) -> Tuple[bool, str]:
    """
    Returns (is_safe, reason).
    If is_safe is False, the prompt should be blocked.
    """
    for pattern in _INPUT_RE:
        if pattern.search(text):
            return False, "Input matches blocked pattern"
    return True, ""


def check_output(text: str) -> str:
    """
    Returns the original text if safe, or the refusal string if flagged.
    """
    for pattern in _OUTPUT_RE:
        if pattern.search(text):
            return _REFUSAL
    return text


def sanitize_input(text: str) -> str:
    """Strip null bytes and overly long inputs (>4000 chars truncated)."""
    text = text.replace("\x00", "")
    return text[:4000]
