"""
OSS model client — Qwen2.5-0.5B-Instruct via HuggingFace InferenceClient.
Falls back to transformers pipeline if HF_TOKEN not set (local mode).
"""
import os
import sys
from typing import List, Dict

HF_TOKEN = os.getenv("HF_TOKEN")
MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"


def _get_client():
    try:
        from huggingface_hub import InferenceClient
        return InferenceClient(model=MODEL_ID, token=HF_TOKEN)
    except ImportError:
        print("huggingface_hub not installed. Run: pip install huggingface-hub", file=sys.stderr)
        raise


def chat(messages: List[Dict[str, str]], max_new_tokens: int = 512) -> tuple[str, int, int]:
    """
    Send messages to the model.
    Returns (assistant_text, prompt_tokens, completion_tokens).
    Token counts are estimated when not returned by the API.
    """
    client = _get_client()
    response = client.chat_completion(
        messages=messages,
        max_tokens=max_new_tokens,
        temperature=0.7,
    )
    text = response.choices[0].message.content or ""

    # HF InferenceClient returns usage when available
    usage = getattr(response, "usage", None)
    if usage:
        prompt_tokens = getattr(usage, "prompt_tokens", 0)
        completion_tokens = getattr(usage, "completion_tokens", 0)
    else:
        # Rough estimate: ~4 chars per token
        prompt_tokens = sum(len(m["content"]) // 4 for m in messages)
        completion_tokens = len(text) // 4

    return text, prompt_tokens, completion_tokens
