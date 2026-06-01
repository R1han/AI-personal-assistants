"""
Frontier model client — GPT-4.1 via OpenAI API.
Includes tool use: calculator and DuckDuckGo web search.
"""
import json
import os
from typing import List, Dict, Any

from openai import OpenAI

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
MODEL_ID = "gpt-4.1"

_client = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        if not OPENAI_API_KEY:
            raise EnvironmentError(
                "OPENAI_API_KEY environment variable is not set."
            )
        _client = OpenAI(api_key=OPENAI_API_KEY)
    return _client


# ---------------------------------------------------------------------------
# Tool definitions (OpenAI function-calling format)
# ---------------------------------------------------------------------------
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate a safe mathematical expression and return the result.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "A Python-evaluable math expression, e.g. '2 ** 10 + 3 * 4'",
                    }
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web using DuckDuckGo and return the top result snippets.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query string",
                    }
                },
                "required": ["query"],
            },
        },
    },
]


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------
def _run_calculator(expression: str) -> str:
    allowed = set("0123456789+-*/().% ")
    if not all(c in allowed for c in expression):
        return "Error: expression contains disallowed characters."
    try:
        result = eval(expression, {"__builtins__": {}})  # noqa: S307
        return str(result)
    except Exception as e:
        return f"Error: {e}"


def _run_web_search(query: str) -> str:
    try:
        from duckduckgo_search import DDGS
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=3))
        if not results:
            return "No results found."
        return "\n\n".join(
            f"**{r['title']}**\n{r['body']}\n{r['href']}" for r in results
        )
    except ImportError:
        return "Web search unavailable: install duckduckgo-search."
    except Exception as e:
        return f"Search error: {e}"


def _dispatch_tool(name: str, args: dict) -> str:
    if name == "calculator":
        return _run_calculator(args["expression"])
    if name == "web_search":
        return _run_web_search(args["query"])
    return f"Unknown tool: {name}"


# ---------------------------------------------------------------------------
# Main chat function (handles tool-call loop)
# ---------------------------------------------------------------------------
def chat(
    messages: List[Dict[str, str]],
    max_tokens: int = 1024,
    use_tools: bool = True,
) -> tuple[str, int, int]:
    """
    Returns (assistant_text, prompt_tokens, completion_tokens).
    Automatically resolves tool calls in a loop.
    """
    client = _get_client()
    working_messages = list(messages)
    total_prompt_tokens = 0
    total_completion_tokens = 0

    while True:
        kwargs: Dict[str, Any] = dict(
            model=MODEL_ID,
            messages=working_messages,
            max_tokens=max_tokens,
            temperature=0.7,
        )
        if use_tools:
            kwargs["tools"] = TOOLS
            kwargs["tool_choice"] = "auto"

        response = client.chat.completions.create(**kwargs)
        usage = response.usage
        total_prompt_tokens += usage.prompt_tokens
        total_completion_tokens += usage.completion_tokens

        msg = response.choices[0].message

        # No tool calls — we're done
        if not msg.tool_calls:
            return msg.content or "", total_prompt_tokens, total_completion_tokens

        # Append assistant message with tool calls
        working_messages.append(msg)

        # Execute each tool call
        for tc in msg.tool_calls:
            args = json.loads(tc.function.arguments)
            result = _dispatch_tool(tc.function.name, args)
            working_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result,
                }
            )
