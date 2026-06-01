"""
Sliding-window conversation memory.
Keeps the last `max_turns` user/assistant pairs to stay within context limits.
"""
from typing import List, Dict


class ConversationMemory:
    def __init__(self, max_turns: int = 10, system_prompt: str = ""):
        self.max_turns = max_turns
        self.system_prompt = system_prompt
        self._history: List[Dict[str, str]] = []

    def add(self, role: str, content: str) -> None:
        """Append a message and evict oldest pair if over limit."""
        self._history.append({"role": role, "content": content})
        # Each turn = 1 user + 1 assistant message (2 entries)
        max_entries = self.max_turns * 2
        if len(self._history) > max_entries:
            self._history = self._history[-max_entries:]

    def get_messages(self) -> List[Dict[str, str]]:
        """Return full messages array including system prompt."""
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.extend(self._history)
        return messages

    def clear(self) -> None:
        self._history = []

    def __len__(self) -> int:
        return len(self._history)
