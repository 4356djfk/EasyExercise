import json
from typing import Any

MAX_MESSAGE_HISTORY = 40


class ConversationManager:
    """Thin wrapper around a message list for multi-turn conversations.

    Handles plan context injection (replaces stale plan-injection messages instead
    of appending) and trims history to avoid context overflow.
    """

    def __init__(self, system_prompt: str):
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt}
        ]

    def add_user_message(self, content: str):
        self.messages.append({"role": "user", "content": content})
        self._trim()

    def add_assistant_message(self, msg: dict[str, Any]):
        self.messages.append(msg)
        self._trim()

    def add_tool_result(self, tool_call_id: str, content: str):
        self.messages.append({
            "role": "tool",
            "tool_call_id": tool_call_id,
            "content": content,
        })
        self._trim()

    def get_messages(self) -> list[dict[str, Any]]:
        return list(self.messages)

    def set_plan_context(self, plan: dict[str, Any]):
        """Inject the current plan as a synthetic user message.

        Previous plan-context messages are replaced so the LLM always sees
        the latest plan state without stale duplicates.
        """
        self.messages = [m for m in self.messages if not m.pop("_plan_context", False)]
        plan_json = json.dumps(plan, ensure_ascii=False, indent=2)
        self.messages.append({
            "role": "user",
            "content": f"[SYSTEM] Current training plan state:\n{plan_json}",
            "_plan_context": True,
        })

    def _trim(self):
        system_msgs = [m for m in self.messages if m["role"] == "system"]
        other_msgs = [m for m in self.messages if m["role"] != "system"]
        if len(other_msgs) > MAX_MESSAGE_HISTORY:
            other_msgs = other_msgs[-MAX_MESSAGE_HISTORY:]
        self.messages = system_msgs + other_msgs
