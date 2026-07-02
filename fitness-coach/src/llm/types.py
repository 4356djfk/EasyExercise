from typing import TypedDict, Optional, NotRequired


class ToolCallFunction(TypedDict):
    name: str
    arguments: str  # JSON string


class ToolCall(TypedDict):
    id: str
    type: str  # "function"
    function: ToolCallFunction


class ChatMessage(TypedDict, total=False):
    role: str  # "system" | "user" | "assistant" | "tool"
    content: Optional[str]
    tool_calls: Optional[list[ToolCall]]
    tool_call_id: Optional[str]
    name: Optional[str]


class ChatChoice(TypedDict):
    index: int
    message: ChatMessage
    finish_reason: Optional[str]


class Usage(TypedDict):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatResponse(TypedDict):
    id: str
    choices: list[ChatChoice]
    usage: Optional[Usage]


class AgentResult(TypedDict):
    plan: dict
    message: str
    turns: int
    mode: str  # "agent"
