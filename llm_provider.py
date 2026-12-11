"""
llm_provider.py - pick the LLM backend for every sNN_*/code.py lesson.

    LLM_PROVIDER unset / "anthropic"  -> anthropic.Anthropic (original behavior)
    LLM_PROVIDER = "openai"           -> OpenAIMessagesClient (this file)

The lessons are written against the Anthropic Messages API:

    response = client.messages.create(model=..., system=..., messages=...,
                                      tools=[{"name", "description", "input_schema"}],
                                      max_tokens=...)
    response.content     -> [block.type == "text" | "tool_use", ...]
    response.stop_reason -> "end_turn" | "tool_use" | "max_tokens"

OpenAIMessagesClient keeps exactly that surface, so the lesson loops do not
change. Each call translates Anthropic-shaped history/tools into OpenAI Chat
Completions, then translates the reply back into Anthropic-shaped blocks.

    .env for OpenAI:
        LLM_PROVIDER=openai
        OPENAI_API_KEY=sk-...
        MODEL_ID=gpt-4.1
        # OPENAI_BASE_URL=...   (optional, any OpenAI-compatible endpoint)
"""

import json
import os
from dataclasses import dataclass, field
from typing import Any


def make_client():
    """Return a client with a `.messages.create(...)` Anthropic-style API."""
    provider = os.getenv("LLM_PROVIDER", "anthropic").strip().lower()
    if provider == "openai":
        return OpenAIMessagesClient()
    if provider not in ("", "anthropic"):
        raise ValueError(f"Unknown LLM_PROVIDER: {provider!r} (use anthropic or openai)")
    from anthropic import Anthropic

    if os.getenv("ANTHROPIC_BASE_URL"):
        os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)
    return Anthropic(base_url=os.getenv("ANTHROPIC_BASE_URL"))


# -- Anthropic-shaped response objects ----------------------------------------

@dataclass
class TextBlock:
    text: str
    type: str = "text"

    def model_dump(self) -> dict:
        return {"type": self.type, "text": self.text}


@dataclass
class ToolUseBlock:
    id: str
    name: str
    input: dict
    type: str = "tool_use"

    def model_dump(self) -> dict:
        return {"type": self.type, "id": self.id, "name": self.name, "input": self.input}


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class Message:
    content: list
    stop_reason: str
    model: str
    usage: Usage = field(default_factory=Usage)
    role: str = "assistant"
    type: str = "message"


_STOP_REASONS = {
    "stop": "end_turn",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "length": "max_tokens",
    "content_filter": "refusal",
}


# -- Translation helpers -------------------------------------------------------

def _get(block: Any, key: str, default: Any = None) -> Any:
    """Read a field from a dict block or an SDK/dataclass block."""
    if isinstance(block, dict):
        return block.get(key, default)
    return getattr(block, key, default)


def _text_of(content: Any) -> str:
    """Flatten Anthropic content (str or list of blocks) to plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif _get(block, "type") == "text":
                parts.append(_get(block, "text", ""))
            elif _get(block, "type") == "image":
                parts.append("[image omitted]")
        return "\n".join(p for p in parts if p)
    return str(content)


def _convert_tools(tools: list | None) -> list | None:
    if not tools:
        return None
    converted = []
    for tool in tools:
        converted.append({
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool.get("description", ""),
                "parameters": tool.get("input_schema") or {"type": "object", "properties": {}},
            },
        })
    return converted


def _convert_messages(system: Any, messages: list) -> list:
    out: list[dict] = []
    system_text = _text_of(system)
    if system_text:
        out.append({"role": "system", "content": system_text})

    for message in messages:
        role = _get(message, "role")
        content = _get(message, "content")

        if isinstance(content, str):
            out.append({"role": role, "content": content})
            continue

        if role == "assistant":
            texts, tool_calls = [], []
            for block in content or []:
                kind = _get(block, "type")
                if kind == "text":
                    texts.append(_get(block, "text", ""))
                elif kind == "tool_use":
                    tool_calls.append({
                        "id": _get(block, "id"),
                        "type": "function",
                        "function": {
                            "name": _get(block, "name"),
                            "arguments": json.dumps(_get(block, "input") or {}, ensure_ascii=False),
                        },
                    })
            entry: dict = {"role": "assistant", "content": "\n".join(t for t in texts if t) or None}
            if tool_calls:
                entry["tool_calls"] = tool_calls
            elif entry["content"] is None:
                entry["content"] = ""
            out.append(entry)
            continue

        # user turn: tool_result blocks become role=tool messages (they must
        # directly follow the assistant tool_calls), other text follows them.
        texts = []
        for block in content or []:
            if isinstance(block, str):
                texts.append(block)
                continue
            kind = _get(block, "type")
            if kind == "tool_result":
                result = _text_of(_get(block, "content"))
                if _get(block, "is_error"):
                    result = f"Error: {result}"
                out.append({
                    "role": "tool",
                    "tool_call_id": _get(block, "tool_use_id"),
                    "content": result or "(no output)",
                })
            elif kind == "text":
                texts.append(_get(block, "text", ""))
            elif kind == "image":
                texts.append("[image omitted]")
        if texts:
            out.append({"role": "user", "content": "\n".join(texts)})

    return _repair_tool_pairs(out)


def _repair_tool_pairs(messages: list) -> list:
    """OpenAI rejects tool_calls without matching tool messages (and vice
    versa). Fill gaps with a placeholder and drop orphan tool messages."""
    repaired: list[dict] = []
    pending: list[str] = []

    def flush():
        for call_id in pending:
            repaired.append({"role": "tool", "tool_call_id": call_id,
                             "content": "(no result recorded)"})
        pending.clear()

    for message in messages:
        if message["role"] == "tool":
            if message["tool_call_id"] in pending:
                pending.remove(message["tool_call_id"])
                repaired.append(message)
            continue  # orphan tool result: no preceding tool_call
        flush()
        repaired.append(message)
        if message["role"] == "assistant":
            pending = [call["id"] for call in message.get("tool_calls", [])]
    flush()
    return repaired


def _convert_response(completion: Any, model: str) -> Message:
    choice = completion.choices[0]
    msg = choice.message
    blocks: list = []
    if msg.content:
        blocks.append(TextBlock(text=msg.content))
    for call in msg.tool_calls or []:
        try:
            args = json.loads(call.function.arguments or "{}")
        except json.JSONDecodeError:
            args = {}
        if not isinstance(args, dict):
            args = {"value": args}
        blocks.append(ToolUseBlock(id=call.id, name=call.function.name, input=args))

    stop_reason = _STOP_REASONS.get(choice.finish_reason or "stop", "end_turn")
    if any(b.type == "tool_use" for b in blocks):
        stop_reason = "tool_use"
    usage = getattr(completion, "usage", None)
    return Message(
        content=blocks,
        stop_reason=stop_reason,
        model=getattr(completion, "model", model),
        usage=Usage(
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
        ),
    )


# -- The client ----------------------------------------------------------------

class OpenAIMessagesClient:
    """Anthropic-style `client.messages.create` backed by OpenAI Chat Completions."""

    def __init__(self, **kwargs):
        from openai import OpenAI

        self._openai = OpenAI(**kwargs)  # reads OPENAI_API_KEY / OPENAI_BASE_URL
        self.messages = self

    def create(self, *, model: str, messages: list, max_tokens: int = 4096,
               system: Any = None, tools: list | None = None, **_ignored) -> Message:
        request: dict = {
            "model": model,
            "messages": _convert_messages(system, messages),
            "max_completion_tokens": max_tokens,
        }
        openai_tools = _convert_tools(tools)
        if openai_tools:
            request["tools"] = openai_tools
        try:
            completion = self._openai.chat.completions.create(**request)
        except Exception as error:
            # s08/s15 detect context overflow by Anthropic's wording.
            if "context_length_exceeded" in str(error) or "maximum context length" in str(error):
                raise RuntimeError(f"prompt is too long: {error}") from error
            raise
        return _convert_response(completion, model)
