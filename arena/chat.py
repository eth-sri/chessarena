"""Give DeepSeek and Kimi their own past reasoning back in Claude Code.

Claude Code speaks Anthropic Messages. The gateway's Messages route accepts past
thinking blocks but silently drops them for these models. Its Chat Completions route
keeps them as `reasoning_content`, which both vendors require between tool calls. So
the host translates, and the CLI still sees plain Messages. Anything without a tested
counterpart is an error, never a silent omission.
"""

import json
from uuid import uuid4

FIELDS = {"model", "system", "messages", "tools", "max_tokens", "stream", "output_config"}
FIELDS |= {"temperature", "top_p", "top_k", "thinking"}
# Account details and an instruction to keep all thinking, which this route always does.
FIELDS |= {"metadata", "context_management"}
STOPS = {
    "stop": "end_turn",
    "tool_calls": "tool_use",
    "length": "max_tokens",
    "content_filter": "refusal",
}
FAILED = {"type": "error", "error": {"type": "overloaded_error", "message": "Inference failed"}}


def parts(content):
    """Text and images in their original order."""
    if isinstance(content, str):
        return content
    out = []
    for block in content:
        kind = block["type"]
        if kind == "text":
            out.append({"type": "text", "text": block["text"]})
        elif kind == "image" and block["source"]["type"] == "base64":
            source = block["source"]
            url = f"data:{source['media_type']};base64,{source['data']}"
            out.append({"type": "image_url", "image_url": {"url": url}})
        elif kind != "tool_addition":
            # An added tool is already in the tool list, and text beside it announces it.
            raise ValueError(f"Cannot translate {kind} content")
    return out


def assistant(content):
    if isinstance(content, str):
        return {"role": "assistant", "content": content}
    thoughts, texts, calls = [], [], []
    for block in content:
        kind = block["type"]
        if kind == "thinking":
            thoughts.append(block["thinking"])
        elif kind == "text":
            texts.append(block["text"])
        elif kind == "tool_use":
            args = json.dumps(block["input"], ensure_ascii=False)
            calls.append(
                {
                    "id": block["id"],
                    "type": "function",
                    "function": {"name": block["name"], "arguments": args},
                }
            )
        else:
            raise ValueError(f"Cannot translate {kind} content")
    message = {"role": "assistant", "content": "".join(texts)}
    if thoughts:
        message["reasoning_content"] = "".join(thoughts)
    if calls:
        message["tool_calls"] = calls
    return message


def tool_result(block):
    """Chat has no is_error field. Keep the status alongside the original output."""
    content = parts(block.get("content") or "")
    if not block.get("is_error"):
        return content
    marker = "[Tool failed]"
    if isinstance(content, str):
        return f"{marker}\n{content}" if content else marker
    return [{"type": "text", "text": marker}, *content]


def conversation(payload):
    if payload.get("system"):
        yield {"role": "system", "content": parts(payload["system"])}
    for message in payload["messages"]:
        role, content = message["role"], message["content"]
        if role == "assistant":
            yield assistant(content)
        elif role == "system" or isinstance(content, str):
            yield {"role": role, "content": parts(content)}
        else:
            # Tool results are messages of their own and must directly follow the calls.
            for block in content:
                if block["type"] == "tool_result":
                    yield {
                        "role": "tool",
                        "tool_call_id": block["tool_use_id"],
                        "content": tool_result(block),
                    }
            rest = [block for block in content if block["type"] != "tool_result"]
            if rest:
                yield {"role": role, "content": parts(rest)}


def request(raw):
    """The same request for the chat route, and whether the CLI wants a stream."""
    payload = json.loads(raw)
    config = payload.get("output_config") or {}
    if unknown := (payload.keys() - FIELDS) | (config.keys() - {"effort"}):
        raise ValueError("Cannot translate " + ", ".join(sorted(unknown)))
    body = {
        key: payload[key]
        for key in ("model", "max_tokens", "temperature", "top_p", "top_k")
        if key in payload
    }
    # Always stream from the provider, so that long reasoning never looks like a dead connection.
    body.update(
        messages=list(conversation(payload)), stream=True, stream_options={"include_usage": True}
    )
    if payload.get("tools"):
        body["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool.get("description", ""),
                    "parameters": tool["input_schema"],
                },
            }
            for tool in payload["tools"]
        ]
    if (payload.get("thinking") or {}).get("type") == "disabled":
        body["reasoning_effort"] = "none"
    elif "effort" in config:
        body["reasoning_effort"] = config["effort"]
    wire = json.dumps(body, allow_nan=False, separators=(",", ":")).encode()
    return wire, bool(payload.get("stream"))


def usage(counts):
    """Messages counts cached input separately, chat includes it in the prompt."""
    details = counts.get("prompt_tokens_details") or {}
    cached = details.get("cached_tokens") or 0
    written = details.get("cache_write_tokens") or 0
    thinking = (counts.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
    return {
        "input_tokens": counts["prompt_tokens"] - cached - written,
        "cache_read_input_tokens": cached,
        "cache_creation_input_tokens": written,
        "output_tokens": counts["completion_tokens"],
        "output_tokens_details": {"thinking_tokens": thinking},
    }


class Reply:
    """Rewrite a streamed chat completion as the Messages reply the CLI asked for."""

    def __init__(self, streaming):
        self.streaming = streaming
        self.content_type = "text/event-stream" if streaming else "application/json"
        self.partial = b""
        self.message = None
        self.open = None
        self.provider_id = None
        self.calls = set()
        self.counts = {}
        self.stop = None
        self.done = self.failed = False
        self.out = []

    def emit(self, kind, **data):
        if self.streaming:
            event = json.dumps({"type": kind, **data})
            self.out.append(f"event: {kind}\ndata: {event}\n\n".encode())

    def flush(self):
        out, self.out = b"".join(self.out), []
        return out

    def feed(self, chunk):
        *lines, self.partial = (self.partial + chunk).split(b"\n")
        for line in lines:
            if self.done:
                break
            if line.startswith(b":") and self.streaming:
                # A heartbeat while the model is still queued.
                self.out.append(line.strip() + b"\n\n")
            elif line.startswith(b"data:"):
                self.data(line[5:].strip())
        return self.flush()

    def data(self, data):
        try:
            if data == b"[DONE]":
                self.end()
            else:
                self.chunk(json.loads(data))
        except (ValueError, LookupError, TypeError, AttributeError):
            self.fail()

    def fail(self):
        # Provider details stay on the host. The CLI retries an overloaded server.
        self.done = self.failed = True
        self.emit("error", error=FAILED["error"])

    def chunk(self, item):
        if item.get("error"):
            raise ValueError("The provider failed during the reply")
        if self.message is None:
            self.message = {
                "id": item["id"],
                "type": "message",
                "role": "assistant",
                "model": item["model"],
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 0, "output_tokens": 0},
            }
            self.emit("message_start", message=self.message)
        self.counts = item.get("usage") or self.counts
        for choice in item.get("choices") or []:
            delta = choice.get("delta") or {}
            # Both names carry the same text.
            if text := delta.get("reasoning_content") or delta.get("reasoning"):
                self.write("thinking", {"thinking": "", "signature": ""}, "thinking_delta", text)
            if text := delta.get("content"):
                self.write("text", {"text": ""}, "text_delta", text)
            for call in delta.get("tool_calls") or []:
                self.call(call)
            self.stop = choice.get("finish_reason") or self.stop

    def write(self, kind, fields, delta, text):
        if self.open != kind:
            self.start(kind, {"type": kind, **fields})
        self.append(kind, delta, text)

    def call(self, call):
        function = call.get("function") or {}
        provider_id = call.get("id")
        slot = ("tool_use", call.get("index", 0))
        # Later pieces of one call repeat its index and may leave out its ID.
        if self.open != slot or provider_id not in (None, "", self.provider_id):
            key = (slot, provider_id)
            if (
                not isinstance(provider_id, str)
                or not provider_id
                or key in self.calls
                or not function.get("name")
            ):
                raise ValueError("Unordered tool call")
            self.calls.add(key)
            self.provider_id = provider_id
            # Providers can reuse IDs across replies. Claude Code deduplicates by ID
            # across the session, so give each new call its own stable history ID.
            block = {
                "type": "tool_use",
                "id": "call_" + uuid4().hex,
                "name": function["name"],
                "input": {},
            }
            self.start(slot, block)
            self.args = ""
        elif function.get("name") and function["name"] != self.message["content"][-1]["name"]:
            raise ValueError("Inconsistent tool name")
        if text := function.get("arguments"):
            self.args += text
            self.emit(
                "content_block_delta",
                index=len(self.message["content"]) - 1,
                delta={"type": "input_json_delta", "partial_json": text},
            )

    def start(self, key, block):
        self.close()
        self.open = key
        self.message["content"].append(block)
        self.emit("content_block_start", index=len(self.message["content"]) - 1, content_block=block)

    def append(self, kind, delta, text):
        self.message["content"][-1][kind] += text
        self.emit(
            "content_block_delta",
            index=len(self.message["content"]) - 1,
            delta={"type": delta, kind: text},
        )

    def close(self):
        if self.open is None:
            return
        if self.open[0] == "tool_use" and not self.streaming:
            self.message["content"][-1]["input"] = json.loads(self.args or "{}")
        self.emit("content_block_stop", index=len(self.message["content"]) - 1)
        self.open = None

    def end(self):
        if self.message is None or self.stop not in STOPS:
            raise ValueError("The reply is incomplete")
        self.close()
        self.message["stop_reason"] = STOPS[self.stop]
        if self.counts:
            self.message["usage"] = usage(self.counts)
        self.emit(
            "message_delta",
            delta={"stop_reason": STOPS[self.stop], "stop_sequence": None},
            usage=self.message["usage"] if self.counts else {},
        )
        self.emit("message_stop")
        self.done = True

    def finish(self):
        """Whatever is still owed once the provider has closed the connection."""
        out = self.feed(b"\n") if self.partial else b""
        if not self.done:
            self.data(b"[DONE]")
            out += self.flush()
        if self.streaming:
            return out
        return json.dumps(FAILED if self.failed else self.message).encode()
