"""What the players say. Only visible assistant text is saved, never reasoning or tool records."""

import json

MAX_TEXT = 32768


def public_text(text):
    # Saved as written. Only whitespace is trimmed and the length is capped.
    if not isinstance(text, str):
        return ""
    text = text.strip()
    return text if len(text) <= MAX_TEXT else text[:MAX_TEXT] + "…"


def blocks(parts, kind):
    if not isinstance(parts, list):
        return ""
    return "".join(
        b["text"]
        for b in parts
        if isinstance(b, dict) and b.get("type") == kind and isinstance(b.get("text"), str)
    )


def claude_text(message):
    if (
        isinstance(message, dict)
        and message.get("model") != "<synthetic>"
        and message.get("role") == "assistant"
    ):
        return blocks(message.get("content"), "text")


def codex_text(item):
    if (
        item.get("type") == "message"
        and item.get("role") == "assistant"
        and item.get("phase") in (None, "commentary", "final_answer")
    ):
        return blocks(item.get("content"), "output_text")


def cli_text(provider, event):
    if event.get("parent_tool_use_id") or event.get("isSidechain"):
        return
    if provider == "claude" and event.get("type") == "assistant":
        return claude_text(event.get("message") or {})
    if provider == "codex" and event.get("type") == "item.completed":
        item = event.get("item") or {}
        if (
            isinstance(item, dict)
            and item.get("type") == "agent_message"
            and item.get("phase") in (None, "commentary", "final_answer")
            and isinstance(item.get("text"), str)
        ):
            return item["text"]


class ResponseText:
    """Join only visible text from a single API response, never request history."""

    def __init__(self, provider):
        self.provider = provider
        self.parts = []
        self.done = False
        self.text_block = None

    def accept(self, event):
        kind = event.get("type")
        if self.provider == "antigravity":
            for candidate in event.get("candidates", []):
                if candidate.get("index", 0) != 0:
                    continue
                content = candidate.get("content", {})
                if content.get("role", "model") != "model":
                    continue
                for part in content.get("parts", []):
                    if not part.get("thought") and isinstance(part.get("text"), str):
                        self.parts.append(part["text"])
                self.done |= candidate.get("finishReason") in ("STOP", "MAX_TOKENS")
        elif self.provider == "claude":
            if kind == "message":
                self.parts = [claude_text(event)]
                self.done = True
            elif kind == "content_block_start":
                block = event["content_block"]
                if block["type"] == "text":
                    self.text_block = event["index"]
                    self.parts.append(block.get("text", ""))
            elif kind == "content_block_delta" and event["index"] == self.text_block:
                if event["delta"]["type"] == "text_delta":
                    self.parts.append(event["delta"]["text"])
            elif kind == "content_block_stop":
                self.text_block = None
            elif kind == "message_stop":
                self.done = True
        elif self.provider in ("codex", "muse"):
            if kind == "response.output_item.done":
                self.parts.append(codex_text(event["item"]))
            elif kind in ("response.completed", "response"):
                output = event.get("response", event).get("output")
                if output:
                    self.parts = [codex_text(item) for item in output]
                self.done = True

    def text(self):
        if self.done:
            return "".join(p for p in self.parts if isinstance(p, str))


def writer(turn):
    """Bind the turn before the API worker starts. Failures cannot change a verdict."""
    game = turn.game
    ply = 0 if turn.exploring else game.plies + 1

    def emit(text):
        if not text:
            return
        try:
            text = public_text(text)
            if text:
                entry = dict(
                    game_id=game.game_id,
                    ply=ply,
                    side=turn.side,
                    elapsed_s=round(turn.elapsed(), 4),
                    text=text,
                )
                path = game.output / "messages.jsonl"
                if path.is_symlink():
                    return
                with path.open("a") as f:
                    f.write(json.dumps(entry, allow_nan=False) + "\n")
        except (OSError, TypeError, ValueError):
            pass

    return emit
