"""Per-request API equivalents, adapted from MathArena's pricing and native usage logic.

Only the trusted match runner reads native session files. Usage reports contain
aggregate counts, never transcripts or session paths.
"""

import json
import warnings
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

from .messages import ResponseText


@dataclass(frozen=True)
class Rates:
    # USD per million tokens. Writes replace ordinary input billing on these tokens.
    input: float
    cached: float
    output: float
    write: float = 0
    extended_write: float = 0


# Standard online rates, without subscription fees or account discounts.
# https://developers.openai.com/api/docs/models
# https://platform.claude.com/docs/en/about-claude/pricing
# https://aistudio.google.com/docs/pricing#gemini-4-neon
# https://api-docs.deepseek.com/quick_start/pricing/
# https://dev.meta.ai/docs/pricing-rate-limits
# https://www.kimi.ai/resources/kimi-k3-1-pro-pricing
PRICING_DATE = "2026-12-24"
DEEPSEEK_FLASH = "openrouter/deepseek/deepseek-v4.1-flash-1214"
MUSE_WONDER = "openrouter/meta/muse-wonder"
KIMI_K31_PRO = "openrouter/moonshotai/kimi-k3.1-pro"
STANDARD = {
    "gpt-6.2-sol": Rates(2, 0.10, 10, 2.5, 5),
    "gpt-6.3-astra": Rates(8, 0.40, 40, 10, 20),
    "claude-opus-5-5": Rates(4, 0.20, 20, 5, 8),
    "claude-opus-5-6": Rates(4, 0.20, 20, 5, 8),
    "claude-fable-5-2": Rates(8, 0.20, 40, 10, 16),
    "gemini-4-neon": Rates(3, 0.15, 15),
    # Use peak rates at all hours for comparable games. Writes cost as much as cache misses.
    DEEPSEEK_FLASH: Rates(0.30, 0.006, 1.20, 0.30, 0.30),
    MUSE_WONDER: Rates(4, 0.20, 20, 4, 4),
    KIMI_K31_PRO: Rates(2, 0.20, 10, 2, 4),
}
# For single requests above 272,000 input tokens.
LONG = {
    "gpt-6.2-sol": Rates(4, 0.20, 15, 5, 10),
    "gpt-6.3-astra": Rates(16, 0.80, 60, 20, 40),
}


@dataclass(frozen=True)
class Request:
    # Total input includes reads AND writes. Output includes billed reasoning.
    model: str
    inputs: int
    outputs: int
    cached: int = 0
    writes: int = 0
    extended: int = 0

    @property
    def long(self):
        return self.model in LONG and self.inputs > 272_000

    def cost(self):
        rates = (LONG if self.long else STANDARD).get(self.model)
        if not rates:
            return None
        # Bifrost starts its Anthropic stream with a zeroed usage placeholder.
        if self.model.startswith("openrouter/") and not self.inputs and not self.outputs:
            return None
        fresh = self.inputs - self.cached - self.writes
        if min(fresh, self.cached, self.outputs, self.writes - self.extended, self.extended) < 0:
            return None
        return (
            fresh * rates.input
            + self.cached * rates.cached
            + (self.writes - self.extended) * rates.write
            + self.extended * rates.extended_write
            + self.outputs * rates.output
        ) / 1_000_000


def normalize(provider, model, u):
    """Fold vendor-specific input categories into the same inclusive totals."""
    if provider == "antigravity":
        return Request(
            model,
            u["promptTokenCount"],
            u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0),
            u.get("cachedContentTokenCount", 0),
        )
    if provider == "claude":
        cached = u.get("cache_read_input_tokens", 0)
        writes = u.get("cache_creation_input_tokens", 0)
        extended = (u.get("cache_creation") or {}).get("ephemeral_1h_input_tokens", 0)
        return Request(
            model, u["input_tokens"] + cached + writes, u["output_tokens"], cached, writes, extended
        )
    details = u.get("input_tokens_details") or {}
    return Request(
        model,
        u["input_tokens"],
        u["output_tokens"],
        u.get("cached_input_tokens", details.get("cached_tokens", 0)),
        max(
            u.get("cache_write_input_tokens", 0),
            details.get("cache_write_tokens", 0),
            details.get("cache_write_input_tokens", 0),
        ),
        details.get("cache_write_12h_tokens", 0),
    )


class ResponseUsage:
    """Decode the provider stream once for usage, tool evidence and visible replies."""

    def __init__(self, provider, model, streaming, trace=None, on_message=None):
        self.on_message = on_message
        self.reply = ResponseText(provider) if on_message else None
        self.provider, self.model = provider, model
        self.streaming = streaming
        self.partial = bytearray()
        self.counts = {}
        self.trace = trace

    def feed(self, chunk):
        self.partial.extend(chunk)
        if self.streaming:
            *lines, self.partial = self.partial.split(b"\n")
            for line in lines:
                if line.startswith(b"data:") and (self.trace or self.reply or b'"usage' in line):
                    self.extract(line[5:])

    def extract(self, raw):
        if raw.strip() in (b"", b"[DONE]"):
            return
        try:
            item = json.loads(raw)
            if self.trace:
                self.trace.response(item)
            if self.provider == "antigravity":
                self.counts = item.get("usageMetadata") or self.counts
            elif self.provider == "claude":
                # message_start carries input, message_delta the final output.
                self.counts.update(item.get("message", item).get("usage") or {})
            else:
                self.counts = item.get("response", item).get("usage") or self.counts
        except (ValueError, AttributeError, TypeError):
            if self.trace:
                self.trace.error = True
            return
        if self.reply:
            try:
                self.reply.accept(item)
            except (ValueError, KeyError, TypeError, AttributeError):
                self.reply = None

    def finish(self):
        if self.partial:
            self.extract(self.partial.removeprefix(b"data:"))
        if self.reply and (text := self.reply.text()):
            self.on_message(text)
        try:
            r = normalize(self.provider, self.model, self.counts)
        except (KeyError, TypeError, AttributeError):
            return None
        return dict(
            input_tokens=r.inputs,
            output_tokens=r.outputs,
            cached_input_tokens=r.cached,
            cache_write_tokens=r.writes,
            extended_write_tokens=r.extended,
        )


def lines(path):
    with path.open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def cut_short(event):
    """Why the events log shows a turn ended without a normal harness exit, if it did."""
    kind = event["event"]
    reason = kind if kind != "exploration_end" else event.get("reason")
    if kind in ("timeout", "abandoned", "exploration_end") and reason in ("timeout", "abandoned"):
        return reason


def codex_starts(tasks, starts, partial):
    """Codex turns are positional. A CLI stopped at once may not have recorded a cut-short turn."""
    starts = list(starts)
    for i in reversed(range(len(starts))):
        if len(starts) > tasks and starts[i][0] in partial:
            del starts[i]
    if len(starts) != tasks:
        raise ValueError("Missing or unaligned Codex turns")
    return starts


def next_start(index, content, starts, partial):
    """Match a Claude user message to the next turn, passing an unrecorded cut-short turn."""
    for i in range(index + 1, len(starts)):
        if content == starts[i][1]:
            return i
        if starts[i][0] not in partial:
            break
    return index


def codex_requests(path, thread, starts, partial=()):
    """Count each response once, ignoring repeated status and token-count events."""
    turns = []
    records = {}
    for event in lines(path):
        data = event.get("payload") or {}
        if event["type"] == "token_usage_record" and data["thread_id"] == thread:
            records[data["response_id"]] = data
        elif event["type"] == "event_msg" and data.get("type") == "task_started":
            turns.append(data["turn_id"])
    if not records:
        raise ValueError("Missing or unaligned Codex usage")
    starts = codex_starts(len(turns), starts, partial)
    plies = dict(zip(turns, (ply for ply, _ in starts), strict=True))
    for record in records.values():
        yield plies[record["turn_id"]], normalize("codex", record["model"], record["usage"])


def claude_requests(path, starts, partial=()):
    # One logical message may appear in many tool/text blocks. As in MathArena,
    # take the highest reported counter for that message, never sum its blocks.
    messages = {}
    index = -1
    for event in lines(path):
        message = event.get("message") or {}
        if event["type"] == "user" and isinstance(message.get("content"), str):
            index = next_start(index, message["content"], starts, partial)
        if (
            index < 0
            or event["type"] != "assistant"
            or not message.get("id")
            or not message.get("usage")
            # Local notices for API errors and rate limits. They are not requests.
            or message.get("model") == "<synthetic>"
        ):
            continue
        r = normalize("claude", message["model"], message["usage"])
        key = (starts[index][0], message["model"], message["id"])
        values = (r.inputs - r.cached - r.writes, r.outputs, r.cached, r.writes, r.extended)
        messages[key] = tuple(map(max, values, messages.get(key, values)))
    if any(ply not in partial for ply, _ in starts[index + 1 :]):
        raise ValueError("Cannot align Claude turns")
    for (ply, name, _), (fresh, output, cached, writes, extended) in messages.items():
        yield ply, Request(name, fresh + cached + writes, output, cached, writes, extended)


def native_path(provider, thread):
    # Only use the exact session identified by the host harness, never a
    # transcript named by an in-container player or a fuzzy time match.
    thread = str(UUID(thread))
    if provider == "codex":
        paths = (Path.home() / ".codex/sessions").glob(f"**/rollout-*-{thread}.jsonl")
    elif provider == "claude":
        paths = (Path.home() / ".claude/projects").glob(f"*/{thread}.jsonl")
    else:
        raise ValueError("No host transcript for this provider")
    (path,) = paths
    return path


def native_requests(provider, thread, starts, partial=()):
    path = native_path(provider, thread)
    if provider == "codex":
        return list(codex_requests(path, thread, starts, partial))
    return list(claude_requests(path, starts, partial))


def summarize(requests):
    costs = [r.cost() for r in requests]
    return dict(
        requests=len(requests),
        long_requests=sum(r.long for r in requests),
        input_tokens=sum(r.inputs for r in requests),
        cached_input_tokens=sum(r.cached for r in requests),
        cache_write_tokens=sum(r.writes for r in requests),
        extended_write_tokens=sum(r.extended for r in requests),
        output_tokens=sum(r.outputs for r in requests),
        api_cost_usd=round(sum(costs), 9) if None not in costs else None,
    )


def collect(folder):
    report = json.loads((folder / "report.json").read_text())
    if report["status"] != "finished":
        raise ValueError("Only finished games have a usage summary")
    starts = defaultdict(list)
    sessions = {}
    requests = defaultdict(list)
    partial = defaultdict(set)
    turns = []
    for e in lines(folder / "events.jsonl"):
        kind, side = e["event"], e.get("side")
        if cut_short(e):
            # The CLI may have been stopped before it recorded this turn at all.
            partial[side].add(e["ply"])
        if kind in ("exploration_start", "turn"):
            starts[side].append((e["ply"], e["message"]))
        elif kind == "harness":
            sessions[side] = e["thread"]
        elif kind == "usage":
            model = report["players"][side].partition(":")[2]
            requests[side, e["ply"]].append(
                Request(
                    model,
                    e["input_tokens"],
                    e["output_tokens"],
                    e["cached_input_tokens"],
                    e.get("cache_write_tokens", 0),
                    e.get("extended_write_tokens", 0),
                )
            )
        elif kind in ("verdict", "timeout", "abandoned"):
            turns.append(dict(side=side, ply=e["ply"]))
    for side, thread in sessions.items():
        provider = report["players"][side].partition(":")[0]
        if provider not in ("codex", "claude"):
            continue
        try:
            for ply, request in native_requests(provider, thread, starts[side], partial[side]):
                requests[side, ply].append(request)
        except (ValueError, OSError, KeyError, TypeError):
            warnings.warn(
                f"Missing or unaligned {provider} usage for {folder.name} {side}", stacklevel=2
            )
    # Practice has ply zero. Only adjudicated competitive attempts enter the denominator.
    for turn in turns:
        records = requests.get((turn["side"], turn["ply"]))
        if records:
            turn.update(summarize(records))
    return dict(game_id=report["game_id"], pricing_date=PRICING_DATE, turns=turns)


def save_usage(folder):
    """Accounting failures must never change a result or prevent the next match."""
    try:
        data = collect(folder)
        if any("requests" in t for t in data["turns"]):
            (folder / "usage.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        return data
    except Exception as exc:
        warnings.warn(f"Usage unavailable for {folder.name} ({type(exc).__name__})", stacklevel=2)
