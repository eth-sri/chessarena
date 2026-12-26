"""Private fair-play evidence. Only tool calls, their text results and move metadata."""

import json
from pathlib import Path

from .usage import codex_starts, cut_short, lines, native_path, next_start


def text_only(value):
    if isinstance(value, list):
        return "\n".join(
            block["text"]
            for block in value
            if isinstance(block, dict) and block.get("type") in ("text", "input_text", "output_text")
        )
    return value if isinstance(value, str) else ""


def call(ply, name, args):
    # The judge and the saved evidence get every input exactly as the player sent it.
    if isinstance(args, dict) and set(args) == {"command"}:
        args = args["command"]
    if not isinstance(args, str):
        args = json.dumps(args, ensure_ascii=False, indent=2)
    return dict(ply=ply, tool=name, input=args, output="")


def native_calls(provider, thread, starts, partial=()):
    """Use provider IDs to join outputs and discard repeated conversation history.

    A turn in `partial` was cut short by its clock or a lost seat. Its CLI may
    have been stopped before writing anything, so that turn alone can be absent.
    """
    try:
        path = native_path(provider, thread)
    except ValueError:
        if all(ply in partial for ply, _ in starts):
            return []
        raise
    if provider == "codex":
        tasks = sum(
            e["type"] == "event_msg" and (e.get("payload") or {}).get("type") == "task_started"
            for e in lines(path)
        )
        try:
            starts = codex_starts(tasks, starts, partial)
        except ValueError:
            raise ValueError("Incomplete player session") from None
    calls = {}
    index = -1
    for event in lines(path):
        kind = event["type"]
        if provider == "codex":
            data = event.get("payload") or {}
            if kind == "event_msg" and data.get("type") == "task_started":
                index += 1
            if kind != "response_item":
                continue
            typ = data["type"]
            if typ in ("function_call", "custom_tool_call"):
                if not 0 <= index < len(starts):
                    raise ValueError("Unaligned Codex tool call")
                args = data["input"] if typ == "custom_tool_call" else data["arguments"]
                key = data["call_id"]
                if key not in calls:
                    calls[key] = call(starts[index][0], data["name"], args)
            elif typ in ("function_call_output", "custom_tool_call_output"):
                if data["call_id"] in calls:
                    calls[data["call_id"]]["output"] = text_only(data["output"])
            elif typ.endswith("_call") and typ != "tool_search_call":
                raise ValueError("Unsupported Codex tool call")
        else:
            content = (event.get("message") or {}).get("content")
            if kind == "user" and isinstance(content, str):
                index = next_start(index, content, starts, partial)
            if kind not in ("assistant", "user") or not isinstance(content, list):
                continue
            for block in content:
                if block["type"] == "tool_use" and kind == "assistant" and block["id"] not in calls:
                    if not 0 <= index < len(starts):
                        raise ValueError("Unaligned Claude tool call")
                    calls[block["id"]] = call(starts[index][0], block["name"], block["input"])
                elif block["type"] == "tool_result" and block["tool_use_id"] in calls:
                    calls[block["tool_use_id"]]["output"] = text_only(block.get("content"))
    if any(ply not in partial for ply, _ in starts[index + 1 :]):
        raise ValueError("Incomplete player session")
    return list(calls.values())


def evidence(folder: Path, side):
    report = json.loads((folder / "report.json").read_text())
    seat = report["runtime"]["seats"][side]
    starts, history, threads, actions = [], [], set(), set()
    # A flag fall or a lost seat is a legitimate ending. The harness may have
    # been stopped before recording anything, so only that turn may be partial.
    partial = {}
    for event in lines(folder / "events.jsonl"):
        kind = event["event"]
        if kind in ("verdict", "timeout", "abandoned"):
            history.append({k: event[k] for k in ("side", "ply", "uci", "san") if k in event})
        if event.get("side") != side:
            continue
        if reason := cut_short(event):
            partial[event["ply"]] = reason
        if kind in ("exploration_start", "turn"):
            starts.append((event["ply"], event["message"]))
        elif kind == "tool":
            actions.add(event["ply"])
        elif kind == "harness":
            threads.add(event["thread"])
    if not starts:
        calls = []
    elif seat["auth"] == "subscription":
        if not threads and all(ply in partial for ply, _ in starts):
            calls = []
        else:
            (thread,) = threads
            calls = native_calls(seat["harness"], thread, starts, partial)
    else:
        calls = api_calls(folder, side, starts, partial)
    if actions - {row["ply"] for row in calls} - set(partial):
        raise ValueError("Robot activity is missing from the player trace")
    trace = dict(side=side, plies=[p for p, _ in starts], moves=history, calls=calls)
    cut = {ply: reason for ply, reason in partial.items() if ply in trace["plies"]}
    if cut:
        trace["evidence_note"] = " ".join(
            f"The turn at ply {ply} was cut short ({reason}). Its tool record may be partial."
            for ply, reason in sorted(cut.items())
        )
    return trace


class ApiTurn:
    """Record calls from the trusted inference response, even if files are later deleted.

    Join optional text results from the next request. Never accept player-supplied
    history as evidence of what tools the model asked to run.
    """

    def __init__(self, folder, side, ply, provider):
        self.path = folder / ".fair-play" / f"{side}-{ply}.json"
        self.ply, self.provider = ply, provider
        self.seen = False
        self.error = False
        self.calls = []
        self.pending = {}
        self.blocks = {}
        # Responses API tool inputs still streaming. Only saved if the turn is cut short.
        self.drafts = {}

    def add(self, data, args, key=None):
        row = call(self.ply, data["name"], args)
        if key and key in self.pending:
            # Responses repeats each finished item in the response summary.
            if self.provider in ("codex", "muse") and self.pending[key] == row:
                return
            # Conflicting calls in a single reply cannot be matched reliably.
            # Preserve both inputs for review.
            self.error = True
        self.calls.append(row)
        if key:
            self.pending[key] = row

    def response(self, obj):
        try:
            typ = obj.get("type")
            if self.provider in ("codex", "muse"):
                if typ == "response.output_item.added":
                    item = obj.get("item")
                    if (
                        isinstance(item, dict)
                        and item.get("type") in ("function_call", "custom_tool_call")
                        and isinstance(item.get("id"), str)
                    ):
                        self.drafts[item["id"]] = (item, [])
                    items = []
                elif typ in (
                    "response.function_call_arguments.delta",
                    "response.custom_tool_call_input.delta",
                ):
                    key = obj.get("item_id")
                    if (
                        isinstance(key, str)
                        and key in self.drafts
                        and isinstance(obj.get("delta"), str)
                    ):
                        self.drafts[key][1].append(obj["delta"])
                    items = []
                elif typ == "response.output_item.done":
                    items = [obj["item"]]
                else:
                    items = obj.get("response", obj).get("output", [])
                for item in items:
                    kind = item["type"]
                    if kind in ("function_call", "custom_tool_call"):
                        key = "arguments" if kind == "function_call" else "input"
                        self.add(item, item[key], item["call_id"])
                        self.drafts.pop(item.get("id"), None)
                    elif kind.endswith("_call") and kind != "tool_search_call":
                        self.error = True
            elif self.provider == "claude":
                if typ == "content_block_start" and obj["content_block"]["type"] == "tool_use":
                    self.blocks[obj["index"]] = (obj["content_block"], [])
                elif typ == "content_block_delta" and obj["delta"]["type"] == "input_json_delta":
                    self.blocks[obj["index"]][1].append(obj["delta"]["partial_json"])
                elif typ == "content_block_stop" and obj["index"] in self.blocks:
                    block, parts = self.blocks.pop(obj["index"])
                    self.add(
                        block, json.loads("".join(parts)) if parts else block["input"], block["id"]
                    )
                elif typ == "message":
                    for block in obj["content"]:
                        if block["type"] == "tool_use":
                            self.add(block, block["input"], block["id"])
            elif self.provider == "antigravity":
                for candidate in obj.get("candidates", []):
                    for part in candidate.get("content", {}).get("parts", []):
                        fn = part.get("functionCall") or part.get("function_call")
                        if fn:
                            self.add(fn, fn.get("args", {}), fn.get("id"))
            else:
                self.error = True
            self.seen = True
        except (ValueError, KeyError, AttributeError, TypeError, IndexError):
            self.error = True

    def results(self, payload):
        if not self.calls:
            return
        try:
            if self.provider == "antigravity":
                # Gemini sometimes omits call IDs. Only match the last response group.
                parts = payload["contents"][-1].get("parts", [])
                replies = [p["functionResponse"] for p in parts if "functionResponse" in p]
                for row, reply in zip(reversed(self.calls), reversed(replies)):
                    if reply["name"] == row["tool"]:
                        result = reply["response"]
                        if isinstance(result, dict):
                            result = result.get("output", result.get("content", result.get("result")))
                        row["output"] = text_only(result)
            elif self.provider == "claude":
                for block in payload["messages"][-1]["content"]:
                    if isinstance(block, dict) and block.get("tool_use_id") in self.pending:
                        self.pending[block["tool_use_id"]]["output"] = text_only(block["content"])
            else:
                for item in reversed(payload.get("input", [])):
                    if not isinstance(item, dict) or item.get("type") in (
                        "function_call",
                        "custom_tool_call",
                    ):
                        break
                    if item.get("call_id") in self.pending and "output" in item:
                        self.pending[item["call_id"]]["output"] = text_only(item["output"])
        except (ValueError, KeyError, TypeError, AttributeError, IndexError):
            # Result formats vary. Only a call's input can establish a violation.
            pass
        finally:
            # Call IDs are scoped to a reply. A later request can legitimately
            # produce the same ID again, even for an identical action.
            self.pending.clear()

    def save(self, *, worker_running=False):
        self.path.parent.mkdir(mode=0o700, exist_ok=True)
        issues = []
        if not self.seen:
            issues.append("no_response")
        if self.error:
            issues.append("response_error")
        if self.blocks:
            issues.append("unfinished_tool_input")
        if worker_running:
            issues.append("recorder_still_running")
        data = dict(complete=not issues, calls=self.calls)
        if issues:
            data["issues"] = issues
        # Keep the text of a tool input that was still streaming when the turn
        # stopped. It is only used for a turn the events log shows was cut short.
        unfinished = [
            call(self.ply, block["name"], "".join(parts) if parts else block.get("input", ""))
            for block, parts in self.blocks.values()
        ]
        unfinished += [
            call(self.ply, item["name"], "".join(parts))
            for item, parts in self.drafts.values()
            if item.get("call_id") not in self.pending and isinstance(item.get("name"), str)
        ]
        if unfinished:
            data["unfinished"] = unfinished
        self.path.write_text(json.dumps(data))


def api_calls(folder, side, starts, partial=()):
    calls = []
    for ply, _ in starts:
        path = folder / ".fair-play" / f"{side}-{ply}.json"
        if ply in partial and not path.exists():
            continue
        data = json.loads(path.read_text())
        rows = data["calls"]
        if ply in partial:
            rows = rows + data.get("unfinished", [])
        elif not data["complete"]:
            reason = ", ".join(data.get("issues") or ["cause not recorded"])
            raise ValueError(f"Missing or incomplete API evidence for {side} ply {ply} ({reason})")
        if any(row["ply"] != ply for row in rows):
            raise ValueError(f"Mismatched API evidence for {side} ply {ply}")
        calls.extend(rows)
    return calls
