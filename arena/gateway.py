"""Host-only inference bridge. It has one fixed model and endpoint per seat."""

import contextlib
import http.client
import json
import os
import socket
import socketserver
import threading
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlsplit

from . import antigravity, chat, credentials, muse
from .usage import ResponseUsage

GATEWAY_REQUEST_BYTES = 32_000_000
EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


def clamp_effort(holder, key, limit):
    """Lower a requested effort to the seat's recorded effort. Never raise it."""
    if limit not in EFFORTS or not isinstance(holder, dict) or key not in holder:
        return
    value = holder[key]
    if value not in EFFORTS or EFFORTS.index(value) > EFFORTS.index(limit):
        holder[key] = limit


def betas(value):
    # The CLI needs its own protocol betas. Fast output is a paid speed tier.
    kept = [b.strip() for b in value[:2048].split(",")]
    return ",".join(b for b in kept if b and not b.lower().startswith("fast-mode"))


def tool_images(payload):
    """Newest batches first. Parallel camera results belong to the same reply."""
    messages = payload.get("messages")
    chat_format = isinstance(messages, list)
    items = messages if chat_format else payload.get("input")
    if not isinstance(items, list):
        return
    if chat_format:
        field, tool, content, image = "role", "tool", "content", "image_url"
    else:
        field, tool, content, image = "type", "function_call_output", "output", "input_image"
    batch = []
    for item in reversed(items):
        if isinstance(item, dict) and item.get(field) == tool:
            parts = item.get(content)
            if isinstance(parts, list):
                batch.extend(p for p in parts if isinstance(p, dict) and p.get("type") == image)
            continue
        if batch:
            yield batch
            batch = []
        # Untranslated Messages groups all results in one user message.
        if chat_format and isinstance(item, dict) and item.get("role") == "user":
            blocks = item.get("content")
            if not isinstance(blocks, list):
                continue
            images = [
                p
                for block in blocks
                if isinstance(block, dict)
                and block.get("type") == "tool_result"
                and isinstance(block.get("content"), list)
                for p in block["content"]
                if isinstance(p, dict) and p.get("type") == "image"
            ]
            if images:
                yield images
    if batch:
        yield batch


def compact_json(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":")).encode()


def fit_image_history(wire, limit):
    """Fit a compact, translated request by replacing the fewest oldest batches.

    Never touch the newest batch, tool inputs, text, reasoning or user images.
    Count bytes per replacement so we need only one final serialization.
    """
    payload = json.loads(wire)
    batches = list(tool_images(payload))
    total = sum(map(len, batches))
    size, removed = len(wire), 0
    for batch in reversed(batches[1:]):
        if size <= limit:
            break
        for image in batch:
            kind = "input_text" if image["type"] == "input_image" else "text"
            notice = {"type": kind, "text": "[Earlier image omitted for size]"}
            size += len(compact_json(notice)) - len(compact_json(image))
            image.clear()
            image.update(notice)
        removed += len(batch)
    if size >= len(wire):
        return wire, 0, total
    return compact_json(payload), removed, total - removed


def filter_body(raw, provider, model, effort=None, trace=None, *, routed=False, sampling=None):
    payload = json.loads(raw)
    if trace:
        trace.results(payload)
    if provider == "antigravity":
        return antigravity.request_body(payload, model, effort)
    expected = muse.CLI_MODEL if provider == "muse" else model
    if not isinstance(payload, dict) or payload.get("model") != expected:
        raise ValueError("Only the configured model is allowed")
    if provider == "muse":
        muse.validate(model, "gateway" if routed else None)
        muse.prepare(payload, model, effort)
    # A gateway can interpret these as alternate models, routing overrides
    # or remote tools even when the primary model matches.
    if routed and payload.keys() & {"fallbacks", "models", "provider", "extra_params", "plugins"}:
        raise ValueError("Only the configured model and local tools are allowed")

    # Local function declarations are fine. Forbid remote tools, file stores,
    # other sessions, and server-side retrieval of external images.
    def check_tools(tools):
        for tool in tools:
            if tool.get("type", "custom") not in ("function", "custom", "namespace", "tool_search"):
                raise ValueError("Only local tools are allowed")
            if tool.get("type") == "tool_search" and tool.get("execution") != "client":
                raise ValueError("Remote tool search is disabled")
            check_tools(tool.get("tools", []))

    check_tools(payload.get("tools", []))
    if any(
        payload.get(k)
        for k in (
            "previous_response_id",
            "conversation",
            "background",
            "mcp_servers",
            "container",
            "prompt",
            "files",
            "web_search_options",
        )
    ):
        raise ValueError("Remote service resources are disabled")

    def media(obj):
        if isinstance(obj, list):
            for item in obj:
                media(item)
        elif isinstance(obj, dict):
            if obj.get("type") in ("input_file", "file", "document", "url", "item_reference"):
                raise ValueError("External media disabled")
            if "file_id" in obj or (
                "image_url" in obj and not str(obj["image_url"]).startswith("data:image/")
            ):
                raise ValueError("Use inline images")
            for child in obj.values():
                media(child)

    # A body can carry both fields. Check each one.
    media(payload.get("input", []))
    media(payload.get("messages", []))
    # The profile records one effort and standard service. A player can post
    # straight to this socket, so neither is taken from the request.
    for key in ("service_tier", "speed"):
        payload.pop(key, None)
    if routed and sampling:
        # A seat can write directly to the socket. Only the host profile sets sampling.
        for key in ("temperature", "top_p", "top_k"):
            payload.pop(key, None)
        payload.update(sampling)
    clamp_effort(payload, "reasoning_effort", effort)
    for key in ("reasoning", "output_config"):
        clamp_effort(payload.get(key), "effort", effort)
    messages = payload.get("messages")
    for message in messages if isinstance(messages, list) else []:
        # Claude also accepts an effort change on a message inside the conversation.
        if isinstance(message, dict):
            clamp_effort(message.get("output_config"), "effort", effort)
    if provider in ("codex", "muse"):
        payload["store"] = False
    if routed:
        return compact_json(payload)
    return json.dumps(payload, allow_nan=False).encode()


def endpoint(address):
    url = urlsplit(address)
    if url.scheme != "https" and not (
        url.scheme == "http" and url.hostname in ("127.0.0.1", "localhost", "::1")
    ):
        raise ValueError("Use HTTPS or loopback HTTP for inference")
    if not url.hostname or url.username or url.query or url.fragment:
        raise ValueError("Invalid inference endpoint")
    return url


class Inference:
    def __init__(self, provider, model, side, effort=None, *, sampling=None):
        self.provider, self.model = provider, model
        self.effort = effort
        self.sampling = sampling
        # A profile with endpoint: gateway goes through a shared Bifrost server. Neither
        # the player nor a colour-specific URL override may change its destination.
        self.routed = side == "gateway"
        if provider == "muse":
            muse.validate(model, side)
        if self.routed:
            if provider not in ("claude", "muse"):
                raise ValueError("The gateway requires Claude Code or Muse Code")
            self.url = endpoint(credentials.read("ARENA_GATEWAY_URL"))
            self.key = credentials.read("ARENA_GATEWAY_KEY")
            return
        api, base = {
            "codex": ("OPENAI", "https://api.openai.com"),
            "claude": ("ANTHROPIC", "https://api.anthropic.com"),
            "antigravity": ("GEMINI", "https://generativelanguage.googleapis.com"),
        }[provider]
        override = os.environ.get("ARENA_" + side.upper() + "_URL")
        if override:
            # Never send an ambient API key to a local or custom endpoint.
            self.key = os.environ.get("ARENA_" + side.upper() + "_KEY")
        else:
            # Never send the custom endpoint's key to the hosted provider either.
            self.key = credentials.read(api + "_API_KEY")
        self.url = endpoint(override or base)

    def connect(self, path):
        if self.provider in ("codex", "muse"):
            allowed = ("/v1/responses",)
            if self.provider == "codex":
                allowed += ("/v1/responses/compact",)
            headers = {"Authorization": "Bearer " + (self.key or "local")}
        elif self.provider == "antigravity":
            allowed = (
                f"/v1beta/models/{self.model}:streamGenerateContent",
                f"/v1beta/models/{self.model}:generateContent",
            )
            headers = {"x-goog-api-key": self.key or "local"}
        else:
            allowed = ("/v1/messages", "/v1/messages/count_tokens")
            headers = {"x-api-key": self.key or "local", "anthropic-version": "2023-06-01"}
        if path not in allowed:
            raise ValueError("Not an inference path")
        if self.routed and path == "/v1/messages":
            # The Messages route loses the model's own past reasoning. chat.py translates.
            path = "/v1/chat/completions"
            headers = {"Authorization": "Bearer " + self.key}
        elif self.routed and self.provider == "claude":
            path = "/anthropic" + path
        if path.endswith(":streamGenerateContent"):
            path += "?alt=sse"
        prefix = self.url.path.rstrip("/").removesuffix("/v1")
        cls = http.client.HTTPSConnection if self.url.scheme == "https" else http.client.HTTPConnection
        conn = cls(self.url.hostname, self.url.port, timeout=240)
        return conn, prefix + path, headers


@contextlib.contextmanager
def gateway(path: Path, inference, on_usage=None, trace=None, on_message=None):
    if inference is None:
        yield
        return

    routed = getattr(inference, "routed", False)

    class Handler(BaseHTTPRequestHandler):
        def address_string(self):
            return "player"

        def log_message(self, *args):
            pass

        def do_GET(self):
            # Muse Code checks its catalog at startup. Never proxy discovery
            # or let the player enumerate other models available to the key.
            if inference.provider != "muse" or self.path != "/muse-code/models":
                self.send_error(404)
                return
            body = json.dumps({"data": [{"id": muse.CLI_MODEL}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            try:
                route = self.path.split("?")[0]
                upstream, dest, headers = inference.connect(route)
                # Token counting and compaction do not start a new model reply.
                # They must not consume the pending tool results.
                generation = not route.endswith(("/compact", "/count_tokens"))
                size = int(self.headers.get("Content-Length", "-1"))
                if not 0 < size <= 48 << 20 or self.headers.get("Transfer-Encoding"):
                    raise ValueError("Invalid inference request size")
                body = filter_body(
                    self.rfile.read(size),
                    inference.provider,
                    inference.model,
                    inference.effort,
                    trace if generation else None,
                    routed=routed,
                    sampling=getattr(inference, "sampling", None)
                    if route in ("/v1/messages", "/v1/responses")
                    else None,
                )
                chats = dest.endswith("/v1/chat/completions")
                wire, streams = chat.request(body) if chats else (body, None)
                trim_images = routed and route in ("/v1/messages", "/v1/responses")
                omitted = retained = 0
                if trim_images and len(wire) > GATEWAY_REQUEST_BYTES:
                    wire, omitted, retained = fit_image_history(wire, GATEWAY_REQUEST_BYTES)
            except (ValueError, LookupError, AttributeError, TypeError, RecursionError) as exc:
                self.send_error(400, str(exc)[:140])
                return
            headers["Content-Type"] = "application/json"
            if (
                inference.provider == "claude"
                and not chats
                and (beta := betas(self.headers.get("anthropic-beta", "")))
            ):
                headers["anthropic-beta"] = beta
            usage = translated = None
            retried = False
            try:
                while True:
                    upstream.request("POST", dest, wire, headers)
                    # getresponse() can detach the socket from HTTPConnection while
                    # HTTPResponse is still using its buffered reader.
                    self.server.active = upstream.sock
                    if stop.is_set():
                        return
                    reply = upstream.getresponse()
                    # Only a rejected request can be retried. Never replay a streamed
                    # generation, a tool call or an ambiguous network failure.
                    if not (trim_images and reply.status == 413 and not retried):
                        break
                    # If the upstream cap is tighter than expected, remove one
                    # more old batch. Never repeat an unchanged request.
                    reduced, extra, left = fit_image_history(wire, len(wire) - 1)
                    if not extra:
                        break
                    reply.close()
                    upstream.close()
                    self.server.active = None
                    if stop.is_set():
                        return
                    upstream, _, _ = inference.connect(route)
                    wire = reduced
                    omitted += extra
                    retained = left
                    retried = True
                if reply.status >= 400 and (inference.provider == "antigravity" or routed):
                    # Keep provider diagnostics and credentials outside the player.
                    self.send_error(reply.status, "Inference failed")
                    return
                content_type = reply.getheader("Content-Type", "application/json")
                if chats and reply.status == 200:
                    translated = chat.Reply(streams)
                    content_type = translated.content_type
                if reply.status == 200 and (on_usage or trace or on_message):
                    usage = ResponseUsage(
                        inference.provider,
                        inference.model,
                        "text/event-stream" in content_type,
                        trace if generation else None,
                        on_message=on_message if generation else None,
                    )
                self.send_response(reply.status)
                self.send_header("Content-Type", content_type)
                self.send_header("Connection", "close")
                self.end_headers()
                while chunk := reply.read1(65536):
                    if translated:
                        chunk = translated.feed(chunk)
                    if usage:
                        usage.feed(chunk)
                    self.wfile.write(chunk)
                    if translated and translated.done:
                        break
                if translated:
                    chunk = translated.finish()
                    if usage:
                        usage.feed(chunk)
                    self.wfile.write(chunk)
            except (http.client.HTTPException, OSError):
                self.close_connection = True
            finally:
                upstream.close()
                self.server.active = None
                if usage and (counts := usage.finish()) and on_usage and not stop.is_set():
                    if omitted:
                        counts["image_history_omitted"] = omitted
                        counts["image_history_retained"] = retained
                    if retried:
                        counts["image_history_retry"] = True
                    on_usage(counts)

    class Server(socketserver.UnixStreamServer):
        active = None

        def get_request(self):
            client, addr = super().get_request()
            client.settimeout(30)
            return client, addr

    with Server(str(path), Handler) as server:
        path.chmod(0o666)
        server.timeout = 0.1
        stop = threading.Event()

        def serve():
            while not stop.is_set():
                server.handle_request()

        worker = threading.Thread(target=serve, daemon=True)
        worker.start()
        try:
            yield
        finally:
            stop.set()
            path.unlink(missing_ok=True)
            # The seat has already stopped. Interrupt a pending provider read
            # on timeout. close() alone leaves the reader
            # blocked. Let the handler drain the decoder and close its own socket.
            active = server.active
            if active is not None:
                with contextlib.suppress(OSError):
                    active.shutdown(socket.SHUT_RDWR)
            worker.join(0.5)
            if trace:
                trace.save(worker_running=worker.is_alive())
