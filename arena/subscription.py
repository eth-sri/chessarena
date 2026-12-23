"""Native subscription logins. The CLI shares the offline seat's resource budget."""

import json
import os
import shutil
import subprocess
import time
import uuid

from .messages import cli_text

WORKSPACE = """

OFFLINE WORKSPACE
Discover the arm MCP tools (mcp__arm) if deferred. Use the shell tool to run
Python with import arm in /play/repo in your private offline player container.
Your scripts and notes persist for the game. Shell calls run on your practice or
game clock. Bound your loops so a stuck script cannot use up your remaining time.
Use the MCP observe tool for a live view or display_image for an image file you saved."""


def environment():
    # No API keys, custom providers, parent session IDs or inherited billing overrides.
    return {
        k: os.environ[k]
        for k in (
            "PATH",
            "HOME",
            "USER",
            "LOGNAME",
            "LANG",
            "LC_ALL",
            "XDG_RUNTIME_DIR",
            "DBUS_SESSION_BUS_ADDRESS",
        )
        if k in os.environ
    } | {
        "DISABLE_AUTOUPDATER": "1",
        "DISABLE_TELEMETRY": "1",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "ENABLE_CLAUDEAI_MCP_SERVERS": "false",
        "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
        "NO_COLOR": "1",
    }


def check_login(provider):
    if provider == "codex":
        cmd = ["codex", "login", "status"]
    elif provider == "claude":
        cmd = ["claude", "--restricted", "--setting-sources", "", "auth", "status"]
    else:
        raise ValueError("Unsupported subscription harness")
    status = subprocess.run(cmd, env=environment(), capture_output=True, text=True, timeout=20)
    if provider == "codex":
        ok = "Logged in using ChatGPT" in (status.stderr + status.stdout)
    else:
        data = json.loads(status.stdout or "{}")
        ok = (
            data.get("loggedIn")
            and data.get("authMethod") == "claude.ai"
            and data.get("apiProvider") == "firstParty"
            and data.get("subscriptionType")
        )
    if status.returncode or not ok:
        raise RuntimeError(f"{provider} needs a signed-in subscription. No API fallback.")


def command(executable, request, mcp, *, review_schema=None):
    """MCP shell commands run in the container. Codex can also compute in its own runtime."""
    mcp_cmd = shutil.which(mcp[0])
    if not mcp_cmd:
        raise RuntimeError("Container engine unavailable")
    if request.get("exploring"):
        mcp = [*mcp, "--exploration"]
    model = request["model"]
    session = request.get("session")
    if session:
        session = str(uuid.UUID(session))
    effort = request.get("effort")
    if request["provider"] == "codex":
        cfg = {
            "forced_login_method": "chatgpt",
            "approval_policy": "never",
            "default_permissions": "arena",
            "permissions.arena.network.enabled": False,
            "project_doc_max_bytes": 0,
            "features.skip_host_skill_discovery": True,
            "web_search": "disabled",
            "developer_instructions": request["rules"],
            "mcp_servers.arm.command": mcp_cmd,
            "mcp_servers.arm.args": mcp[1:],
            "mcp_servers.arm.required": True,
            "mcp_servers.arm.tool_timeout_sec": request.get("tool_timeout_s", 60),
            "mcp_servers.arm.startup_timeout_sec": 25,
        }
        tools = (
            ["shell"]
            if review_schema
            else ["observe", "state", "move", "grip", "joints", "finish", "shell", "display_image"]
        )
        if request.get("exploring") and not review_schema:
            tools.remove("finish")
        cfg["mcp_servers.arm.enabled_tools"] = tools
        for tool in tools:
            cfg[f"mcp_servers.arm.tools.{tool}.approval_mode"] = "approve"
        for feature in (
            "goals",
            "shell_tool",
            "unified_exec",
            "view_image",
            "apps",
            "plugins",
            "hooks",
            "memories",
            "multi_agent",
            "multi_agent_v2",
            "browser_use",
            "computer_use",
            "image_generation",
            "js_repl",
            "code_mode",
            "shell_snapshot",
            "unbounded_connection_retries",
        ):
            cfg["features." + feature] = False
        if effort:
            cfg["model_reasoning_effort"] = effort
        args = [
            executable,
            "exec",
            "--ignore-user-config",
            "--ignore-rules",
            "--skip-git-repo-check",
            "--json",
            "--model",
            model,
            "-c",
            'permissions.arena.filesystem={":workspace_roots"="read"}',
        ]
        for key, val in cfg.items():
            args.extend(["-c", key + "=" + json.dumps(val)])
        if review_schema:
            args.extend(["--ephemeral", "--output-schema", str(review_schema)])
        if session:
            args.extend(["resume", session])
    elif request["provider"] == "claude":
        servers = {"mcpServers": {"arm": {"command": mcp_cmd, "args": mcp[1:]}}}
        args = [
            executable,
            "--restricted",
            "-p",
            "--model",
            model,
            "--output-format",
            "stream-json",
            "--verbose",
            "--tools",
            "",
            "--disable-slash-commands",
            "--strict-mcp-config",
            "--setting-sources",
            "",
            "--mcp-config",
            json.dumps(servers),
            "--permission-mode",
            "dontAsk",
            "--allowedTools",
            "mcp__arm",
            "--append-system-prompt",
            request["rules"],
        ]
        if effort:
            args.extend(["--effort", effort])
        if session:
            args.extend(["--resume", session])
        args.append("--")
    else:
        raise ValueError("Unsupported subscription harness")
    return [*args, request["message"]]


class FiveHourLimit(RuntimeError):
    """A subscription rejection, never a game result."""

    def __init__(self, reset_at):
        super().__init__("Claude five-hour subscription limit reached")
        self.reset_at = reset_at


class Events:
    """Consume CLI JSONL. Keep the session ID, quota resets and visible assistant messages."""

    def __init__(self, request, log, on_message=None):
        self.on_message = on_message
        self.request = request
        self.log = log
        self.buffer = bytearray()
        self.session = None
        self.done = False
        self.error = None
        self.reset_at = 0
        self.rejected = False

    def note_limit(self, info):
        # Keep just the reset deadline in the host process, outside the event log.
        if not isinstance(info, dict) or info.get("errorCode"):
            return
        if info.get("status") not in ("allowed_warning", "rejected"):
            return
        if info.get("rateLimitType") not in (None, "five_hour"):
            return
        # A rejection stays a rejection, whatever follows it and whatever its
        # timestamp. Without a usable reset time, result() waits the full window.
        if info["status"] == "rejected":
            self.rejected = True
        reset = info.get("resetsAt")
        if isinstance(reset, bool) or not isinstance(reset, (int, float)):
            return
        if reset > 1e12:
            reset /= 1000
        now = time.time()
        if now < reset <= now + 5 * 3600 + 300:
            self.reset_at = max(self.reset_at, reset)

    def feed(self, chunk):
        self.buffer.extend(chunk)
        if b"\n" not in chunk:
            if len(self.buffer) > 32 << 20:
                raise RuntimeError("Overlong harness event")
            return
        *events, self.buffer = self.buffer.split(b"\n")
        for line in events:
            try:
                item = json.loads(line)
            except (ValueError, UnicodeError):
                continue
            if not isinstance(item, dict):
                continue
            kind = item.get("type")
            if kind == "rate_limit_event" and self.request["provider"] == "claude":
                self.note_limit(item.get("rate_limit_info"))
            if kind == "thread.started" or (kind == "system" and item.get("subtype") == "init"):
                self.session = str(uuid.UUID(item.get("thread_id") or item["session_id"]))
                if self.request["session"] and self.session != self.request["session"]:
                    raise RuntimeError("Harness changed threads")
                if kind == "system" and item.get("model") != self.request["model"]:
                    raise RuntimeError("Unexpected Claude model")
                self.log(
                    "harness",
                    side=self.request["side"],
                    thread=self.session,
                    model=self.request["model"],
                )
            if (
                self.on_message
                and self.session
                and item.get("session_id", self.session) == self.session
                and (text := cli_text(self.request["provider"], item))
            ):
                self.on_message(text)
            if kind == "turn.completed":
                self.done = True
            if kind == "result" and not item.get("is_error") and item.get("subtype") == "success":
                self.done = self.session == item["session_id"]
            elif kind in ("turn.failed", "error", "result"):
                self.error = str(
                    item.get("error") or item.get("message") or item.get("result") or "failed"
                )[:450]

    def result(self, code, stderr):
        if code or not self.done or not self.session:
            # Some versions only emit the five-hour rejection as a final error.
            if self.request["provider"] == "claude" and (
                self.rejected or "hit your 5-hour limit" in (self.error or "").lower()
            ):
                raise FiveHourLimit(self.reset_at or time.time() + 5 * 3600)
            raise RuntimeError(
                "Subscription harness failed: " + (self.error or stderr[-1200:] or f"exit {code}")
            )
        return {"session": self.session}
