"""Runs inside the networkless seat. No API keys or simulator code live here."""

import json
import os
import select
import signal
import socket
import socketserver
import subprocess
import sys
import threading
import uuid
from pathlib import Path


class Relay(socketserver.BaseRequestHandler):
    def handle(self):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as upstream:
            upstream.connect("/link/inference")
            pair = [self.request, upstream]
            while True:
                sockets, _, _ = select.select(pair, [], [], 300)
                if not sockets:
                    return
                for s in sockets:
                    data = s.recv(65536)
                    if not data:
                        return
                    pair[1 - pair.index(s)].sendall(data)


def arm_args(turn):
    return ["/opt/mcp_stdio.py"] + (["--exploration"] if turn.get("exploring") else [])


def codex(turn, url):
    os.environ["ARENA_STUB"] = "local"
    cfg = {
        "model_provider": "arena",
        "model_providers.arena.name": "Arena",
        "model_providers.arena.base_url": url + "/v1",
        "model_providers.arena.env_key": "ARENA_STUB",
        "model_providers.arena.wire_api": "responses",
        "model_providers.arena.supports_websockets": False,
        "model_providers.arena.request_max_retries": 1,
        "model_providers.arena.stream_max_retries": 1,
        "mcp_servers.arm.command": sys.executable,
        "mcp_servers.arm.args": arm_args(turn),
        "mcp_servers.arm.required": True,
        "mcp_servers.arm.tool_timeout_sec": turn["tool_timeout_s"],
        "web_search": "disabled",
        "features.multi_agent": False,
        "features.multi_agent_v2": False,
        "developer_instructions": turn["rules"],
    }
    if turn.get("effort"):
        cfg["model_reasoning_effort"] = turn["effort"]
    args = ["/opt/codex", "exec"]
    if turn["session"]:
        args += ["resume"]
    args += ["--json", "--dangerously-bypass-approvals-and-sandbox", "--model", turn["model"]]
    for k, v in cfg.items():
        args += ["-c", k + "=" + json.dumps(v)]
    if turn["session"]:
        args += [turn["session"]]
    return [*args, turn["message"]]


def claude(turn, url):
    os.environ["MCP_TOOL_TIMEOUT"] = str(1000 * turn["tool_timeout_s"])
    # Otherwise Claude Code drops a call after 30 silent minutes. Zero turns this off.
    os.environ["CLAUDE_CODE_MCP_TOOL_IDLE_TIMEOUT"] = "0"
    os.environ.update(
        ANTHROPIC_BASE_URL=url,
        ANTHROPIC_API_KEY="local",
        CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",
        DISABLE_AUTOUPDATER="1",
        DISABLE_TELEMETRY="1",
    )
    config = {"mcpServers": {"arm": {"command": sys.executable, "args": arm_args(turn)}}}
    args = [
        "/opt/claude",
        "-p",
        "--model",
        turn["model"],
        "--output-format",
        "stream-json",
        "--verbose",
        "--permission-mode",
        "bypassPermissions",
        "--strict-mcp-config",
        "--setting-sources",
        "",
        "--mcp-config",
        json.dumps(config),
        "--append-system-prompt",
        turn["rules"],
        "--tools",
        "Read,Write,Edit,Glob,Grep,Bash",
    ]
    if turn.get("effort"):
        args += ["--effort", turn["effort"]]
    if turn["session"]:
        args += ["--resume", turn["session"]]
    return [*args, "--", turn["message"]]


def muse(turn, url):
    os.environ.update(META_API_KEY="arena-local", MUSE_NO_AUTO_UPDATE="1")
    # Muse Code reads project rules from the trusted disposable workspace.
    if not turn["session"]:
        Path("AGENTS.md").write_text(turn["rules"])
    settings = Path.home() / ".config/muse/settings.json"
    settings.parent.mkdir(parents=True, exist_ok=True)
    arm = {
        "transport": "stdio",
        "command": sys.executable,
        "args": arm_args(turn),
        "tool_timeout_sec": turn["tool_timeout_s"],
    }
    config = {
        "schema_version": 1,
        "mcp_servers": {"arm": arm},
        "run": {
            "toolset": [
                "bash",
                "bash_input",
                "work_list",
                "work_status",
                "work_stop",
                "read_file",
                "search",
                "write_file",
                "edit_file",
                "mcp__arm__*",
            ]
        },
        "agents": {"execution_capacity": 1},
        "tools": {"web_search": {"mode": "off"}, "web_fetch": {"enabled": False}},
        "telemetry": {"enabled": False},
        "contributor_mode_enabled": False,
    }
    settings.write_text(json.dumps(config))
    return [
        "/opt/muse",
        "exec",
        "--json",
        "--model",
        turn["model"],
        "--reasoning-effort",
        turn["effort"],
        "--base-url",
        url + "/v1",
        "--session-id",
        turn["session"] or str(uuid.uuid4()),
        "--disable-web-tools",
        "--disable-reminders",
        "--disable-request-user-input",
        "--no-foreign-personal-context",
        "--yolo",
        "--",
        turn["message"],
    ]


def antigravity(turn, url):
    # Only a placeholder reaches the player. The host proxy owns the Google key.
    os.environ.update(
        GEMINI_API_KEY="arena-local", GOOGLE_GEMINI_BASE_URL=url, GOMAXPROCS="1", GOMEMLIMIT="960MiB"
    )
    home = Path.home() / ".gemini"
    settings = home / "antigravity-cli/settings.json"
    settings.parent.mkdir(parents=True, exist_ok=True)
    settings.write_text(
        json.dumps(
            dict(
                modelProvider="gemini",
                enableTelemetry=False,
                showTips=False,
                showFeedbackSurvey=False,
                allowNonWorkspaceAccess=True,
            )
        )
    )
    config = home / "config"
    agent = config / "agents/arena/agent.md"
    agent.parent.mkdir(parents=True, exist_ok=True)
    # Antigravity drops a call after 180 seconds by default.
    server = {
        "command": sys.executable,
        "args": arm_args(turn),
        "timeoutSeconds": turn["tool_timeout_s"],
    }
    (config / "mcp_config.json").write_text(json.dumps({"mcpServers": {"arm": server}}))
    agent.write_text(
        """---
name: arena
description: Embodied Chess Arena player.
tools: [view_file, write_to_file, replace_file_content, multi_replace_file_content, list_dir, find_by_name, grep_search, run_command]
mainAgent: true
subagent: false
model: inherit
commandExecutionPolicy: eager
mcpServers:
  - name: arm
skills: []
plugins: []
---

"""
        + turn["rules"]
        + "\n"
    )
    args = [
        "/opt/antigravity",
        "--output-format",
        "stream-json",
        "--model",
        turn["model"],
        "--disable-slash-commands",
        "--agent",
        "arena",
        "--mode",
        "accept-edits",
        "--dangerously-skip-permissions",
        "--print-timeout",
        "24h",
    ]
    if turn.get("effort"):
        args += ["--effort", turn["effort"]]
    if turn["session"]:
        args += ["--conversation", turn["session"]]
    return [*args, "--prompt", turn["message"]]


def end_exploration():
    """Stop leftover practice clients in this disposable seat's private PID namespace."""
    if (
        not Path("/opt/entry.py").samefile(__file__)
        or Path("/proc/1/cmdline").read_bytes() != b"tini\0--\0sleep\0infinity\0"
    ):
        raise RuntimeError("Expected the arena seat supervisor")
    # The initial sleep is tini's first child. Leave both alive to retain /play.
    sleeper = min(map(int, Path("/proc/1/task/1/children").read_text().split()))
    if Path(f"/proc/{sleeper}/cmdline").read_bytes() != b"sleep\0infinity\0":
        raise RuntimeError("Missing arena seat keeper")
    for proc in Path("/proc").glob("[0-9]*"):
        pid = int(proc.name)
        if pid not in (1, sleeper, os.getpid()):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def interrupt_on_flag(proc):
    # The CLI has its own stdin. The host sends Ctrl-C here only after closing
    # the arm and inference sockets, so the CLI can flush completed tool results.
    if os.read(sys.stdin.fileno(), 1) == b"\x03":
        proc.send_signal(signal.SIGINT)


def main():
    turn = json.loads(sys.stdin.buffer.readline())
    if not turn["session"] and sorted(os.listdir(".")) != [".git"]:
        raise RuntimeError("Expected an empty Git repository")
    if turn["provider"] == "demo":
        from demo import play

        play(turn)
        return
    with socketserver.ThreadingTCPServer(("127.0.0.1", 0), Relay) as server:
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_address[1]}"
        harness = {"codex": codex, "claude": claude, "antigravity": antigravity, "muse": muse}
        cmd = harness[turn["provider"]](turn, url)
        # This process lives under the container's unprivileged UID. Its only
        # writable storage is the private in-memory volume and temporary space.
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True)
        if turn.get("exploring") and turn["provider"] == "claude":
            threading.Thread(target=interrupt_on_flag, args=(proc,), daemon=True).start()
        session = None
        completed = False
        for line in proc.stdout:
            try:
                item = json.loads(line)
            except ValueError:
                continue
            if turn["provider"] == "muse":
                stream = item.get("stream", {})
                if stream.get("kind") != "session":
                    continue
                kind = item.get("payload_type")
                if kind == "session.run.linked" and session is None:
                    session = stream["id"]
                    print(json.dumps({"session": session}), flush=True)
                if kind == "run.terminal.completed" and stream["id"] == session:
                    completed = True
                continue
            if turn["provider"] == "antigravity":
                kind = item.get("event")
                data = item.get(kind) or item
                if kind == "init" and not session:
                    session = data.get("conversation_id") or item.get("conversation_id")
                    print(json.dumps({"session": session}), flush=True)
                if kind == "result":
                    completed = data.get("status", "").upper() == "SUCCESS"
                continue
            typ = item.get("type")
            if typ == "thread.started" or (typ == "system" and item.get("subtype") == "init"):
                if session is None:
                    session = item.get("thread_id") or item["session_id"]
                    # Report only the resume token, even if practice later times out.
                    print(json.dumps({"session": session}), flush=True)
            if typ == "turn.completed":
                completed = True
            if typ == "result" and not item.get("is_error") and item.get("subtype") == "success":
                completed = session == item["session_id"]
            elif typ in ("turn.failed", "error", "result"):
                print(
                    str(item.get("error", item.get("message", item.get("result", "failed"))))[:500],
                    file=sys.stderr,
                )
        if proc.wait() or not completed or not session:
            raise RuntimeError("Harness did not complete its turn")


if __name__ == "__main__":
    if sys.argv[1:] == ["--end-exploration"]:
        end_exploration()
    else:
        main()
