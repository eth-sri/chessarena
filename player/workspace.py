"""Subscription seats run this MCP extension only inside the offline player container."""

import base64
import io
import os
import signal
import subprocess
import tempfile
from pathlib import Path

from mcp_stdio import tool

REPO = Path("/play/repo")
# The arena owns the player's deadline, including time spent waiting on arm
# calls. Only the separate, read-only review container has no chess clock.
SHELL_TIMEOUT = 45 if os.environ.get("ARENA_REVIEW") == "1" else None
TOOLS = [
    tool(
        "shell",
        "Run a shell command in your persistent offline Git repository at /play/repo. "
        "Use Python, NumPy, Pillow, git and the local MCP client. Each call starts a fresh shell. "
        "Output is capped at 32 KiB. "
        + (
            "Timeout is 45 seconds."
            if SHELL_TIMEOUT
            else "Your practice or game clock runs throughout."
        ),
        ["command"],
        command={"type": "string"},
    ),
    tool(
        "display_image",
        "Display a PNG or JPEG you created in your offline repository.",
        ["path"],
        path={"type": "string"},
    ),
]


def run(name, args):
    if name == "display_image":
        from PIL import Image

        path = Path(args["path"]).resolve()
        if not path.is_relative_to(REPO) or not path.is_file():
            raise ValueError("Expected an image in /play/repo")
        try:
            with Image.open(path, formats=("PNG", "JPEG")) as im:
                im.thumbnail((1536, 1536))
                buf = io.BytesIO()
                im.convert("RGB").save(buf, "JPEG", quality=93)
        except Exception as exc:
            # Pillow has its own errors, such as DecompressionBombError. A bad
            # file is a tool error. It must never stop this server.
            raise ValueError(f"Cannot display this image ({type(exc).__name__})") from exc
        return {
            "type": "image",
            "mimeType": "image/jpeg",
            "data": base64.b64encode(buf.getvalue()).decode(),
        }

    with tempfile.TemporaryFile() as f:
        proc = subprocess.Popen(
            ["/bin/sh", "-c", args["command"]],
            stdin=subprocess.DEVNULL,
            stdout=f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            status = str(proc.wait(timeout=SHELL_TIMEOUT))
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            status = "timed out"
        f.seek(0)
        data = f.read(32769)
    suffix = "\n[output truncated]" if len(data) > 32768 else ""
    return {"type": "text", "text": f"Exit {status}\n" + data[:32768].decode(errors="replace") + suffix}
