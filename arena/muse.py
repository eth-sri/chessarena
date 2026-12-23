"""Meta's native Muse Code binary and the single model exposed to its offline seat."""

import os
import shutil
from pathlib import Path

from .usage import MUSE_WONDER

CLI_MODEL = "muse-wonder-1.0"
INSTALL = Path(__file__).resolve().parents[1] / ".tools/muse-code"


def validate(model, endpoint):
    if endpoint != "gateway" or model != MUSE_WONDER:
        raise ValueError(f"Muse Code requires {MUSE_WONDER} with endpoint: gateway")


def prepare(payload, model, effort):
    """Keep tool identifiers consistent between Bifrost and Muse's session history."""
    payload["model"] = model
    payload.pop("reasoning_effort", None)
    payload.pop("output_config", None)
    payload.setdefault("reasoning", {})["effort"] = effort
    if "tools" not in payload:
        return
    # Bifrost returns name=state and namespace=mcp__arm separately. Muse Code
    # dispatches on name alone, treating a bare name as a built-in muse tool.
    functions = []
    for group in payload["tools"]:
        if group.get("type") != "namespace" or group.get("name") not in ("muse", "mcp__arm"):
            raise ValueError("Expected a Muse Code tool namespace")
        for tool in group.get("tools", []):
            if tool.get("type") != "function" or not isinstance(tool.get("name"), str):
                raise ValueError("Expected a local Muse Code function")
            functions.append(dict(tool, name=group["name"] + "." + tool["name"]))
    payload["tools"] = functions


def executable():
    # The installer puts a self-updating shell launcher next to the versioned
    # binary. Only mount the latter into the offline container.
    candidates = [INSTALL / "muse"]
    if path := shutil.which("muse"):
        candidates.append(Path(path).resolve())
    for path in candidates:
        version = path.with_name(".muse-version")
        if version.is_file():
            path = path.with_name("muse-bin-" + version.read_text().strip())
        if path.is_file() and os.access(path, os.X_OK):
            with path.open("rb") as stream:
                if stream.read(4) == b"\x7fELF":
                    return path
    raise RuntimeError("Install Muse Code in .tools/muse-code as described in README.md")
