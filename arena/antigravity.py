"""Gemini API bridge for a networkless Antigravity CLI seat.

Request normalization and usage follow MathArena's Antigravity adapter.
Only the trusted host can attach credentials to a request.
"""

import json
import os
import shutil
from pathlib import Path

# Sent as Gemini's thinkingLevel. Other profile efforts fail at the first request.
EFFORTS = ("low", "medium", "high")


def executable():
    path = shutil.which("agy")
    if path and Path(path).resolve().name in ("snap", "snapd"):
        # Mount the actual executable, not the host's Snap launcher.
        path = "/snap/antigravity-cli/current/bin/agy"
    if not path or not os.access(path, os.X_OK):
        raise RuntimeError("Install the Antigravity CLI (agy)")
    return path


def request_body(payload, model, effort):
    if not isinstance(payload, dict) or payload.get("model", model) not in (model, f"models/{model}"):
        raise ValueError("Unexpected Gemini model")
    if not payload.get("contents") or payload.get("cachedContent") or payload.get("cached_content"):
        raise ValueError("Gemini requires local messages")
    for tool in payload.get("tools", []):
        if set(tool) - {"functionDeclarations", "function_declarations"}:
            raise ValueError("Only local function declarations are allowed")

    def check(data):
        if isinstance(data, dict):
            for key, value in data.items():
                if key in ("fileData", "file_data", "fileUri", "file_uri"):
                    raise ValueError("Only inline media allowed")
                check(value)
        elif isinstance(data, list):
            for value in data:
                check(value)

    check(payload)
    for content in payload["contents"]:
        parts = content.get("parts", [])
        # Signed function calls retain their own signature. The CLI may copy
        # signatures to accompanying text, which Gemini rejects on replay.
        if any("functionCall" in p and p.get("thoughtSignature") for p in parts):
            for part in parts:
                if "text" in part and "functionCall" not in part:
                    part.pop("thoughtSignature", None)
    if effort:
        if effort not in EFFORTS:
            raise ValueError("Unsupported Gemini effort")
        config = payload.setdefault("generationConfig", {}).setdefault("thinkingConfig", {})
        config.pop("thinkingBudget", None)
        config.update(thinkingLevel=effort.upper(), includeThoughts=True)
    return json.dumps(payload, allow_nan=False).encode()
