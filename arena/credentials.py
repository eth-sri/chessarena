"""Host-side settings from .env or the environment. The .env file is never evaluated or exported."""

import os
import re
from pathlib import Path

ENV = Path(__file__).resolve().parents[1] / ".env"


def read(name):
    if ENV.is_file():
        for line in ENV.read_text().splitlines():
            match = re.fullmatch(
                rf"""\s*(?:export\s+)?{re.escape(name)}\s*=\s*(["']?)([^\s"'#]+)\1\s*(?:#.*)?""",
                line,
            )
            if match:
                return match[2]
    value = os.environ.get(name)
    if not value:
        raise ValueError(f"Set {name} in .env or the environment")
    return value
