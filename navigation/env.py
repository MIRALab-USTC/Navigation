"""Minimal .env loader; existing process environment variables take precedence."""
from __future__ import annotations

import os
from pathlib import Path


def load_dotenv(path: str | Path) -> None:
    path = Path(path)
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        else:
            # Allow comments after unquoted values. Quoted values may contain '#'.
            value = value.split(" #", 1)[0].rstrip()
        os.environ.setdefault(key, value)
