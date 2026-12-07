"""Standalone manifest utilities for the Paper 1 verification archive."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import platform
import sys
from pathlib import Path
from typing import Any

STATUSES = {"active", "used", "superseded", "dead-end"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def input_key(command: str, input_hashes: dict[str, str]) -> str:
    blob = json.dumps({"command": command, "inputs": input_hashes}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def write_manifest(
    run_dir: Path,
    *,
    project: str,
    track: str,
    command: str,
    seed: int | None,
    summary: dict[str, Any],
    repo_root: Path | None = None,
    question: str | None = None,
    inputs: list[str | Path] | None = None,
    claims: list[str] | None = None,
    status: str = "active",
) -> Path:
    if status not in STATUSES:
        raise ValueError(f"status must be one of {sorted(STATUSES)}")
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    input_hashes = {str(Path(x)): sha256_file(Path(x)) for x in (inputs or [])}
    payload = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "project": project,
        "track": track,
        "command": command,
        "seed": seed,
        "git_commit": "standalone",
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "question": question,
        "inputs": input_hashes,
        "input_key": input_key(command, input_hashes),
        "claims": claims or [],
        "status": status,
        "summary": summary,
    }
    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    return manifest_path
