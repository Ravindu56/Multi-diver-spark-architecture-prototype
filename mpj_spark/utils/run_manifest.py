"""run_manifest.json: what one run was, so its result files can be traced later."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path

MANIFEST_NAME = "run_manifest.json"


def code_revision() -> str:
    """Commit of the running code: MPJ_GIT_COMMIT (set in the image), else git, else unknown."""
    env = os.environ.get("MPJ_GIT_COMMIT", "").strip()
    if env and env != "unknown":
        return env
    try:
        out = subprocess.run(
            ["git", "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return out.stdout.strip() or "unknown"


def describe_dataset(path: str) -> dict:
    """Size, MD5 (as recorded by stage_datasets.sh) and non-blank line count, in one read."""
    digest = hashlib.md5(usedforsecurity=False)
    lines = 0
    with open(path, "rb") as f:
        for line in f:
            digest.update(line)
            if line.strip():
                lines += 1
    return {
        "path": os.path.abspath(path),
        "size_bytes": os.path.getsize(path),
        "md5": digest.hexdigest(),
        "input_rows": lines,
    }


def write_run_manifest(
    results_dir: str,
    *,
    app: str,
    sync_mode: str | None,
    input_file: str,
    num_drivers: int,
    params: dict,
    rows_used: int | None = None,
) -> str:
    """Write the manifest and return its path.

    ``dropped_rows`` is every non-blank input line that no driver trained on, so it
    includes a header line. It is null when the workload does not count rows.
    """
    dataset = describe_dataset(input_file)
    manifest = {
        "written_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "code_revision": code_revision(),
        "app": app,
        "sync_mode": sync_mode,
        "num_drivers": num_drivers,
        "params": params,
        "dataset": dataset,
        "rows_used": rows_used,
        "dropped_rows": None if rows_used is None else dataset["input_rows"] - rows_used,
    }
    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, MANIFEST_NAME)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    return path
