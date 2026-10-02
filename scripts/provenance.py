"""Deterministic provenance helpers for simulation run manifests."""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path
from typing import Iterable


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_records(root: Path, paths: Iterable[Path]) -> list[dict[str, object]]:
    records = []
    for path in sorted(paths, key=lambda item: item.relative_to(root).as_posix()):
        if not path.is_file():
            continue
        records.append(
            {
                "path": path.relative_to(root).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return records


def tree_file_records(
    root: Path,
    *,
    excluded_relative_paths: Iterable[str] = (),
) -> list[dict[str, object]]:
    excluded = set(excluded_relative_paths)
    if not root.exists():
        return []
    paths = [
        path
        for path in root.rglob("*")
        if path.is_file() and path.relative_to(root).as_posix() not in excluded
    ]
    return file_records(root, paths)


def concatenated_checksum_manifest_hash(records: Iterable[dict[str, object]]) -> str:
    lines = [f"{record['sha256']}  {record['path']}\n" for record in records]
    return hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()


def _git_bytes(repo_root: Path, *args: str) -> bytes:
    completed = subprocess.run(
        ["git", "-C", str(repo_root), *args],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return completed.stdout


def git_repository_snapshot(repo_root: Path) -> dict[str, object]:
    try:
        head = _git_bytes(repo_root, "rev-parse", "HEAD").decode("ascii").strip()
        status = _git_bytes(
            repo_root,
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
        )
        tracked_diff = _git_bytes(
            repo_root,
            "diff",
            "--binary",
            "--no-ext-diff",
            "--no-textconv",
            "HEAD",
            "--",
            ".",
        )
        untracked = _git_bytes(
            repo_root,
            "ls-files",
            "--others",
            "--exclude-standard",
            "-z",
        ).split(b"\0")
    except (OSError, subprocess.CalledProcessError, UnicodeDecodeError) as exc:
        return {"available": False, "error_type": type(exc).__name__}

    untracked_digest = hashlib.sha256()
    untracked_count = 0
    for raw_path in sorted(path for path in untracked if path):
        path = repo_root / os.fsdecode(raw_path)
        if path.is_symlink():
            content_hash = hashlib.sha256(os.readlink(path).encode("utf-8")).hexdigest()
        elif path.is_file():
            content_hash = sha256_file(path)
        else:
            continue
        untracked_count += 1
        untracked_digest.update(raw_path)
        untracked_digest.update(b"\0")
        untracked_digest.update(content_hash.encode("ascii"))
        untracked_digest.update(b"\0")

    return {
        "available": True,
        "head_commit": head,
        "dirty": bool(status),
        "status_sha256": hashlib.sha256(status).hexdigest(),
        "tracked_diff_sha256": hashlib.sha256(tracked_diff).hexdigest(),
        "untracked_file_count": untracked_count,
        "untracked_files_sha256": untracked_digest.hexdigest(),
        "privacy_note": "Dirty-state fingerprints omit path names and file contents.",
    }
