"""Validate staged state blob sizes before the existing Git commit/push."""
from __future__ import annotations
import subprocess

MAX_GITHUB_BLOB = 100 * 1024 * 1024


def check() -> int:
    names = subprocess.check_output(["git", "diff", "--cached", "--name-only",
                                     "--diff-filter=AM", "--no-renames", "-z", "--", "data"])
    oversized = []
    for raw in names.split(b"\0"):
        if not raw:
            continue
        path = raw.decode("utf-8")
        size = int(subprocess.check_output(["git", "cat-file", "-s", ":" + path]))
        if size > MAX_GITHUB_BLOB:
            oversized.append((path, size))
    for path, size in oversized:
        print(f"::error::Oversized staged state: {path} ({size} bytes); manual state recovery required")
    return int(bool(oversized))


if __name__ == "__main__":
    raise SystemExit(check())
