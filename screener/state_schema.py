"""One current state schema: initialize empty state, reject incompatible state.

No conversion, deletion or imports of a previous runtime state are supported.
"""
from pathlib import Path
import json
import os
import tempfile

SCHEMA_FILE = "state_schema.json"
SCHEMA = {"application": "screener", "state_schema": "1.2", "candidate_partition": "UTC_HOUR", "decision_partition":"UTC_HOUR", "rejection_partition":"UTC_HOUR"}


def ensure_state_schema(directory: Path, *, create: bool) -> None:
    directory = Path(directory)
    marker = directory / SCHEMA_FILE
    if marker.is_file():
        try:
            actual = json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError("Invalid Screener state schema marker; state untouched") from exc
        if actual != SCHEMA:
            raise ValueError("Incompatible Screener state schema; use a new empty data directory")
        return
    if directory.exists() and any(
        p.is_file() and p.stat().st_size != 0
        for p in directory.rglob("*")
        if p.name != ".gitkeep"
    ):
        raise ValueError("Screener state schema marker missing in non-empty data directory; use a new empty directory; existing state untouched")
    if not create:
        return
    directory.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".schema-", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(SCHEMA, stream, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, marker)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    ensure_state_schema(args.data_dir, create=False)
    print("Screener state schema check: OK")


if __name__ == "__main__":
    main()
