"""Coinalyze perpetual-market screener and Telegram observer."""
from pathlib import Path
import re


def _read_version(path: Path) -> str:
    """One release identity shared by CLI, Telegram, API headers and journals."""
    try:
        text = path.read_text(encoding="ascii")
    except (OSError, UnicodeError) as exc:
        raise RuntimeError("Missing or unreadable root VERSION file") from exc
    # One explicit version, with optional terminal newline; never guess a version.
    if not re.fullmatch(r"screener-v(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*))?\n?", text):
        raise RuntimeError("Invalid root VERSION file; expected screener-vMAJOR.MINOR[.PATCH]")
    return text.rstrip("\n")


VERSION = _read_version(Path(__file__).resolve().parents[1] / "VERSION")
