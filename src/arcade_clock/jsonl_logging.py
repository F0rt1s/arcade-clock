"""Structured JSONL logging: every record is one JSON object per line.

Attach structured fields to an event via ``extra``:

    logging.getLogger("clock.pong").info(
        "scoring_event", extra={"side": "minutes", "score": 37}
    )
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime
from pathlib import Path

# Attribute names every LogRecord carries; anything else came in via `extra`.
_RESERVED = frozenset(
    logging.LogRecord("", 0, "", 0, "", (), None).__dict__
) | {"message", "asctime", "taskName"}

_JSONL_MARKER = "_arcade_clock_jsonl"


class JsonlFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "ts": datetime.fromtimestamp(record.created)
            .astimezone()
            .isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in _RESERVED and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def setup_logging(
    level: str = "INFO",
    stream=None,
    file_path: str | Path | None = None,
) -> None:
    """Configure the root logger with JSONL handlers.

    Idempotent: repeated calls replace previously installed JSONL handlers
    instead of stacking them.
    """
    root = logging.getLogger()
    for handler in [h for h in root.handlers if getattr(h, _JSONL_MARKER, False)]:
        root.removeHandler(handler)
        handler.close()

    handlers: list[logging.Handler] = [logging.StreamHandler(stream or sys.stdout)]
    if file_path is not None:
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(path, encoding="utf-8"))

    formatter = JsonlFormatter()
    for handler in handlers:
        handler.setFormatter(formatter)
        setattr(handler, _JSONL_MARKER, True)
        root.addHandler(handler)
    root.setLevel(level)
