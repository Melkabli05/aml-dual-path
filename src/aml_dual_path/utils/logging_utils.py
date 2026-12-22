"""Structured (key=value) logging shared by library code and CLI scripts."""

from __future__ import annotations

import logging
import sys

LOG_FORMAT = "%(asctime)s level=%(levelname)s logger=%(name)s msg=%(message)s"


def configure_logging(level: int = logging.INFO) -> None:
    """Install a single stderr handler with a parseable key=value format (idempotent)."""
    root = logging.getLogger()
    if any(getattr(h, "_aml_handler", False) for h in root.handlers):
        root.setLevel(level)
        return
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter(LOG_FORMAT))
    handler._aml_handler = True  # type: ignore[attr-defined]
    root.addHandler(handler)
    root.setLevel(level)


def kv(**fields: object) -> str:
    """Render ``key=value`` pairs for log messages: ``log.info(kv(model="M1", seed=42))``."""
    return " ".join(f"{k}={v}" for k, v in fields.items())
