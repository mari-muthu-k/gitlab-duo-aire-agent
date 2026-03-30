"""
Structured JSON logging — replaces bare print() calls in the original code.
GCP Cloud Logging ingests this natively.
"""
from __future__ import annotations
import logging, sys
from config.settings import settings


def configure_logging() -> None:
    """Call once at application startup (in lifespan)."""
    try:
        from pythonjsonlogger import jsonlogger
        handler = logging.StreamHandler(sys.stdout)
        formatter = jsonlogger.JsonFormatter(
            fmt="%(asctime)s %(name)s %(levelname)s %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S",
            rename_fields={"asctime": "timestamp", "levelname": "severity"},
        )
        handler.setFormatter(formatter)
    except ImportError:
        handler = logging.StreamHandler(sys.stdout)

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(settings.log_level)

    for noisy in ("httpx", "httpcore", "urllib3", "google.auth"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
