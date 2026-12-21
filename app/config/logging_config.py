from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any


_SECRET_ASSIGNMENT = re.compile(
    r"(?i)\b(api[_ -]?key|authorization|password|passwd|secret|"
    r"access[_ -]?token|refresh[_ -]?token)\b(\s*[:=]\s*)"
    r"(?:bearer\s+)?(?:\"[^\"\r\n]*\"|'[^'\r\n]*'|[^\s,;]+)"
)
_BEARER_TOKEN = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]+=*")
_COMMON_TOKEN = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9_]{20,}|"
    r"xox[baprs]-[A-Za-z0-9-]{16,}|AKIA[0-9A-Z]{16})\b"
)
_PRIVATE_PAYLOAD_KEY = re.compile(
    r"(?i)(?:form[_ -]?draft|draft[_ -]?(?:value|data)|memory|"
    r"screenshot|audio|image|credential|api[_ -]?key|password|token|authorization)"
)


def _contains_private_payload(value: Any) -> bool:
    if isinstance(value, (bytes, bytearray, memoryview)):
        return True
    if isinstance(value, Mapping):
        return any(
            _PRIVATE_PAYLOAD_KEY.search(str(key))
            or _contains_private_payload(item)
            for key, item in value.items()
        )
    if isinstance(value, (tuple, list, set)):
        return any(_contains_private_payload(item) for item in value)
    return False


class SensitiveDataFilter(logging.Filter):
    """Redacts known credentials and omits explicitly private or binary payloads."""

    def filter(self, record: logging.LogRecord) -> bool:
        if _contains_private_payload(record.msg) or _contains_private_payload(record.args):
            record.msg = "[sensitive or binary payload omitted]"
            record.args = ()
            return True
        try:
            message = record.getMessage()
        except (TypeError, ValueError):
            record.msg = "[unformattable log record omitted]"
            record.args = ()
            return True

        message = _SECRET_ASSIGNMENT.sub(r"\1\2[REDACTED]", message)
        message = _BEARER_TOKEN.sub("Bearer [REDACTED]", message)
        message = _COMMON_TOKEN.sub("[REDACTED]", message)
        record.msg = message
        record.args = ()
        return True


def configure_logging(
    log_level: str = "INFO",
    log_dir: str | Path | None = None,
) -> logging.Logger:
    if log_dir is None or not str(log_dir).strip():
        from app.config.settings import get_settings

        log_dir = get_settings().log_dir

    logger = logging.getLogger("jarvis")
    logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))
    logger.propagate = False

    log_path = Path(log_dir).expanduser().resolve()
    existing_file_handlers = [
        handler
        for handler in logger.handlers
        if isinstance(handler, logging.FileHandler)
        and getattr(handler, "_jarvis_managed", False)
    ]
    if existing_file_handlers and Path(
        existing_file_handlers[0].baseFilename
    ).parent != log_path:
        for handler in list(logger.handlers):
            if getattr(handler, "_jarvis_managed", False):
                logger.removeHandler(handler)
                handler.close()

    for handler in logger.handlers:
        if not any(isinstance(item, SensitiveDataFilter) for item in handler.filters):
            handler.addFilter(SensitiveDataFilter())
    if logger.handlers:
        return logger

    log_path.mkdir(parents=True, exist_ok=True)

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(log_path / "jarvis.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    file_handler.addFilter(SensitiveDataFilter())
    file_handler._jarvis_managed = True
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    stream_handler.addFilter(SensitiveDataFilter())
    stream_handler._jarvis_managed = True
    logger.addHandler(stream_handler)

    return logger
