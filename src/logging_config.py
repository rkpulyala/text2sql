import logging
import os
from typing import Optional


_DEFAULT_FORMAT = "%(asctime)s %(levelname)s [%(name)s] (rid=%(request_id)s) %(message)s%(extra)s"
_DEFAULT_DATEFMT = "%Y-%m-%d %H:%M:%S"


class ContextFormatter(logging.Formatter):
    """Formatter that appends any extra= fields to the log line and tolerates missing request_id."""
    STANDARD_ATTRS = {
        "name",
        "msg",
        "args",
        "levelname",
        "levelno",
        "pathname",
        "filename",
        "module",
        "exc_info",
        "exc_text",
        "stack_info",
        "lineno",
        "funcName",
        "created",
        "msecs",
        "relativeCreated",
        "thread",
        "threadName",
        "processName",
        "process",
        "message",
        "asctime",
    }

    def __init__(self, fmt: str, datefmt: Optional[str] = None, max_field_len: int = 300):
        super().__init__(fmt=fmt, datefmt=datefmt)
        self.max_field_len = max_field_len

    def _safe_val(self, v):
        try:
            s = str(v)
        except Exception:
            s = repr(v)
        if len(s) > self.max_field_len:
            return s[: self.max_field_len] + "...(+truncated)"
        return s

    def format(self, record: logging.LogRecord) -> str:
        # Ensure request_id exists to avoid KeyError if other libs log without it
        if not hasattr(record, "request_id"):
            setattr(record, "request_id", "-")

        # Build an 'extra' string from any non-standard attributes (excluding request_id itself)
        extras = []
        for k, v in record.__dict__.items():
            if k in self.STANDARD_ATTRS or k == "request_id":
                continue
            # Skip internal/private attributes
            if k.startswith("_"):
                continue
            extras.append(f"{k}={self._safe_val(v)}")
        # Inject 'extra' into the record for use in format string
        if extras:
            record.extra = " | " + " ".join(extras)
        else:
            record.extra = ""

        return super().format(record)


class _RequestLogger(logging.LoggerAdapter):
    """LoggerAdapter that ensures 'request_id' is always present in log records."""
    def __init__(self, logger: logging.Logger, request_id: Optional[str] = None):
        super().__init__(logger, {})
        self._request_id = request_id or "-"

    def process(self, msg, kwargs):
        extra = kwargs.get("extra") or {}
        # ensure request_id is present
        if "request_id" not in extra:
            extra["request_id"] = self._request_id
        kwargs["extra"] = extra
        return msg, kwargs


def setup_logging(level: Optional[str] = None) -> None:
    """Initialize global logging configuration once."""
    if getattr(setup_logging, "_initialized", False):
        return

    level_name = (level or os.getenv("LOG_LEVEL") or "INFO").upper()
    try:
        log_level = getattr(logging, level_name, logging.INFO)
    except Exception:
        log_level = logging.INFO

    root = logging.getLogger()
    if not root.handlers:
        # Fresh configuration
        handler = logging.StreamHandler()
        handler.setLevel(log_level)
        handler.setFormatter(ContextFormatter(_DEFAULT_FORMAT, _DEFAULT_DATEFMT))
        root.addHandler(handler)
        root.setLevel(log_level)
    else:
        # Update existing handlers to use our ContextFormatter and level
        for h in root.handlers:
            try:
                h.setFormatter(ContextFormatter(_DEFAULT_FORMAT, _DEFAULT_DATEFMT))
                h.setLevel(log_level)
            except Exception:
                pass
        root.setLevel(log_level)

    # Quiet noisy libraries by default
    for noisy in ("httpx", "urllib3", "asyncio", "langchain", "langgraph", "google"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    setup_logging._initialized = True  # type: ignore[attr-defined]


def get_logger(name: str, request_id: Optional[str] = None) -> _RequestLogger:
    """Return a logger adapter that injects request_id into records."""
    base = logging.getLogger(name)
    return _RequestLogger(base, request_id=request_id)
