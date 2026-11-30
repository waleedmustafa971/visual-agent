"""Logging with secret redaction."""
from __future__ import annotations
import logging, os, re

class SecretRedactionFilter(logging.Filter):
    def filter(self, record):
        msg = record.getMessage()
        key = os.environ.get("MUSE_API_KEY")
        if key:
            msg = msg.replace(key, "[REDACTED]")
        msg = re.sub(r"(?i)(api[_-]?key\s*[:=]\s*)\S+", r"\1[REDACTED]", msg)
        record.msg, record.args = msg, ()
        return True

def setup_logging(level: str = "INFO", log_file: str | None = "visual_agent.log") -> logging.Logger:
    logger = logging.getLogger("visual_agent")
    logger.setLevel(getattr(logging, str(level).upper(), logging.INFO))
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    filt = SecretRedactionFilter()
    sh = logging.StreamHandler(); sh.setFormatter(fmt); sh.addFilter(filt); logger.addHandler(sh)
    if log_file:
        fh = logging.FileHandler(log_file, encoding="utf-8"); fh.setFormatter(fmt); fh.addFilter(filt); logger.addHandler(fh)
    logger.propagate = False
    return logger
