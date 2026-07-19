"""Logging setup. Replaces the scattered print/cprint calls from the original code."""
from __future__ import annotations

import logging
import sys
from pathlib import Path


def setup_logger(
    name: str = "muavugv",
    level: int = logging.INFO,
    log_file: str | Path | None = None,
) -> logging.Logger:
    """Get a configured logger.

    Usage:
        log = setup_logger()
        log.info("training started")
        log.debug("action selected: %d", action)
    """
    logger = logging.getLogger(name)
    if logger.handlers:  # already configured
        return logger

    logger.setLevel(level)
    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(level)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    # Optional file handler
    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file)
        fh.setLevel(level)
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    logger.propagate = False
    return logger


def get_logger(name: str = "muavugv") -> logging.Logger:
    """Get an existing logger (or default-configured one)."""
    return setup_logger(name)
