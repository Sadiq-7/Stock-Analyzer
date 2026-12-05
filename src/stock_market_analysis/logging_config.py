"""Consistent console logging for command-line workflows."""

import logging
import os


def configure_logging(level: str | None = None) -> None:
    """Configure logging once; invalid configured levels are reported explicitly."""
    level_name = (level or os.environ.get("STOCK_ANALYSIS_LOG_LEVEL", "INFO")).upper()
    numeric_level = getattr(logging, level_name, None)
    if not isinstance(numeric_level, int):
        raise ValueError(f"Invalid log level: {level_name}")
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
