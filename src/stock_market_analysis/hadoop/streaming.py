"""Shared logic for the Hadoop Streaming mapper and reducer scripts."""

import logging
import os
import sys
from pathlib import Path
from typing import TextIO

logger = logging.getLogger(__name__)


def _input_stock(input_path: str | None = None) -> str:
    path = (
        input_path
        or os.environ.get("mapreduce_map_input_file")
        or os.environ.get("map_input_file")
        or "unknown"
    )
    return Path(path).name.removesuffix(".csv")


def map_rows(lines, input_path: str | None = None, cutoff: str | None = None):
    """Yield the original tab-separated stock and daily-range records."""
    stock = _input_stock(input_path)
    for line_number, line in enumerate(lines, start=1):
        parts = line.strip().split(",")
        if len(parts) < 9 or parts[0] == "Date":
            continue
        if cutoff is not None and parts[0] < cutoff:
            continue
        try:
            high, low, close = float(parts[5]), float(parts[6]), float(parts[8])
        except ValueError:
            logger.warning("Skipping malformed CSV row %d", line_number)
            continue
        if close <= 0:
            continue
        yield f"{stock}\t{(high - low) / close * 100:.4f}"


def run_mapper(cutoff: str | None = None, input_stream: TextIO = sys.stdin) -> None:
    for mapped in map_rows(input_stream, cutoff=cutoff):
        print(mapped)


def reduce_rows(lines):
    """Yield per-stock count, average range, and largest range from sorted input."""
    current = None
    count = 0
    total = 0.0
    biggest = 0.0
    for line_number, line in enumerate(lines, start=1):
        fields = line.rstrip("\n").split("\t")
        if len(fields) != 2:
            logger.warning("Skipping malformed Hadoop record %d", line_number)
            continue
        key, raw_value = fields
        try:
            value = float(raw_value)
        except ValueError:
            logger.warning("Skipping nonnumeric Hadoop record %d", line_number)
            continue
        if key != current:
            if current is not None:
                yield f"{current}\t{count}\t{total / count:.3f}\t{biggest:.2f}"
            current, count, total, biggest = key, 0, 0.0, 0.0
        count += 1
        total += value
        biggest = max(biggest, value)
    if current is not None:
        yield f"{current}\t{count}\t{total / count:.3f}\t{biggest:.2f}"


def run_reducer(input_stream: TextIO = sys.stdin) -> None:
    for reduced in reduce_rows(input_stream):
        print(reduced)
