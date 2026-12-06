"""Hadoop Streaming analytics over genuine cleaned stock observations."""

import csv
import json
import logging
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import TextIO

import pandas as pd

from stock_market_analysis.config import Settings, get_settings
from stock_market_analysis.mongodb.schema import prepare_metadata_frame

logger = logging.getLogger(__name__)
OUTPUT_COLUMNS = [
    "scope",
    "group",
    "observations",
    "average_range_pct",
    "maximum_range_pct",
    "average_return_pct",
    "period_adjusted_return_pct",
    "start_date",
    "end_date",
]


def _input_stock(input_path: str | None = None) -> str:
    path = (
        input_path
        or os.environ.get("mapreduce_map_input_file")
        or os.environ.get("map_input_file")
        or "unknown"
    )
    return Path(path).name.removesuffix(".csv")


def _row_value(row: dict[str, str], *names: str) -> str | None:
    lowered = {str(key).strip().lower(): value for key, value in row.items()}
    for name in names:
        value = lowered.get(name.lower())
        if value is not None and value.strip():
            return value.strip()
    return None


def map_rows(
    lines,
    input_path: str | None = None,
    cutoff: str | None = None,
):
    """Map CSV price rows to stock and genuine metadata-industry summaries."""
    reader = csv.DictReader(lines)
    if not reader.fieldnames:
        return
    fallback_stock = _input_stock(input_path)
    for line_number, row in enumerate(reader, start=2):
        try:
            date = _row_value(row, "Date")
            stock = _row_value(row, "Stock", "Symbol") or fallback_stock
            high = float(_row_value(row, "High"))
            low = float(_row_value(row, "Low"))
            close = float(_row_value(row, "Close"))
            adj_close_value = _row_value(row, "AdjClose", "Adj Close")
            adj_close = float(adj_close_value) if adj_close_value else None
            return_value = _row_value(row, "ret", "Return")
            daily_return = float(return_value) if return_value else None
            industry = _row_value(row, "Industry", "Sector")
        except (TypeError, ValueError):
            logger.warning("Skipping malformed CSV row %d", line_number)
            continue
        if not date or (cutoff is not None and date < cutoff):
            continue
        if (
            high <= 0
            or low <= 0
            or close <= 0
            or high < low
            or (adj_close is not None and adj_close <= 0)
            or not all(
                math.isfinite(value)
                for value in (high, low, close)
                + (() if adj_close is None else (adj_close,))
                + (() if daily_return is None else (daily_return,))
            )
        ):
            logger.warning("Skipping invalid price row %d", line_number)
            continue

        range_pct = (high - low) / close * 100
        payload = (
            f"{date}\t{range_pct:.10f}\t"
            f"{'' if daily_return is None else format(daily_return, '.15g')}\t"
            f"{'' if adj_close is None else format(adj_close, '.15g')}"
        )
        yield f"STOCK|{stock}\t{payload}"
        if industry:
            yield f"INDUSTRY|{industry}\t{payload}"


def run_mapper(cutoff: str | None = None, input_stream: TextIO = sys.stdin) -> None:
    for mapped in map_rows(input_stream, cutoff=cutoff):
        print(mapped)


def _parse_mapped_record(line: str, line_number: int) -> tuple[str, dict] | None:
    fields = line.rstrip("\n").split("\t")
    if len(fields) != 5 or "|" not in fields[0]:
        logger.warning("Skipping malformed Hadoop record %d", line_number)
        return None
    key, date, raw_range, raw_return, raw_adj_close = fields
    scope, group = key.split("|", 1)
    if scope not in {"STOCK", "INDUSTRY"} or not group:
        logger.warning("Skipping invalid Hadoop key on record %d", line_number)
        return None
    try:
        range_pct = float(raw_range)
        daily_return = float(raw_return) if raw_return else None
        adj_close = float(raw_adj_close) if raw_adj_close else None
    except ValueError:
        logger.warning("Skipping nonnumeric Hadoop record %d", line_number)
        return None
    if (
        not date
        or not math.isfinite(range_pct)
        or range_pct < 0
        or (daily_return is not None and not math.isfinite(daily_return))
        or (adj_close is not None and (not math.isfinite(adj_close) or adj_close <= 0))
    ):
        logger.warning("Skipping invalid Hadoop record %d", line_number)
        return None
    return key, {
        "date": date,
        "range_pct": range_pct,
        "return": daily_return,
        "adj_close": adj_close,
    }


def _format_group(key: str, observations: list[dict]) -> str:
    scope, group = key.split("|", 1)
    ranges = [row["range_pct"] for row in observations]
    returns = [row["return"] for row in observations if row["return"] is not None]
    start = min(observations, key=lambda row: row["date"])
    end = max(observations, key=lambda row: row["date"])
    period_return = ""
    if (
        scope == "STOCK"
        and start["adj_close"] is not None
        and end["adj_close"] is not None
        and start["adj_close"] > 0
    ):
        period_return = f"{(end['adj_close'] / start['adj_close'] - 1) * 100:.8f}"
    average_return = (
        f"{sum(returns) / len(returns) * 100:.8f}" if returns else ""
    )
    values = [
        scope.lower(),
        group,
        str(len(observations)),
        f"{sum(ranges) / len(ranges):.8f}",
        f"{max(ranges):.8f}",
        average_return,
        period_return,
        start["date"],
        end["date"],
    ]
    return "\t".join(values)


def reduce_rows(lines):
    """Aggregate sorted mapper records to stock and industry result rows."""
    current_key = None
    observations = []
    for line_number, line in enumerate(lines, start=1):
        parsed = _parse_mapped_record(line, line_number)
        if parsed is None:
            continue
        key, observation = parsed
        if current_key is not None and key != current_key:
            yield _format_group(current_key, observations)
            observations = []
        current_key = key
        observations.append(observation)
    if current_key is not None:
        yield _format_group(current_key, observations)


def run_reducer(input_stream: TextIO = sys.stdin) -> None:
    print("\t".join(OUTPUT_COLUMNS))
    for reduced in reduce_rows(input_stream):
        print(reduced)


def _hadoop_executable() -> str:
    executable = shutil.which("hadoop")
    if not executable:
        raise RuntimeError(
            "Hadoop is not available on PATH. Install a supported Hadoop "
            "distribution and configure HADOOP_HOME before running Hadoop analytics."
        )
    return executable


def _streaming_jar(executable: str) -> Path:
    configured_home = os.environ.get("HADOOP_HOME")
    hadoop_home = (
        Path(configured_home)
        if configured_home
        else Path(executable).resolve().parent.parent
    )
    candidates = sorted(
        (hadoop_home / "share" / "hadoop" / "tools" / "lib").glob(
            "hadoop-streaming-*.jar"
        )
    )
    if not candidates:
        raise FileNotFoundError(
            "Hadoop Streaming JAR was not found under "
            f"{hadoop_home / 'share' / 'hadoop' / 'tools' / 'lib'}."
        )
    return candidates[-1]


def _prepare_input(settings: Settings, input_path: Path) -> int:
    frame = pd.read_parquet(
        settings.clean_parquet_path,
        columns=["Stock", "Date", "High", "Low", "Close", "AdjClose", "ret"],
    )
    metadata = prepare_metadata_frame(pd.read_csv(settings.metadata_path))
    industry_by_stock = dict(zip(metadata["Symbol"], metadata["Industry"]))
    symbols = set(frame["Stock"].dropna().astype(str))
    missing_metadata = sorted(
        symbol
        for symbol in symbols
        if not industry_by_stock.get(symbol)
    )
    if missing_metadata:
        raise ValueError(
            "Genuine Industry metadata is missing for: "
            + ", ".join(missing_metadata)
        )
    if frame.duplicated(["Stock", "Date"]).any():
        raise ValueError("Cleaned Parquet contains duplicate Stock/Date rows.")
    for column in ["High", "Low", "Close", "AdjClose"]:
        values = pd.to_numeric(frame[column], errors="coerce")
        if values.isna().any() or not values.map(math.isfinite).all():
            raise ValueError(f"Cleaned Parquet has invalid {column} values.")
        frame[column] = values
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    if frame["Date"].isna().any() or frame["Date"].dt.tz is not None:
        raise ValueError("Cleaned Parquet contains invalid or timezone-aware dates.")
    frame["Industry"] = frame["Stock"].map(industry_by_stock)
    frame = frame.sort_values(["Stock", "Date"])
    export = frame[
        ["Stock", "Industry", "Date", "High", "Low", "Close", "AdjClose", "ret"]
    ].copy()
    export["Date"] = export["Date"].dt.strftime("%Y-%m-%d")
    export.to_csv(input_path, index=False, date_format="%Y-%m-%d")
    return len(export)


def latest_hadoop_output(results_dir: Path) -> Path | None:
    runs_root = Path(results_dir) / "hadoop_runs"
    if not runs_root.is_dir():
        return None
    outputs = sorted(
        runs_root.glob("run-*/analytics.tsv"),
        key=lambda path: path.parent.name,
        reverse=True,
    )
    return outputs[0] if outputs else None


def _validate_reducer_output(output_path: Path) -> int:
    try:
        frame = pd.read_csv(output_path, sep="\t")
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise RuntimeError(f"Hadoop reducer output is not valid TSV: {exc}") from exc
    if list(frame.columns) != OUTPUT_COLUMNS:
        raise RuntimeError("Hadoop reducer output has an unexpected schema.")
    if frame.empty:
        raise RuntimeError("Hadoop reducer output contains no analytics rows.")
    if (
        frame[["scope", "group", "start_date", "end_date"]].isna().any().any()
        or frame["group"].astype("string").str.strip().eq("").any()
        or not frame["scope"].isin(["stock", "industry"]).all()
        or frame.duplicated(["scope", "group"]).any()
    ):
        raise RuntimeError("Hadoop reducer output contains invalid group rows.")
    observations = pd.to_numeric(frame["observations"], errors="coerce")
    if (
        observations.isna().any()
        or not observations.map(math.isfinite).all()
        or (observations <= 0).any()
        or (observations % 1 != 0).any()
    ):
        raise RuntimeError("Hadoop reducer output contains invalid observation counts.")
    for column in ("average_range_pct", "maximum_range_pct"):
        values = pd.to_numeric(frame[column], errors="coerce")
        if (
            values.isna().any()
            or not values.map(math.isfinite).all()
            or (values < 0).any()
        ):
            raise RuntimeError(
                f"Hadoop reducer output contains invalid {column} values."
            )
    dates = frame[["start_date", "end_date"]].apply(
        pd.to_datetime, errors="coerce"
    )
    if dates.isna().any().any() or (dates["start_date"] > dates["end_date"]).any():
        raise RuntimeError("Hadoop reducer output contains invalid date ranges.")
    return len(frame)


def run_hadoop_analytics(settings: Settings | None = None) -> Path:
    """Run Hadoop Streaming with run-isolated input, HDFS paths, and output."""
    settings = settings or get_settings()
    if not settings.clean_parquet_path.is_file():
        raise FileNotFoundError(
            f"Cleaned Parquet dataset not found: {settings.clean_parquet_path}"
        )
    if not settings.metadata_path.is_file():
        raise FileNotFoundError(
            f"Company metadata is required for industry grouping: {settings.metadata_path}"
        )
    executable = _hadoop_executable()
    jar = _streaming_jar(executable)
    run_root = settings.results_dir / "hadoop_runs"
    timestamp = pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%SZ")
    run_id = f"run-{timestamp}-{os.urandom(4).hex()}"
    run_dir = run_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    local_input = run_dir / "input.csv"
    local_output = run_dir / "analytics.tsv"
    row_count = _prepare_input(settings, local_input)

    hdfs_root = os.environ.get(
        "STOCK_ANALYSIS_HADOOP_HDFS_ROOT", "/tmp/stock-analyzer"
    ).rstrip("/")
    hdfs_input = f"{hdfs_root}/input/{run_id}"
    hdfs_output = f"{hdfs_root}/output/{run_id}"

    def run(command: list[str]) -> subprocess.CompletedProcess:
        logger.info("Running Hadoop command: %s", command[0])
        return subprocess.run(command, check=True, capture_output=True, text=True)

    output_exists = subprocess.run(
        [executable, "fs", "-test", "-e", hdfs_output],
        capture_output=True,
        text=True,
    )
    if output_exists.returncode == 0:
        raise FileExistsError(
            f"Refusing to overwrite existing Hadoop output {hdfs_output}."
        )
    if output_exists.returncode not in {1}:
        raise RuntimeError(
            "Could not verify that the Hadoop output path is unused: "
            + output_exists.stderr.strip()
        )

    run([executable, "fs", "-mkdir", "-p", hdfs_input])
    run([executable, "fs", "-put", str(local_input), f"{hdfs_input}/input.csv"])
    mapper = settings.project_root / "mapreduce" / "mapper.py"
    reducer = settings.project_root / "mapreduce" / "reducer.py"
    for script in (mapper, reducer):
        if not script.is_file():
            raise FileNotFoundError(f"Hadoop Streaming wrapper is missing: {script}")
    streaming_command = [
        executable,
        "jar",
        str(jar),
        "-D",
        "mapreduce.job.reduces=1",
        "-files",
        f"{mapper},{reducer}",
        "-input",
        hdfs_input,
        "-output",
        hdfs_output,
        "-mapper",
        "python3 mapper.py",
        "-reducer",
        "python3 reducer.py",
    ]
    run(streaming_command)
    run(
        [
            executable,
            "fs",
            "-get",
            f"{hdfs_output}/part-00000",
            str(local_output),
        ]
    )
    if not local_output.is_file() or local_output.stat().st_size == 0:
        raise RuntimeError("Hadoop completed without a non-empty reducer output.")
    output_rows = _validate_reducer_output(local_output)

    metadata = {
        "run_id": run_id,
        "input_dataset": str(settings.clean_parquet_path),
        "input_rows": row_count,
        "output_rows": output_rows,
        "hdfs_input": hdfs_input,
        "hdfs_output": hdfs_output,
        "streaming_jar": str(jar),
        "output": local_output.name,
    }
    with (run_dir / "metadata.json").open("x", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)
        file.write("\n")
    print(f"Hadoop Streaming results saved to {local_output}")
    return local_output
