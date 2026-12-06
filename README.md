# Stock Market Data Analysis Using Big Data Analytics

This project analyzes historical NIFTY-50 constituent data using a `src/`
Python package, PySpark, MongoDB, Hadoop Streaming, and a Streamlit dashboard.
It preserves the existing dashboard design and distinguishes genuine outputs
from unavailable services and model artifacts.

## Architecture

```text
app.py
  Streamlit pages: market, stock, comparison, technical, sector, ML, big data
src/stock_market_analysis/
  ingestion/          Yahoo downloads and source inspection
  preprocessing/      Validation, adjustment, and Parquet creation
  analytics/          Returns, sector/industry, correlation, diagnostics
  machine_learning/   Causal features, temporal splits, validation, models
  mongodb/            Schema, idempotent ingestion, aggregation, diagnostics
  hadoop/             Streaming mapper, reducer, and run orchestration
  dashboard/          Cached data access, charts, and page rendering
  config.py           Paths and external-service settings
  cli.py              `stock-analysis` command registry
mapreduce/             Hadoop Streaming command wrappers
tests/                 Unit and local genuine-data integration tests
```

The source package is installed from `src/`; use the project environment
instead of relying on the current working directory for imports.

## Installation

Use Python 3.10–3.13 and Java 17 or another Java version supported by the
installed Spark release. For Windows PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
python -m pip check
python -m unittest discover -s tests -v
```

`requirements.txt` also installs the local project (`-e .`). The project pins
PySpark 4.2.0, NumPy, pandas, and PyArrow; the remaining dependency ranges are
specified in `pyproject.toml`.

## Dataset and licensing

The workflows expect genuine historical price data in
`data/clean_stocks.parquet`. The current local dataset contains 46 symbols,
from 2011-05-02 through 2021-04-29. Three members of the original universe
were unavailable and were not replaced. Yahoo source CSVs and
`data/stock_metadata.csv` are local data inputs, not fabricated examples.
No data download is required to run tests that use deterministic test-only
fixtures.

The Yahoo pipeline is `stock-analysis download-data` followed by
`stock-analysis build-clean-yahoo`; the downloader's end date is exclusive.
Downloads write per-symbol history and corporate-action CSVs and update the
metadata and validation-report files under the configured data directory.
Those paths can replace files from an earlier download, so preserve existing
inputs before requesting another download.

Yahoo Finance data is subject to Yahoo's current terms and restrictions. This
repository does not grant redistribution rights or assert that public
redistribution, deployment, or commercial use is permitted. Review the
provider's applicable terms and obtain any required permission before
publishing or redistributing downloaded prices or derived files.

## Machine learning

Run the validation-selected Logistic Regression and Random Forest workflow:

```powershell
stock-analysis model
```

Features use only current and past observations; the target remains the
direction of adjusted close 20 stock observations later. Candidate parameters
are selected using a chronological validation period within the training era.
The fitting labels are purged so their target dates precede validation feature
dates. Only after selection is fixed are models retrained on the full outer
training period and evaluated on the final historical holdout. The test set is
not used for parameter or threshold selection.

Each run is isolated under `ml_runs/run-.../` in the configured results
directory. It records validation candidates and metrics, test predictions,
pooled and per-stock accuracy/precision/recall/F1/ROC-AUC, confusion counts,
class balance, probability summaries, feature diagnostics, parameters, date
ranges, and model artifact status. Rate metrics are fractions from 0 to 1;
confusion values are counts. These are historical direction predictions, not
guaranteed future returns or exact price forecasts.

Spark-native persistence is attempted; artifacts are never represented as
saved unless Spark's writer succeeds. Check/reload them with:

```powershell
stock-analysis verify-models
```

This verifies both model classes against their saved holdout predictions and
probabilities. The verifier requires the same Spark version and a run whose
metadata reports successful native persistence.

On Windows, Spark model saving may fail because Hadoop's Windows filesystem
utilities are unavailable. Do not download untrusted `winutils.exe` files or
use pickle/joblib as a workaround. A reproducible WSL2/Linux route is:

1. Enable CPU virtualization in UEFI/BIOS if Windows reports it unavailable.
   In elevated PowerShell, install Ubuntu 24.04 with `wsl --install
   --distribution Ubuntu-24.04`, then restart and finish Ubuntu's first-run
   account setup. Confirm `wsl --list --verbose` reports version 2.
2. In Ubuntu install Java and Python tooling:

   ```bash
   sudo apt update
   sudo apt install -y openjdk-17-jre-headless python3.12 python3.12-venv python3-pip
   ```

3. To keep build metadata and results out of the Windows project, copy only
   `pyproject.toml` and `src/` into a new directory under `$HOME`, then install
   that copy in a virtual environment:

   ```bash
   WIN_PROJECT='/mnt/c/Users/Mohammed Sadiq/Downloads/Stock-Analyzer-main/Stock-Analyzer-main'
   SOURCE_COPY="$HOME/stock-analyzer-src"
   mkdir "$SOURCE_COPY"
   cp "$WIN_PROJECT/pyproject.toml" "$SOURCE_COPY/"
   cp -a "$WIN_PROJECT/src" "$SOURCE_COPY/"
   python3.12 -m venv "$HOME/.venvs/stock-analyzer"
   source "$HOME/.venvs/stock-analyzer/bin/activate"
   python -m pip install --upgrade pip
   python -m pip install -e "$SOURCE_COPY"
   python -m pip check
   ```

4. Point reads at the existing genuine dataset and route new ML runs to Linux
   home. Choose a results directory that does not already exist:

   ```bash
   export STOCK_ANALYSIS_ROOT="$WIN_PROJECT"
   export STOCK_ANALYSIS_PARQUET="$WIN_PROJECT/data/clean_stocks.parquet"
   export STOCK_ANALYSIS_RESULTS_DIR="$HOME/stock-analysis-wsl-results"
   test -f "$STOCK_ANALYSIS_PARQUET"
   test ! -e "$STOCK_ANALYSIS_RESULTS_DIR"
   mkdir -p "$STOCK_ANALYSIS_RESULTS_DIR"
   stock-analysis model
   stock-analysis verify-models
   ```

Successful verification must report parity for both algorithms. WSL setup and
Linux persistence have not been verified on every machine; hardware
virtualization and the Ubuntu dependency resolver must be checked locally.

## MongoDB

The price schema uses a unique `(Stock, Date)` index and stores raw and
adjusted OHLCV values, return, and adjustment factor. Genuine company metadata
is stored separately, keyed by `Stock`. Ingestion validates before writing,
collapses exact duplicate input rows, rejects conflicting duplicates, and
uses batched upserts. It does not drop collections or delete existing records.
Stock and metadata analytics are server-side aggregations; industry groupings
use the provider's recorded `Industry` labels, not an asserted index sector.

For a local development server with Docker Desktop:

```powershell
docker run --name stock-analyzer-mongo -p 127.0.0.1:27017:27017 -d mongo:8.0
```

This loopback-only, unauthenticated container is for local development only;
do not expose it to a network. Run ingestion and the menu/diagnostics with:

```powershell
stock-analysis load-mongo
stock-analysis mongo
stock-analysis mongo-index-crud
```

`mongo-index-crud` is now read-only index/query-plan diagnostics. Configure an
external authenticated service through environment variables; never place
credentials in source control:

```powershell
$env:STOCK_ANALYSIS_MONGO_URI = '<secret supplied by your environment>'
$env:STOCK_ANALYSIS_MONGO_DATABASE = 'stockdb'
$env:STOCK_ANALYSIS_MONGO_COLLECTION = 'prices'
$env:STOCK_ANALYSIS_MONGO_METADATA_COLLECTION = 'stock_metadata'
```

If Docker is unavailable, MongoDB Community's official Windows ZIP is another
supported installation method. Download the current ZIP from MongoDB's
[Community Server downloads](https://www.mongodb.com/try/download/community),
verify its published checksum, and extract it under a user-writable directory.
Set `$env:MONGO_HOME` to the extracted directory that contains `bin\mongod.exe`,
then run a loopback-only local server in a separate PowerShell window:

```powershell
$env:MONGO_HOME = "$env:LOCALAPPDATA\MongoDB\Server\8.0"
$mongoData = "$env:LOCALAPPDATA\MongoDB\stock-analyzer-data"
New-Item -ItemType Directory -Force -Path $mongoData | Out-Null
& "$env:MONGO_HOME\bin\mongod.exe" --dbpath $mongoData --bind_ip 127.0.0.1 --port 27017
```

Keep the server window open during ingestion and dashboard use; press Ctrl+C
when finished. This standalone option does not install a Windows service or
require credentials and must remain bound to loopback for local development.

The default URI is `mongodb://localhost:27017`. Dashboard queries have bounded
connection timeouts and show an explicit message if MongoDB or its collections
are unavailable. The loader and analytics have unit tests; a live MongoDB
ingestion/query requires a running server.

## Hadoop Streaming

`stock-analysis hadoop-analytics` exports the genuine cleaned Parquet data and
its genuine company Industry metadata to a run-specific local input, stages it
through Hadoop's configured filesystem, and executes the Python mapper and
reducer with one reducer. It
produces stock-level average daily range/return and period adjusted return,
plus observation-weighted Industry aggregates. The industry values are
provider classifications, not official sector-index performance.

Apache Hadoop supports GNU/Linux and a standalone local-runner mode, which is
sufficient to execute this workflow without a distributed cluster or HDFS.
For that mode, install a supported Java runtime, download an official Hadoop
binary distribution from the [Apache Hadoop downloads](https://hadoop.apache.org/releases.html),
verify its published signature/checksum, and set `JAVA_HOME`, `HADOOP_HOME`,
and `PATH` to that distribution. Confirm `hadoop version` and that the
distribution contains `share/hadoop/tools/lib/hadoop-streaming-*.jar`; install
this project in the Python environment used by the mapper/reducer, then run
`stock-analysis hadoop-analytics`. If using pseudo-distributed or cluster
mode, configure HDFS and set `STOCK_ANALYSIS_HADOOP_HDFS_ROOT` to a unique
namespace in that filesystem. Local and Hadoop-filesystem run paths are
unique; existing output paths are not overwritten. Results are retained below
`hadoop_runs/run-.../` and appear in the Big Data dashboard when present.
Mapper/reducer and genuine-input export tests run locally, but a Hadoop
Streaming execution must be verified separately; a local-runner execution is
not a distributed-cluster run.

## Dashboard and other workflows

Start Streamlit with:

```powershell
python -m streamlit run app.py
```

The existing navigation, layout, and styling are retained. The Big Data page
displays actual MongoDB aggregations and the latest actual Hadoop output when
available; it reports missing services/results rather than substituting sample
values. The Machine Learning page shows validation selection, final holdout
metrics, and diagnostics when the corresponding run artifacts exist.

Useful CLI commands include:

```powershell
stock-analysis --help
stock-analysis download-data
stock-analysis build-clean-yahoo
stock-analysis summary
stock-analysis sectors
stock-analysis correlations
stock-analysis model
stock-analysis verify-models
stock-analysis load-mongo
stock-analysis hadoop-analytics
```

The Yahoo download and cleaning commands require provider access; summary and
analytics commands require the relevant genuine inputs. The project does not
automatically replace unavailable or delisted symbols.

## Configuration

| Variable | Purpose |
| --- | --- |
| `STOCK_ANALYSIS_ROOT` | Project/data root |
| `STOCK_ANALYSIS_DATA_DIR` | Data directory |
| `STOCK_ANALYSIS_PARQUET` | Cleaned Parquet path |
| `STOCK_ANALYSIS_RESULTS_DIR` | Output root; ML and Hadoop runs are isolated below it |
| `STOCK_ANALYSIS_MONGO_URI` | MongoDB connection URI |
| `STOCK_ANALYSIS_MONGO_DATABASE` | MongoDB database name |
| `STOCK_ANALYSIS_MONGO_COLLECTION` | Price collection |
| `STOCK_ANALYSIS_MONGO_METADATA_COLLECTION` | Company metadata collection |
| `STOCK_ANALYSIS_SPARK_MASTER` | Spark master, default `local[*]` |
| `STOCK_ANALYSIS_HADOOP_HDFS_ROOT` | Hadoop run namespace in the configured filesystem (local in standalone mode) |

Other individual summary/output paths are available in
`stock_market_analysis.config`.

## Tests and known limitations

Run unit tests and syntax checks:

```powershell
python -m unittest discover -s tests -v
python -m compileall -q src tests app.py mapreduce
```

Tests use deterministic fixtures only for unit logic; actual training and
analytics read the genuine Parquet dataset. Dashboard smoke testing does not
prove external services are running. The current integration status is:

- MongoDB ingestion and stock/industry aggregations were verified against a
  real local MongoDB Community 8.0.38 service using the genuine dataset:
  113,252 price documents and 46 metadata documents, stable counts on a
  repeated ingestion, unique-index checks, duplicate-key rejection, and 46
  stock plus 25 industry aggregation rows. The isolated validation database
  and temporary server were removed after the check.
- Spark-native model persistence and save/reload prediction/probability parity
  remain unverified. The Windows run recorded a native save failure because
  Hadoop's Windows filesystem support was unavailable; no model artifact is
  marked saved. The current machine has no usable WSL/Linux runtime.
- Hadoop Streaming has not been executed against a real Hadoop runtime or
  cluster. Mapper/reducer unit tests and genuine Parquet export tests are not
  evidence of a Hadoop job or cluster execution.
- The genuine-data ML holdout results are weak: Logistic Regression ROC-AUC
  was about 0.507 and Random Forest ROC-AUC about 0.520, and both predicted UP
  for almost every holdout row. These retrospective results are not reliable
  stock predictions and must not be presented as such.

These implementation and test results do not mean all project phases have
been runtime-verified. Yahoo data redistribution permissions remain
unconfirmed; do not publish downloaded prices or derived summaries without
permission.
