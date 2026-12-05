"""Generate the four existing project visualizations."""

import logging
from pathlib import Path

from stock_market_analysis.config import Settings, get_settings

logger = logging.getLogger(__name__)


def generate_charts(settings: Settings | None = None) -> list[Path]:
    """Generate risk-return, correlation, sector, and adjusted-price charts."""
    settings = settings or get_settings()
    required = [
        settings.results_10y_path,
        settings.correlation_matrix_path,
        settings.sector_yearly_path,
        settings.clean_parquet_path,
        settings.metadata_path,
    ]
    missing = [path for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Required chart inputs are missing: " + ", ".join(map(str, missing))
        )

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import pandas as pd
        import seaborn as sns
    except ImportError as exc:
        raise RuntimeError(
            "Pandas, Matplotlib, and Seaborn are required to generate charts."
        ) from exc

    output_dir = settings.charts_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    generated = []
    try:
        returns = pd.read_csv(settings.results_10y_path)
        returns["vol_pct"] = returns["ann_vol"] * 100
        figure, axis = plt.subplots(figsize=(10, 7))
        axis.scatter(returns["vol_pct"], returns["cagr_pct"], s=40)
        for _, row in returns.iterrows():
            axis.annotate(
                row["Stock"],
                (row["vol_pct"], row["cagr_pct"]),
                fontsize=7,
                xytext=(3, 3),
                textcoords="offset points",
            )
        axis.axhline(0, color="grey", lw=0.8)
        axis.set_xlabel("Annualized volatility (%)")
        axis.set_ylabel("10-year CAGR (%)")
        axis.set_title("Risk vs return, 49 NIFTY-50 stocks (May 2011 to Apr 2021)")
        figure.tight_layout()
        path = output_dir / "1_risk_return.png"
        figure.savefig(path, dpi=150)
        plt.close(figure)
        generated.append(path)

        correlation = pd.read_csv(
            settings.correlation_matrix_path, index_col=0
        )
        metadata = pd.read_csv(settings.metadata_path)
        metadata["Stock"] = (
            metadata["Symbol"]
            .str.replace("&", "", regex=False)
            .str.replace("-", "_", regex=False)
        )
        sector_of = dict(zip(metadata["Stock"], metadata["Industry"]))
        order = sorted(
            correlation.columns, key=lambda stock: (sector_of.get(stock, "ZZZ"), stock)
        )
        figure, axis = plt.subplots(figsize=(13, 11))
        sns.heatmap(
            correlation.loc[order, order],
            cmap="RdYlGn",
            vmin=0,
            vmax=1,
            ax=axis,
            xticklabels=True,
            yticklabels=True,
            cbar_kws={"label": "Correlation of daily returns"},
        )
        axis.tick_params(labelsize=7)
        axis.set_title("Correlation of daily returns (stocks ordered by sector)")
        figure.tight_layout()
        path = output_dir / "2_correlation.png"
        figure.savefig(path, dpi=150)
        plt.close(figure)
        generated.append(path)

        yearly = pd.read_csv(settings.sector_yearly_path).set_index("Industry").sort_index()
        figure, axis = plt.subplots(figsize=(11, 6))
        sns.heatmap(
            yearly,
            annot=True,
            fmt=".0f",
            cmap="RdYlGn",
            center=0,
            ax=axis,
            cbar_kws={"label": "Average yearly return (%)"},
        )
        axis.set_ylabel("")
        axis.set_title("Average yearly return by sector (%)")
        figure.tight_layout()
        path = output_dir / "3_sector_yearly.png"
        figure.savefig(path, dpi=150)
        plt.close(figure)
        generated.append(path)

        prices = pd.read_parquet(
            settings.clean_parquet_path,
            filters=[("Stock", "==", "INFY")],
            columns=["Date", "Close", "AdjClose"],
        ).sort_values("Date")
        figure, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
        axes[0].plot(prices["Date"], prices["Close"])
        axes[0].set_title("Infosys raw close price (drops at every split and bonus issue)")
        axes[1].plot(prices["Date"], prices["AdjClose"], color="tab:green")
        axes[1].set_title("Infosys adjusted close price (continuous)")
        axes[1].set_xlabel("Date")
        figure.tight_layout()
        path = output_dir / "4_infy_adjustment.png"
        figure.savefig(path, dpi=150)
        plt.close(figure)
        generated.append(path)
        logger.info("Generated charts: %s", ", ".join(map(str, generated)))
        print("Saved:", sorted(path.name for path in generated))
        return generated
    except Exception:
        logger.exception("Chart generation failed")
        raise
