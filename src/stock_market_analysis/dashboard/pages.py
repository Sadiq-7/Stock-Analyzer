"""Interactive Streamlit pages backed by existing project outputs and prices."""

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from stock_market_analysis.config import get_settings
from stock_market_analysis.dashboard.data import (
    DashboardDataError,
    get_price_data,
    get_stock_symbols,
    mongo_industry_analytics,
    mongo_range_analytics,
    read_csv_data,
    select_date_range,
)
from stock_market_analysis.dashboard.indicators import add_technical_indicators
from stock_market_analysis.hadoop.streaming import latest_hadoop_output
from stock_market_analysis.machine_learning.artifacts import (
    latest_complete_ml_run,
    read_ml_metadata,
)

COLORS = {
    "background": "#0B1018",
    "panel": "#121A25",
    "panel_light": "#192434",
    "text": "#E8EDF4",
    "muted": "#8B98A9",
    "teal": "#40D6BE",
    "green": "#91D98A",
    "red": "#FA7786",
    "blue": "#83A9FF",
    "gold": "#F3C969",
}

CHART_LAYOUT = {
    "paper_bgcolor": "rgba(0,0,0,0)",
    "plot_bgcolor": "rgba(0,0,0,0)",
    "font": {"family": "Inter, Segoe UI, sans-serif", "color": COLORS["text"]},
    "margin": {"l": 16, "r": 16, "t": 42, "b": 16},
    "hoverlabel": {"bgcolor": COLORS["panel_light"], "font_color": COLORS["text"]},
    "xaxis": {"gridcolor": "rgba(139,152,169,.14)", "zerolinecolor": "rgba(139,152,169,.2)"},
    "yaxis": {"gridcolor": "rgba(139,152,169,.14)", "zerolinecolor": "rgba(139,152,169,.2)"},
}


def _read_optional_csv(path: Path, label: str) -> pd.DataFrame | None:
    try:
        return read_csv_data(str(path))
    except DashboardDataError as exc:
        st.info(f"{label} is not available yet. {exc}")
        return None


def _load_prices(
    source: str, stock: str | None = None, *, optional: bool = False
) -> pd.DataFrame | None:
    try:
        with st.spinner("Loading historical observations…"):
            return get_price_data(source, stock)
    except DashboardDataError as exc:
        if optional:
            st.info(
                "Historical price data is not configured, so the constituent "
                "trend is unavailable. Saved analysis summaries above remain "
                "available. To add the trend, place the source CSV files under "
                "`data/stocks/` and run `python -m stock_market_analysis build-clean`."
            )
        else:
            st.warning(str(exc))
        return None


def _symbols(source: str) -> list[str]:
    try:
        return get_stock_symbols(source)
    except DashboardDataError as exc:
        st.warning(str(exc))
        return []


def _chart(fig, height: int = 430) -> None:
    fig.update_layout(**CHART_LAYOUT, height=height, autosize=True)
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


def _format_percent(value, digits: int = 1) -> str:
    if pd.isna(value):
        return "—"
    return f"{value:.{digits}f}%"


def _price_column(frame: pd.DataFrame, adjusted: bool = True) -> str:
    adjusted_column = "AdjClose" if adjusted else "Close"
    if adjusted and adjusted_column in frame.columns and frame[adjusted_column].notna().any():
        return adjusted_column
    if "Close" in frame.columns:
        return "Close"
    raise DashboardDataError("The selected dataset does not contain a closing price.")


def _show_no_summary_message() -> None:
    st.info(
        "No saved analysis summary was found. Run "
        "`python -m stock_market_analysis summary` to create it from your real data."
    )


def _page_header(title: str, caption: str, eyebrow: str = "MARKET INTELLIGENCE") -> None:
    st.markdown(
        f"""
        <div class="page-intro">
          <div class="eyebrow">{eyebrow}</div>
          <h1>{title}</h1>
          <p>{caption}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_market_overview(source: str) -> None:
    settings = get_settings()
    _page_header(
        "Market overview",
        "Historical NIFTY-50 constituent analysis · Saved research outputs and price trends",
        "PORTFOLIO DASHBOARD",
    )

    summary = _read_optional_csv(settings.results_10y_path, "Ten-year stock summary")
    if summary is not None and not summary.empty and {"Stock", "cagr_pct"} <= set(summary):
        cagr = pd.to_numeric(summary["cagr_pct"], errors="coerce").dropna()
        volatility = pd.to_numeric(summary.get("ann_vol", pd.Series(dtype=float)), errors="coerce").dropna()
        best = summary.loc[pd.to_numeric(summary["cagr_pct"], errors="coerce").idxmax()]
        worst = summary.loc[pd.to_numeric(summary["cagr_pct"], errors="coerce").idxmin()]
        st.markdown(
            """
            <div class="status-strip">
              <span class="status-chip"><span class="status-dot"></span>Saved research available</span>
              <span class="status-chip">May 2011 - Apr 2021</span>
              <span class="status-chip">Historical analysis</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        metrics = st.columns(4)
        metrics[0].metric("Stocks covered", f"{summary['Stock'].nunique():,}")
        metrics[1].metric("Median 10Y CAGR", _format_percent(cagr.median()))
        metrics[2].metric(
            f"Best · {best['Stock']}", _format_percent(best["cagr_pct"])
        )
        metrics[3].metric(
            f"Lowest · {worst['Stock']}", _format_percent(worst["cagr_pct"])
        )
        st.download_button(
            "Download stock summary",
            data=summary.to_csv(index=False).encode("utf-8"),
            file_name="nifty50_stock_summary.csv",
            mime="text/csv",
            type="secondary",
        )
        if not volatility.empty:
            st.caption(
                f"Annualized volatility in the saved analysis: "
                f"{_format_percent(volatility.mean() * 100)} average across covered stocks."
            )
        st.caption(
            "Saved summary window: May 2011–April 2021. These are historical "
            "constituent results, not a live NIFTY-50 index series."
        )

        if {"ann_vol", "cagr_pct"} <= set(summary.columns):
            st.subheader("Risk and return")
            risk_data = summary.copy()
            risk_data["annualized_volatility_pct"] = (
                pd.to_numeric(risk_data["ann_vol"], errors="coerce") * 100
            )
            chart = px.scatter(
                risk_data,
                x="annualized_volatility_pct",
                y="cagr_pct",
                hover_name="Stock",
                color="cagr_pct",
                color_continuous_scale=["#FA7786", "#F3C969", "#40D6BE"],
                labels={
                    "annualized_volatility_pct": "Annualized volatility (%)",
                    "cagr_pct": "10-year CAGR (%)",
                },
            )
            chart.add_hline(y=0, line_color=COLORS["muted"], line_dash="dot")
            _chart(chart, 430)

        st.subheader("Performance leaders and laggards")
        ranked = summary.assign(
            cagr_pct=pd.to_numeric(summary["cagr_pct"], errors="coerce")
        ).dropna(subset=["cagr_pct"])
        leaders = pd.concat(
            [ranked.nlargest(5, "cagr_pct"), ranked.nsmallest(5, "cagr_pct")]
        ).drop_duplicates("Stock")
        chart = px.bar(
            leaders.sort_values("cagr_pct"),
            x="cagr_pct",
            y="Stock",
            orientation="h",
            color="cagr_pct",
            color_continuous_scale=["#FA7786", "#40D6BE"],
            labels={"cagr_pct": "10-year CAGR (%)"},
        )
        _chart(chart, max(360, 42 * len(leaders)))
    else:
        _show_no_summary_message()

    st.subheader("Historical constituent trend")
    st.caption(
        "Equal-weighted cumulative return from available constituent daily returns; "
        "this is not the official NIFTY-50 index."
    )
    prices = _load_prices(source, optional=True)
    if prices is not None and "ret" in prices.columns:
        selected = select_date_range(prices, "overview")
        daily = selected.dropna(subset=["ret"]).groupby("Date")["ret"].mean().sort_index()
        if not daily.empty:
            trend = (1 + daily).cumprod()
            trend = (trend / trend.iloc[0] - 1) * 100
            chart = px.area(
                x=trend.index,
                y=trend.values,
                labels={"x": "Date", "y": "Cumulative return (%)"},
                color_discrete_sequence=[COLORS["teal"]],
            )
            chart.update_traces(fill="tozeroy", fillcolor="rgba(64,214,190,.10)")
            _chart(chart, 380)
        else:
            st.info("No daily returns exist in the selected date range.")
    elif prices is not None:
        st.info("Daily returns are not present in the selected price source.")


def render_stock_explorer(source: str) -> None:
    _page_header(
        "Stock explorer",
        "Explore historical OHLCV, adjusted prices, and observed returns.",
        "INDIVIDUAL SECURITY",
    )
    symbols = _symbols(source)
    if not symbols:
        st.info("No stock symbols are available from the selected data source.")
        return
    stock = st.selectbox("Search and select a stock", symbols, index=0)
    prices = _load_prices(source, stock)
    if prices is None:
        return
    prices = select_date_range(prices, f"explorer_{stock}")
    if prices.empty:
        st.info("No observations fall within this date range.")
        return

    adjusted = st.toggle("Use corporate-action adjusted prices when available", value=True)
    adjusted_ohlc = adjusted and all(
        column in prices.columns and prices[column].notna().any()
        for column in ["AdjOpen", "AdjHigh", "AdjLow", "AdjClose"]
    )
    close_column = _price_column(prices, adjusted_ohlc)
    open_column = "AdjOpen" if adjusted_ohlc else "Open"
    high_column = "AdjHigh" if adjusted_ohlc else "High"
    low_column = "AdjLow" if adjusted_ohlc else "Low"
    volume_column = (
        "AdjVolume"
        if adjusted_ohlc and "AdjVolume" in prices.columns
        else "Volume"
    )
    if adjusted and not adjusted_ohlc and "AdjClose" in prices.columns:
        st.caption(
            "Adjusted OHLC fields are unavailable from this source; the chart "
            "uses the complete raw OHLC series to keep candles consistent."
        )
    first_close = prices[close_column].dropna()
    if first_close.empty:
        st.warning(f"No usable {close_column} prices are available for this stock.")
        return
    last_value = first_close.iloc[-1]
    first_value = first_close.iloc[0]
    change_pct = ((last_value / first_value) - 1) * 100 if first_value else float("nan")
    returns = first_close.pct_change().dropna()
    volume = prices[volume_column].dropna() if volume_column in prices else pd.Series(dtype=float)

    metrics = st.columns(4)
    metrics[0].metric("Latest close", f"{last_value:,.2f}")
    metrics[1].metric("Period return", _format_percent(change_pct))
    metrics[2].metric("Period high", f"{first_close.max():,.2f}")
    metrics[3].metric("Daily volatility", _format_percent(returns.std() * 100))

    chart = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.76, 0.24],
    )
    chart.add_trace(
        go.Candlestick(
            x=prices["Date"],
            open=prices[open_column],
            high=prices[high_column],
            low=prices[low_column],
            close=prices[close_column],
            name="Adjusted OHLC" if close_column.startswith("Adj") else "OHLC",
            increasing_line_color=COLORS["teal"],
            decreasing_line_color=COLORS["red"],
        ),
        row=1,
        col=1,
    )
    if volume_column in prices.columns:
        chart.add_trace(
            go.Bar(
                x=prices["Date"],
                y=prices[volume_column],
                name="Volume",
                marker_color=COLORS["blue"],
                opacity=0.62,
            ),
            row=2,
            col=1,
        )
    chart.update_layout(title=f"{stock} · Historical price and volume", xaxis_rangeslider_visible=False)
    chart.update_yaxes(title_text="Price", row=1, col=1)
    chart.update_yaxes(title_text="Volume", row=2, col=1)
    _chart(chart, 650)

    st.subheader("Historical returns")
    return_view = st.radio(
        "Return view",
        ["Daily return", "Cumulative return"],
        horizontal=True,
        key=f"return_view_{stock}",
    )
    historical_returns = prices[["Date", close_column]].copy()
    historical_returns["Daily return"] = historical_returns[close_column].pct_change()
    historical_returns = historical_returns.dropna(subset=["Daily return"])
    if historical_returns.empty:
        st.info("At least two valid price observations are needed to calculate returns.")
    elif return_view == "Daily return":
        returns_chart = px.bar(
            historical_returns,
            x="Date",
            y="Daily return",
            color="Daily return",
            color_continuous_scale=["#FA7786", "#192434", "#40D6BE"],
            color_continuous_midpoint=0,
            labels={"Daily return": "Daily return (%)"},
        )
        returns_chart.update_yaxes(tickformat=".1%")
        _chart(returns_chart, 330)
    else:
        historical_returns["Cumulative return"] = (
            (1 + historical_returns["Daily return"]).cumprod() - 1
        )
        returns_chart = px.area(
            historical_returns,
            x="Date",
            y="Cumulative return",
            color_discrete_sequence=[COLORS["teal"]],
            labels={"Cumulative return": "Cumulative return (%)"},
        )
        returns_chart.update_yaxes(tickformat=".0%")
        returns_chart.add_hline(y=0, line_color=COLORS["muted"], line_dash="dot")
        _chart(returns_chart, 330)

    st.subheader("Historical observations")
    history = prices[["Date", "Open", "High", "Low", "Close", "Volume"]].copy()
    if "AdjClose" in prices:
        history["AdjClose"] = prices["AdjClose"]
    st.dataframe(history.sort_values("Date", ascending=False), width="stretch", hide_index=True)
    st.download_button(
        "Download selected stock history",
        data=history.sort_values("Date", ascending=False).to_csv(index=False).encode("utf-8"),
        file_name=f"{stock}_historical_prices.csv",
        mime="text/csv",
        type="secondary",
        key=f"download_history_{stock}",
    )


def render_stock_comparison(source: str) -> None:
    _page_header(
        "Stock comparison",
        "Compare normalized growth and realized risk using observed prices.",
        "RELATIVE PERFORMANCE",
    )
    symbols = _symbols(source)
    if not symbols:
        st.info("No stock symbols are available from the selected data source.")
        return
    default = symbols[: min(4, len(symbols))]
    selected_symbols = st.multiselect(
        "Select stocks to compare (up to 8)", symbols, default=default, max_selections=8
    )
    if not selected_symbols:
        st.info("Select at least one stock to display a comparison.")
        return
    prices = _load_prices(source)
    if prices is None:
        return
    selected = select_date_range(
        prices.loc[prices["Stock"].isin(selected_symbols)].copy(), "comparison"
    )
    if selected.empty:
        st.info("No observations fall within this date range.")
        return

    price_col = "AdjClose" if "AdjClose" in selected and selected["AdjClose"].notna().any() else "Close"
    selected = selected.dropna(subset=[price_col]).sort_values(["Stock", "Date"])
    selected["normalized"] = selected.groupby("Stock")[price_col].transform(
        lambda values: values / values.iloc[0] * 100 if values.iloc[0] else float("nan")
    )
    chart = px.line(
        selected,
        x="Date",
        y="normalized",
        color="Stock",
        labels={"normalized": "Indexed performance (start = 100)"},
        color_discrete_sequence=[COLORS["teal"], COLORS["blue"], COLORS["gold"], COLORS["red"]],
    )
    chart.add_hline(y=100, line_color=COLORS["muted"], line_dash="dot")
    _chart(chart, 470)

    selected["daily_return"] = selected.groupby("Stock")[price_col].pct_change()
    risk = (
        selected.groupby("Stock")["daily_return"]
        .agg(["mean", "std"])
        .dropna()
        .rename(columns={"mean": "Mean daily return", "std": "Daily volatility"})
    )
    risk["Annualized volatility"] = risk["Daily volatility"] * (252**0.5)
    risk["Annualized mean return"] = risk["Mean daily return"] * 252
    risk_pct = risk[["Annualized mean return", "Annualized volatility"]] * 100
    risk_pct = risk_pct.reset_index()
    left, right = st.columns([1.1, 1])
    with left:
        st.subheader("Risk and return")
        scatter = px.scatter(
            risk_pct,
            x="Annualized volatility",
            y="Annualized mean return",
            color="Stock",
            hover_name="Stock",
            labels={
                "Annualized volatility": "Annualized volatility (%)",
                "Annualized mean return": "Annualized mean return (%)",
            },
            color_discrete_sequence=[COLORS["teal"], COLORS["blue"], COLORS["gold"], COLORS["red"]],
        )
        _chart(scatter, 360)
    with right:
        st.subheader("Period statistics")
        st.dataframe(
            risk_pct.style.format(
                {
                    "Annualized mean return": "{:.2f}%",
                    "Annualized volatility": "{:.2f}%",
                }
            ),
            width="stretch",
            hide_index=True,
        )
        st.caption("Annualization uses 252 trading sessions; historical results are not forecasts.")


def render_technical_analysis(source: str) -> None:
    _page_header(
        "Technical analysis",
        "Indicators are calculated from the selected stock's observed daily prices.",
        "PRICE SIGNALS",
    )
    symbols = _symbols(source)
    if not symbols:
        st.info("No stock symbols are available from the selected data source.")
        return
    stock = st.selectbox("Select a stock", symbols, key="technical_stock")
    prices = _load_prices(source, stock)
    if prices is None:
        return
    indicator_frame = prices.copy()
    use_adjusted_ohlc = all(
        column in indicator_frame.columns and indicator_frame[column].notna().any()
        for column in ["AdjOpen", "AdjHigh", "AdjLow", "AdjClose"]
    )
    if use_adjusted_ohlc:
        for raw, adjusted_column in [
            ("Open", "AdjOpen"),
            ("High", "AdjHigh"),
            ("Low", "AdjLow"),
            ("Close", "AdjClose"),
        ]:
            indicator_frame[raw] = indicator_frame[adjusted_column]
    indicator_frame = add_technical_indicators(indicator_frame)
    indicator_frame = select_date_range(indicator_frame, f"technical_{stock}")
    if indicator_frame.empty:
        st.info("No observations fall within this date range.")
        return

    chart = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.58, 0.2, 0.22],
        subplot_titles=("Price · moving averages · Bollinger Bands", "RSI (14)", "MACD (12, 26, 9)"),
    )
    chart.add_trace(
        go.Candlestick(
            x=indicator_frame["Date"],
            open=indicator_frame.get("Open"),
            high=indicator_frame.get("High"),
            low=indicator_frame.get("Low"),
            close=indicator_frame["Close"],
            name="Close",
            increasing_line_color=COLORS["teal"],
            decreasing_line_color=COLORS["red"],
        ),
        row=1,
        col=1,
    )
    for column, color in [
        ("SMA 20", COLORS["gold"]),
        ("SMA 50", COLORS["blue"]),
        ("EMA 20", "#C39BFF"),
        ("EMA 50", "#8FD5FF"),
        ("Bollinger upper", COLORS["muted"]),
        ("Bollinger lower", COLORS["muted"]),
    ]:
        chart.add_trace(
            go.Scatter(x=indicator_frame["Date"], y=indicator_frame[column], name=column, mode="lines"),
            row=1,
            col=1,
        )
    chart.add_trace(
        go.Scatter(x=indicator_frame["Date"], y=indicator_frame["RSI 14"], name="RSI 14", line_color=COLORS["gold"]),
        row=2,
        col=1,
    )
    chart.add_hline(y=70, line_dash="dot", line_color=COLORS["red"], row=2, col=1)
    chart.add_hline(y=30, line_dash="dot", line_color=COLORS["teal"], row=2, col=1)
    chart.add_trace(
        go.Scatter(x=indicator_frame["Date"], y=indicator_frame["MACD"], name="MACD", line_color=COLORS["blue"]),
        row=3,
        col=1,
    )
    chart.add_trace(
        go.Scatter(x=indicator_frame["Date"], y=indicator_frame["MACD signal"], name="Signal", line_color=COLORS["gold"]),
        row=3,
        col=1,
    )
    chart.add_trace(
        go.Bar(x=indicator_frame["Date"], y=indicator_frame["MACD histogram"], name="Histogram", marker_color=COLORS["teal"], opacity=0.45),
        row=3,
        col=1,
    )
    chart.update_layout(title=f"{stock} · Technical indicators", xaxis_rangeslider_visible=False)
    _chart(chart, 850)
    st.caption(
        "RSI uses a 14-session exponentially smoothed gain/loss estimate. "
        "Indicators require sufficient history; early values are intentionally blank."
    )


def render_sector_analysis() -> None:
    settings = get_settings()
    _page_header(
        "Sector analysis",
        "Interactive views of the project's saved sector calculations.",
        "SECTOR RESEARCH",
    )
    summary = _read_optional_csv(settings.sector_summary_path, "Sector summary")
    yearly = _read_optional_csv(settings.sector_yearly_path, "Yearly sector returns")
    if summary is not None and not summary.empty:
        metric_options = [column for column in ["avg_cagr", "avg_vol", "n"] if column in summary]
        if metric_options:
            metric = st.selectbox(
                "Compare sectors by",
                metric_options,
                format_func=lambda value: {
                    "avg_cagr": "Average 10-year CAGR (%)",
                    "avg_vol": "Average annualized volatility (%)",
                    "n": "Stocks represented",
                }[value],
            )
            sector_filter = st.multiselect(
                "Sectors", sorted(summary["Industry"].dropna().unique()), default=sorted(summary["Industry"].dropna().unique())
            )
            filtered = summary.loc[summary["Industry"].isin(sector_filter)].copy()
            chart = px.bar(
                filtered.sort_values(metric),
                x=metric,
                y="Industry",
                orientation="h",
                color=metric,
                color_continuous_scale=["#FA7786", "#F3C969", "#40D6BE"],
                hover_data=[column for column in ["n", "best", "worst", "avg_vol", "avg_cagr"] if column in filtered],
            )
            _chart(chart, max(360, 42 * len(filtered)))
            st.dataframe(filtered, width="stretch", hide_index=True)
    if yearly is not None and not yearly.empty:
        st.subheader("Year-by-year sector return heatmap")
        years = [column for column in yearly.columns if column.isdigit()]
        selected_years = st.multiselect("Years", years, default=years, key="sector_years")
        available_sectors = sorted(yearly["Industry"].dropna().unique())
        selected_sectors = st.multiselect(
            "Heatmap sectors", available_sectors, default=available_sectors, key="heatmap_sectors"
        )
        heat = yearly.loc[yearly["Industry"].isin(selected_sectors), ["Industry", *selected_years]]
        if selected_years and not heat.empty:
            z = heat[selected_years].apply(pd.to_numeric, errors="coerce")
            chart = go.Figure(
                go.Heatmap(
                    z=z.values,
                    x=selected_years,
                    y=heat["Industry"],
                    colorscale=[[0, "#FA7786"], [0.5, "#172334"], [1, "#40D6BE"]],
                    zmid=0,
                    colorbar={"title": "Return %"},
                    hovertemplate="%{y}<br>%{x}: %{z:.1f}%<extra></extra>",
                )
            )
            _chart(chart, max(400, 34 * len(heat)))


def render_machine_learning() -> None:
    settings = get_settings()
    _page_header(
        "Machine learning",
        "Historical holdout direction predictions for the 20-observation target; "
        "not guaranteed future returns or exact price forecasts.",
        "PREDICTIVE MODEL",
    )
    run_dir = latest_complete_ml_run(settings.results_dir / "ml_runs")
    if run_dir is None:
        metrics_path = settings.ml_metrics_path
        predictions_path = settings.ml_predictions_path
        importance_path = settings.feature_importance_path
    else:
        metrics_path = run_dir / "metrics.csv"
        predictions_path = run_dir / "predictions.csv"
        importance_path = run_dir / "feature_importance.csv"
        st.caption(f"Showing persisted run `{run_dir.name}`.")
        metadata = read_ml_metadata(run_dir)
        unavailable_models = []
        for model_name, model_info in metadata["models"].items():
            artifact_path = run_dir / model_info["artifact"]
            if (
                model_info["artifact_status"] != "saved"
                or not artifact_path.is_dir()
            ):
                detail = model_info.get(
                    "artifact_error", "model artifact is missing"
                )
                unavailable_models.append(f"{model_name}: {detail}")
        if unavailable_models:
            st.warning(
                "This run's genuine holdout metrics and predictions are available, "
                "but its trained model artifacts are incomplete: "
                + "; ".join(unavailable_models)
            )
    metrics = _read_optional_csv(metrics_path, "Model metrics")
    predictions = _read_optional_csv(predictions_path, "Test predictions")
    importance = _read_optional_csv(importance_path, "Feature importance")
    if metrics is None or predictions is None:
        st.info(
            "Saved prediction artifacts were not found. After installing the "
            "Spark requirements and providing the cleaned "
            "Parquet dataset, run `python -m stock_market_analysis model` to "
            "calculate and save actual test predictions and metrics."
        )
        return
    if not metrics.empty:
        st.subheader("Historical holdout model metrics")
        st.caption(
            "Accuracy, precision, recall, F1, up rates, and ROC AUC use fractions "
            "from 0 to 1; ROC AUC is unavailable for a stock with only one class."
        )
        st.dataframe(metrics, width="stretch", hide_index=True)
        if {"model", "accuracy"} <= set(metrics.columns):
            chart_metrics = metrics
            if "scope" in chart_metrics.columns:
                chart_metrics = chart_metrics.loc[
                    chart_metrics["scope"] == "pooled"
                ]
            chart = px.bar(
                chart_metrics,
                x="model",
                y="accuracy",
                color="model",
                labels={"accuracy": "Pooled holdout accuracy (fraction)"},
                color_discrete_sequence=[COLORS["teal"], COLORS["blue"]],
            )
            _chart(chart, 320)

    if run_dir is not None:
        validation_metrics_path = run_dir / "validation_metrics.csv"
        if validation_metrics_path.is_file():
            validation_metrics = _read_optional_csv(
                validation_metrics_path, "Validation metrics"
            )
            if validation_metrics is not None and not validation_metrics.empty:
                st.subheader("Chronological validation model selection")
                st.caption(
                    "Candidate settings were selected on the historical validation "
                    "period only; the final holdout is reported separately."
                )
                pooled_validation = validation_metrics.loc[
                    validation_metrics["scope"] == "pooled"
                ]
                st.dataframe(
                    pooled_validation,
                    width="stretch",
                    hide_index=True,
                )
        diagnostics_path = run_dir / "probability_summary.csv"
        if diagnostics_path.is_file():
            probability_summary = _read_optional_csv(
                diagnostics_path, "Probability summary"
            )
            if probability_summary is not None and not probability_summary.empty:
                with st.expander("Class balance and probability diagnostics"):
                    for filename, title in (
                        ("class_balance.csv", "Class balance by chronological split"),
                        ("feature_diagnostics.csv", "Training-only feature diagnostics"),
                    ):
                        diagnostic_path = run_dir / filename
                        if diagnostic_path.is_file():
                            diagnostic = _read_optional_csv(diagnostic_path, title)
                            if diagnostic is not None:
                                st.markdown(f"**{title}**")
                                st.dataframe(
                                    diagnostic,
                                    width="stretch",
                                    hide_index=True,
                                )
                    st.markdown("**Predicted probability distribution by actual class**")
                    st.dataframe(
                        probability_summary,
                        width="stretch",
                        hide_index=True,
                    )

    if not predictions.empty and {"Stock", "Date", "label", "prediction"} <= set(predictions.columns):
        predictions["Date"] = pd.to_datetime(predictions["Date"], errors="coerce")
        model_options = sorted(predictions["model"].dropna().unique()) if "model" in predictions else []
        chosen_model = st.selectbox("Model", model_options) if model_options else None
        available = sorted(predictions["Stock"].dropna().unique())
        chosen_stock = st.selectbox("Stock", available, key="ml_stock") if available else None
        actual = predictions.copy()
        if chosen_model is not None:
            actual = actual.loc[actual["model"] == chosen_model]
        if chosen_stock is not None:
            actual = actual.loc[actual["Stock"] == chosen_stock]
        actual = (
            select_date_range(actual, "ml_predictions").sort_values("Date")
            if not actual.empty
            else actual
        )
        if not actual.empty:
            actual["label"] = pd.to_numeric(actual["label"], errors="coerce")
            actual["prediction"] = pd.to_numeric(
                actual["prediction"], errors="coerce"
            )
            actual = actual.dropna(subset=["label", "prediction"])
            if actual.empty:
                st.info("The selected prediction rows do not contain usable labels.")
                return
            correct = actual["label"] == actual["prediction"]
            prediction_metrics = st.columns(3)
            prediction_metrics[0].metric("Scored observations", f"{len(actual):,}")
            prediction_metrics[1].metric(
                "Accuracy in selected view", f"{correct.mean() * 100:.1f}%"
            )
            prediction_metrics[2].metric(
                "Up predictions",
                f"{(actual['prediction'] == 1).mean() * 100:.1f}%",
            )
            chart = go.Figure()
            chart.add_trace(
                go.Scatter(x=actual["Date"], y=actual["label"], mode="lines", name="Actual direction", line={"color": COLORS["teal"]})
            )
            chart.add_trace(
                go.Scatter(x=actual["Date"], y=actual["prediction"], mode="lines", name="Predicted direction", line={"color": COLORS["gold"]})
            )
            chart.update_yaxes(tickvals=[0, 1], ticktext=["Down / flat", "Up"])
            chart.update_layout(title="Actual vs predicted direction")
            _chart(chart, 390)
            confusion = pd.crosstab(
                actual["label"].astype(int),
                actual["prediction"].astype(int),
                rownames=["Actual"],
                colnames=["Predicted"],
            ).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
            confusion_chart = go.Figure(
                go.Heatmap(
                    z=confusion.values,
                    x=["Down / flat", "Up"],
                    y=["Down / flat", "Up"],
                    colorscale=[[0, "#121A25"], [1, COLORS["teal"]]],
                    text=confusion.values,
                    texttemplate="%{text}",
                    hovertemplate="Actual %{y}<br>Predicted %{x}<br>Count %{z}<extra></extra>",
                    colorbar={"title": "Observations"},
                )
            )
            confusion_chart.update_layout(
                title="Confusion matrix · selected observations",
                xaxis_title="Predicted direction",
                yaxis_title="Actual direction",
            )
            _chart(confusion_chart, 360)
            if "score" in actual.columns:
                probability_chart = px.scatter(
                    actual,
                    x="Date",
                    y="score",
                    color="label",
                    color_discrete_map={"0": COLORS["red"], "1": COLORS["teal"], 0: COLORS["red"], 1: COLORS["teal"]},
                    labels={"score": "Predicted probability of an upward move"},
                    hover_data=["Stock", "prediction"],
                )
                probability_chart.add_hline(y=0.5, line_dash="dot", line_color=COLORS["muted"])
                _chart(probability_chart, 330)
    if importance is not None and not importance.empty and {"feature", "importance"} <= set(importance.columns):
        st.subheader("Random Forest feature importance")
        chart = px.bar(
            importance.sort_values("importance"),
            x="importance",
            y="feature",
            orientation="h",
            color="importance",
            color_continuous_scale=["#192434", "#40D6BE"],
        )
        _chart(chart, 350)
    st.caption(
        "Prediction dates are feature dates; each actual direction label is "
        "measured 20 trading observations later. These retrospective holdout "
        "results do not guarantee future returns or predict exact prices."
    )


def _hadoop_frame(uploaded_file) -> pd.DataFrame:
    settings = get_settings()
    output_path = latest_hadoop_output(settings.results_dir)
    source = uploaded_file or output_path or settings.hadoop_results_path
    if uploaded_file is None and not Path(source).is_file():
        return pd.DataFrame()
    if uploaded_file is not None:
        uploaded_file.seek(0)
        header = pd.read_csv(uploaded_file, sep="\t", nrows=0)
        uploaded_file.seek(0)
        frame = (
            pd.read_csv(uploaded_file, sep="\t")
            if {"scope", "group"} <= set(header.columns)
            else pd.read_csv(
                uploaded_file,
                sep="\t",
                header=None,
                names=[
                    "group",
                    "observations",
                    "average_range_pct",
                    "maximum_range_pct",
                ],
            )
        )
    else:
        path = Path(source)
        header = pd.read_csv(path, sep="\t", nrows=0)
        frame = (
            pd.read_csv(path, sep="\t")
            if {"scope", "group"} <= set(header.columns)
            else pd.read_csv(
                path,
                sep="\t",
                header=None,
                names=[
                    "group",
                    "observations",
                    "average_range_pct",
                    "maximum_range_pct",
                ],
            )
        )
    if "scope" not in frame.columns:
        frame["scope"] = "stock"
    if "group" not in frame.columns and "Stock" in frame.columns:
        frame = frame.rename(columns={"Stock": "group"})
    for column in (
        "observations",
        "average_range_pct",
        "maximum_range_pct",
        "average_return_pct",
        "period_adjusted_return_pct",
    ):
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame.dropna(subset=["group", "average_range_pct"])


def render_big_data(source: str) -> None:
    settings = get_settings()
    _page_header(
        "Big data analytics",
        "Runtime and storage facts are read from your configured project and services.",
        "DATA ENGINEERING",
    )

    parquet_path = settings.clean_parquet_path
    if parquet_path.is_dir():
        parquet_files = list(parquet_path.rglob("*.parquet"))
    elif parquet_path.is_file() and parquet_path.suffix.lower() == ".parquet":
        parquet_files = [parquet_path]
    else:
        parquet_files = []
    parquet_bytes = sum(path.stat().st_size for path in parquet_files)
    metrics = st.columns(4)
    metrics[0].metric("Selected source", source)
    metrics[1].metric("Cleaned Parquet", "Available" if parquet_files else "Not found")
    metrics[2].metric("Parquet files", f"{len(parquet_files):,}")
    metrics[3].metric("Parquet size", f"{parquet_bytes / (1024**2):,.1f} MB" if parquet_files else "—")
    st.caption(
        f"Configured Spark master: `{settings.spark_master}` · "
        "The dashboard reports the configured master; it does not claim that a "
        "distributed cluster is running."
    )
    st.markdown("#### PySpark outputs")
    result_files = [
        ("10-year stock summary", settings.results_10y_path),
        ("Sector summary", settings.sector_summary_path),
        ("Yearly sector returns", settings.sector_yearly_path),
        ("Correlation matrix", settings.correlation_matrix_path),
    ]
    st.dataframe(
        pd.DataFrame(
            [
                {"Analysis output": label, "Available": path.is_file(), "Path": str(path)}
                for label, path in result_files
            ]
        ),
        width="stretch",
        hide_index=True,
    )

    st.markdown("#### MongoDB analytics")
    if st.button("Run live MongoDB range analysis", type="secondary"):
        try:
            with st.spinner("Querying MongoDB…"):
                mongo_result = mongo_range_analytics()
            st.session_state["mongo_range_result"] = mongo_result
            st.success(f"Loaded {len(mongo_result):,} actual MongoDB aggregate rows.")
        except DashboardDataError as exc:
            st.error(str(exc))
    mongo_result = st.session_state.get("mongo_range_result")
    if isinstance(mongo_result, pd.DataFrame) and not mongo_result.empty:
        chart = px.bar(
            mongo_result.head(15).sort_values("average_range_pct"),
            x="average_range_pct",
            y="Stock",
            orientation="h",
            color="average_range_pct",
            color_continuous_scale=["#192434", "#40D6BE"],
            labels={"average_range_pct": "Average daily range (%)"},
        )
        _chart(chart, 420)
        st.dataframe(mongo_result, width="stretch", hide_index=True)
    else:
        st.caption(
            f"MongoDB target: `{settings.mongo_database}.{settings.mongo_collection}`. "
            "Run the analysis button to query the configured database."
        )
    if st.button("Run MongoDB industry analysis", type="secondary"):
        try:
            with st.spinner("Querying genuine company metadata and prices…"):
                industry_result = mongo_industry_analytics()
            st.session_state["mongo_industry_result"] = industry_result
            st.success(
                f"Loaded {len(industry_result):,} actual MongoDB industry aggregates."
            )
        except DashboardDataError as exc:
            st.error(str(exc))
    industry_result = st.session_state.get("mongo_industry_result")
    if isinstance(industry_result, pd.DataFrame) and not industry_result.empty:
        st.caption(
            "Industry groups use genuine Yahoo Finance metadata; averages are "
            "observation-weighted and are not index returns."
        )
        chart = px.bar(
            industry_result.head(15).sort_values("average_range_pct"),
            x="average_range_pct",
            y="Industry",
            orientation="h",
            color="average_range_pct",
            color_continuous_scale=["#192434", "#83A9FF"],
            labels={"average_range_pct": "Average daily range (%)"},
        )
        _chart(chart, max(360, 28 * min(len(industry_result), 15)))
        st.dataframe(industry_result, width="stretch", hide_index=True)

    st.markdown("#### Hadoop MapReduce output")
    st.caption(
        "Shows the latest non-overwriting Hadoop Streaming result when available. "
        "Industry aggregates use genuine provider metadata and are not sector indexes."
    )
    uploaded_file = st.file_uploader(
        "Reducer output (.tsv/.txt)", type=["tsv", "txt"], key="hadoop_output"
    )
    try:
        hadoop = _hadoop_frame(uploaded_file)
    except (OSError, UnicodeDecodeError, pd.errors.ParserError, ValueError) as exc:
        st.error(f"Could not read Hadoop reducer output: {exc}")
        hadoop = pd.DataFrame()
    if not hadoop.empty:
        stock_rows = hadoop.loc[hadoop["scope"] == "stock"]
        industry_rows = hadoop.loc[hadoop["scope"] == "industry"]
        if not stock_rows.empty:
            chart = px.bar(
                stock_rows.sort_values("average_range_pct"),
                x="average_range_pct",
                y="group",
                orientation="h",
                color="average_range_pct",
                color_continuous_scale=["#192434", "#83A9FF"],
                labels={"average_range_pct": "Average daily range (%)", "group": "Stock"},
                hover_data=[
                    column
                    for column in (
                        "observations",
                        "maximum_range_pct",
                        "average_return_pct",
                        "period_adjusted_return_pct",
                    )
                    if column in stock_rows
                ],
            )
            _chart(chart, max(360, 30 * len(stock_rows)))
        if not industry_rows.empty:
            st.subheader("Industry-level MapReduce results")
            industry_chart = px.bar(
                industry_rows.sort_values("average_range_pct"),
                x="average_range_pct",
                y="group",
                orientation="h",
                color="average_range_pct",
                color_discrete_sequence=[COLORS["blue"]],
                labels={
                    "average_range_pct": "Average daily range (%)",
                    "group": "Industry",
                },
                hover_data=[
                    column
                    for column in ("observations", "maximum_range_pct", "average_return_pct")
                    if column in industry_rows
                ],
            )
            _chart(industry_chart, max(360, 28 * len(industry_rows)))
        st.dataframe(hadoop, width="stretch", hide_index=True)
    elif uploaded_file is None:
        st.info(
            "No real reducer output is available. Run "
            "`python -m stock_market_analysis hadoop-analytics` on a configured "
            "Hadoop Streaming cluster or upload an actual output file."
        )
