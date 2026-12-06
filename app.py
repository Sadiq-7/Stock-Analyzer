"""Streamlit entry point for the interactive stock analytics dashboard."""

import logging
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from stock_market_analysis.config import get_settings
from stock_market_analysis.dashboard.pages import (
    render_big_data,
    render_market_overview,
    render_machine_learning,
    render_sector_analysis,
    render_stock_comparison,
    render_stock_explorer,
    render_technical_analysis,
)
from stock_market_analysis.logging_config import configure_logging

logger = logging.getLogger(__name__)

PAGES = {
    "Market Overview": render_market_overview,
    "Stock Explorer": render_stock_explorer,
    "Stock Comparison": render_stock_comparison,
    "Technical Analysis": render_technical_analysis,
    "Sector Analysis": render_sector_analysis,
    "Machine Learning": render_machine_learning,
    "Big Data Analytics": render_big_data,
}

STYLES = """
<style>
:root { color-scheme: dark; }
html, body, [class*="css"] {
  font-family: Inter, "Segoe UI", sans-serif;
}
.stApp {
  background:
    radial-gradient(ellipse at 82% -10%, rgba(64, 214, 190, .12), transparent 32%),
    radial-gradient(ellipse at 20% 110%, rgba(131, 169, 255, .055), transparent 28%),
    linear-gradient(145deg, #0a1018 0%, #0d131d 58%, #0a1017 100%);
  color: #e8edf4;
}
.block-container {
  max-width: 1500px;
  padding-top: 1.35rem;
  padding-bottom: 3.5rem;
}
.header-actions, [data-testid="stMainBlockContainer"] > div:first-child {
  scroll-margin-top: 1rem;
}
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, rgba(16, 24, 35, .98), rgba(9, 15, 23, .98));
  border-right: 1px solid rgba(139, 152, 169, .12);
  box-shadow: 12px 0 38px rgba(0, 0, 0, .12);
}
[data-testid="stSidebar"] [data-testid="stRadio"] label {
  width: 100%;
  margin: 2px 0;
  padding: .58rem .72rem;
  border: 1px solid transparent;
  border-radius: 10px;
  color: #9aa7b8;
  transition: .18s ease;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
  border-color: rgba(139, 152, 169, .12);
  background: rgba(139, 152, 169, .055);
  color: #e8edf4;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
  border-color: rgba(64, 214, 190, .19);
  background: linear-gradient(90deg, rgba(64, 214, 190, .13), rgba(64, 214, 190, .025));
  color: #eafcf8;
  box-shadow: inset 3px 0 0 #40d6be;
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] {
  gap: 2px;
}
h1, h2, h3 {
  font-family: Inter, "Segoe UI", sans-serif !important;
  letter-spacing: -.035em;
}
h1 {
  font-size: clamp(2rem, 3vw, 2.65rem) !important;
  font-weight: 650 !important;
  margin-bottom: .15rem !important;
}
h2 { font-size: 1.35rem !important; }
h3 { font-size: 1.08rem !important; }
[data-testid="stMetric"] {
  background:
    linear-gradient(145deg, rgba(22, 33, 47, .96), rgba(15, 23, 34, .86));
  border: 1px solid rgba(139, 152, 169, .135);
  border-radius: 16px;
  padding: 1rem 1.1rem;
  min-height: 112px;
  box-shadow: 0 12px 28px rgba(0, 0, 0, .10);
}
[data-testid="stMetricLabel"] {
  color: #93a1b2 !important;
  font-size: .78rem !important;
  font-weight: 650;
  text-transform: uppercase;
  letter-spacing: .055em;
}
[data-testid="stMetricValue"] {
  color: #edf3f8 !important;
  font-family: Inter, "Segoe UI", sans-serif;
  font-weight: 620;
}
[data-testid="stMetricDelta"] { font-weight: 600; }
[data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"] { gap: .85rem; }
[data-testid="stAlert"] { border-radius: 12px; }
[data-testid="stDataFrame"] {
  border: 1px solid rgba(139, 152, 169, .14);
  border-radius: 12px;
  overflow: hidden;
  background: rgba(18, 26, 37, .44);
}
div[data-testid="stPlotlyChart"] {
  border: 1px solid rgba(139, 152, 169, .115);
  border-radius: 14px;
  padding: .28rem;
  background: linear-gradient(145deg, rgba(18, 26, 37, .48), rgba(13, 20, 30, .32));
  box-shadow: 0 14px 34px rgba(0, 0, 0, .09);
}
.stButton button, .stDownloadButton button {
  border-radius: 9px;
  border-color: rgba(139, 152, 169, .22);
  background: rgba(18, 27, 39, .82);
  color: #dfe7ef;
  font-weight: 600;
  transition: .16s ease;
}
.stButton button:hover, .stDownloadButton button:hover {
  border-color: rgba(64, 214, 190, .42);
  color: #70e5d1;
  background: rgba(64, 214, 190, .08);
}
[data-baseweb="select"] > div, [data-baseweb="input"] > div,
[data-baseweb="base-input"] {
  border-radius: 9px !important;
  border-color: rgba(139, 152, 169, .18) !important;
  background: rgba(15, 23, 34, .78) !important;
}
[data-testid="stTabs"] [role="tab"] {
  border-radius: 8px 8px 0 0;
  color: #8f9daf;
}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
  color: #40d6be;
}
.brand-mark {
  width: 43px; height: 43px; display:flex; align-items:center; justify-content:center;
  border: 1px solid rgba(64,214,190,.38); border-radius: 13px;
  color:#40d6be; font:700 19px Inter,'Segoe UI',sans-serif;
  background:linear-gradient(145deg,rgba(64,214,190,.17),rgba(64,214,190,.035));
  box-shadow:0 6px 22px rgba(0,0,0,.2);
}
.brand-row { display:flex; align-items:center; gap:12px; margin:2px 0 10px; }
.brand-name { font:600 16px Inter,'Segoe UI',sans-serif; color:#e8edf4; }
.brand-sub { font:500 10px Inter,'Segoe UI',sans-serif; letter-spacing:.14em; color:#8090a3; text-transform:uppercase; margin-top:3px; }
.eyebrow {
  color:#9cacbe; background:rgba(139,152,169,.075); border:1px solid rgba(139,152,169,.14);
  border-radius:999px; display:inline-block; padding:5px 10px; font-size:9.5px;
  letter-spacing:.14em; font-weight:750; margin:2px 0 10px;
}
.page-intro { margin: 2px 0 1.05rem; }
.page-intro .eyebrow { margin-bottom: 8px; }
.page-intro p { color:#8f9dac; margin:.18rem 0 0; font-size:.92rem; }
.status-strip {
  display:flex; flex-wrap:wrap; gap:7px; margin:.1rem 0 1rem;
}
.status-chip {
  display:inline-flex; align-items:center; gap:7px;
  border:1px solid rgba(139,152,169,.13); border-radius:999px;
  background:rgba(18,26,37,.68); color:#98a6b7;
  padding:5px 9px; font-size:11px;
}
.status-dot { width:6px; height:6px; border-radius:50%; background:#40d6be; box-shadow:0 0 10px rgba(64,214,190,.55); }
.sidebar-note { color:#7f8da0; font-size:11px; line-height:1.58; }
@media (max-width: 760px) {
  .block-container { padding: 1rem .72rem 2rem; }
  [data-testid="stMetric"] { min-height: 96px; padding: .8rem; }
  [data-testid="stSidebar"] [data-testid="stRadio"] label { padding: .48rem .62rem; }
}
</style>
"""


def main() -> None:
    configure_logging()
    st.set_page_config(
        page_title="NIFTY 50 · Analytics",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(STYLES, unsafe_allow_html=True)
    settings = get_settings()

    with st.sidebar:
        st.markdown(
            """
            <div class="brand-row">
              <div class="brand-mark">N</div>
              <div><div class="brand-name">NIFTY / 50</div>
              <div class="brand-sub">Market intelligence</div></div>
            </div>
            <div class="eyebrow">HISTORICAL RESEARCH</div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("#### Workspace")
        page = st.radio(
            "Navigate dashboard",
            list(PAGES),
            label_visibility="collapsed",
        )
        st.divider()
        source = st.selectbox(
            "Price data source",
            ["Parquet", "MongoDB", "Auto"],
            help="Auto uses cleaned Parquet when present; otherwise it tries the configured MongoDB collection.",
        )
        st.caption("Source preference applies to price and stock-level pages.")
        resolved_source = "Parquet" if (
            source == "Auto" and settings.clean_parquet_path.exists()
        ) or source == "Parquet" else source
        st.markdown(
            f"""
            <div class="status-strip">
              <span class="status-chip"><span class="status-dot"></span>{resolved_source} source</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.divider()
        st.markdown(
            f"""
            <div class="sidebar-note">
              <b>Configured data</b><br>
              Clean prices: {settings.clean_parquet_path.name}<br>
              MongoDB: {settings.mongo_database}.{settings.mongo_collection}<br><br>
              Only available project outputs are plotted. Missing model or
              Hadoop artifacts are never replaced with sample values.
            </div>
            """,
            unsafe_allow_html=True,
        )

    try:
        if page in {
            "Market Overview",
            "Stock Explorer",
            "Stock Comparison",
            "Technical Analysis",
            "Big Data Analytics",
        }:
            PAGES[page](source)
        else:
            PAGES[page]()
    except Exception as exc:
        logger.exception("Dashboard page %s failed", page)
        st.error(f"{page} could not be rendered: {exc}")
        st.caption("Check the configured data paths and the VS Code terminal logs.")


if __name__ == "__main__":
    main()
