#!/usr/bin/env python3
from stock_market_analysis.hadoop.streaming import run_mapper


if __name__ == "__main__":
    run_mapper(cutoff="2011-05-02")
