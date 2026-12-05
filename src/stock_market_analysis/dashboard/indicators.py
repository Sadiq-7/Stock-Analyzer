"""Technical indicators calculated from actual historical price observations."""

import pandas as pd


def add_technical_indicators(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with SMA, EMA, Bollinger Bands, RSI, and MACD columns."""
    if "Date" not in frame or "Close" not in frame:
        raise ValueError("Technical analysis requires Date and Close columns.")
    result = frame.sort_values("Date").copy()
    close = pd.to_numeric(result["Close"], errors="coerce")
    result["SMA 20"] = close.rolling(20, min_periods=20).mean()
    result["SMA 50"] = close.rolling(50, min_periods=50).mean()
    result["EMA 20"] = close.ewm(span=20, adjust=False, min_periods=20).mean()
    result["EMA 50"] = close.ewm(span=50, adjust=False, min_periods=50).mean()
    rolling_mean = close.rolling(20, min_periods=20).mean()
    rolling_std = close.rolling(20, min_periods=20).std()
    result["Bollinger upper"] = rolling_mean + 2 * rolling_std
    result["Bollinger lower"] = rolling_mean - 2 * rolling_std

    change = close.diff()
    gains = change.clip(lower=0)
    losses = -change.clip(upper=0)
    average_gain = gains.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    average_loss = losses.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    relative_strength = average_gain / average_loss
    result["RSI 14"] = 100 - 100 / (1 + relative_strength)
    result.loc[(average_loss == 0) & (average_gain > 0), "RSI 14"] = 100

    ema_12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema_26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
    result["MACD"] = ema_12 - ema_26
    result["MACD signal"] = result["MACD"].ewm(
        span=9, adjust=False, min_periods=9
    ).mean()
    result["MACD histogram"] = result["MACD"] - result["MACD signal"]
    return result
