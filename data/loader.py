"""
Data loader for CSV files.
"""
import pandas as pd
import logging

logger = logging.getLogger(__name__)


def load_csv(path: str) -> pd.DataFrame:
    """Load OHLCV CSV with timestamp index."""
    df = pd.read_csv(path)

    # Find timestamp column
    ts_col = None
    for col in df.columns:
        if col.lower() in ("timestamp", "date", "datetime", "time", "open_time"):
            ts_col = col
            break

    if ts_col is None:
        if df.columns[0].lower() not in ("open", "high", "low", "close", "volume"):
            ts_col = df.columns[0]

    if ts_col:
        df[ts_col] = pd.to_datetime(df[ts_col], utc=True)
        df = df.set_index(ts_col)
        df.index.name = "timestamp"

    # Normalize column names
    col_map = {}
    for col in df.columns:
        cl = col.lower().strip()
        if cl in ("open", "high", "low", "close", "volume"):
            col_map[col] = cl
    df = df.rename(columns=col_map)

    required = ["open", "high", "low", "close"]
    for r in required:
        if r not in df.columns:
            raise ValueError(f"Missing column: {r}")

    if "volume" not in df.columns:
        df["volume"] = 0.0

    df = df[["open", "high", "low", "close", "volume"]].astype(float)
    df = df.sort_index()

    return df
