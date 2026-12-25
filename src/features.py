"""Rekayasa fitur dan pembentukan sekuens untuk LSTM."""
import numpy as np
import pandas as pd

FEATURES = ["rainfall_mm", "water_level_m", "rain_roll7", "rain_roll14",
            "wl_roll7", "wl_lag1", "rain_lag1"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["rain_roll7"] = out["rainfall_mm"].rolling(7, min_periods=1).mean()
    out["rain_roll14"] = out["rainfall_mm"].rolling(14, min_periods=1).mean()
    out["wl_roll7"] = out["water_level_m"].rolling(7, min_periods=1).mean()
    out["wl_lag1"] = out["water_level_m"].shift(1)
    out["rain_lag1"] = out["rainfall_mm"].shift(1)
    return out.bfill().dropna()


def make_sequences(df, seq_len=14, stats=None):
    """X: (n, seq_len, n_features), y: tinggi muka air hari berikutnya."""
    arr = df[FEATURES].to_numpy(dtype=np.float32)
    if stats is None:
        stats = (arr.mean(0).astype(np.float32), (arr.std(0) + 1e-6).astype(np.float32))
    mean, std = stats
    z = (arr - mean) / std
    y = df["water_level_m"].to_numpy(dtype=np.float32)
    xs, ys = [], []
    for i in range(seq_len, len(df)):
        xs.append(z[i - seq_len:i])
        ys.append(y[i])
    return np.asarray(xs, np.float32), np.asarray(ys, np.float32), stats
