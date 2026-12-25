"""Prediksi tinggi muka air beberapa hari ke depan (recursive forecast)."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from preprocess import load_clean
from features import add_features, make_sequences
from train_lstm import FloodLSTM

ROOT = Path(__file__).resolve().parents[1]


def load_model():
    meta = json.loads((ROOT / "models/feature_stats.json").read_text())
    model = FloodLSTM(len(meta["features"]))
    model.load_state_dict(torch.load(ROOT / "models/lstm_flood.pt", weights_only=True))
    model.eval()
    return model, meta


def status_banjir(tma: float) -> str:
    if tma >= 3.2:
        return "SIAGA 1 (rawan banjir)"
    if tma >= 2.7:
        return "SIAGA 2 (waspada)"
    return "NORMAL"


def predict_next(df, model, meta):
    d = add_features(df)
    stats = (np.array(meta["mean"], np.float32), np.array(meta["std"], np.float32))
    X, _, _ = make_sequences(d, meta["seq_len"], stats)
    with torch.no_grad():
        tma = float(model(torch.tensor(X[-1:]))[0])
    return {"tanggal": str((df.index[-1] + pd.Timedelta(days=1)).date()),
            "prediksi_tma_m": round(tma, 3), "status": status_banjir(tma)}


def forecast(n_days: int = 3):
    model, meta = load_model()
    df = load_clean()
    result = []
    for _ in range(n_days):
        row = predict_next(df, model, meta)
        result.append(row)
        nxt = df.index[-1] + pd.Timedelta(days=1)
        extra = pd.DataFrame({"rainfall_mm": [0.0], "water_level_m": [row["prediksi_tma_m"]]}, index=[nxt])
        df = pd.concat([df, extra])
    return result


if __name__ == "__main__":
    for item in forecast():
        print(item)
