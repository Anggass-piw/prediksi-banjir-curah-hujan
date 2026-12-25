"""Latih model LSTM untuk memprediksi tinggi muka air sungai."""
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn

from preprocess import load_clean
from features import add_features, make_sequences, FEATURES

ROOT = Path(__file__).resolve().parents[1]
torch.manual_seed(0)
np.random.seed(0)


class FloodLSTM(nn.Module):
    def __init__(self, n_features: int, hidden: int = 32):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)


def train(epochs: int = 12, seq_len: int = 14):
    df = add_features(load_clean())
    X, y, stats = make_sequences(df, seq_len)
    n = int(len(X) * 0.85)
    Xtr, ytr, Xte, yte = X[:n], y[:n], X[n:], y[n:]
    model = FloodLSTM(len(FEATURES))
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    lossf = nn.MSELoss()
    xt, yt = torch.tensor(Xtr), torch.tensor(ytr)
    for _ in range(epochs):
        opt.zero_grad()
        loss = lossf(model(xt), yt)
        loss.backward()
        opt.step()
    with torch.no_grad():
        pred = model(torch.tensor(Xte)).numpy()
    metrics = {"rmse": float(np.sqrt(np.mean((pred - yte) ** 2))),
               "mae": float(np.mean(np.abs(pred - yte)))}
    (ROOT / "models").mkdir(exist_ok=True)
    torch.save(model.state_dict(), ROOT / "models/lstm_flood.pt")
    (ROOT / "models/feature_stats.json").write_text(json.dumps({
        "features": FEATURES, "seq_len": seq_len,
        "mean": stats[0].tolist(), "std": stats[1].tolist()}))
    return metrics


if __name__ == "__main__":
    print("metrik validasi:", train())
