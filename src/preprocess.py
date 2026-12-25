"""Muat dan bersihkan data curah hujan - tinggi muka air."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def load_clean(path=ROOT / "data/rainfall_waterlevel.csv"):
    df = pd.read_csv(path, parse_dates=["date"]).sort_values("date")
    df = df.drop_duplicates("date").set_index("date").asfreq("D")
    df["rainfall_mm"] = df["rainfall_mm"].interpolate().clip(lower=0).round(2)
    df["water_level_m"] = df["water_level_m"].interpolate()
    return df.dropna()


if __name__ == "__main__":
    df = load_clean()
    print(df.describe().round(2))
    print("jumlah hari:", len(df))
