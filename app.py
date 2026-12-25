"""API Flask untuk prediksi banjir."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
from flask import Flask, jsonify
from predict import forecast

app = Flask(__name__)


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


@app.get("/predict")
def predict():
    return jsonify({"forecast": forecast(3)})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
