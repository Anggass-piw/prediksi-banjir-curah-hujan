# prediksi-banjir-curah-hujan

Prediksi tinggi muka air sungai dan status siaga banjir dari data curah hujan harian memakai LSTM (PyTorch), lengkap dengan API Flask.

## Struktur Proyek

```
prediksi-banjir-curah-hujan/
├── .gitignore
├── README.md
├── app.py
├── requirements.txt
├── data/
│   ├── rainfall_waterlevel.csv
├── models/
│   ├── feature_stats.json
│   ├── lstm_flood.pt
├── src/
│   ├── features.py
│   ├── predict.py
│   ├── preprocess.py
│   ├── train_lstm.py
```

## Cara Menjalankan

```bash
pip install -r requirements.txt
python src/train_lstm.py
python src/predict.py
python app.py  # API di http://localhost:5000/predict
```

Model disimpan di `models/lstm_flood.pt` setelah training berjalan.

## Catatan Data

Data di folder `data/` adalah data sintetis/contoh yang dihasilkan dengan seed tetap
agar proyek dapat dijalankan langsung. Ganti dengan data asli (BMKG, BPS, OpenStreetMap,
dsb.) dengan skema kolom yang sama.

## Lisensi

MIT
