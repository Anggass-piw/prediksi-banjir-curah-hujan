# prediksi-banjir-curah-hujan

![Language](https://img.shields.io/badge/Language-Python-3776AB?style=flat-square)
![Category](https://img.shields.io/badge/Domain-Bencana%20%26%20Kebencanaan-F97316?style=flat-square)
![Portfolio](https://img.shields.io/badge/Portfolio-Indonesia%20Applied%20Math-0F172A?style=flat-square)

Prediksi tinggi muka air sungai dan status siaga banjir dari data curah hujan harian memakai LSTM (PyTorch), lengkap dengan API Flask.

![Preview prediksi-banjir-curah-hujan](assets/preview.png)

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

---

> Bagian dari portofolio **100 Proyek Matematika Terapan & Pemodelan Data Indonesia** oleh [@Anggass-piw](https://github.com/Anggass-piw).
