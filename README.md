# TelUPark-Vision

Sistem klasifikasi ketersediaan ruang parkir (*empty* vs. *not empty*) berbasis citra slot parkir menggunakan algoritma **k-Nearest Neighbors (k-NN)** dalam bahasa Python, disusun untuk Tugas Besar mata kuliah **Kecerdasan Buatan** (Semester Ganjil 2026/2027).

## Gambaran Proyek
Proyek ini mengadaptasi alur segmentasi area slot parkir berbasis *mask* dan *cropping* per slot dari repositori referensi, lalu menyesuaikan modul klasifikasinya ke algoritma **k-NN** dengan fokus pada ekstraksi fitur numerik, pemilihan nilai $K$ optimal, validasi/evaluasi hasil luaran, serta simulasi perhitungan jarak.

## Struktur Repositori
```text
TelUPark-Vision/
├── README.md                  # Ringkasan proyek, referensi, instalasi, & panduan eksekusi
├── requirements.txt           # Daftar dependensi Python (opencv-python, numpy, pandas, scikit-learn, matplotlib)
├── .gitignore                 # Pengabaian cache Python, virtual env, & file sementara
├── clf-data (1).zip           # Arsip dataset awal/referensi
├── model.p                    # File model tersimpan
│
├── data/
│   ├── raw/                   # Dataset crop slot parkir (empty & not empty, min. 100 sampel) & mask/video referensi
│   └── processed/             # Fitur numerik hasil ekstraksi & normalisasi/scaling (csv/npz)
│
├── src/
│   ├── extract_features.py    # Ekstraksi fitur numerik ringkas dari citra crop slot parkir
│   ├── train_knn.py           # Split/CV, scaling, evaluasi variasi nilai K, & penyimpanan hasil metrik
│   ├── predict_video.py       # Adaptasi mask -> bounding box -> crop -> prediksi k-NN + visualisasi/counter
│   └── simulate_manual.py     # Simulasi perhitungan jarak & voting untuk dokumentasi laporan
│
├── outputs/
│   ├── metrics/               # Tabel hasil eksperimen nilai K, confusion matrix, & metrik evaluasi
│   └── figures/               # Grafik tren nilai K & visualisasi hasil/kesalahan klasifikasi
│
└── docs/
    ├── report_draft/          # Draf laporan sesuai template & catatan kontribusi anggota
    └── presentation/          # Outline/naskah & materi video presentasi kelompok
```

## Referensi
- Repositori rujukan utama alur *parking spot detection & counter*: [computer
