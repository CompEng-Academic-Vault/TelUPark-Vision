# TelUPark-Vision

telu-parkvision/
├── README.md                  # Ringkasan proyek, cara instalasi, & cara menjalankan skrip
├── requirements.txt           # Daftar library (opencv-python, numpy, pandas, scikit-learn, matplotlib)
├── .gitignore                 # Abaikan cache Python, env, file sementara, & output besar yang tidak perlu
│
├── data/
│   ├── raw/                   # Dataset crop slot parkir (empty & not empty, min. 100 sampel) & mask/video referensi
│   └── processed/             # Hasil ekstraksi fitur numerik + scaling (csv/npz) yang dipakai train/test & simulasi
│
├── src/
│   ├── extract_features.py    # Baca crop slot -> resize & ekstrak fitur numerik ringkas (mis. statistik RGB/HSV)
│   ├── train_knn.py           # Split/CV, scaling, uji beberapa nilai K, simpan model/scaler & hasil metrik
│   ├── predict_video.py       # Adaptasi alur mask -> bounding box -> crop -> prediksi KNN + visualisasi status/counter
│   └── simulate_manual.py     # Ambil 1 data uji + beberapa data latih -> cetak tabel jarak & voting untuk Bab II.D
│
├── outputs/
│   ├── metrics/               # Tabel hasil variasi K, confusion matrix, & ringkasan metrik evaluasi
│   └── figures/               # Grafik akurasi/F1 vs nilai K & contoh visualisasi prediksi/misclassification
│
└── docs/
    ├── report_draft/          # Draf laporan (sesuai template) & catatan pembagian kontribusi anggota
    └── presentation/          # Outline/script & bahan video presentasi kelompok
