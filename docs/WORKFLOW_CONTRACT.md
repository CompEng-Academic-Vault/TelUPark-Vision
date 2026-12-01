# Kesepakatan Alur Kerja & Kontrak Input–Output — TelUPark-Vision

Dokumen ini menjadi pedoman bersama agar pengerjaan kolaboratif antara **VS Code** dan **Notebook** berjalan mulus, bebas bentrok file (*merge conflict*), serta memiliki kontrak input–output yang konsisten antar-modul di folder `src/`.

---

## Ringkasan 3 Kesepakatan Inti (Quick Reference)

Sebelum mulai menulis kode, cukup kunci tiga standar utama berikut:
1. **File Jembatan Fitur:** `data/processed/features.csv`
2. **Nama Kolom Target:** `label` (nilai kelas: `empty` dan `not empty`, atau `0` dan `1`)
3. **File Jembatan Model:** `data/processed/knn_model.pkl` (dan `data/processed/scaler.pkl` jika menggunakan *feature scaling*)

---

## 1. Kontrak Input–Output Tiap File `.py` (`src/`)

| File Skrip | Penanggung Jawab | Input Utama | Output yang Dihasilkan |
| :--- | :--- | :--- | :--- |
| `src/extract_features.py` | **Anggota 1 (Alya)** | Dataset *crop* slot parkir (`empty` vs. `not empty`, minimal 100 sampel) di `data/raw/` | `data/processed/features.csv` (kolom fitur numerik + kolom `label`) |
| `src/train_knn.py` | **Anggota 2 (Partner)** | `data/processed/features.csv` | • `data/processed/knn_model.pkl`<br>• `data/processed/scaler.pkl` (jika pakai *scaling*)<br>• Tabel metrik & grafik evaluasi di `outputs/` |
| `src/simulate_manual.py` | **Anggota 2 (Partner)** | `data/processed/features.csv` (dan `scaler.pkl` jika dipakai) | `outputs/metrics/manual_simulation.txt` (rincian hitung jarak & *voting* untuk Bab II.D laporan) |
| `src/predict_video.py` | **Anggota 1 (Alya)** | `data/processed/knn_model.pkl` (dan `scaler.pkl` jika dipakai) + *frame*/video/*mask* parkir | Gambar/video hasil deteksi status slot parkir & *counter* di `outputs/figures/` |

---

## 2. Aturan Struktur & Penamaan di GitHub

Agar tidak perlu bolak-balik mengubah kode saat digabung di repositori:

* **Kunci Lokasi & Nama File Operan:** Gunakan nama dan folder yang sama persis (`data/processed/features.csv`, `data/processed/knn_model.pkl`, dan `data/processed/scaler.pkl`).
* **Seragamkan Struktur `features.csv`:** Pastikan nama kolom kelas adalah `label` dengan format isi yang sama (`empty` / `not empty` atau `0` / `1`), sehingga pemanggilan seperti `df["label"]` langsung cocok tanpa penyesuaian ulang.
* **Gunakan *Path* Relatif dari *Root* Repo:** Selalu tulis *path* relatif seperti `data/processed/features.csv`. Hindari *path* lokal komputer pribadi (misalnya `C:\Users\...`) maupun *path* sementara platform (misalnya `/kaggle/input/...`) pada file `.py` akhir di GitHub.
* **Sinkronkan Hasil *Notebook* ke File `.py`:** Eksperimen bebas dilakukan di Kaggle/Jupyter Notebook terlebih dahulu, tetapi kode final wajib dipindahkan dan dirapikan ke file `.py` terkait (`train_knn.py` dan `simulate_manual.py`) di repositori GitHub.

---

## 3. Alur Eksekusi Berurutan

```text
data/raw/ (Dataset Crop Slot Parkir)
   │
   ▼  [src/extract_features.py — Anggota 1]
data/processed/features.csv
   │
   ├──▶ [src/train_knn.py — Anggota 2] ──▶ data/processed/knn_model.pkl (+ scaler.pkl) & outputs/
   │                                              │
   ├──▶ [src/simulate_manual.py — Anggota 2]      ▼
   │                                       [src/predict_video.py — Anggota 1]
   ▼                                              │
outputs/metrics/manual_simulation.txt             ▼
                                           outputs/figures/ (Visualisasi & Demo)
