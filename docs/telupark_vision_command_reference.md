# Command Reference — TelUPark-Vision

Panduan kumpulan perintah siap *copy-paste* untuk menjalankan seluruh alur proyek **TelUPark-Vision** di terminal VS Code (`PowerShell`), mulai dari aktivasi lingkungan virtual, ekstraksi fitur, pelatihan model k-NN, simulasi hitung manual, pemetaan koordinat slot, hingga pengujian video dan sinkronisasi GitHub.

> **Catatan Path:** Pastikan terminal VS Code berada di direktori utama proyek (`C:\Users\Windows 11\Projects\TelUPark-Vision`).

---

## 1. Persiapan Lingkungan Virtual & Dependensi

```powershell
# Pindah ke folder utama proyek
cd "C:\Users\Windows 11\Projects\TelUPark-Vision"

# Aktivasi virtual environment (Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# Instalasi seluruh library yang dibutuhkan
pip install -r requirements.txt
```

---

## 2. Validasi Kebocoran Data & Ekstraksi Fitur Tabular

```powershell
# Cek integritas split data dan potensi kebocoran data
python check_leakage_and_split.py

# Ekstraksi 12 fitur statistik warna/intensitas (32x32) ke CSV tabular
python src/extract_features.py
```
*Output utama:* `data/processed/features.csv`

---

## 3. Pelatihan Model k-NN & Evaluasi Lintas Nilai K

```powershell
# Melatih model k-NN dengan StandardScaler, tuning K, dan menyimpan artefak model
python src/train_knn.py
```
*Output utama:*
* Model & Scaler: `data/processed/knn_model.pkl`, `data/processed/scaler.pkl`
* Grafik Evaluasi: `outputs/figures/knn_k_tuning.png`, `outputs/figures/knn_confusion_matrix.png`

---

## 4. Simulasi Perhitungan Manual k-NN (Verifikasi Matematis)

```powershell
# Simulasi kelas 'empty' (indeks 0) dengan K=5
python src/simulate_manual.py --index 0 --k 5

# Simulasi kelas 'not empty' (indeks 3045) dengan K=5
python src/simulate_manual.py --index 3045 --k 5

# Perbandingan sensitivitas nilai K (K=3, K=5, K=7)
python src/simulate_manual.py --index 0 --k 3
python src/simulate_manual.py --index 0 --k 7
```

---

## 5. Pemetaan Koordinat Slot Parkir (`data/slots.json`)

```powershell
# Buka frame pertama video uji untuk memilih 4 titik sudut per petak parkir
python tools/pick_slots.py --video data/raw/sample_parking.mp4 --output data/slots.json
```
*Kontrol di jendela OpenCV:*
* **Klik kiri 4x:** Tandai 4 sudut searah jarum jam untuk 1 petak parkir.
* **Tekan `u`:** Batalkan 1 slot terakhir (*undo*).
* **Tekan `s` atau `q`:** Simpan hasil ke `data/slots.json` dan keluar.

---

## 6. Pengujian Prediksi Visual pada Video (`predict_video.py`)

```powershell
# Jalankan prediksi okupansi slot secara visual pada video uji
python src/predict_video.py --video data/raw/sample_parking.mp4 --slots data/slots.json --stride 3 --show
```
*Output utama:* `outputs/predicted_video.mp4` (diabaikan oleh Git melalui `.gitignore`)

---

## 7. Pemeriksaan File & Sinkronisasi ke GitHub

```powershell
# Cek status file yang berubah atau belum dilacak
git status

# Cek apakah file video besar sudah terabaikan oleh .gitignore
git check-ignore -v data/raw/sample_parking.mp4 outputs/predicted_video.mp4

# Sinkronisasi dengan remote repository (jika rekan tim baru melakukan push)
git pull --rebase

# Tambahkan seluruh perubahan, buat commit, dan push ke GitHub
git add .
git commit -m "Update TelUPark-Vision pipeline, slots configuration, and documentation"
git push
```