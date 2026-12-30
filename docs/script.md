# Naskah Presentasi & Demo — TelUPark-Vision (Durasi Minimal 7 Menit)

**Anggota Tim:**
- Alya Febriana Cipta (NIM: 101032400209)
- Dimas Rasya Nayottama (NIM: 101032400065)

**Media Rekaman:** Microsoft Teams (*Share Screen*)  
**Target Durasi:** Minimal 7 menit (~7–8,5 menit)  
**Aturan Giliran Bicara:** Pembukaan & Penutup oleh Alya; bagian tengah bergantian Alya & Dimas

---

## Ringkasan Waktu (Checklist Durasi)
1. **Pembukaan & Latar Belakang Masalah** — Alya (~60–75 detik)
2. **Dataset, Preprocessing & Ekstraksi Fitur** — Dimas (~75–90 detik)
3. **Model k-NN, Simulasi Manual & Pemilihan K** — Alya (~75–90 detik)
4. **Evaluasi Model, Grafik & Confusion Matrix** — Dimas (~60–75 detik)
5. **Demo Langsung: ROI Manual & Inferensi Video** — Dimas → Alya (~120–150 detik)
6. **Analisis Keterbatasan, Kesimpulan & Penutup** — Alya (~60–75 detik)

---

## 1. Pembukaan & Latar Belakang Masalah (~60–75 detik)
**Pembicara:** Alya  
> *[Tampilkan halaman judul laporan `TelUPark-Vision_GrupM_LaporanTubes.docx` atau struktur folder di VS Code]*

**Alya:**  
"Halo semuanya, selamat siang/sore. Kami dari Grup M—saya sendiri Alya Febriana Cipta dengan NIM 101032400209, dan rekan saya Dimas Rasya Nayottama dengan NIM 101032400065—akan mempresentasikan hasil tugas besar kami yang berjudul **TelUPark-Vision**."

"Latar belakang proyek ini berangkat dari permasalahan klasik di area parkir bervolume tinggi seperti Gedung TULT. Ketika informasi ketersediaan slot tidak tampil secara *real-time*, pengendara membuang waktu dan bahan bakar untuk berputar mencari petak kosong. Solusi sensor per petak seperti ultrasonik atau magnetik sebenarnya efektif, tetapi biaya instalasi dan perawatannya membesar seiring jumlah slot. Karena itu, kami merancang pendekatan *computer vision* berbasis kamera yang lebih ekonomis karena satu kamera bisa memantau banyak petak sekaligus."

"Perlu kami sampaikan sejak awal, meskipun konteks masalahnya mengangkat TULT, pelatihan dan pengujian pada tahap ini belum menggunakan dataset asli lahan parkir TULT akibat keterbatasan SDM serta kendala akses dan jangkauan untuk mengambil foto maupun video sudut pandang atas (*top-down view*) secara langsung di lokasi. Sebagai *proof of concept*, kami menggunakan dataset publik `clf-data` dan video eksternal `sample_parking.mp4`."

---

## 2. Dataset, Preprocessing & Ekstraksi Fitur (~75–90 detik)
**Pembicara:** Dimas  
> *[Arahkan share screen ke `src/extract_features.py` dan folder `data/processed/`]*

**Dimas:**  
"Dataset utama yang kami gunakan adalah `clf-data` dari repositori publik GitHub dengan total **6.090 citra *crop* slot parkir** yang berimbang: **3.045 `empty`** dan **3.045 `not empty`**. Keseimbangan 50:50 ini penting agar model tidak bias ke salah satu kelas."

"Pada tahap *preprocessing*, sistem menjalankan beberapa langkah penting. Pertama, penyaringan file citra agar hanya format valid yang terbaca dan tidak memunculkan *NaN*. Kedua, *resizing* setiap *crop* ke ukuran seragam **32 × 32 piksel** menggunakan `cv2.INTER_AREA`. Ketiga, ekstraksi **12 fitur statistik warna dan intensitas** ke dalam `data/processed/features.csv`, yang terdiri atas 6 fitur kanal BGR (`r_mean`, `g_mean`, `b_mean`, `r_std`, `g_std`, `b_std`), 4 fitur HSV (`s_mean`, `v_mean`, `s_std`, `v_std`), dan 2 fitur *Grayscale* (`gray_mean`, `gray_std`)."

"Setelah pengkodean label biner (`0` untuk `empty`, `1` untuk `not empty`), data dibagi 80:20 menjadi **4.872 data latih** dan **1.218 data uji**, lalu dinormalisasi menggunakan **Z-score standardization (`StandardScaler`)** yang di-*fit* hanya pada data latih untuk mencegah *data leakage*."

---

## 3. Model k-NN, Simulasi Manual & Pemilihan K (~75–90 detik)
**Pembicara:** Alya  
> *[Tampilkan `src/train_knn.py` dan `src/simulate_manual.py` atau bagian simulasi di laporan]*

**Alya:**  
"Untuk klasifikasinya, kami memilih **k-Nearest Neighbors (k-NN)** karena ringan, transparan secara matematis, dan cocok sebagai *baseline* yang dapat diaudit. Prediksi dihitung menggunakan jarak **Euclidean** pada ruang fitur ternormalisasi, lalu ditentukan lewat *majority voting* dari $K$ tetangga terdekat."

"Kami juga menyertakan simulasi perhitungan manual (`src/simulate_manual.py`) pada sampel terstandardisasi agar pembaca dan penguji bisa menelusuri bagaimana jarak dihitung dan diurutkan sebelum voting kelas; hasilnya selaras dengan keluaran `scikit-learn`."

"Untuk pemilihan parameter $K$, kami melakukan *5-Fold Cross-Validation* pada data latih. Nilai CV tertinggi berada di **0,9992** untuk $K \in \{1, 3, 5, 7\}$. Meskipun kandidat ganjil umum dipakai untuk menghindari seri pada voting, pada eksperimen kami **K = 1** terpilih otomatis karena memiliki standar deviasi paling kecil, yaitu **±0,0004**, lalu model dan *scaler* disimpan ke `data/processed/knn_model.pkl` dan `data/processed/scaler.pkl`."

---

## 4. Evaluasi Model, Grafik & Confusion Matrix (~60–75 detik)
**Pembicara:** Dimas  
> *[Buka `outputs/figures/knn_k_tuning.png` lalu `outputs/figures/knn_confusion_matrix.png`]*

**Dimas:**  
"Pada grafik *tuning* nilai $K$ ini, terlihat akurasi *5-Fold CV* bertahan stabil di **0,9992** pada $K = 1$ sampai $7$, lalu mulai sedikit turun ke **0,9982** di $K=9$, **0,9977** di $K=11$, dan **0,9975** di $K=15$ dengan rentang standar deviasi yang ikut melebar."

"Sementara pada *Confusion Matrix* untuk **1.218 data uji** (609 `empty` dan 609 `not empty`), seluruh sampel terklasifikasi tepat tanpa *False Positive* maupun *False Negative*. Artinya *Accuracy*, *Precision*, *Recall*, dan *F1-Score* mencapai **1,0000** pada *split* uji tersebut. Namun kami tetap membaca angka ini secara kritis: `clf-data` merupakan *crop* yang relatif rapi dan seragam, sehingga batas antar-kelasnya jelas."

---

## 5. Demo Langsung: ROI Manual & Inferensi Video (~120–150 detik)
**Pembicara:** Dimas → Alya  
> *[Tampilkan terminal VS Code dan `data/slots.json`]*

**Dimas (Penjelasan Pemetaan ROI Manual — ~45–60 detik):**  
"Sekarang kita masuk ke uji inferensi pada video `sample_parking.mp4`. Hal penting yang perlu kami tekankan: kotak-kotak petak parkir pada demo ini **bukan hasil deteksi objek otomatis**, melainkan **Region of Interest (ROI)** yang dipetakan secara manual oleh pengguna menggunakan `tools/pick_slots.py` dan disimpan ke `data/slots.json`."

"Di `data/slots.json`, setiap slot direpresentasikan sebagai 4 titik koordinat polygon. Kalau batas polygon terlalu lebar atau bergeser keluar petak, piksel latar belakang bisa ikut tercampur dan menurunkan akurasi. Pada sesi persiapan sebelumnya kami juga sempat mengalami kendala *freeze* saat menutup jendela OpenCV, jadi untuk demo ini kami memakai konfigurasi slot yang sudah stabil dan terverifikasi."

**Alya (Eksekusi `predict_video.py` & Pembahasan Hasil — ~60–90 detik):**  
> *[Jalankan `python src/predict_video.py --video data/raw/sample_parking.mp4 --slots data/slots.json --stride 3 --show`]*

"Kita jalankan perintah `predict_video.py` dengan `--stride 3` dan `--show`. Jendela **TelUPark-Vision Video Prediction** muncul dan memproses *frame* video secara berkala. Terlihat petak yang diprediksi `empty` diberi bingkai hijau, sedangkan `not empty` diberi bingkai merah, dengan ringkasan di pojok kiri atas **`Empty: 2/4 | Not Empty: 2/4`**."

"Pemilihan 4 petak sampel (2 kosong dan 2 terisi) dipakai sebagai verifikasi representatif di video ini; jika ingin memantau lebih banyak petak, koordinat slot baru cukup ditambahkan ke `slots.json`."

---

## 6. Analisis Keterbatasan, Kesimpulan & Penutup (~60–75 detik)
**Pembicara:** Alya  
> *[Kembali ke bagian Kesimpulan & Referensi di laporan / repositori GitHub]*

**Alya:**  
"Sebagai kesimpulan, kombinasi ekstraksi 12 fitur statistik warna dan intensitas, `StandardScaler`, dan k-NN ($K=1$) sangat efektif pada dataset `clf-data` (CV 0,9992; *test* 1,0000). Namun pada pengujian video, keandalan sistem sangat bergantung pada presisi pemetaan ROI serta kondisi pencahayaan, bayangan, dan sudut pandang kamera."

"Untuk pengembangan lanjutan, kami menargetkan pengumpulan data primer dari kamera sudut pandang atas di area parkir TULT, penambahan modul deteksi batas slot otomatis agar tidak bergantung penuh pada pemetaan manual, serta perluasan variasi data untuk malam hari dan cuaca berbeda. Seluruh kode, dokumentasi, dan tautan repositori acuan dataset sudah kami cantumkan di laporan dan GitHub."

"Sekian presentasi dan demo **TelUPark-Vision** dari Grup M. Terima kasih atas perhatiannya."

---

## Catatan Teknis Saat Rekaman di MS Teams
- **Jeda transisi:** Beri jeda ±1 detik saat bergantian bicara agar suara tidak saling menimpa.
- **Cadangan demo:** Jika *frame rate* saat *share screen* terasa berat, siapkan rekaman *preview* singkat atau pastikan `--stride 3` berjalan lancar sebelum menekan *Record*.
- **Kontrol jendela:** Tutup jendela OpenCV dengan `q`/`Esc` (atau *Kill Terminal* bila *freeze*) sebelum mengakhiri rekaman.
