# Naskah Presentasi & Demo — TelUPark-Vision

**Anggota Tim:**
- Alya Febriana Cipta
- Dimas Rasya Nayottama

**Media Rekaman:** Microsoft Teams (*Share Screen*)  
**Estimasi Total Durasi:** ~5–6 menit

---

## 1. Pembukaan & Latar Belakang Masalah (~45–60 detik)
**Pembicara:** Alya  
> *[Tampilkan halaman judul/awal laporan atau VS Code]*

**Alya:**  
"Halo semuanya, selamat siang/sore. Kami dari kelompok dengan anggota saya sendiri, Alya Febriana Cipta, dan rekan saya, Dimas Rasya Nayottama, akan mempresentasikan proyek tugas besar kami yang berjudul **TelUPark-Vision**."

"Proyek ini berangkat dari kebutuhan pemantauan ketersediaan ruang parkir yang cepat dan akurat di area dengan mobilitas tinggi seperti parkir Gedung TULT. Memasang sensor di tiap petak parkir biayanya cukup besar, sehingga pendekatan *computer vision* lewat kamera jauh lebih hemat karena satu kamera bisa memantau banyak slot sekaligus. Untuk pelatihan dan pengujian tahap ini, kami menggunakan dataset publik `clf-data` serta video eksternal `sample_parking.mp4`, karena ada keterbatasan SDM dan akses untuk mengambil data langsung dengan sudut pandang kamera atas di area parkir TULT."

---

## 2. Alur Data, Preprocessing & Model k-NN (~60–90 detik)
**Pembicara:** Dimas → Alya

**Dimas (Dataset & Preprocessing):**  
"Dataset utama yang kami pakai adalah `clf-data` dari repositori publik GitHub dengan total 6.090 citra *crop* slot parkir—terbagi seimbang 3.045 `empty` dan 3.045 `not empty`. Di tahap *preprocessing*, sistem menyaring file citra yang valid, mengubah ukuran setiap *crop* menjadi 32 × 32 piksel, lalu mengekstrak 12 fitur statistik warna dan intensitas: 6 fitur BGR, 4 fitur HSV, dan 2 fitur *Grayscale*. Setelah itu data dibagi menjadi 4.872 data latih dan 1.218 data uji, lalu dinormalisasi memakai *Z-score standardization* (`StandardScaler`) agar skala antar-fitur seimbang."

**Alya (Model k-NN & Simulasi Manual):**  
"Untuk klasifikasinya, kami menggunakan algoritma *k-Nearest Neighbors* atau k-NN. Cara kerjanya menghitung jarak Euclidean antara vektor fitur data uji dengan data latih, mengambil $K$ tetangga terdekat, lalu menentukan kelas lewat *majority voting*. Kami juga sudah menyusun simulasi perhitungan manual dan memverifikasinya terhadap implementasi kode agar alur perhitungannya transparan."

---

## 3. Hasil Evaluasi & Pemilihan $K$ Terbaik (~60–90 detik)
**Pembicara:** Alya → Dimas  
> *[Arahkan share screen ke output evaluasi / grafik tuning K & Confusion Matrix]*

**Alya (Hasil 5-Fold CV & Data Uji):**  
"Dari hasil evaluasi *5-Fold Cross-Validation* pada data latih, akurasi tertinggi berada di angka 0,9992 untuk $K = 1, 3, 5,$ dan $7$, dengan $K = 1$ terpilih karena memiliki standar deviasi paling kecil yaitu ±0,0004. Saat diuji ke 1.218 data uji—masing-masing 609 `empty` dan 609 `not empty`—model memperoleh *Accuracy*, *Precision*, *Recall*, dan *F1-Score* sebesar 1,0000."

**Dimas (Grafik Tuning K & Confusion Matrix):**  
"Di grafik *tuning* nilai $K$ ini terlihat akurasi validasi stabil tinggi di $K = 1$ sampai $7$, lalu mulai sedikit turun dan variansnya melebar saat $K$ diperbesar ke 9, 11, dan 15. Sementara di *Confusion Matrix* data uji, seluruh 609 sampel `empty` dan 609 sampel `not empty` terprediksi tepat tanpa kesalahan."

---

## 4. Demo Langsung Inferensi Video & Pemetaan ROI (~90–120 detik)
**Pembicara:** Dimas → Alya  
> *[Tampilkan terminal VS Code dan jendela prediksi video]*

**Dimas (Pemetaan ROI Manual `pick_slots.py`):**  
"Untuk pengujian pada video `sample_parking.mp4`, kami memetakan area *Region of Interest* atau ROI secara manual menggunakan `tools/pick_slots.py` yang tersimpan ke `data/slots.json`. Perlu ditekankan, kotak-kotak slot ini dipilih manual oleh pengguna, bukan hasil deteksi objek otomatis."

**Alya (Menjalankan `predict_video.py` & Hasil Visual):**  
"Sekarang kita jalankan `predict_video.py` pada `sample_parking.mp4`. Terlihat slot yang diprediksi `empty` ditandai kotak hijau dan `not empty` ditandai kotak merah, lengkap dengan ringkasan jumlah slot di bagian atas seperti `Empty: 2/4 | Not Empty: 2/4`."

---

## 5. Kesimpulan & Penutup (~30–45 detik)
**Pembicara:** Alya  
> *[Kembali ke tampilan laporan/ringkasan]*

**Alya:**  
"Sebagai kesimpulan, kombinasi 12 fitur statistik warna dan intensitas, `StandardScaler`, serta algoritma k-NN bekerja sangat kuat pada dataset pengujian, sementara akurasi di video nyata sangat dipengaruhi oleh ketepatan pemetaan ROI dan kondisi visual kamera. Ke depannya, sistem ini dapat dikembangkan dengan pengumpulan data langsung dari sudut pandang atas di area parkir TULT, deteksi batas slot secara otomatis, serta penambahan variasi pencahayaan dan cuaca."

"Sekian presentasi dan demo **TelUPark-Vision** dari kami, terima kasih atas perhatiannya."

---

## Catatan Teknis Saat Rekaman di MS Teams
- **Jaga transisi giliran:** Beri jeda sekitar 1 detik sebelum bergantian bicara agar audio tidak saling bertumpuk.
- **Siapkan aset sebelum menekan *Record*:** Buka terlebih dahulu grafik *tuning* $K$, *Confusion Matrix*, dan terminal VS Code dengan perintah `python src/predict_video.py --video data/raw/sample_parking.mp4 --slots data/slots.json --stride 3 --show` siap dijalankan.
