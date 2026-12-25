# Klasifikasi Jenis Kendaraan untuk Pemantauan Lalu Lintas

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow%20%2F%20Keras-Transfer%20Learning-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Community%20Cloud-FF4B4B)

Proyek Ujian Akhir Praktikum (UAP) Pembelajaran Mesin Laboratorium Informatika, Universitas Muhammadiyah Malang (UMM).

* **Tautan Demo Langsung:** https://feml-vehicle-classification.streamlit.app/
* **Tautan Repositori GitHub:** https://github.com/Nullspecter-ops/vehicle-classification
* **Pengembang:** Muhammad Rifqi Amiluddin (`Nullspecter-ops`)

---

## 1. Deskripsi Proyek

### Latar Belakang & Tujuan
Pemantauan arus dan komposisi lalu lintas secara manual membutuhkan waktu dan rentan terhadap kesalahan pencatatan. Proyek ini mengembangkan aplikasi web berbasis *deep learning* untuk mengklasifikasikan citra kendaraan ke dalam empat kategori utama (**Bus**, **Car**, **Motorcycle**, dan **Truck**), sekaligus membandingkan kinerja dua arsitektur *Transfer Learning* (**MobileNetV2** dan **InceptionV3**).

### Fitur Aplikasi Web (Streamlit)
* **Beranda:** Ringkasan jumlah kelas, ukuran dataset seimbang, akurasi kedua model, dan verifikasi kelengkapan artefak (`7/7`).
* **Klasifikasi & Hitung Jenis Kendaraan:**
  * *Mode 1 Gambar:* Prediksi satu foto dengan pilihan perbandingan langsung (`MobileNetV2` vs `InceptionV3`) atau model tunggal, lengkap dengan distribusi probabilitas dan waktu inferensi.
  * *Mode Batch Upload:* Unggah banyak foto sekaligus untuk menghitung jumlah & proporsi kendaraan serta mengunduh rekap dalam format CSV.
* **Evaluasi & Perbandingan Model:** Menampilkan metrik *test set*, performa per kelas, distribusi dataset, kurva *training* dua tahap, dan *confusion matrix*.

### Sumber Dataset & Prapemrosesan
* **Sumber:** [Roboflow Universe — `paul-guerrie-tang1/vehicle-classification-eapcd` (v11)](https://universe.roboflow.com/paul-guerrie-tang1/vehicle-classification-eapcd)
* **Data mentah (4 kelas):** 13.933 gambar
* **Pembersihan data:** 52 gambar gelap/polos (`dark_or_blank`) dihapus (`duplicate`: 0, `corrupt`: 0, `too_small`: 0)
* **Penyeimbangan kelas (*balancing*):** 1.500 gambar per kelas → **6.000 gambar total**
* **Pembagian dataset:**
  * *Training*: **4.800 gambar** (80%)
  * *Validation*: **600 gambar** (10%)
  * *Testing*: **600 gambar** (10% — 150 gambar per kelas)

![Distribusi Dataset](Artifacts/dataset_distribution.png)

---

## 2. Langkah-langkah Instalasi & Menjalankan Lokal

### Prasyarat
* Python 3.10 atau lebih baru
* Git

### Instalasi
1. *Clone* repositori ini:
   ```bash
   git clone [https://github.com/Nullspecter-ops/vehicle-classification.git](https://github.com/Nullspecter-ops/vehicle-classification.git)
   cd vehicle-classification
   ```

2. Buat dan aktifkan *virtual environment* (disarankan):
   ```bash
   python -m venv .venv
   # Windows (CMD)
   .venv\Scripts\activate
   # Linux / macOS
   source .venv/bin/activate
   ```

3. Pasang seluruh dependensi:
   ```bash
   pip install -r requirements.txt
   ```

4. Jalankan aplikasi Streamlit:
   ```bash
   streamlit run uap_ml.py
   ```

5. Buka browser ke alamat lokal yang muncul (umumnya `http://localhost:8501`).

> **Catatan Notebook:** Saat menjalankan ulang `UAP ML.ipynb` di Google Colab, ganti nilai `api_key="MY_API_KEY"` dengan API Key akun Roboflow Anda sendiri.

---

## 3. Deskripsi Model

Kedua model dilatih menggunakan strategi *Transfer Learning* **dua tahap** (*Stage 1*: *feature extraction* dengan *backbone* dibekukan, *Stage 2*: *fine-tuning* sebagian layer atas). Seluruh evaluasi akhir menggunakan bobot terbaik dari **Stage 2 (Fine-Tuned)**.

| Aspek | MobileNetV2 | InceptionV3 |
| :--- | :---: | :---: |
| **Ukuran Input** | 224 × 224 | 299 × 299 |
| **Total Parameter** | 2.263.108 (~2,26 juta) | 21.810.980 (~21,81 juta) |
| **Ukuran File Model** | 21,52 MB | 84,25 MB* *(training: 164,71 MB)* |
| **Jumlah Epoch** | 17 epoch (*fine-tuning* mulai epoch ke-8) | 16 epoch (*fine-tuning* mulai epoch ke-7) |
| **Waktu Pelatihan** | 2.150,5 detik (~35 menit 51 detik) | 3.001,4 detik (~50 menit 1 detik) |
| **Inferensi (GPU batch)** | 34,13 ms / gambar | 22,78 ms / gambar |

*\*File `Artifacts/inceptionv3_vehicle.keras` disimpan ulang tanpa state optimizer (`compile=False`) untuk kebutuhan deployment sehingga ukuran turun dari 164,71 MB menjadi 84,25 MB tanpa mengubah bobot prediksi.*

* **MobileNetV2:** Arsitektur ringan berbasis *depthwise separable convolutions* dan *inverted residuals*. Sangat hemat ukuran file dan parameter, cocok untuk perangkat berkapasitas terbatas atau kebutuhan *deployment* ringkas.
* **InceptionV3:** Arsitektur lebih dalam dengan blok paralel multi-skala (konvolusi 1×1, 3×3, 5×5) dan resolusi input lebih tinggi (299×299), sehingga mampu menangkap detail struktur bodi kendaraan yang lebih halus.

---

## 4. Hasil dan Analisis

### Perbandingan Metrik *Test Set* (600 Gambar)

| Metrik | MobileNetV2 | InceptionV3 | Selisih (InceptionV3 vs MobileNetV2) |
| :--- | :---: | :---: | :---: |
| **Test Accuracy** | **92,83%** (557/600) | **94,00%** (564/600) | **+1,17 pp** (+7 prediksi benar) |
| **Macro Precision** | 92,93% | 94,09% | +1,16 pp |
| **Macro Recall** | 92,83% | 94,00% | +1,17 pp |
| **Macro F1-Score** | 92,86% | 94,03% | +1,16 pp |
| **Weighted F1-Score** | 92,86% | 94,03% | +1,16 pp |

### Performa per Kelas (*Support*: 150 Gambar / Kelas)

| Kelas | MobileNetV2 (Precision / Recall / F1) | InceptionV3 (Precision / Recall / F1) |
| :--- | :---: | :---: |
| **Bus** | 96,55% / 93,33% / 94,92% | 98,63% / 96,00% / **97,30%** |
| **Car** | 88,54% / 92,67% / **90,55%** | 87,90% / 92,00% / 89,90% |
| **Motorcycle** | 97,30% / 96,00% / 96,64% | 98,67% / 98,67% / **98,67%** |
| **Truck** | 89,33% / 89,33% / 89,33% | 91,16% / 89,33% / **90,24%** |

### Kurva Pelatihan (*Training Curves*)
![Kurva Training](Artifacts/training_curves.png)

* **Puncak Validasi:** `MobileNetV2` mencapai `val_accuracy` tertinggi **94,00%** (epoch ke-10 & ke-15) dengan `val_loss` terendah **0,1732** (epoch ke-13), sedangkan `InceptionV3` mencapai `val_accuracy` tertinggi **95,50%** (epoch ke-13) dengan `val_loss` terendah **0,1315** (epoch ke-13).
* **Dampak *Fine-Tuning*:** Pada kedua model, penurunan *validation loss* berlanjut signifikan tepat setelah masuk tahap *fine-tuning* (`MobileNetV2`: 0,2210 → 0,1952 pada epoch ke-8; `InceptionV3`: 0,1731 → 0,1541 pada epoch ke-7).
* **Pola `val_accuracy` > `train_accuracy` di awal:** Wajar terjadi pada skema *transfer learning* karena augmentasi data dan mekanisme regularisasi aktif saat *training*, tetapi dinonaktifkan ketika menghitung metrik pada data validasi.

### Confusion Matrix & Analisis Kesalahan
![Confusion Matrix](Artifacts/confusion_matrices.png)

* **MobileNetV2** (43 salah prediksi): `Bus` `[140, 2, 0, 8]`, `Car` `[2, 139, 3, 6]`, `Motorcycle` `[0, 4, 144, 2]`, `Truck` `[3, 12, 1, 134]`.
* **InceptionV3** (36 salah prediksi): `Bus` `[144, 3, 0, 3]`, `Car` `[1, 138, 1, 10]`, `Motorcycle` `[0, 2, 148, 0]`, `Truck` `[1, 14, 1, 134]`.

**Temuan Utama:**
1. **`InceptionV3` unggul signifikan membedakan `Bus` vs `Truck`:** Kesalahan silang `Bus ↔ Truck` turun dari **11 kasus** pada `MobileNetV2` (8 *Bus* diprediksi *Truck*, 3 *Truck* diprediksi *Bus*) menjadi hanya **4 kasus** pada `InceptionV3` (3 dan 1).
2. **`Motorcycle` paling mudah dikenali:** Karena siluet roda dua sangat berbeda dari kendaraan roda empat+, `InceptionV3` mencapai F1 **98,67%** (148/150 benar tanpa tertukar ke `Bus` atau `Truck`).
3. **Kesalahan tersisa didominasi `Car ↔ Truck`:** Pada `InceptionV3`, 24 dari 36 kesalahan (**66,7%**) berasal dari pasangan `Car ↔ Truck` (10 *Car* → *Truck*, 14 *Truck* → *Car*), dibanding 18 dari 43 kesalahan (**41,9%**) pada `MobileNetV2`. Hal ini wajar karena kendaraan seperti *pickup*, *double cabin*, atau SUV besar memiliki proporsi visual yang berada di area abu-abu antara `Car` dan `Truck`.
4. **Trade-off Efisiensi:** `MobileNetV2` jauh lebih ringan (21,52 MB vs 84,25 MB deployment / 164,71 MB training) dan waktu latihnya ~14 menit lebih cepat. Menariknya, pada pengujian *throughput GPU batch*, `InceptionV3` tercatat lebih cepat per gambar (**22,78 ms** vs **34,13 ms**) karena konvolusi standar padat lebih optimal di GPU dibanding *depthwise separable convolutions* yang cenderung terbatas *memory bandwidth*.

---

## 5. Tautan Demo Langsung

Aplikasi sudah di-*deploy* secara publik di **Streamlit Community Cloud**:

> **https://feml-vehicle-classification.streamlit.app/**

---

## 6. Struktur Repositori

```text
vehicle-classification/
├── Artifacts/
│   ├── class_names.json
│   ├── confusion_matrices.png
│   ├── dataset_distribution.png
│   ├── inceptionv3_vehicle.keras
│   ├── mobilenetv2_vehicle.keras
│   ├── model_comparison.json
│   └── training_curves.png
├── .gitignore
├── README.md
├── requirements.txt
├── UAP ML.ipynb
└── uap_ml.py
```
