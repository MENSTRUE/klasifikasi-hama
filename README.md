# 🌿 Klasifikasi Hama Tanaman
### Real-Time Pest & Disease Detection — YOLOv8 + NLP

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10-blue?logo=python" />
  <img src="https://img.shields.io/badge/YOLOv8-Ultralytics-orange?logo=github" />
  <img src="https://img.shields.io/badge/PyTorch-2.5.1+cu121-red?logo=pytorch" />
  <img src="https://img.shields.io/badge/CUDA-12.1-green?logo=nvidia" />
  <img src="https://img.shields.io/badge/License-MIT-lightgrey" />
</p>

---

## 📌 Tentang Proyek

Sistem deteksi hama dan penyakit tanaman secara **real-time** menggunakan kamera HP atau laptop. Model dilatih dengan **14 dataset gabungan** mencakup **53 kelas** hama dan penyakit pada tanaman padi, cabai, tomat, melon, kubis, dan bawang.

Setelah hama terdeteksi, sistem menampilkan **panel NLP** berisi nama hama, tingkat bahaya, gejala, dan cara penanganan secara otomatis.

---

## 🎯 Demo

| Real-Time Detection | NLP Info Panel |
|---|---|
| Bounding box + confidence score | Nama, bahaya, gejala, penanganan |
| FPS 30+ (RTX 3050 Ti) | Preventif, organik, kimia |
| Tracking antar frame | Tekan `I` untuk detail di terminal |

---

## 🗂️ Kelas yang Didukung (53 Kelas)

| Kategori | Kelas |
|---|---|
| **Hama Umum** | `kutu_daun`, `kutu_kebul`, `thrips`, `ulat`, `melon_thrips`, `fruit_borer`, `cabbage_pest` |
| **Penyakit Cabai** | `antraknosa`, `busuk`, `fruit_rot`, `daun_keriting`, `virus_kuning`, `bercak_daun` |
| **Penyakit Padi** | `blast`, `rice_blast`, `tungro`, `bacterial_blight`, `hawar_daun_bakteri`, `brown_spot`, `bercak_coklat` |
| **Penyakit Bawang** | `botrytis_leaf_blight`, `downy_mildew`, `purple_blotch`, `stemphylium_leaf_blight`, `xanthomonas_leaf_blight` |
| **Penyakit Lain** | `layu_fusarium`, `busuk_daun`, `keriting_daun`, `rust`, `daun_kuning` |
| **Sehat** | `healthy`, `cabai_sehat`, `daun_sehat`, `padi_sehat`, `tomat_sehat` |

---

## 📊 Performa Model

| Metrik | Nilai |
|---|---|
| mAP@0.5 | **0.563** |
| mAP@0.5:0.95 | **0.360** |
| Precision | **0.619** |
| Recall | **0.528** |
| FPS (RTX 3050 Ti) | **~30 FPS** |
| Training Duration | 23 jam (100 epoch) |

> Model dilatih dengan YOLOv8s, image size 640, batch 8, GPU RTX 3050 Ti Laptop 4GB VRAM.

---

## 🚀 Instalasi

### 1. Clone repo
```bash
git clone https://github.com/MENSTRUE/klasifikasi-hama.git
cd klasifikasi-hama
```

### 2. Buat virtual environment
```bash
python -m venv .venv-gpu
# Windows:
.\.venv-gpu\Scripts\Activate.ps1
```

### 3. Install dependencies
```bash
pip install ultralytics torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu121
pip install requests
```

### 4. Download model weights
Model `best.pt` tidak disertakan di repo karena ukurannya besar.
> 📥 **[Download best.pt dari Google Drive](#)** ← *(isi link setelah upload)*

Taruh di:
```
runs/detect/pest_detection/run_20260509_2259/weights/best.pt
```

---

## 📁 Struktur Proyek

```
klasifikasi-hama/
│
├── step1_rapikan_dataset.py      # Unifikasi & cleaning semua dataset
├── step2_train_and_test.py       # Training YOLOv8 + validasi + inference
├── step3_realtime.py             # Real-time deteksi (tanpa NLP)
├── step4_generate_nlp_data.py    # Generate knowledge base NLP (Claude API)
├── step5_nlp_integration.py      # Real-time deteksi + panel NLP
│
├── nlp_data/
│   └── knowledge_base.json       # Database info hama (53 kelas)
│
├── .gitignore
└── README.md
```

---

## 🖥️ Cara Pakai

### Real-time dengan kamera laptop
```bash
python step5_nlp_integration.py --source 0
```

### Real-time dengan kamera HP (DroidCam / IP Webcam)
```bash
# WiFi (IP Webcam)
python step5_nlp_integration.py --source "http://192.168.x.x:8080/video"

# WiFi (DroidCam)
python step5_nlp_integration.py --source "http://192.168.x.x:4747/video"
```

### Dari foto
```bash
python step5_nlp_integration.py --source foto_hama.jpg
```

### Kontrol keyboard
| Tombol | Fungsi |
|---|---|
| `Q` / `ESC` | Keluar |
| `S` | Screenshot |
| `I` | Print info detail di terminal |

---

## 🔧 Training Ulang (Opsional)

Jika ingin training sendiri dari awal:

```bash
# Step 1: Rapikan dan unifikasi dataset
python step1_rapikan_dataset.py

# Step 2: Training
python step2_train_and_test.py
```

Edit konfigurasi di bagian atas `step2_train_and_test.py`:
```python
EPOCHS         = 100
BATCH          = 8       # sesuaikan VRAM GPU
MODEL_BACKBONE = "yolov8s.pt"
DEVICE         = "0"     # GPU
```

---

## 📦 Dataset

Dataset yang digunakan (tidak disertakan di repo, download manual dari Roboflow/Kaggle):

| Dataset | Sumber | Kelas |
|---|---|---|
| Cabbage Pest | Roboflow | 1 |
| Eggplant Disease | Roboflow | 4 |
| Hama Cabai | Roboflow | 5 |
| Hama Tanaman Padi | Roboflow | 6 |
| Rice Disease Detection | Roboflow | 4 |
| Tomat Cabe Padi | Roboflow | 8 |
| New Plant Diseases | Kaggle | 38 |
| IP102 | Kaggle | 102 |
| *...dan lainnya* | | |

---

## 🛠️ Tech Stack

- **Detection**: [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- **Deep Learning**: PyTorch 2.5.1 + CUDA 12.1
- **NLP Data**: Claude API (Anthropic)
- **Camera**: OpenCV + DroidCam
- **Language**: Python 3.10

---

## 📝 TODO

- [ ] Upload `best.pt` ke Google Drive & update link
- [ ] Tambah dataset hama lebih banyak
- [ ] Export model ke ONNX / TFLite untuk mobile
- [ ] Buat aplikasi Android/Flutter
- [ ] Fine-tune kelas dengan akurasi rendah (rust, stemphylium, dll)

---

## 👤 Author

**MENSTRUE**
- GitHub: [@MENSTRUE](https://github.com/MENSTRUE)

---

## 📄 Lisensi

MIT License — bebas digunakan untuk keperluan penelitian dan edukasi.
