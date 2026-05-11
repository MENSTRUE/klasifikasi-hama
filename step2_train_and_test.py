"""
╔══════════════════════════════════════════════════════════════════╗
║        STEP 2 — TRAINING MODEL DETEKSI HAMA                     ║
║        YOLOv8 / YOLOv11 — Multi-Dataset Unified                 ║
╚══════════════════════════════════════════════════════════════════╝

CARA PAKAI:
  pip install ultralytics torch torchvision pillow
  python step2_train_and_test.py

SETELAH TRAINING SELESAI:
  - Model terbaik: runs/detect/pest_model/weights/best.pt
  - Hasil test gambar: runs/detect/pest_model/predict/
"""

import os, sys, cv2, time
import numpy as np
from pathlib import Path
from datetime import datetime

# ─────────────────────────── KONFIGURASI ────────────────────────────
# Path ke unified_dataset (hasil step1)
DATA_YAML = Path(r"D:\codingan\BI x dicoding\machine learning\unified_dataset\data.yaml")

# Path 1 gambar test (ganti sesuai file kamu)
TEST_IMAGE = Path(r"D:\codingan\BI x dicoding\machine learning\test_image.jpg")

# Model YOLO yang dipakai (pilih salah satu):
#   "yolov8n.pt"  → nano, paling ringan, cocok untuk awal
#   "yolov8s.pt"  → small, balance speed/accuracy
#   "yolov8m.pt"  → medium
#   "yolo11n.pt"  → YOLOv11 nano
MODEL_BACKBONE = "yolov8s.pt"

# Hyperparameter training
EPOCHS        = 100
IMGSZ         = 640
BATCH         = 8      # kurangi jika VRAM < 8GB (misal: 8 atau 4)
WORKERS       = 4
PATIENCE      = 20      # early stopping jika tidak ada improvement
DEVICE        = "0"     # "0" = GPU pertama, "cpu" = CPU only
PROJECT_NAME  = "pest_detection"
RUN_NAME      = f"run_{datetime.now().strftime('%Y%m%d_%H%M')}"

# Augmentasi (aktif semua untuk dataset pertanian)
AUGMENT_CFG = dict(
    hsv_h      = 0.015,
    hsv_s      = 0.7,
    hsv_v      = 0.4,
    degrees    = 10.0,
    translate  = 0.1,
    scale      = 0.5,
    fliplr     = 0.5,
    flipud     = 0.1,
    mosaic     = 1.0,
    mixup      = 0.1,
    copy_paste = 0.1,
)

# Confidence threshold untuk inference
CONF_THRESH = 0.25
IOU_THRESH  = 0.45
# ────────────────────────────────────────────────────────────────────


def check_requirements():
    """Cek dependencies sebelum mulai."""
    print("=" * 60)
    print("  CEK REQUIREMENTS")
    print("=" * 60)
    try:
        import torch
        cuda_ok = torch.cuda.is_available()
        print(f"  PyTorch  : {torch.__version__}")
        print(f"  CUDA     : {'✅ ' + torch.cuda.get_device_name(0) if cuda_ok else '❌ (pakai CPU)'}")
        if not cuda_ok:
            print("  ⚠️  Training di CPU akan sangat lambat!")
            print("     Pertimbangkan pakai Google Colab (GPU gratis)")
    except ImportError:
        print("  ❌ PyTorch belum terinstall: pip install torch torchvision")
        sys.exit(1)

    try:
        from ultralytics import YOLO
        import ultralytics
        print(f"  Ultralytics: {ultralytics.__version__}")
    except ImportError:
        print("  ❌ Ultralytics belum terinstall: pip install ultralytics")
        sys.exit(1)

    if not DATA_YAML.exists():
        print(f"\n  ❌ data.yaml tidak ditemukan: {DATA_YAML}")
        print("     Pastikan Step 1 (rapikan dataset) sudah dijalankan!")
        sys.exit(1)

    if not TEST_IMAGE.exists():
        print(f"\n  ⚠️  Test image tidak ditemukan: {TEST_IMAGE}")
        print("     Inference test akan dilewati.")

    print()


def train():
    """Training model YOLOv8/v11 dengan seluruh dataset."""
    from ultralytics import YOLO
    import yaml

    # Baca info kelas dari yaml
    with open(DATA_YAML, "r", encoding="utf-8") as f:
        data_info = yaml.safe_load(f)
    n_classes = data_info.get("nc", "?")
    class_names = data_info.get("names", [])

    print("=" * 60)
    print("  MULAI TRAINING")
    print("=" * 60)
    print(f"  Dataset YAML : {DATA_YAML}")
    print(f"  Jumlah kelas : {n_classes}")
    print(f"  Backbone     : {MODEL_BACKBONE}")
    print(f"  Epochs       : {EPOCHS}")
    print(f"  Batch size   : {BATCH}")
    print(f"  Image size   : {IMGSZ}x{IMGSZ}")
    print(f"  Device       : {DEVICE}")
    print()

    # Load model (download otomatis jika belum ada)
    model = YOLO(MODEL_BACKBONE)

    # Training
    start = time.time()
    results = model.train(
        data       = str(DATA_YAML),
        epochs     = EPOCHS,
        imgsz      = IMGSZ,
        batch      = BATCH,
        workers    = WORKERS,
        patience   = PATIENCE,
        device     = DEVICE,
        project    = PROJECT_NAME,
        name       = RUN_NAME,
        exist_ok   = True,
        verbose    = True,
        # Augmentasi
        **AUGMENT_CFG,
        # Optimizer
        optimizer  = "AdamW",
        lr0        = 0.001,
        lrf        = 0.01,
        weight_decay = 0.0005,
        warmup_epochs = 3,
        # Logging
        plots      = True,
        save       = True,
        save_period = 10,   # simpan checkpoint setiap 10 epoch
    )

    elapsed = time.time() - start
    hours, rem = divmod(int(elapsed), 3600)
    mins, secs = divmod(rem, 60)

    print("\n" + "=" * 60)
    print("  TRAINING SELESAI")
    print("=" * 60)
    print(f"  Durasi          : {hours}j {mins}m {secs}s")

    # Ambil path model terbaik
    best_weights = Path(PROJECT_NAME) / RUN_NAME / "weights" / "best.pt"
    if best_weights.exists():
        print(f"  Model terbaik   : {best_weights.resolve()}")
    else:
        # Fallback cari di runs/
        candidates = list(Path(".").glob(f"**/runs/**/{RUN_NAME}/weights/best.pt"))
        if candidates:
            best_weights = candidates[0]
            print(f"  Model terbaik   : {best_weights.resolve()}")

    return best_weights, class_names


def validate(best_weights: Path):
    """Validasi model pada test split."""
    from ultralytics import YOLO
    print("\n" + "=" * 60)
    print("  VALIDASI PADA TEST SET")
    print("=" * 60)

    model = YOLO(str(best_weights))
    metrics = model.val(
        data     = str(DATA_YAML),
        split    = "test",
        imgsz    = IMGSZ,
        batch    = BATCH,
        device   = DEVICE,
        project  = PROJECT_NAME,
        name     = RUN_NAME + "_val",
        exist_ok = True,
    )

    print(f"\n  📊 HASIL VALIDASI TEST SET:")
    print(f"  mAP@0.5       : {metrics.box.map50:.4f}")
    print(f"  mAP@0.5:0.95  : {metrics.box.map:.4f}")
    print(f"  Precision     : {metrics.box.mp:.4f}")
    print(f"  Recall        : {metrics.box.mr:.4f}")

    return metrics


def predict_single_image(best_weights: Path, class_names: list):
    """
    Inference 1 gambar test — tampilkan & simpan hasil deteksi.
    """
    from ultralytics import YOLO
    print("\n" + "=" * 60)
    print("  INFERENCE: TEST GAMBAR TUNGGAL")
    print("=" * 60)
    print(f"  Gambar : {TEST_IMAGE}")

    if not TEST_IMAGE.exists():
        print("  ⚠️  File tidak ditemukan, skip inference.")
        return

    model = YOLO(str(best_weights))

    results = model.predict(
        source      = str(TEST_IMAGE),
        conf        = CONF_THRESH,
        iou         = IOU_THRESH,
        imgsz       = IMGSZ,
        device      = DEVICE,
        save        = True,
        save_conf   = True,
        save_txt    = True,
        project     = PROJECT_NAME,
        name        = "predict_test",
        exist_ok    = True,
        line_width  = 2,
        show_labels = True,
        show_conf   = True,
    )

    # Print hasil ke konsol
    result = results[0]
    boxes  = result.boxes

    if boxes is None or len(boxes) == 0:
        print("\n  Tidak ada objek terdeteksi (coba turunkan conf_thresh)")
        return

    print(f"\n  ✅ DETEKSI: {len(boxes)} objek ditemukan")
    print(f"  {'No':<4} {'Kelas':<30} {'Conf':>6}  {'BBox (x1,y1,x2,y2)'}")
    print("  " + "-" * 70)

    for i, box in enumerate(boxes):
        cls_id   = int(box.cls[0])
        conf     = float(box.conf[0])
        x1,y1,x2,y2 = [int(v) for v in box.xyxy[0]]
        cls_name = class_names[cls_id] if cls_id < len(class_names) else f"kelas_{cls_id}"
        print(f"  {i+1:<4} {cls_name:<30} {conf:>6.3f}  ({x1},{y1},{x2},{y2})")

    # Simpan gambar hasil dengan anotasi manual juga (cv2 untuk preview)
    output_path = Path(PROJECT_NAME) / "predict_test"
    saved_files = list(output_path.glob("*.jpg")) + list(output_path.glob("*.png"))
    if saved_files:
        print(f"\n  Hasil disimpan di: {saved_files[0].resolve()}")

    # Visualisasi summary
    class_counts = {}
    for box in boxes:
        cls_id = int(box.cls[0])
        cls_name = class_names[cls_id] if cls_id < len(class_names) else f"kelas_{cls_id}"
        class_counts[cls_name] = class_counts.get(cls_name, 0) + 1

    print("\n  📋 RINGKASAN DETEKSI:")
    for cls_name, count in sorted(class_counts.items(), key=lambda x: -x[1]):
        print(f"     {cls_name}: {count}x")


def main():
    check_requirements()
    best_weights, class_names = train()
    validate(best_weights)
    predict_single_image(best_weights, class_names)

    print("\n" + "=" * 60)
    print("  ✅ PIPELINE SELESAI!")
    print("=" * 60)
    print(f"  Model     : {best_weights.resolve()}")
    print(f"  Project   : {Path(PROJECT_NAME).resolve()}")
    print()
    print("  NEXT STEP — Real-Time Inference:")
    print("  Jalankan: python step3_realtime.py")
    print()

if __name__ == "__main__":
    main()
