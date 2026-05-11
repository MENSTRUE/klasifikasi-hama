"""
╔══════════════════════════════════════════════════════════════════╗
║        STEP 3 — REAL-TIME DETEKSI HAMA (KAMERA)                 ║
║        Tekan Q untuk keluar | S untuk screenshot                 ║
╚══════════════════════════════════════════════════════════════════╝

CARA PAKAI:
  python step3_realtime.py
  python step3_realtime.py --source 0          # kamera default
  python step3_realtime.py --source video.mp4  # dari video file
  python step3_realtime.py --source foto.jpg   # foto sekali jalan
"""

import cv2, time, argparse, yaml
import numpy as np
from pathlib import Path
from collections import deque
from datetime import datetime

# ─────────────────────────── KONFIGURASI ────────────────────────────
BEST_WEIGHTS  = Path(r"pest_detection/weights/best.pt")   # ganti sesuai path kamu
DATA_YAML     = Path(r"D:\codingan\BI x dicoding\machine learning\unified_dataset\data.yaml")
CONF_THRESH   = 0.35
IOU_THRESH    = 0.45
IMGSZ         = 640
DEVICE        = "0"    # "0"=GPU, "cpu"=CPU
CAMERA_INDEX  = 0      # 0=kamera default, 1=kamera kedua, dll
SHOW_FPS      = True
SAVE_OUTPUT   = False  # True = rekam video hasil deteksi
# ────────────────────────────────────────────────────────────────────

# Palet warna per kelas (auto-generate)
def generate_colors(n):
    np.random.seed(42)
    return [tuple(int(c) for c in np.random.randint(50, 255, 3)) for _ in range(n)]


def load_class_names(yaml_path: Path) -> list:
    try:
        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        names = data.get("names", [])
        if isinstance(names, dict):
            return [names[k] for k in sorted(names.keys())]
        return list(names)
    except:
        return []


def draw_detections(frame, boxes, class_names, colors, conf_thresh):
    """Gambar bounding box + label di frame."""
    if boxes is None or len(boxes) == 0:
        return frame, {}

    class_counts = {}
    h, w = frame.shape[:2]

    for box in boxes:
        conf = float(box.conf[0])
        if conf < conf_thresh:
            continue

        cls_id = int(box.cls[0])
        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0]]
        cls_name = class_names[cls_id] if cls_id < len(class_names) else f"cls_{cls_id}"
        color = colors[cls_id % len(colors)]

        # Bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Label background
        label = f"{cls_name} {conf:.2f}"
        (lw, lh), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        label_y = max(y1, lh + 8)
        cv2.rectangle(frame, (x1, label_y - lh - 6), (x1 + lw + 2, label_y + baseline), color, -1)
        cv2.putText(frame, label, (x1 + 1, label_y - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        class_counts[cls_name] = class_counts.get(cls_name, 0) + 1

    return frame, class_counts


def draw_overlay(frame, fps, class_counts, total_det):
    """Gambar panel info di pojok kiri atas."""
    h, w = frame.shape[:2]
    overlay = frame.copy()
    panel_h = max(80, 30 + 20 * len(class_counts))
    cv2.rectangle(overlay, (0, 0), (260, panel_h), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.5, frame, 0.5, 0)

    y = 20
    cv2.putText(frame, f"FPS: {fps:.1f}", (8, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)
    y += 22
    cv2.putText(frame, f"Deteksi: {total_det}", (8, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 1)
    y += 22
    for cls, count in sorted(class_counts.items(), key=lambda x: -x[1]):
        cv2.putText(frame, f"  {cls[:22]}: {count}", (8, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 200), 1)
        y += 18

    # Watermark
    cv2.putText(frame, "Pest Detection | Q=quit S=screenshot",
                (8, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1)
    return frame


def find_available_cameras(max_index=5):
    """Scan semua kamera yang tersedia."""
    available = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                available.append(i)
            cap.release()
    return available


def run_realtime(source, model, class_names, colors):
    """Loop utama real-time deteksi."""

    # Auto-detect kamera
    if str(source) == "0":
        print("  🔍 Scanning kamera yang tersedia...")
        cams = find_available_cameras()
        if not cams:
            print("  ❌ Tidak ada kamera ditemukan!")
            return
        print(f"  ✅ Kamera ditemukan di index: {cams}")
        if len(cams) > 1:
            source = cams[-1]  # HP biasanya index lebih besar
            print(f"  ℹ️  Pakai index {source} (kamera HP)")
            print(f"     Kalau salah coba: python step3_realtime.py --source {cams[0]}")
        else:
            source = cams[0]

    # Buka source
    if str(source).isdigit():
        cap = cv2.VideoCapture(int(source), cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(str(source))

    if not cap.isOpened():
        print(f"  ❌ Tidak bisa buka source: {source}")
        print(f"  💡 Pastikan DroidCam Client sudah dibuka dan HP tersambung USB")
        print(f"     Coba manual: python step3_realtime.py --source 1")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # Info kamera
    fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"  Source  : {source}")
    print(f"  Resolusi: {fw}x{fh}")
    print(f"  Model   : {BEST_WEIGHTS}")
    print(f"  Conf    : {CONF_THRESH}  |  IoU: {IOU_THRESH}")
    print(f"\n  🟢 Streaming dimulai — tekan Q untuk keluar, S untuk screenshot\n")

    # Video writer (opsional)
    writer = None
    if SAVE_OUTPUT:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = f"output_{ts}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_path, fourcc, 30, (fw, fh))
        print(f"  Merekam ke: {out_path}")

    fps_buffer = deque(maxlen=30)
    prev_time = time.time()
    screenshot_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("  Stream selesai atau frame kosong.")
            break

        # Inference + Tracking dengan fallback  ← harus sejajar dengan if not ret
        try:
            results = model.track(
                source=frame,
                conf=CONF_THRESH,
                iou=IOU_THRESH,
                imgsz=IMGSZ,
                device=DEVICE,
                verbose=False,
                persist=True,
            )
        except Exception:
            results = model.predict(
                source=frame,
                conf=CONF_THRESH,
                iou=IOU_THRESH,
                imgsz=IMGSZ,
                device=DEVICE,
                verbose=False,
            )

        # Hitung FPS
        now = time.time()

        # Hitung FPS
        now = time.time()
        fps_buffer.append(1.0 / max(now - prev_time, 1e-6))
        fps = np.mean(fps_buffer)
        prev_time = now

        # Gambar hasil
        result = results[0]
        frame, class_counts = draw_detections(frame, result.boxes, class_names, colors, CONF_THRESH)
        total_det = sum(class_counts.values())

        if SHOW_FPS:
            frame = draw_overlay(frame, fps, class_counts, total_det)

        cv2.imshow("Pest Detection — Real-Time", frame)
        if writer:
            writer.write(frame)

        # Input keyboard
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:  # Q atau ESC
            print("\n  Keluar...")
            break
        elif key == ord("s"):             # Screenshot
            screenshot_count += 1
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            fname = f"screenshot_{ts}_{screenshot_count}.jpg"
            cv2.imwrite(fname, frame)
            print(f"  📸 Screenshot disimpan: {fname}")

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print("  ✅ Selesai.")


def run_single_image(image_path, model, class_names, colors):
    """Inference satu gambar, tampilkan hasilnya."""
    frame = cv2.imread(str(image_path))
    if frame is None:
        print(f"❌ Tidak bisa baca gambar: {image_path}")
        return

    results = model.predict(
        source  = frame,
        conf    = CONF_THRESH,
        iou     = IOU_THRESH,
        imgsz   = IMGSZ,
        device  = DEVICE,
        verbose = False,
    )
    result = results[0]
    frame, class_counts = draw_detections(frame, result.boxes, class_names, colors, CONF_THRESH)
    total_det = sum(class_counts.values())
    frame = draw_overlay(frame, 0, class_counts, total_det)

    # Simpan hasil
    out_name = Path(image_path).stem + "_detected.jpg"
    cv2.imwrite(out_name, frame)
    print(f"\n  ✅ {total_det} objek terdeteksi")
    for cls, cnt in sorted(class_counts.items(), key=lambda x: -x[1]):
        print(f"     {cls}: {cnt}x")
    print(f"  Hasil disimpan: {out_name}")

    # Tampilkan
    cv2.imshow("Pest Detection", frame)
    print("  Tekan tombol apapun untuk tutup...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def main():
    global CONF_THRESH, IOU_THRESH, BEST_WEIGHTS  # ← harus di awal fungsi

    parser = argparse.ArgumentParser(description="Real-time Pest Detection")
    parser.add_argument("--source", default=str(CAMERA_INDEX),
                        help="Sumber: 0=kamera, path video, atau path gambar")
    parser.add_argument("--weights", default=str(BEST_WEIGHTS),
                        help="Path ke model best.pt")
    parser.add_argument("--conf", type=float, default=CONF_THRESH)
    parser.add_argument("--iou",  type=float, default=IOU_THRESH)
    args = parser.parse_args()

    CONF_THRESH   = args.conf
    IOU_THRESH    = args.iou
    BEST_WEIGHTS  = Path(args.weights)

    print("=" * 60)
    print("  PEST DETECTION — REAL-TIME")
    print("=" * 60)

    # Load model
    try:
        from ultralytics import YOLO
    except ImportError:
        print("❌ pip install ultralytics")
        return

    if not BEST_WEIGHTS.exists():
        # Cari otomatis
        candidates = sorted(Path(".").glob("**/weights/best.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
        if candidates:
            BEST_WEIGHTS = candidates[0]
            print(f"  ℹ️  Model ditemukan otomatis: {BEST_WEIGHTS}")
        else:
            print(f"❌ Model tidak ditemukan: {BEST_WEIGHTS}")
            print("   Jalankan dulu: python step2_train_and_test.py")
            return

    model = YOLO(str(BEST_WEIGHTS))
    class_names = load_class_names(DATA_YAML)
    if not class_names:
        # Fallback dari model
        class_names = list(model.names.values()) if model.names else []
    colors = generate_colors(max(len(class_names), 10))

    print(f"  Kelas  : {len(class_names)}")
    print(f"  Device : {DEVICE}")

    # Tentukan mode
    source = args.source
    src_path = Path(source)
    if src_path.exists() and src_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
        run_single_image(src_path, model, class_names, colors)
    else:
        run_realtime(source, model, class_names, colors)


if __name__ == "__main__":
    main()