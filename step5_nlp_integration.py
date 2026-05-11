"""
╔══════════════════════════════════════════════════════════════════╗
║        STEP 5 — INTEGRASI NLP + YOLO REAL-TIME                  ║
║        Deteksi hama + tampilkan info & cara penanganan          ║
╚══════════════════════════════════════════════════════════════════╝

CARA PAKAI:
  python step5_nlp_integration.py --source "http://192.168.137.95:4747/video"
  python step5_nlp_integration.py --source 0
  python step5_nlp_integration.py --source foto_hama.jpg

FITUR:
  - Real-time deteksi hama dengan YOLO
  - Panel NLP di sebelah kanan: nama, gejala, penanganan
  - Tekan I untuk info detail di terminal
  - Tekan S untuk screenshot
  - Tekan Q untuk keluar
"""

import cv2, time, argparse, json, textwrap
import numpy as np
from pathlib import Path
from collections import deque
from datetime import datetime

# ─────────────────────────── KONFIGURASI ────────────────────────────
BEST_WEIGHTS = Path(r"runs/detect/pest_detection/run_20260509_2259/weights/best.pt")
DATA_YAML    = Path(r"D:\codingan\BI x dicoding\machine learning\unified_dataset\data.yaml")
KB_JSON      = Path("nlp_data/knowledge_base.json")
CONF_THRESH  = 0.35
IOU_THRESH   = 0.45
IMGSZ        = 640
DEVICE       = "0"
PANEL_WIDTH  = 380   # lebar panel NLP di kanan
# ────────────────────────────────────────────────────────────────────

# ── Warna tema ──
COLOR_BG      = (20, 20, 20)
COLOR_TITLE   = (0, 220, 255)
COLOR_LABEL   = (255, 200, 0)
COLOR_TEXT    = (220, 220, 220)
COLOR_SAFE    = (50, 205, 50)
COLOR_WARN    = (0, 165, 255)
COLOR_DANGER  = (0, 0, 220)
COLOR_BOX     = (100, 255, 100)

BAHAYA_COLOR = {
    "aman":         COLOR_SAFE,
    "rendah":       COLOR_SAFE,
    "sedang":       COLOR_WARN,
    "tinggi":       COLOR_DANGER,
    "sangat tinggi":(0, 0, 180),
}


def load_knowledge_base(path: Path) -> dict:
    """Load knowledge base JSON ke dict {label: info}."""
    if not path.exists():
        print(f"  ⚠️  Knowledge base tidak ditemukan: {path}")
        print(f"     Jalankan dulu: python step4_generate_nlp_data.py")
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {item["label"]: item for item in data}


def get_info(kb: dict, label: str) -> dict:
    return kb.get(label, {
        "label": label,
        "nama_indonesia": label.replace("_", " ").title(),
        "jenis": "tidak diketahui",
        "deskripsi": "Informasi tidak tersedia di knowledge base.",
        "penanganan": {"darurat": "Hubungi penyuluh pertanian setempat."},
        "tingkat_bahaya": "tidak diketahui",
    })


def generate_colors(n):
    np.random.seed(42)
    return [tuple(int(c) for c in np.random.randint(80, 255, 3)) for _ in range(n)]


def wrap_text(text: str, max_chars: int) -> list[str]:
    """Wrap teks ke list baris."""
    return textwrap.wrap(str(text), width=max_chars) or [""]


def draw_text_wrapped(img, lines: list, x: int, y: int, font_scale=0.38,
                      color=COLOR_TEXT, thickness=1, line_height=16):
    """Gambar teks multi-baris."""
    for line in lines:
        cv2.putText(img, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, color, thickness, cv2.LINE_AA)
        y += line_height
    return y


def draw_nlp_panel(panel: np.ndarray, detections: list, kb: dict):
    """
    Gambar panel NLP di sebelah kanan.
    detections: list of {label, conf, bbox}
    """
    panel[:] = COLOR_BG
    h, w = panel.shape[:2]
    y = 10

    # ── Header ──
    cv2.putText(panel, "PEST DETECTION NLP", (10, y + 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, COLOR_TITLE, 1, cv2.LINE_AA)
    y += 28
    cv2.line(panel, (0, y), (w, y), (60, 60, 60), 1)
    y += 8

    if not detections:
        cv2.putText(panel, "Tidak ada hama terdeteksi", (10, y + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 120, 120), 1)
        cv2.putText(panel, "Arahkan kamera ke tanaman", (10, y + 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (80, 80, 80), 1)
        return

    # Tampilkan max 2 deteksi (prioritas confidence tertinggi)
    shown = sorted(detections, key=lambda d: -d["conf"])[:2]

    for di, det in enumerate(shown):
        label = det["label"]
        conf  = det["conf"]
        info  = get_info(kb, label)

        nama     = info.get("nama_indonesia", label)
        jenis    = info.get("jenis", "-")
        bahaya   = info.get("tingkat_bahaya", "-")
        deskripsi = info.get("deskripsi", "-")
        penanganan = info.get("penanganan", {})
        b_color  = BAHAYA_COLOR.get(bahaya.lower(), COLOR_WARN)

        # ── Nama & confidence ──
        cv2.putText(panel, f"{di+1}. {nama[:28]}", (10, y + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_LABEL, 1, cv2.LINE_AA)
        y += 20
        cv2.putText(panel, f"   Confidence: {conf:.1%}  |  {jenis.upper()}", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, (160, 160, 160), 1)
        y += 16

        # ── Tingkat bahaya ──
        cv2.rectangle(panel, (10, y), (10 + 160, y + 16), b_color, -1)
        cv2.putText(panel, f" BAHAYA: {bahaya.upper()}", (12, y + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1)
        y += 22

        # ── Gejala ──
        if "gejala" in info:
            cv2.putText(panel, "GEJALA:", (10, y + 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 220, 255), 1)
            y += 16
            gejala_awal = info["gejala"].get("awal", "-")
            for line in wrap_text(gejala_awal, 42):
                cv2.putText(panel, "  " + line, (10, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.34, COLOR_TEXT, 1)
                y += 14
        elif "ciri_ciri" in info:
            for c in info["ciri_ciri"][:2]:
                cv2.putText(panel, "✓ " + str(c)[:44], (10, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.34, COLOR_SAFE, 1)
                y += 14

        # ── Penanganan ──
        cv2.putText(panel, "PENANGANAN:", (10, y + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 255, 180), 1)
        y += 16

        # Preventif
        prev = penanganan.get("preventif", [])
        if prev:
            cv2.putText(panel, "Preventif:", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.34, (150, 255, 150), 1)
            y += 13
            for p in prev[:2]:
                for line in wrap_text("• " + p, 44):
                    if y < h - 20:
                        cv2.putText(panel, line, (14, y),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, COLOR_TEXT, 1)
                        y += 12

        # Organik
        org = penanganan.get("organik", [])
        if org:
            cv2.putText(panel, "Organik:", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.34, (100, 220, 100), 1)
            y += 13
            for line in wrap_text("• " + org[0], 44):
                if y < h - 20:
                    cv2.putText(panel, line, (14, y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.32, COLOR_TEXT, 1)
                    y += 12

        # Kimia
        kim = penanganan.get("kimia", [])
        if kim:
            cv2.putText(panel, "Kimia:", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.34, (100, 180, 255), 1)
            y += 13
            for line in wrap_text("• " + kim[0], 44):
                if y < h - 20:
                    cv2.putText(panel, line, (14, y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.32, COLOR_TEXT, 1)
                    y += 12

        y += 6
        cv2.line(panel, (0, y), (w, y), (50, 50, 50), 1)
        y += 10

        if y > h - 60:
            break

    # ── Footer ──
    cv2.putText(panel, "I=detail  S=screenshot  Q=keluar",
                (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (80, 80, 80), 1)


def draw_boxes(frame, boxes, class_names, colors, conf_thresh) -> list:
    """Gambar bounding box dan return list deteksi."""
    detections = []
    if boxes is None:
        return detections

    for box in boxes:
        conf = float(box.conf[0])
        if conf < conf_thresh:
            continue
        cls_id = int(box.cls[0])
        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0]]
        cls_name = class_names[cls_id] if cls_id < len(class_names) else f"cls_{cls_id}"
        color = colors[cls_id % len(colors)]

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{cls_name} {conf:.2f}"
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        label_y = max(y1, lh + 8)
        cv2.rectangle(frame, (x1, label_y - lh - 6), (x1 + lw + 4, label_y + 2), color, -1)
        cv2.putText(frame, label, (x1 + 2, label_y - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        detections.append({"label": cls_name, "conf": conf,
                           "bbox": (x1, y1, x2, y2)})
    return detections


def print_detail(detections: list, kb: dict):
    """Print info lengkap ke terminal saat tekan I."""
    print("\n" + "=" * 60)
    for det in detections:
        info = get_info(kb, det["label"])
        print(f"\n🔴 {info.get('nama_indonesia', det['label'])}")
        print(f"   Label     : {det['label']}")
        print(f"   Ilmiah    : {info.get('nama_ilmiah', '-')}")
        print(f"   Confidence: {det['conf']:.1%}")
        print(f"   Bahaya    : {info.get('tingkat_bahaya', '-').upper()}")
        print(f"   Kerugian  : {info.get('potensi_kerugian', '-')}")
        print(f"\n   📋 Deskripsi:")
        print(f"   {info.get('deskripsi', '-')}")
        gejala = info.get("gejala", {})
        if gejala:
            print(f"\n   🔍 Gejala Awal   : {gejala.get('awal', '-')}")
            print(f"   🔍 Gejala Lanjut : {gejala.get('lanjut', '-')}")
        p = info.get("penanganan", {})
        print(f"\n   🛡️ Preventif:")
        for pp in p.get("preventif", []):
            print(f"      • {pp}")
        print(f"\n   🌿 Organik:")
        for po in p.get("organik", []):
            print(f"      • {po}")
        print(f"\n   💊 Kimia:")
        for pk in p.get("kimia", []):
            print(f"      • {pk}")
        print(f"\n   ⚠️ Darurat: {p.get('darurat', '-')}")
    print("=" * 60)


def run(source, model, class_names, colors, kb):
    """Loop utama real-time."""
    if str(source).isdigit():
        cap = cv2.VideoCapture(int(source), cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(str(source))

    if not cap.isOpened():
        print(f"❌ Tidak bisa buka source: {source}")
        return

    fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_w = fw + PANEL_WIDTH

    print(f"  🟢 Mulai — {fw}x{fh} | tekan I=info Q=keluar S=screenshot")

    fps_buf   = deque(maxlen=30)
    prev_time = time.time()
    last_dets = []
    screenshot_n = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Inference dengan tracking
        try:
            results = model.track(source=frame, conf=CONF_THRESH, iou=IOU_THRESH,
                                  imgsz=IMGSZ, device=DEVICE, verbose=False, persist=True)
        except Exception:
            results = model.predict(source=frame, conf=CONF_THRESH, iou=IOU_THRESH,
                                    imgsz=IMGSZ, device=DEVICE, verbose=False)

        # FPS
        now = time.time()
        fps_buf.append(1.0 / max(now - prev_time, 1e-6))
        fps = np.mean(fps_buf)
        prev_time = now

        # Boxes
        detections = draw_boxes(frame, results[0].boxes, class_names, colors, CONF_THRESH)
        if detections:
            last_dets = detections  # simpan untuk panel NLP

        # FPS overlay
        cv2.putText(frame, f"FPS: {fps:.1f}", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)
        cv2.putText(frame, f"Det: {len(detections)}", (8, 44),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)

        # NLP panel
        panel = np.zeros((fh, PANEL_WIDTH, 3), dtype=np.uint8)
        draw_nlp_panel(panel, last_dets, kb)

        # Gabung frame + panel
        combined = np.hstack([frame, panel])
        cv2.imshow("Pest Detection + NLP", combined)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("s"):
            screenshot_n += 1
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            fname = f"screenshot_{ts}_{screenshot_n}.jpg"
            cv2.imwrite(fname, combined)
            print(f"  📸 {fname}")
        elif key == ord("i"):
            print_detail(last_dets, kb)

    cap.release()
    cv2.destroyAllWindows()
    print("  ✅ Selesai.")


def main():
    global CONF_THRESH, IOU_THRESH, BEST_WEIGHTS

    parser = argparse.ArgumentParser()
    parser.add_argument("--source",  default="0")
    parser.add_argument("--weights", default=str(BEST_WEIGHTS))
    parser.add_argument("--conf",    type=float, default=CONF_THRESH)
    parser.add_argument("--iou",     type=float, default=IOU_THRESH)
    args = parser.parse_args()

    CONF_THRESH  = args.conf
    IOU_THRESH   = args.iou
    BEST_WEIGHTS = Path(args.weights)

    print("=" * 60)
    print("  PEST DETECTION + NLP")
    print("=" * 60)

    from ultralytics import YOLO
    import yaml

    # Auto-cari model
    if not BEST_WEIGHTS.exists():
        candidates = sorted(Path(".").glob("**/weights/best.pt"),
                           key=lambda p: p.stat().st_mtime, reverse=True)
        if candidates:
            BEST_WEIGHTS = candidates[0]
            print(f"  Model   : {BEST_WEIGHTS}")

    model = YOLO(str(BEST_WEIGHTS))

    # Class names
    try:
        with open(DATA_YAML, "r") as f:
            class_names = yaml.safe_load(f).get("names", [])
    except:
        class_names = list(model.names.values())

    colors = generate_colors(max(len(class_names), 10))
    kb     = load_knowledge_base(KB_JSON)

    print(f"  Kelas   : {len(class_names)}")
    print(f"  KB items: {len(kb)}")
    print(f"  Source  : {args.source}")

    source = args.source
    src_path = Path(source)
    if src_path.exists() and src_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
        # Single image
        frame = cv2.imread(str(src_path))
        results = model.predict(source=frame, conf=CONF_THRESH, iou=IOU_THRESH,
                               imgsz=IMGSZ, device=DEVICE, verbose=False)
        detections = draw_boxes(frame, results[0].boxes, class_names, colors, CONF_THRESH)
        fh, fw = frame.shape[:2]
        panel = np.zeros((fh, PANEL_WIDTH, 3), dtype=np.uint8)
        draw_nlp_panel(panel, detections, kb)
        combined = np.hstack([frame, panel])
        out = src_path.stem + "_nlp_result.jpg"
        cv2.imwrite(out, combined)
        print(f"\n  Hasil disimpan: {out}")
        print_detail(detections, kb)
        cv2.imshow("Hasil Deteksi NLP", combined)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    else:
        run(source, model, class_names, colors, kb)


if __name__ == "__main__":
    main()
