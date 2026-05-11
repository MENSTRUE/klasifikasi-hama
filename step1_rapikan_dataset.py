"""
╔══════════════════════════════════════════════════════════════════╗
║        STEP 1 — RAPIKAN & UNIFIKASI SEMUA DATASET               ║
║        Pest & Disease Detection — Multi-Source Merger            ║
╚══════════════════════════════════════════════════════════════════╝

APA YANG DILAKUKAN SCRIPT INI:
  1. Scan semua 14 subdataset (YOLO + ImageFolder)
  2. Bangun master label mapping (remapping class_id per dataset)
  3. Rename file yang ada spasi di nama
  4. Salin + remap semua gambar+label ke satu folder unified_dataset/
  5. Split train/val/test (80/10/10) untuk dataset yang belum punya split
  6. Generate data.yaml tunggal siap pakai YOLOv8/v11
  7. Cetak laporan akhir

STRUKTUR OUTPUT:
  unified_dataset/
  ├── train/images/, train/labels/
  ├── val/images/,   val/labels/
  ├── test/images/,  test/labels/
  └── data.yaml

CARA PAKAI:
  pip install tqdm pillow pyyaml
  python step1_rapikan_dataset.py
"""

import os, sys, re, shutil, random, yaml, logging
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm
from PIL import Image

# ─────────────────────────── KONFIGURASI ────────────────────────────
ROOT_DATASET   = Path(r"D:\codingan\BI x dicoding\machine learning\dataset")
OUTPUT_DIR     = Path(r"D:\codingan\BI x dicoding\machine learning\unified_dataset")
SPLIT_RATIO    = (0.80, 0.10, 0.10)   # train / val / test
SEED           = 42
IMG_EXTS       = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SKIP_CORRUPT   = True   # lewati gambar korup, jangan crash
LOG_FILE       = OUTPUT_DIR / "unification_log.txt"
# ────────────────────────────────────────────────────────────────────

random.seed(SEED)

# ── Logging setup ──
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)

# ── Direktori output ──
for split in ["train", "val", "test"]:
    (OUTPUT_DIR / split / "images").mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / split / "labels").mkdir(parents=True, exist_ok=True)


# ════════════════════════════════════════════════════════════════════
#  BAGIAN A — Daftar dataset & konfigurasinya
# ════════════════════════════════════════════════════════════════════
"""
Tipe dataset yang ada:
  "yolo_split"   → sudah ada train/val/test + labels/*.txt  (YOLO format)
  "imagefolder"  → folder per kelas, tidak ada label txt    (ImageFolder)
  "yolo_flat"    → gambar flat per kelas, ada label txt     (YOLO, struktur aneh)
"""

DATASETS = [
    # ── YOLO dengan split ──
    {
        "name": "cabbage_pest",
        "path": ROOT_DATASET / "cabbage pest",
        "type": "yolo_split",
        # class 0 di yaml ini = apa? kita baca dari data.yaml
        "yaml": ROOT_DATASET / "cabbage pest" / "data.yaml",
    },
    {
        "name": "eggplant_disease",
        "path": ROOT_DATASET / "eggplant disease",
        "type": "yolo_split",
        "yaml": ROOT_DATASET / "eggplant disease" / "data.yaml",
    },
    {
        "name": "hama_cabai",
        "path": ROOT_DATASET / "hama cabai",
        "type": "yolo_split",
        "yaml": ROOT_DATASET / "hama cabai" / "data.yaml",
    },
    {
        "name": "hama_tanaman_cabai",
        "path": ROOT_DATASET / "hama tanaman cabai",
        "type": "yolo_split",
        "yaml": ROOT_DATASET / "hama tanaman cabai" / "data.yaml",
    },
    {
        "name": "hama_tanaman_padi",
        "path": ROOT_DATASET / "hama tanaman padi",
        "type": "yolo_split",
        "yaml": ROOT_DATASET / "hama tanaman padi" / "data.yaml",
    },
    {
        "name": "hama_tanaman_padi_2",
        "path": ROOT_DATASET / "hama tanaman padi 2",
        "type": "yolo_split",
        "yaml": ROOT_DATASET / "hama tanaman padi 2" / "data.yaml",
    },
    {
        "name": "onion_disease",
        "path": ROOT_DATASET / "onion disease",
        "type": "yolo_split",
        "yaml": ROOT_DATASET / "onion disease" / "data.yaml",
    },
    {
        "name": "penyakit_cabe",
        "path": ROOT_DATASET / "Penyakit tanaman cabe",
        "type": "yolo_split",
        "yaml": ROOT_DATASET / "Penyakit tanaman cabe" / "data.yaml",
    },
    {
        "name": "rice_disease",
        "path": ROOT_DATASET / "rice disease detection",
        "type": "yolo_split",
        "yaml": ROOT_DATASET / "rice disease detection" / "data.yaml",
    },
    {
        "name": "tanaman_cabai",
        "path": ROOT_DATASET / "tanaman cabai",
        "type": "yolo_split",
        "yaml": ROOT_DATASET / "tanaman cabai" / "data.yaml",
    },
    {
        "name": "tomat_cabe_padi",
        "path": ROOT_DATASET / "tomat cabe padi",
        "type": "yolo_split",
        "yaml": ROOT_DATASET / "tomat cabe padi" / "data.yaml",
    },
    # ── ImageFolder (tidak ada label YOLO) ──
    {
        "name": "crop_pest_disease",
        "path": ROOT_DATASET / "Dataset for Crop Pest and Disease Detection",
        "type": "imagefolder",
        "yaml": None,
    },
    {
        "name": "new_plant_diseases",
        "path": ROOT_DATASET / "New Plant Diseases Dataset",
        "type": "imagefolder",
        "yaml": None,
    },
    # ── IP102 (flat folder per class id) ──
    {
        "name": "ip102",
        "path": ROOT_DATASET / "ip102",
        "type": "imagefolder",  # folder bernama 0-101
        "yaml": None,
    },
]


# ════════════════════════════════════════════════════════════════════
#  FUNGSI UTILITAS
# ════════════════════════════════════════════════════════════════════

def sanitize_name(name: str) -> str:
    """Ganti spasi & karakter aneh jadi underscore."""
    return re.sub(r"[^\w\-.]", "_", name).strip("_")


def safe_copy(src: Path, dst: Path):
    """Copy file, buat parent dir jika belum ada."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def is_valid_image(path: Path) -> bool:
    """Cek apakah file adalah gambar yang bisa dibaca."""
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


def read_yaml_classes(yaml_path: Path) -> list[str]:
    """Baca nama kelas dari data.yaml YOLO."""
    try:
        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        names = data.get("names", [])
        if isinstance(names, dict):
            return [names[k] for k in sorted(names.keys())]
        return list(names)
    except Exception as e:
        log.warning(f"Tidak bisa baca {yaml_path}: {e}")
        return []


def remap_label_file(src_txt: Path, dst_txt: Path, id_offset: int):
    """
    Baca label YOLO, tambahkan offset ke class_id, simpan ke dst.
    Format YOLO: <class_id> <cx> <cy> <w> <h>
    """
    dst_txt.parent.mkdir(parents=True, exist_ok=True)
    lines_out = []
    try:
        with open(src_txt, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) < 5:
                    continue
                new_id = int(parts[0]) + id_offset
                lines_out.append(f"{new_id} {' '.join(parts[1:])}")
    except Exception as e:
        log.warning(f"Error baca label {src_txt}: {e}")
    with open(dst_txt, "w") as f:
        f.write("\n".join(lines_out))


def write_imagefolder_label(dst_txt: Path, class_id: int):
    """
    Untuk dataset ImageFolder: buat label YOLO dengan bbox seluruh gambar
    (class_id 0.5 0.5 1.0 1.0) — ini placeholder.
    Idealnya user punya label asli; ini agar bisa dipakai classification head.
    """
    dst_txt.parent.mkdir(parents=True, exist_ok=True)
    with open(dst_txt, "w") as f:
        f.write(f"{class_id} 0.5 0.5 1.0 1.0\n")


def assign_split(n_total: int, ratio=(0.8, 0.1, 0.1)) -> list[str]:
    """Buat list split assignment untuk n_total item."""
    n_train = int(n_total * ratio[0])
    n_val   = int(n_total * ratio[1])
    splits  = (["train"] * n_train +
               ["val"]   * n_val   +
               ["test"]  * (n_total - n_train - n_val))
    random.shuffle(splits)
    return splits


# ════════════════════════════════════════════════════════════════════
#  MAIN PIPELINE
# ════════════════════════════════════════════════════════════════════

def main():
    log.info("=" * 65)
    log.info("  MULAI UNIFIKASI DATASET")
    log.info("=" * 65)

    master_classes: list[str] = []   # daftar global semua kelas
    stats = defaultdict(lambda: defaultdict(int))
    total_copied = 0
    corrupt_skipped = 0
    file_counter = 0  # untuk nama file unik

    def next_id():
        nonlocal file_counter
        file_counter += 1
        return file_counter

    # ── STEP 1: Kumpulkan semua kelas dari semua dataset ──
    log.info("\n[STEP 1] Mapping kelas global...")
    dataset_class_map: dict[str, list[str]] = {}  # dataset_name -> [class_names]

    for ds in DATASETS:
        name = ds["name"]
        dpath = ds["path"]
        dtype = ds["type"]

        if not dpath.exists():
            log.warning(f"  ⚠️  Dataset tidak ditemukan: {dpath}")
            continue

        if dtype == "yolo_split":
            yaml_path = ds.get("yaml") or (dpath / "data.yaml")
            classes = read_yaml_classes(yaml_path) if yaml_path and yaml_path.exists() else []
            # Fallback: cari kelas dari struktur folder
            if not classes:
                # Beberapa dataset hanya punya 1 kelas tanpa nama di yaml
                classes = [name]
            dataset_class_map[name] = classes

        elif dtype == "imagefolder":
            # Kelas = subfolder (tapi bisa nested train/val/test → kelas di bawah itu)
            classes = set()
            for root, dirs, files in os.walk(dpath):
                root_path = Path(root)
                depth = len(root_path.relative_to(dpath).parts)
                # Heuristik: kelas ada di kedalaman 1 atau 2
                if depth == 1 and any(f.suffix.lower() in IMG_EXTS for f in root_path.iterdir() if f.is_file()):
                    classes.add(root_path.name)
                elif depth == 2:
                    parent = root_path.parent.name
                    if parent.lower() in {"train", "val", "valid", "test"}:
                        classes.add(root_path.name)
            classes_clean = sorted({sanitize_name(c) for c in classes})
            dataset_class_map[name] = classes_clean

        log.info(f"  {name}: {len(dataset_class_map.get(name, []))} kelas")

    # ── STEP 2: Bangun master class list (tanpa duplikat jika memungkinkan) ──
    log.info("\n[STEP 2] Bangun master class list...")
    master_class_set = {}  # class_name → global_id
    class_id_counter = 0

    for ds in DATASETS:
        name = ds["name"]
        for cls in dataset_class_map.get(name, []):
            cls_clean = sanitize_name(cls).lower()
            if cls_clean not in master_class_set:
                master_class_set[cls_clean] = class_id_counter
                class_id_counter += 1

    master_classes = [cls for cls, _ in sorted(master_class_set.items(), key=lambda x: x[1])]
    log.info(f"  Total kelas unik: {len(master_classes)}")
    for i, c in enumerate(master_classes):
        log.info(f"    [{i:3d}] {c}")

    # ── STEP 3: Proses tiap dataset ──
    log.info("\n[STEP 3] Copy + remap semua gambar & label...")

    for ds in DATASETS:
        name = ds["name"]
        dpath = ds["path"]
        dtype = ds["type"]

        if not dpath.exists():
            continue

        local_classes = dataset_class_map.get(name, [])
        # Buat mapping: local_id → global_id
        local_to_global = {}
        for local_id, cls in enumerate(local_classes):
            cls_clean = sanitize_name(cls).lower()
            global_id = master_class_set.get(cls_clean, 0)
            local_to_global[local_id] = global_id

        log.info(f"\n  ── {name} ({dtype}) ──")

        # ── Kasus A: YOLO dengan split ──
        if dtype == "yolo_split":
            for split in ["train", "val", "valid", "test"]:
                img_dir = dpath / split / "images"
                lbl_dir = dpath / split / "labels"
                if not img_dir.exists():
                    continue
                out_split = "val" if split == "valid" else split
                images = [p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS]

                for img_path in tqdm(images, desc=f"    {split}", leave=False):
                    # Cek spasi di nama → rename on-the-fly (tidak ubah asli)
                    safe_stem = sanitize_name(img_path.stem)
                    uid = next_id()
                    new_name = f"{name}_{uid:06d}_{safe_stem}"

                    # Cek korupsi
                    if SKIP_CORRUPT and not is_valid_image(img_path):
                        corrupt_skipped += 1
                        log.warning(f"      ⚠️  Korup dilewati: {img_path.name}")
                        continue

                    # Copy gambar
                    dst_img = OUTPUT_DIR / out_split / "images" / (new_name + img_path.suffix.lower())
                    safe_copy(img_path, dst_img)

                    # Copy & remap label
                    lbl_src = lbl_dir / (img_path.stem + ".txt")
                    dst_lbl = OUTPUT_DIR / out_split / "labels" / (new_name + ".txt")
                    if lbl_src.exists():
                        # Cek apakah dataset ini hanya 1 kelas, offset = global_id kelas pertama
                        if len(local_to_global) == 1:
                            offset = local_to_global.get(0, 0)
                        else:
                            offset = 0  # remap per baris sudah dilakukan di fungsi
                        remap_label_file(lbl_src, dst_lbl, offset if len(local_to_global) == 1 else 0)
                        # Multi-class remap yang benar
                        if len(local_to_global) > 1:
                            _remap_multiclass(lbl_src, dst_lbl, local_to_global)
                    else:
                        # Tidak ada label → buat kosong (background)
                        dst_lbl.touch()

                    stats[name][out_split] += 1
                    total_copied += 1

        # ── Kasus B: ImageFolder ──
        elif dtype == "imagefolder":
            # Cari gambar: bisa nested train/val/kelas/img atau kelas/img
            image_class_pairs: list[tuple[Path, str]] = []

            for root, dirs, files in os.walk(dpath):
                root_path = Path(root)
                depth = len(root_path.relative_to(dpath).parts)
                img_files = [f for f in files if Path(f).suffix.lower() in IMG_EXTS]
                if not img_files:
                    continue

                if depth == 2:
                    parent = root_path.parent.name.lower()
                    if parent in {"train", "val", "valid", "test"}:
                        cls_name = sanitize_name(root_path.name).lower()
                        for f in img_files:
                            image_class_pairs.append((root_path / f, cls_name))
                    else:
                        cls_name = sanitize_name(root_path.name).lower()
                        for f in img_files:
                            image_class_pairs.append((root_path / f, cls_name))
                elif depth == 1:
                    cls_name = sanitize_name(root_path.name).lower()
                    for f in img_files:
                        image_class_pairs.append((root_path / f, cls_name))

            # Assign split acak
            split_assignments = assign_split(len(image_class_pairs), SPLIT_RATIO)

            for (img_path, cls_name), split in tqdm(
                zip(image_class_pairs, split_assignments),
                total=len(image_class_pairs),
                desc=f"    ImageFolder",
                leave=False
            ):
                global_id = master_class_set.get(cls_name, 0)
                safe_stem = sanitize_name(img_path.stem)
                uid = next_id()
                new_name = f"{name}_{uid:06d}_{safe_stem}"

                if SKIP_CORRUPT and not is_valid_image(img_path):
                    corrupt_skipped += 1
                    continue

                dst_img = OUTPUT_DIR / split / "images" / (new_name + img_path.suffix.lower())
                safe_copy(img_path, dst_img)

                dst_lbl = OUTPUT_DIR / split / "labels" / (new_name + ".txt")
                write_imagefolder_label(dst_lbl, global_id)

                stats[name][split] += 1
                total_copied += 1

    # ── STEP 4: Tulis data.yaml ──
    log.info("\n[STEP 4] Tulis data.yaml...")
    yaml_content = {
        "path": str(OUTPUT_DIR.resolve()),
        "train": "train/images",
        "val":   "val/images",
        "test":  "test/images",
        "nc":    len(master_classes),
        "names": master_classes,
    }
    with open(OUTPUT_DIR / "data.yaml", "w", encoding="utf-8") as f:
        yaml.dump(yaml_content, f, allow_unicode=True, default_flow_style=False, sort_keys=False)
    log.info(f"  Tersimpan: {OUTPUT_DIR / 'data.yaml'}")

    # ── STEP 5: Laporan ──
    log.info("\n" + "=" * 65)
    log.info("  LAPORAN AKHIR UNIFIKASI")
    log.info("=" * 65)
    log.info(f"  Total gambar disalin   : {total_copied:,}")
    log.info(f"  Gambar korup dilewati  : {corrupt_skipped:,}")
    log.info(f"  Total kelas            : {len(master_classes)}")
    log.info(f"\n  Per dataset:")
    for ds_name, splits in stats.items():
        total = sum(splits.values())
        log.info(f"    {ds_name:<30s} → {total:>6,} gambar")
    log.info(f"\n  Per split:")
    for split in ["train", "val", "test"]:
        n = sum(1 for _ in (OUTPUT_DIR / split / "images").iterdir())
        log.info(f"    {split:<10s}: {n:>6,} gambar")
    log.info(f"\n  Output: {OUTPUT_DIR}")
    log.info("  SELESAI ✅")


def _remap_multiclass(src_txt: Path, dst_txt: Path, local_to_global: dict):
    """Remap multi-class label file dengan mapping dict."""
    dst_txt.parent.mkdir(parents=True, exist_ok=True)
    lines_out = []
    try:
        with open(src_txt, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) < 5:
                    continue
                local_id = int(parts[0])
                global_id = local_to_global.get(local_id, local_id)
                lines_out.append(f"{global_id} {' '.join(parts[1:])}")
    except Exception as e:
        pass
    with open(dst_txt, "w") as f:
        f.write("\n".join(lines_out))


if __name__ == "__main__":
    main()
