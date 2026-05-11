"""
╔══════════════════════════════════════════════════════════════╗
║         DATASET DIRECTORY EXPLORER — ML Engineer Tool        ║
║         Senior ML Engineer Utility | Deep Scan Mode          ║
╚══════════════════════════════════════════════════════════════╝

Cara pakai:
    python dataset_explorer.py /path/to/dataset
    python dataset_explorer.py /path/to/dataset --depth 5
    python dataset_explorer.py /path/to/dataset --export report.txt
    python dataset_explorer.py /path/to/dataset --json
"""

import os
import sys
import json
import argparse
import hashlib
from pathlib import Path
from collections import defaultdict
from datetime import datetime

# ── ANSI Colors ──────────────────────────────────────────────
class C:
    RESET   = "\033[0m"
    BOLD    = "\033[1m"
    DIM     = "\033[2m"
    RED     = "\033[91m"
    GREEN   = "\033[92m"
    YELLOW  = "\033[93m"
    BLUE    = "\033[94m"
    MAGENTA = "\033[95m"
    CYAN    = "\033[96m"
    WHITE   = "\033[97m"
    GRAY    = "\033[90m"

# ── File Type Registry ────────────────────────────────────────
FILE_TYPES = {
    # Images
    "image":      {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tiff", ".tif",
                   ".webp", ".svg", ".ico", ".heic", ".raw", ".cr2", ".nef"},
    # Data / Tabular
    "tabular":    {".csv", ".tsv", ".xlsx", ".xls", ".parquet", ".feather",
                   ".orc", ".avro", ".arrow"},
    # Text / NLP
    "text":       {".txt", ".md", ".rst", ".html", ".xml", ".json", ".jsonl",
                   ".ndjson", ".yaml", ".yml", ".toml"},
    # Audio
    "audio":      {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac", ".opus",
                   ".wma"},
    # Video
    "video":      {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".wmv",
                   ".m4v"},
    # ML Models & Weights
    "model":      {".pt", ".pth", ".ckpt", ".h5", ".pb", ".onnx", ".tflite",
                   ".pkl", ".pickle", ".joblib", ".safetensors", ".bin",
                   ".weights"},
    # Numpy / Scientific
    "numpy":      {".npy", ".npz", ".mat", ".hdf5", ".h5", ".nc"},
    # Archives
    "archive":    {".zip", ".tar", ".gz", ".bz2", ".xz", ".7z", ".rar",
                   ".tgz", ".tar.gz"},
    # Code
    "code":       {".py", ".ipynb", ".r", ".R", ".jl", ".sh", ".bash",
                   ".sql", ".scala", ".java", ".cpp", ".c"},
    # Annotation / Labels
    "annotation": {".json", ".xml", ".txt", ".csv", ".label", ".ann",
                   ".voc", ".coco"},
}

TYPE_ICONS = {
    "image":      "🖼️ ",
    "tabular":    "📊",
    "text":       "📄",
    "audio":      "🎵",
    "video":      "🎬",
    "model":      "🤖",
    "numpy":      "🔢",
    "archive":    "📦",
    "code":       "💻",
    "annotation": "🏷️ ",
    "other":      "❓",
}

TYPE_COLORS = {
    "image":      C.GREEN,
    "tabular":    C.CYAN,
    "text":       C.WHITE,
    "audio":      C.MAGENTA,
    "video":      C.MAGENTA,
    "model":      C.RED,
    "numpy":      C.YELLOW,
    "archive":    C.YELLOW,
    "code":       C.BLUE,
    "annotation": C.CYAN,
    "other":      C.GRAY,
}


def get_file_type(ext: str) -> str:
    ext = ext.lower()
    for ftype, exts in FILE_TYPES.items():
        if ext in exts:
            return ftype
    return "other"


def human_size(size_bytes: int) -> str:
    """Convert bytes to human-readable size."""
    if size_bytes == 0:
        return "0 B"
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if size_bytes < 1024:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f} PB"


def bar(value: int, total: int, width: int = 20) -> str:
    """ASCII progress bar."""
    if total == 0:
        return "░" * width
    filled = int(width * value / total)
    return C.GREEN + "█" * filled + C.GRAY + "░" * (width - filled) + C.RESET


# ── Core Scanner ─────────────────────────────────────────────
class DatasetExplorer:
    def __init__(self, root: str, max_depth: int = 999, show_hidden: bool = False):
        self.root       = Path(root).resolve()
        self.max_depth  = max_depth
        self.show_hidden = show_hidden

        # Aggregated stats
        self.total_files  = 0
        self.total_dirs   = 0
        self.total_size   = 0
        self.type_stats   = defaultdict(lambda: {"count": 0, "size": 0})
        self.ext_stats    = defaultdict(lambda: {"count": 0, "size": 0})
        self.depth_stats  = defaultdict(int)   # depth → file count
        self.large_files  = []                 # (size, path)
        self.empty_dirs   = []
        self.deep_paths   = []                 # dirs deeper than max_depth-2
        self.issues       = []                 # anomalies / warnings
        self.tree_lines   = []                 # for export

    # ─────────────────────────────────────────────────────────
    def scan(self):
        print(f"\n{C.BOLD}{C.CYAN}{'═'*64}{C.RESET}")
        print(f"{C.BOLD}{C.WHITE}  🔍  DATASET EXPLORER — Deep Scan Mode{C.RESET}")
        print(f"{C.BOLD}{C.CYAN}{'═'*64}{C.RESET}")
        print(f"  Root  : {C.YELLOW}{self.root}{C.RESET}")
        print(f"  Depth : {C.YELLOW}{'unlimited' if self.max_depth == 999 else self.max_depth}{C.RESET}")
        print(f"  Time  : {C.GRAY}{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}{C.RESET}")
        print(f"{C.CYAN}{'─'*64}{C.RESET}\n")

        if not self.root.exists():
            print(f"{C.RED}ERROR: Path tidak ditemukan → {self.root}{C.RESET}")
            sys.exit(1)

        self._walk(self.root, prefix="", depth=0)
        self._print_summary()

    # ─────────────────────────────────────────────────────────
    def _walk(self, path: Path, prefix: str, depth: int):
        if depth > self.max_depth:
            return

        try:
            entries = sorted(path.iterdir(), key=lambda e: (e.is_file(), e.name.lower()))
        except PermissionError:
            line = f"{prefix}├── {C.RED}[PERMISSION DENIED]{C.RESET}"
            print(line)
            self.tree_lines.append(line)
            self.issues.append(f"Permission denied: {path}")
            return

        # Filter hidden
        if not self.show_hidden:
            entries = [e for e in entries if not e.name.startswith(".")]

        dirs  = [e for e in entries if e.is_dir()]
        files = [e for e in entries if e.is_file()]

        # Track empty dirs
        if not dirs and not files:
            self.empty_dirs.append(str(path))

        all_entries = dirs + files

        for i, entry in enumerate(all_entries):
            is_last    = (i == len(all_entries) - 1)
            connector  = "└── " if is_last else "├── "
            extension  = "    " if is_last else "│   "

            if entry.is_dir():
                self.total_dirs += 1
                dir_label = f"{C.BOLD}{C.BLUE}{entry.name}/{C.RESET}"
                line = f"{prefix}{C.GRAY}{connector}{C.RESET}{dir_label}"
                print(line)
                self.tree_lines.append(f"{prefix}{connector}{entry.name}/")
                self._walk(entry, prefix + extension, depth + 1)

            elif entry.is_file():
                self.total_files += 1
                try:
                    size = entry.stat().st_size
                except OSError:
                    size = 0

                self.total_size += size
                self.depth_stats[depth] += 1

                ext   = entry.suffix.lower() if entry.suffix else "(no ext)"
                ftype = get_file_type(ext)

                self.type_stats[ftype]["count"] += 1
                self.type_stats[ftype]["size"]  += size
                self.ext_stats[ext]["count"]    += 1
                self.ext_stats[ext]["size"]     += size

                # Track large files
                if size > 100 * 1024 * 1024:  # > 100 MB
                    self.large_files.append((size, str(entry)))

                # Detect issues
                if entry.name == entry.name.upper() and ext not in {".py", ".md"}:
                    pass  # UPPERCASE filenames — might be fine
                if " " in entry.name:
                    self.issues.append(f"Spasi dalam nama file: {entry}")
                if not entry.suffix:
                    self.issues.append(f"File tanpa ekstensi: {entry}")

                # Render
                color     = TYPE_COLORS.get(ftype, C.GRAY)
                icon      = TYPE_ICONS.get(ftype, "❓")
                size_str  = human_size(size)
                ext_label = f"{C.DIM}{C.GRAY}[{ext}]{C.RESET}"
                size_label= f"{C.GRAY}{size_str:>8}{C.RESET}"

                line = (
                    f"{prefix}{C.GRAY}{connector}{C.RESET}"
                    f"{icon} {color}{entry.name}{C.RESET} "
                    f"{ext_label} {size_label}"
                )
                print(line)
                self.tree_lines.append(
                    f"{prefix}{connector}{icon} {entry.name} [{ext}] {size_str}"
                )

    # ─────────────────────────────────────────────────────────
    def _print_summary(self):
        sep = f"{C.CYAN}{'═'*64}{C.RESET}"
        thin = f"{C.GRAY}{'─'*64}{C.RESET}"
        print(f"\n{sep}")
        print(f"{C.BOLD}{C.WHITE}  📋  SUMMARY REPORT{C.RESET}")
        print(sep)

        # General
        print(f"\n{C.BOLD}  📂 OVERVIEW{C.RESET}")
        print(thin)
        print(f"  {'Total Direktori':<25}: {C.YELLOW}{self.total_dirs:>8,}{C.RESET}")
        print(f"  {'Total File':<25}: {C.YELLOW}{self.total_files:>8,}{C.RESET}")
        print(f"  {'Total Ukuran':<25}: {C.YELLOW}{human_size(self.total_size):>10}{C.RESET}")
        print(f"  {'Rata-rata per File':<25}: {C.GRAY}{human_size(self.total_size // max(self.total_files, 1)):>10}{C.RESET}")

        # By type
        print(f"\n{C.BOLD}  🗂️  FILE TYPE BREAKDOWN{C.RESET}")
        print(thin)
        for ftype, stats in sorted(self.type_stats.items(),
                                    key=lambda x: x[1]["count"], reverse=True):
            icon  = TYPE_ICONS.get(ftype, "❓")
            color = TYPE_COLORS.get(ftype, C.GRAY)
            cnt   = stats["count"]
            sz    = stats["size"]
            pct   = cnt / max(self.total_files, 1) * 100
            b     = bar(cnt, self.total_files)
            print(
                f"  {icon} {color}{ftype:<12}{C.RESET} "
                f"{b} {C.WHITE}{cnt:>5}{C.RESET} files "
                f"{C.GRAY}({pct:4.1f}%){C.RESET}  {human_size(sz)}"
            )

        # Top extensions
        print(f"\n{C.BOLD}  🔖  TOP 15 EXTENSIONS{C.RESET}")
        print(thin)
        top_exts = sorted(self.ext_stats.items(),
                          key=lambda x: x[1]["count"], reverse=True)[:15]
        for ext, stats in top_exts:
            cnt  = stats["count"]
            sz   = stats["size"]
            pct  = cnt / max(self.total_files, 1) * 100
            b    = bar(cnt, self.total_files, 15)
            print(
                f"  {C.CYAN}{ext:<15}{C.RESET} {b} "
                f"{C.WHITE}{cnt:>5}{C.RESET} {C.GRAY}({pct:4.1f}%){C.RESET}  {human_size(sz)}"
            )

        # Depth distribution
        print(f"\n{C.BOLD}  📏  DISTRIBUSI KEDALAMAN (depth){C.RESET}")
        print(thin)
        max_cnt = max(self.depth_stats.values(), default=1)
        for d in sorted(self.depth_stats):
            cnt = self.depth_stats[d]
            b   = bar(cnt, max_cnt, 25)
            indent = "  " + "  " * d
            print(
                f"{indent}Depth {C.YELLOW}{d}{C.RESET}: {b} "
                f"{C.WHITE}{cnt}{C.RESET} files"
            )

        # Large files
        if self.large_files:
            print(f"\n{C.BOLD}  🐘  FILE BESAR (> 100 MB){C.RESET}")
            print(thin)
            for sz, fp in sorted(self.large_files, reverse=True)[:10]:
                print(f"  {C.RED}{human_size(sz):>10}{C.RESET}  {C.GRAY}{fp}{C.RESET}")

        # Empty dirs
        if self.empty_dirs:
            print(f"\n{C.BOLD}  🕳️  DIREKTORI KOSONG ({len(self.empty_dirs)}){C.RESET}")
            print(thin)
            for d in self.empty_dirs[:10]:
                print(f"  {C.YELLOW}⚠{C.RESET}  {C.GRAY}{d}{C.RESET}")
            if len(self.empty_dirs) > 10:
                print(f"  {C.GRAY}... dan {len(self.empty_dirs) - 10} lainnya{C.RESET}")

        # Issues / anomalies
        if self.issues:
            print(f"\n{C.BOLD}  ⚠️   ANOMALI / MASALAH TERDETEKSI ({len(self.issues)}){C.RESET}")
            print(thin)
            for issue in self.issues[:20]:
                print(f"  {C.RED}!{C.RESET}  {issue}")
            if len(self.issues) > 20:
                print(f"  {C.GRAY}... dan {len(self.issues) - 20} lainnya{C.RESET}")

        # ML Recommendations
        print(f"\n{C.BOLD}  🤖  REKOMENDASI ML ENGINEER{C.RESET}")
        print(thin)
        self._ml_recommendations()

        print(f"\n{sep}\n")

    # ─────────────────────────────────────────────────────────
    def _ml_recommendations(self):
        recs = []

        img_cnt  = self.type_stats["image"]["count"]
        tab_cnt  = self.type_stats["tabular"]["count"]
        mod_cnt  = self.type_stats["model"]["count"]
        arc_cnt  = self.type_stats["archive"]["count"]
        ann_cnt  = self.type_stats["annotation"]["count"]

        if img_cnt > 0 and ann_cnt > 0:
            recs.append(f"✅ Dataset computer vision terdeteksi ({img_cnt} gambar, {ann_cnt} anotasi)")
            recs.append("   → Verifikasi rasio image:annotation sudah 1:1")
        if img_cnt > 0 and ann_cnt == 0:
            recs.append(f"⚠️  {img_cnt} gambar tanpa file anotasi — apakah ini classification dataset?")
        if tab_cnt > 0:
            recs.append(f"📊 {tab_cnt} file tabular — jalankan df.info() & df.describe() untuk EDA")
        if mod_cnt > 0:
            recs.append(f"🤖 {mod_cnt} model/weight ditemukan — pastikan versioning jelas")
        if arc_cnt > 0:
            recs.append(f"📦 {arc_cnt} arsip belum diekstrak — ekstrak sebelum training")
        if self.empty_dirs:
            recs.append(f"🕳️  {len(self.empty_dirs)} direktori kosong — bersihkan atau isi dengan data")
        if len(self.depth_stats) > 6:
            recs.append("📏 Struktur sangat dalam (>6 level) — pertimbangkan flatten untuk DataLoader")
        if self.issues:
            recs.append(f"⚠️  {len(self.issues)} nama file bermasalah (spasi/tanpa ekstensi) — rename sebelum training")
        if self.total_files > 100_000:
            recs.append("💡 Dataset sangat besar — gunakan WebDataset / LMDB / TFRecord format")
        if not recs:
            recs.append("✅ Struktur dataset terlihat bersih dan terorganisir")

        for r in recs:
            print(f"  {r}")

    # ─────────────────────────────────────────────────────────
    def to_json(self) -> dict:
        return {
            "root": str(self.root),
            "scanned_at": datetime.now().isoformat(),
            "overview": {
                "total_dirs": self.total_dirs,
                "total_files": self.total_files,
                "total_size_bytes": self.total_size,
                "total_size_human": human_size(self.total_size),
            },
            "type_breakdown": {k: v for k, v in self.type_stats.items()},
            "extension_breakdown": {k: v for k, v in self.ext_stats.items()},
            "depth_distribution": dict(self.depth_stats),
            "large_files": [{"size": s, "path": p} for s, p in self.large_files],
            "empty_dirs": self.empty_dirs,
            "issues": self.issues,
        }

    def export_tree(self, filepath: str):
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(f"DATASET EXPLORER — {self.root}\n")
            f.write(f"Scanned: {datetime.now()}\n")
            f.write("=" * 64 + "\n\n")
            f.write("\n".join(self.tree_lines))
            f.write(f"\n\n{'='*64}\n")
            f.write(f"Total: {self.total_dirs} dirs, {self.total_files} files, {human_size(self.total_size)}\n")
        print(f"\n{C.GREEN}✅ Tree diekspor ke: {filepath}{C.RESET}")


# ── CLI Entry Point ───────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Dataset Directory Explorer — ML Engineer Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Contoh penggunaan:
  python dataset_explorer.py ./data
  python dataset_explorer.py ./data --depth 4
  python dataset_explorer.py ./data --export laporan.txt
  python dataset_explorer.py ./data --json > stats.json
  python dataset_explorer.py ./data --hidden
        """
    )
    parser.add_argument("path",
                        nargs="?",
                        default=".",
                        help="Path ke direktori dataset (default: direktori saat ini)")
    parser.add_argument("--depth", "-d",
                        type=int, default=999,
                        help="Kedalaman maksimum scan (default: unlimited)")
    parser.add_argument("--export", "-e",
                        type=str, default=None,
                        help="Ekspor tree ke file teks")
    parser.add_argument("--json", "-j",
                        action="store_true",
                        help="Output ringkasan dalam format JSON")
    parser.add_argument("--hidden",
                        action="store_true",
                        help="Tampilkan file/folder tersembunyi (.dotfiles)")

    args = parser.parse_args()

    explorer = DatasetExplorer(
        root=args.path,
        max_depth=args.depth,
        show_hidden=args.hidden
    )
    explorer.scan()

    if args.export:
        explorer.export_tree(args.export)

    if args.json:
        print("\n" + json.dumps(explorer.to_json(), indent=2, default=str))


if __name__ == "__main__":
    main()
