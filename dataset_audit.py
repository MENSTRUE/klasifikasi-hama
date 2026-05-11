"""
╔══════════════════════════════════════════════════════════════════╗
║                 DATASET AUDIT TXT REPORT                        ║
║        AI / ML Dataset Structure Analyzer                       ║
║                  Output : TXT Report                            ║
╚══════════════════════════════════════════════════════════════════╝

Cara pakai:
    python dataset_audit.py "C:/dataset"
    python dataset_audit.py "./dataset" --depth 5

Output:
    dataset_audit_report.txt
"""

import sys
import argparse

from pathlib import Path
from collections import defaultdict
from datetime import datetime

# ─────────────────────────────────────────────────────────────
# ANSI COLORS
# ─────────────────────────────────────────────────────────────

class C:
    R    = "\033[0m"
    BOLD = "\033[1m"

    RED = "\033[91m"
    GRN = "\033[92m"
    YLW = "\033[93m"
    BLU = "\033[94m"
    MAG = "\033[95m"
    CYN = "\033[96m"
    WHT = "\033[97m"
    GRY = "\033[90m"

# ─────────────────────────────────────────────────────────────
# FILE EXTENSIONS
# ─────────────────────────────────────────────────────────────

IMG_EXTS = {
    ".jpg", ".jpeg", ".png",
    ".bmp", ".tiff", ".tif",
    ".webp", ".gif"
}

LABEL_EXTS = {
    ".txt", ".xml", ".json",
    ".csv", ".yaml", ".yml"
}

MODEL_EXTS = {
    ".pt", ".pth", ".onnx",
    ".h5", ".ckpt",
    ".pb", ".pkl",
    ".safetensors"
}

ARC_EXTS = {
    ".zip", ".rar", ".7z",
    ".tar", ".gz", ".tgz"
}

CODE_EXTS = {
    ".py", ".ipynb", ".r",
    ".sh", ".sql"
}

# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────

def ext_category(ext):

    ext = ext.lower()

    if ext in IMG_EXTS:
        return "image"

    if ext in LABEL_EXTS:
        return "label"

    if ext in MODEL_EXTS:
        return "model"

    if ext in ARC_EXTS:
        return "archive"

    if ext in CODE_EXTS:
        return "code"

    return "other"

def human_size(size):

    for unit in ["B", "KB", "MB", "GB", "TB"]:

        if size < 1024:
            return f"{size:.1f} {unit}"

        size /= 1024

    return f"{size:.1f} PB"

def hbar(value, total, width=20):

    if total == 0:
        return "░" * width

    filled = int(width * value / total)

    return "█" * filled + "░" * (width - filled)

# ─────────────────────────────────────────────────────────────
# MAIN AUDITOR
# ─────────────────────────────────────────────────────────────

class DatasetAuditor:

    def __init__(self, root, max_depth=999):

        self.root = Path(root).resolve()
        self.max_depth = max_depth

        self.scan_time = datetime.now()

        self.subdatasets = {}

        self.total_files = 0
        self.total_imgs = 0
        self.total_size = 0

        self.ext_counter = defaultdict(int)

    # ─────────────────────────────────────────────────────────

    def run(self):

        print(f"\n{C.CYN}{'═'*70}{C.R}")
        print(f"{C.BOLD}🌿 DATASET AUDIT TOOL — TXT REPORT{C.R}")
        print(f"{C.CYN}{'═'*70}{C.R}")

        print(f"ROOT  : {self.root}")
        print(f"WAKTU : {self.scan_time}")

        if not self.root.exists():

            print(f"\n{C.RED}❌ Path tidak ditemukan{C.R}")
            sys.exit(1)

        self._scan_root()

        self._print_terminal_summary()

        report_path = self._generate_txt_report()

        return report_path

    # ─────────────────────────────────────────────────────────

    def _scan_root(self):

        try:
            entries = sorted(
                self.root.iterdir(),
                key=lambda x: x.name.lower()
            )

        except PermissionError:

            print(f"{C.RED}Permission denied{C.R}")
            return

        for entry in entries:

            if entry.is_dir():

                info = self._scan_subdataset(entry)

                self.subdatasets[entry.name] = info

            elif entry.is_file():

                size = self._safe_size(entry)

                ext = entry.suffix.lower()

                self.total_files += 1
                self.total_size += size

                self.ext_counter[ext] += 1

    # ─────────────────────────────────────────────────────────

    def _scan_subdataset(self, folder):

        info = {

            "path": str(folder),

            "total_files": 0,
            "total_imgs": 0,
            "total_labels": 0,
            "total_size": 0,

            "max_depth": 0,

            "classes": {},

            "issues": [],

            "tree": [],

            "ext_dist": defaultdict(int)
        }

        self._recurse(
            path=folder,
            info=info,
            depth=0,
            prefix=""
        )

        return info

    # ─────────────────────────────────────────────────────────

    def _recurse(self, path, info, depth, prefix):

        if depth > self.max_depth:
            return

        info["max_depth"] = max(info["max_depth"], depth)

        try:

            entries = sorted(
                path.iterdir(),
                key=lambda e: (e.is_file(), e.name.lower())
            )

        except PermissionError:

            info["issues"].append(
                f"Permission denied: {path}"
            )

            return

        dirs = [e for e in entries if e.is_dir()]
        files = [e for e in entries if e.is_file()]

        all_entries = dirs + files

        for i, entry in enumerate(all_entries):

            is_last = (i == len(all_entries) - 1)

            connector = "└── " if is_last else "├── "
            extension = "    " if is_last else "│   "

            # ─────────────────────────────────────────────
            # DIRECTORY
            # ─────────────────────────────────────────────

            if entry.is_dir():

                info["tree"].append({

                    "indent": prefix + connector,

                    "name": entry.name,

                    "type": "dir",

                    "size": ""
                })

                # detect class folder

                try:
                    subdirs = [
                        x for x in entry.iterdir()
                        if x.is_dir()
                    ]
                except:
                    subdirs = []

                if not subdirs:

                    img_count = sum(

                        1 for f in entry.rglob("*")

                        if f.is_file()
                        and f.suffix.lower() in IMG_EXTS
                    )

                    if img_count > 0:

                        info["classes"][entry.name] = img_count

                self._recurse(
                    entry,
                    info,
                    depth + 1,
                    prefix + extension
                )

            # ─────────────────────────────────────────────
            # FILE
            # ─────────────────────────────────────────────

            else:

                size = self._safe_size(entry)

                ext = entry.suffix.lower()

                category = ext_category(ext)

                info["total_files"] += 1
                info["total_size"] += size

                self.total_files += 1
                self.total_size += size

                info["ext_dist"][ext] += 1
                self.ext_counter[ext] += 1

                if category == "image":

                    info["total_imgs"] += 1
                    self.total_imgs += 1

                elif category == "label":

                    info["total_labels"] += 1

                # ISSUES

                if " " in entry.name:

                    info["issues"].append(
                        f"Spasi di nama file : {entry.name}"
                    )

                if not entry.suffix:

                    info["issues"].append(
                        f"Tanpa ekstensi : {entry.name}"
                    )

                info["tree"].append({

                    "indent": prefix + connector,

                    "name": entry.name,

                    "type": category,

                    "size": human_size(size)
                })

    # ─────────────────────────────────────────────────────────

    def _safe_size(self, path):

        try:
            return path.stat().st_size

        except:
            return 0

    # ─────────────────────────────────────────────────────────

    def _print_terminal_summary(self):

        print(f"\n{C.CYN}{'═'*70}{C.R}")
        print(f"{C.BOLD}📋 RINGKASAN GLOBAL{C.R}")
        print(f"{C.CYN}{'═'*70}{C.R}")

        print(f"Subdataset : {len(self.subdatasets)}")
        print(f"Total Files: {self.total_files:,}")
        print(f"Images     : {self.total_imgs:,}")
        print(f"Size       : {human_size(self.total_size)}")

        print(f"\n{C.BOLD}📂 PER DATASET{C.R}\n")

        max_imgs = max(
            [x["total_imgs"] for x in self.subdatasets.values()],
            default=1
        )

        for name, info in sorted(
            self.subdatasets.items(),
            key=lambda x: x[1]["total_imgs"],
            reverse=True
        ):

            bar = hbar(
                info["total_imgs"],
                max_imgs
            )

            issues = len(info["issues"])

            print(
                f"{C.CYN}{name:<30}{C.R} "
                f"{bar} "
                f"{info['total_imgs']:>6} imgs "
                f"{len(info['classes']):>3} cls "
                f"{human_size(info['total_size']):>10} "
                f"{C.RED if issues else C.GRN}"
                f"{issues} issues{C.R}"
            )

    # ─────────────────────────────────────────────────────────

    def _generate_txt_report(self):

        out_path = self.root / "dataset_audit_report.txt"

        with open(out_path, "w", encoding="utf-8") as f:

            f.write(
                "╔══════════════════════════════════════════════╗\n"
            )

            f.write(
                "║             DATASET AUDIT REPORT            ║\n"
            )

            f.write(
                "╚══════════════════════════════════════════════╝\n\n"
            )

            f.write(f"ROOT DATASET : {self.root}\n")
            f.write(f"SCAN TIME    : {self.scan_time}\n\n")

            # ─────────────────────────────────────────────
            # GLOBAL SUMMARY
            # ─────────────────────────────────────────────

            f.write("════════ GLOBAL SUMMARY ════════\n")

            f.write(f"Subdatasets : {len(self.subdatasets)}\n")
            f.write(f"Total Files : {self.total_files:,}\n")
            f.write(f"Total Images: {self.total_imgs:,}\n")
            f.write(f"Total Size  : {human_size(self.total_size)}\n\n")

            # ─────────────────────────────────────────────
            # PER DATASET
            # ─────────────────────────────────────────────

            for name, info in self.subdatasets.items():

                f.write(
                    "══════════════════════════════════════════════\n"
                )

                f.write(f"DATASET : {name}\n")

                f.write(
                    "══════════════════════════════════════════════\n\n"
                )

                f.write(f"Images      : {info['total_imgs']}\n")
                f.write(f"Labels      : {info['total_labels']}\n")
                f.write(f"Total Files : {info['total_files']}\n")
                f.write(f"Total Size  : {human_size(info['total_size'])}\n")
                f.write(f"Classes     : {len(info['classes'])}\n\n")

                # ─────────────────────────────────────
                # CLASSES
                # ─────────────────────────────────────

                f.write("CLASSES\n")
                f.write("──────────────\n")

                if info["classes"]:

                    sorted_classes = sorted(
                        info["classes"].items(),
                        key=lambda x: x[1],
                        reverse=True
                    )

                    for cls, count in sorted_classes:

                        f.write(
                            f"├── {cls} ({count} images)\n"
                        )

                else:

                    f.write("└── No classes detected\n")

                f.write("\n")

                # ─────────────────────────────────────
                # ISSUES
                # ─────────────────────────────────────

                f.write("ISSUES\n")
                f.write("──────────────\n")

                if info["issues"]:

                    for issue in info["issues"]:

                        f.write(
                            f"├── {issue}\n"
                        )

                else:

                    f.write(
                        "└── No issues detected\n"
                    )

                f.write("\n")

                # ─────────────────────────────────────
                # EXTENSIONS
                # ─────────────────────────────────────

                f.write("EXTENSION DISTRIBUTION\n")
                f.write("──────────────\n")

                sorted_ext = sorted(
                    info["ext_dist"].items(),
                    key=lambda x: x[1],
                    reverse=True
                )

                for ext, count in sorted_ext:

                    f.write(
                        f"├── {ext:<10} : {count}\n"
                    )

                f.write("\n")

                # ─────────────────────────────────────
                # TREE
                # ─────────────────────────────────────

                f.write("DIRECTORY TREE\n")
                f.write("──────────────\n\n")

                for node in info["tree"]:

                    node_type = node["type"]

                    if node_type == "dir":
                        icon = "📁"

                    elif node_type == "image":
                        icon = "🖼️"

                    elif node_type == "label":
                        icon = "🏷️"

                    elif node_type == "model":
                        icon = "🤖"

                    elif node_type == "archive":
                        icon = "📦"

                    elif node_type == "code":
                        icon = "💻"

                    else:
                        icon = "📄"

                    line = (
                        f"{node['indent']}"
                        f"{icon} "
                        f"{node['name']}"
                    )

                    if node["size"]:

                        line += f" ({node['size']})"

                    line += "\n"

                    f.write(line)

                f.write("\n\n")

        print(
            f"\n{C.GRN}✅ TXT report saved:{C.R}"
        )

        print(out_path)

        return out_path

# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

def main():

    parser = argparse.ArgumentParser(

        description="Dataset Audit TXT Tool",

        formatter_class=argparse.RawDescriptionHelpFormatter,

        epilog="""
Contoh:

python dataset_audit.py "C:/dataset"
python dataset_audit.py "./dataset"
python dataset_audit.py "./dataset" --depth 5
"""
    )

    parser.add_argument(

        "path",

        nargs="?",

        default=".",

        help="Path dataset"
    )

    parser.add_argument(

        "--depth",

        "-d",

        type=int,

        default=999,

        help="Maximum recursion depth"
    )

    args = parser.parse_args()

    auditor = DatasetAuditor(

        root=args.path,

        max_depth=args.depth
    )

    report = auditor.run()

    print(f"\n📄 REPORT GENERATED")
    print(report)

# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    main()