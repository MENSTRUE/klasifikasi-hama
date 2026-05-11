"""
╔══════════════════════════════════════════════════════════════════╗
║        STEP 4 — GENERATE DATA NLP HAMA (via Claude API)         ║
║        Menghasilkan knowledge base terstruktur untuk 53 kelas   ║
╚══════════════════════════════════════════════════════════════════╝

CARA PAKAI:
  pip install requests
  python step4_generate_nlp_data.py

OUTPUT:
  nlp_data/knowledge_base.json   ← data lengkap semua kelas
  nlp_data/knowledge_base.py     ← versi hardcoded (offline, tidak butuh API)

KENAPA PAKAI CLAUDE API BUKAN SCRAPING:
  - Scraping DuckDuckGo → snippet 2-3 kalimat, sering block, dapat PDF binary
  - Claude API → konten terstruktur, akurat, bahasa Indonesia, konsisten
  - Hasilnya langsung bisa dipakai NLP tanpa cleaning
"""

import json
import os
import time
import requests
from pathlib import Path

# ─────────────────────────── KONFIGURASI ────────────────────────────
OUTPUT_DIR   = Path("nlp_data")
OUTPUT_JSON  = OUTPUT_DIR / "knowledge_base.json"
OUTPUT_PY    = OUTPUT_DIR / "knowledge_base.py"
API_URL      = "https://api.anthropic.com/v1/messages"
MODEL        = "claude-sonnet-4-20250514"

# Semua 53 kelas dari model YOLO kamu
ALL_LABELS = [
    # Hama
    {"label": "cabbage_pest",            "nama_id": "Hama Kubis (Ulat Daun Kubis)",        "jenis": "hama"},
    {"label": "fruit_rot",               "nama_id": "Busuk Buah Cabai (Antraknosa)",        "jenis": "penyakit"},
    {"label": "fruit_borer",             "nama_id": "Penggerek Buah (Helicoverpa)",         "jenis": "hama"},
    {"label": "healthy",                 "nama_id": "Tanaman Sehat",                        "jenis": "sehat"},
    {"label": "melon_thrips",            "nama_id": "Thrips pada Melon",                    "jenis": "hama"},
    {"label": "kutu_daun",               "nama_id": "Kutu Daun (Aphids)",                   "jenis": "hama"},
    {"label": "kutu_kebul",              "nama_id": "Kutu Kebul (Bemisia tabaci)",          "jenis": "hama"},
    {"label": "thrips",                  "nama_id": "Thrips (Thrips parvispinus)",          "jenis": "hama"},
    {"label": "ulat",                    "nama_id": "Ulat (Larva Lepidoptera)",             "jenis": "hama"},
    {"label": "brown_spot",              "nama_id": "Bercak Coklat Padi (Helminthosporium)","jenis": "penyakit"},
    {"label": "botrytis_leaf_blight",    "nama_id": "Hawar Daun Botrytis (Bawang)",        "jenis": "penyakit"},
    {"label": "downy_mildew",            "nama_id": "Embun Bulu (Downy Mildew)",           "jenis": "penyakit"},
    {"label": "purple_blotch",           "nama_id": "Bercak Ungu Bawang (Alternaria)",     "jenis": "penyakit"},
    {"label": "rust",                    "nama_id": "Karat Daun (Puccinia)",               "jenis": "penyakit"},
    {"label": "stemphylium_leaf_blight", "nama_id": "Hawar Daun Stemphylium (Bawang)",    "jenis": "penyakit"},
    {"label": "xanthomonas_leaf_blight", "nama_id": "Hawar Daun Xanthomonas",             "jenis": "penyakit"},
    {"label": "antraknosa",              "nama_id": "Antraknosa / Patek (Cabai)",          "jenis": "penyakit"},
    {"label": "bercak_daun",             "nama_id": "Bercak Daun",                         "jenis": "penyakit"},
    {"label": "busuk",                   "nama_id": "Busuk (Phytophthora)",                "jenis": "penyakit"},
    {"label": "cabai_sehat",             "nama_id": "Cabai Sehat",                         "jenis": "sehat"},
    {"label": "daun_keriting",           "nama_id": "Daun Keriting (Virus/Thrips)",        "jenis": "penyakit"},
    {"label": "daun_keroak",             "nama_id": "Daun Keroak (Kerusakan Mekanis)",     "jenis": "penyakit"},
    {"label": "daun_kuning",             "nama_id": "Daun Kuning (Klorosis)",              "jenis": "penyakit"},
    {"label": "daun_sehat",              "nama_id": "Daun Sehat",                          "jenis": "sehat"},
    {"label": "bacterial_blight",        "nama_id": "Hawar Daun Bakteri Padi (Xanthomonas)","jenis": "penyakit"},
    {"label": "rice_blast",              "nama_id": "Blas Padi (Pyricularia oryzae)",      "jenis": "penyakit"},
    {"label": "bercak_coklat",           "nama_id": "Bercak Coklat",                       "jenis": "penyakit"},
    {"label": "blast",                   "nama_id": "Blas Padi",                           "jenis": "penyakit"},
    {"label": "busuk_daun",              "nama_id": "Busuk Daun",                          "jenis": "penyakit"},
    {"label": "hawar_daun_bakteri",      "nama_id": "Hawar Daun Bakteri",                  "jenis": "penyakit"},
    {"label": "keriting_daun",           "nama_id": "Keriting Daun",                       "jenis": "penyakit"},
    {"label": "layu_fusarium",           "nama_id": "Layu Fusarium (Fusarium oxysporum)",  "jenis": "penyakit"},
    {"label": "padi_sehat",              "nama_id": "Padi Sehat",                          "jenis": "sehat"},
    {"label": "tomat_sehat",             "nama_id": "Tomat Sehat",                         "jenis": "sehat"},
    {"label": "tungro",                  "nama_id": "Tungro Padi (Virus Tungro)",          "jenis": "penyakit"},
    {"label": "virus_kuning",            "nama_id": "Virus Kuning Cabai (Geminivirus)",    "jenis": "penyakit"},
    # IP102 (kelas numerik — generik)
    {"label": "0",  "nama_id": "Hama IP102 Kelas 0",  "jenis": "hama"},
    {"label": "2",  "nama_id": "Hama IP102 Kelas 2",  "jenis": "hama"},
    {"label": "3",  "nama_id": "Hama IP102 Kelas 3",  "jenis": "hama"},
    {"label": "4",  "nama_id": "Hama IP102 Kelas 4",  "jenis": "hama"},
    {"label": "5",  "nama_id": "Hama IP102 Kelas 5",  "jenis": "hama"},
    {"label": "test", "nama_id": "Test",               "jenis": "lainnya"},
]
# ────────────────────────────────────────────────────────────────────


def build_prompt(item: dict) -> str:
    label    = item["label"]
    nama_id  = item["nama_id"]
    jenis    = item["jenis"]

    if jenis == "sehat":
        return f"""Kamu adalah ahli pertanian Indonesia. Berikan informasi singkat untuk tanaman/kondisi berikut dalam format JSON.

Label: {label}
Nama: {nama_id}

Respond HANYA dengan JSON ini (tanpa markdown, tanpa penjelasan lain):
{{
  "label": "{label}",
  "nama_indonesia": "{nama_id}",
  "jenis": "sehat",
  "deskripsi": "deskripsi singkat kondisi sehat 2-3 kalimat",
  "ciri_ciri": ["ciri sehat 1", "ciri sehat 2", "ciri sehat 3"],
  "saran": "saran perawatan rutin 2-3 kalimat",
  "penanganan": {{
    "preventif": ["langkah preventif 1", "langkah preventif 2"],
    "organik": [],
    "kimia": [],
    "darurat": "tidak diperlukan"
  }},
  "tingkat_bahaya": "aman",
  "tanaman_inang": ["nama tanaman"]
}}"""

    return f"""Kamu adalah ahli fitopatologi dan entomologi pertanian Indonesia. Berikan informasi LENGKAP dan AKURAT untuk hama/penyakit berikut dalam format JSON.

Label: {label}
Nama Umum: {nama_id}
Jenis: {jenis}

Respond HANYA dengan JSON ini (tanpa markdown, tanpa komentar, tanpa penjelasan):
{{
  "label": "{label}",
  "nama_indonesia": "{nama_id}",
  "nama_ilmiah": "nama ilmiah lengkap",
  "jenis": "{jenis}",
  "deskripsi": "deskripsi lengkap 3-4 kalimat tentang hama/penyakit ini",
  "gejala": {{
    "awal": "gejala awal yang terlihat",
    "lanjut": "gejala lanjut jika tidak ditangani",
    "parah": "kondisi parah / gagal panen"
  }},
  "ciri_visual": ["ciri visual 1 yang terlihat di kamera", "ciri visual 2", "ciri visual 3"],
  "tanaman_inang": ["tanaman yang diserang 1", "tanaman 2"],
  "kondisi_pemicu": "kondisi cuaca/lingkungan yang memicu serangan",
  "tingkat_bahaya": "rendah/sedang/tinggi/sangat tinggi",
  "potensi_kerugian": "estimasi kerugian hasil panen jika tidak ditangani",
  "penanganan": {{
    "preventif": [
      "langkah pencegahan 1",
      "langkah pencegahan 2",
      "langkah pencegahan 3"
    ],
    "organik": [
      "pengendalian organik/hayati 1",
      "pengendalian organik/hayati 2"
    ],
    "kimia": [
      "nama pestisida/fungisida yang direkomendasikan dan dosis",
      "alternatif kimia 2"
    ],
    "darurat": "tindakan darurat jika serangan sudah parah"
  }},
  "waktu_kritis": "fase tanaman yang paling rentan",
  "sumber_referensi": "Kementerian Pertanian RI / Balitbangtan"
}}"""


def call_claude_api(prompt: str) -> dict | None:
    """Panggil Claude API dan parse response JSON."""
    headers = {
        "Content-Type": "application/json",
        "anthropic-version": "2023-06-01",
    }
    payload = {
        "model": MODEL,
        "max_tokens": 1000,
        "messages": [{"role": "user", "content": prompt}],
    }
    try:
        resp = requests.post(API_URL, headers=headers, json=payload, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        text = data["content"][0]["text"].strip()

        # Bersihkan jika ada markdown fence
        if text.startswith("```"):
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
        text = text.strip()

        return json.loads(text)
    except json.JSONDecodeError as e:
        print(f"    ⚠️  JSON parse error: {e}")
        return None
    except Exception as e:
        print(f"    ❌ API error: {e}")
        return None


def generate_fallback(item: dict) -> dict:
    """Fallback hardcoded jika API gagal."""
    if item["jenis"] == "sehat":
        return {
            "label": item["label"],
            "nama_indonesia": item["nama_id"],
            "jenis": "sehat",
            "deskripsi": "Tanaman dalam kondisi sehat dan prima.",
            "ciri_ciri": ["Daun hijau segar", "Tidak ada bercak", "Pertumbuhan normal"],
            "saran": "Lakukan pemantauan rutin, jaga sanitasi, dan pemupukan berimbang.",
            "penanganan": {"preventif": ["Pemupukan rutin", "Penyiraman teratur"], "organik": [], "kimia": [], "darurat": "tidak diperlukan"},
            "tingkat_bahaya": "aman",
            "tanaman_inang": [],
        }
    return {
        "label": item["label"],
        "nama_indonesia": item["nama_id"],
        "nama_ilmiah": "Belum diidentifikasi",
        "jenis": item["jenis"],
        "deskripsi": f"{item['nama_id']} merupakan salah satu organisme pengganggu tanaman.",
        "gejala": {"awal": "Perubahan warna daun", "lanjut": "Kerusakan meluas", "parah": "Gagal panen"},
        "ciri_visual": ["Bercak pada daun", "Perubahan warna", "Kerusakan jaringan"],
        "tanaman_inang": ["Berbagai tanaman pertanian"],
        "kondisi_pemicu": "Kelembaban tinggi dan suhu hangat",
        "tingkat_bahaya": "sedang",
        "potensi_kerugian": "Dapat menurunkan hasil panen 20-50%",
        "penanganan": {
            "preventif": ["Sanitasi kebun", "Pergiliran tanaman", "Penggunaan varietas tahan"],
            "organik": ["Pestisida nabati", "Agens hayati"],
            "kimia": ["Pestisida sesuai anjuran dinas pertanian setempat"],
            "darurat": "Hubungi penyuluh pertanian setempat",
        },
        "waktu_kritis": "Fase vegetatif hingga generatif",
        "sumber_referensi": "Kementerian Pertanian RI",
    }


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    # Load existing data jika ada (resume)
    existing = {}
    if OUTPUT_JSON.exists():
        with open(OUTPUT_JSON, "r", encoding="utf-8") as f:
            existing_list = json.load(f)
            existing = {item["label"]: item for item in existing_list}
        print(f"  ℹ️  Resume: {len(existing)} data sudah ada")

    print("=" * 60)
    print("  GENERATE NLP KNOWLEDGE BASE")
    print("=" * 60)
    print(f"  Total label  : {len(ALL_LABELS)}")
    print(f"  Sudah ada    : {len(existing)}")
    print(f"  Akan diproses: {len(ALL_LABELS) - len(existing)}")
    print()

    results = dict(existing)
    failed  = []

    for i, item in enumerate(ALL_LABELS):
        label = item["label"]

        if label in results:
            print(f"  [{i+1:02d}/{len(ALL_LABELS)}] ✅ Skip (sudah ada): {label}")
            continue

        print(f"  [{i+1:02d}/{len(ALL_LABELS)}] 🔄 Generate: {label} ({item['jenis']})")

        prompt = build_prompt(item)
        data   = call_claude_api(prompt)

        if data:
            results[label] = data
            print(f"             ✅ OK — {data.get('nama_ilmiah', '')}")
        else:
            fallback = generate_fallback(item)
            results[label] = fallback
            failed.append(label)
            print(f"             ⚠️  Fallback dipakai")

        # Simpan setiap iterasi (anti-loss jika crash)
        with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
            json.dump(list(results.values()), f, indent=2, ensure_ascii=False)

        time.sleep(0.5)  # Rate limit

    # Generate .py hardcoded untuk offline use
    generate_python_module(results)

    print("\n" + "=" * 60)
    print("  SELESAI!")
    print("=" * 60)
    print(f"  Total data   : {len(results)}")
    print(f"  Gagal (fallback): {len(failed)}")
    if failed:
        print(f"  Label fallback: {failed}")
    print(f"  Output JSON  : {OUTPUT_JSON.resolve()}")
    print(f"  Output PY    : {OUTPUT_PY.resolve()}")
    print(f"\n  Next: jalankan python step5_nlp_integration.py")


def generate_python_module(results: dict):
    """Generate knowledge_base.py untuk akses offline tanpa API."""
    lines = [
        '"""',
        'NLP Knowledge Base — Deteksi Hama & Penyakit Tanaman',
        'Auto-generated by step4_generate_nlp_data.py',
        'Gunakan get_info(label) untuk mengambil info suatu kelas.',
        '"""',
        '',
        'KNOWLEDGE_BASE = ',
        json.dumps(list(results.values()), indent=2, ensure_ascii=False),
        '',
        '# Index untuk akses cepat',
        '_INDEX = {item["label"]: item for item in KNOWLEDGE_BASE}',
        '',
        '',
        'def get_info(label: str) -> dict:',
        '    """Ambil info hama/penyakit berdasarkan label YOLO."""',
        '    return _INDEX.get(label, {',
        '        "label": label,',
        '        "nama_indonesia": label,',
        '        "deskripsi": "Informasi tidak tersedia.",',
        '        "penanganan": {"darurat": "Hubungi penyuluh pertanian setempat."},',
        '        "tingkat_bahaya": "tidak diketahui"',
        '    })',
        '',
        '',
        'def get_penanganan(label: str) -> str:',
        '    """Ambil ringkasan penanganan dalam format teks."""',
        '    info = get_info(label)',
        '    p = info.get("penanganan", {})',
        '    parts = []',
        '    if info.get("jenis") == "sehat":',
        '        return f"✅ {info[\'nama_indonesia\']} — {info.get(\'saran\', \'Pertahankan kondisi ini.\')}"',
        '    lines = [f"🔴 {info[\'nama_indonesia\']}"]',
        '    if "gejala" in info:',
        '        g = info["gejala"]',
        '        lines.append(f"📋 Gejala: {g.get(\'awal\', \'-\')}")',
        '    if p.get("preventif"):',
        '        lines.append("🛡️ Pencegahan: " + " | ".join(p["preventif"][:2]))',
        '    if p.get("organik"):',
        '        lines.append("🌿 Organik: " + p["organik"][0])',
        '    if p.get("kimia"):',
        '        lines.append("💊 Kimia: " + p["kimia"][0])',
        '    if p.get("darurat"):',
        '        lines.append(f"⚠️ Darurat: {p[\'darurat\']}")',
        '    lines.append(f"⚡ Bahaya: {info.get(\'tingkat_bahaya\', \'-\').upper()}")',
        '    return "\\n".join(lines)',
    ]
    with open(OUTPUT_PY, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()
