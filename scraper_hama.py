import requests
from bs4 import BeautifulSoup
import time
import json
import os
import random


class SeniorAgriMinerV2:
    def __init__(self):
        self.output_dir = os.path.join("dataset", "raw")
        os.makedirs(self.output_dir, exist_ok=True)
        self.headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
            "Accept-Language": "id-ID,id;q=0.9"
        }

        # Mapping label internal ke istilah ilmiah/formal untuk meningkatkan akurasi mining
        self.scientific_mapping = {
            "cabbage_pest": "hama ulat daun kubis Plutella xylostella",
            "fruit_rot": "penyakit busuk buah cabai Colletotrichum",
            "fruit_borer": "hama penggerek buah Helicoverpa armigera",
            "melon_thrips": "hama Thrips parvispinus pada melon",
            "kutu_daun": "hama Aphids tanaman",
            "kutu_kebul": "hama kutu kebul Bemisia tabaci",
            "antraknosa": "penyakit antraknosa patek",
            "daun_keriting": "penyakit virus kuning keriting daun",
            "busuk": "penyakit busuk daun Phytophthora",
            "bacterial_blight": "Xanthomonas oryzae hawar daun bakteri",
            "rice_blast": "Pyricularia oryzae blas padi",
            "layu_fusarium": "Fusarium oxysporum layu tanaman",
            "tungro": "virus tungro padi",
            "virus_kuning": "Geminivirus virus kuning cabai"
        }

    def fetch_solution(self, label):
        # Gunakan nama ilmiah jika ada di mapping, jika tidak pakai label asli
        search_key = self.scientific_mapping.get(label, label.replace("_", " "))

        # Query dibuat lebih natural namun tetap mengarah ke situs otoritas
        queries = [
            f"cara pengendalian {search_key} site:pertanian.go.id",
            f"gejala dan solusi {search_key} site:litbang.pertanian.go.id",
            f"pengendalian hama {search_key} secara organik dan kimiawi"
        ]

        random.shuffle(queries)  # Acak query agar tidak monoton

        for query in queries:
            try:
                # Prioritas DuckDuckGo untuk stabilitas
                url = f"https://html.duckduckgo.com/html/?q={query.replace(' ', '+')}"
                res = requests.get(url, headers=self.headers, timeout=12)
                soup = BeautifulSoup(res.text, 'html.parser')

                snippets = [s.get_text() for s in soup.select('.result__snippet')]
                if snippets:
                    return " ".join(snippets[:3])

                # Jeda tipis antar query jika gagal
                time.sleep(1)
            except:
                continue

        return "Data belum ditemukan setelah ekspansi query"

    def run(self):
        # Daftar label asli kamu (Internal)
        labels = [
            "cabbage_pest", "fruit_rot", "fruit_borer", "melon_thrips", "kutu_daun",
            "kutu_kebul", "thrips", "ulat", "brown_spot", "botrytis_leaf_blight",
            "downy_mildew", "purple_blotch", "rust", "stemphylium_leaf_blight",
            "xanthomonas_leaf_blight", "antraknosa", "daun_keriting", "bercak_daun",
            "busuk", "daun_keroak", "daun_kuning", "bacterial_blight", "rice_blast",
            "bercak_coklat", "blast", "busuk_daun", "hawar_daun_bakteri",
            "keriting_daun", "layu_fusarium", "tungro", "virus_kuning"
        ]

        print(f"🚀 Memulai Robust Mining V2 dengan IP: {self.output_dir}")
        final_data = []

        for i, label in enumerate(labels):
            # Cek kondisi sehat agar tidak buang-buang bandwidth
            if "sehat" in label or "healthy" in label:
                content = "Tanaman dalam kondisi prima. Lakukan pemantauan rutin dan jaga sanitasi lingkungan."
            else:
                print(f"[{i + 1}/{len(labels)}] Mining Spesifik: {label}...")
                content = self.fetch_solution(label)

            final_data.append({
                "id": i,
                "label": label,
                "raw_text": content,
                "scientific_ref": self.scientific_mapping.get(label, "N/A"),
                "mined_at": time.strftime("%Y-%m-%d %H:%M:%S")
            })

            # Jeda lebih lama agar IP VPN tidak cepat 'hangat'
            wait = random.uniform(5, 10)
            time.sleep(wait)

        output_file = os.path.join(self.output_dir, "master_dataset_hama.json")
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(final_data, f, indent=4, ensure_ascii=False)

        print(f"\n✅ SUCCESS! Mining V2 selesai. Data tersimpan di {output_file}")


if __name__ == "__main__":
    miner = SeniorAgriMinerV2()
    miner.run()