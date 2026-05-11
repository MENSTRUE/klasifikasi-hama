import requests
from bs4 import BeautifulSoup
import time
import json
import os
import random


class JournalDeepMiner:
    def __init__(self):
        # OTOMATIS: Langsung nembak ke folder yang sama dengan script V2
        self.raw_path = os.path.join("dataset", "raw")
        os.makedirs(self.raw_path, exist_ok=True)
        self.headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
        }

    def fetch_deep_data(self, label, scientific_ref):
        search_key = f"{label} {scientific_ref}" if scientific_ref != "N/A" else label
        queries = [
            f"filetype:pdf pengendalian {search_key} site:pertanian.go.id",
            f"jurnal penelitian cara mengatasi {search_key}",
            f"SOP pengendalian teknis {search_key} kementan"
        ]

        all_contents = []
        for query in queries:
            url = f"https://html.duckduckgo.com/html/?q={query.replace(' ', '+')}"
            try:
                res = requests.get(url, headers=self.headers, timeout=15)
                soup = BeautifulSoup(res.text, 'html.parser')
                snippets = soup.select('.result__snippet')
                for s in snippets[:5]:
                    text = s.get_text().strip()
                    if len(text) > 100:
                        all_contents.append(text)
                time.sleep(random.uniform(2, 4))
            except:
                continue

        if all_contents:
            return "\n\n--- SUMBER LAIN ---\n\n".join(list(set(all_contents)))
        return "Data tetap tidak ditemukan setelah ekspansi jurnal"

    def run(self):
        # OTOMATIS: Mencari file input di folder dataset/raw
        input_file = os.path.join(self.raw_path, 'master_dataset_hama.json')

        if not os.path.exists(input_file):
            print(f"❌ Error: File {input_file} tidak ditemukan!")
            return

        with open(input_file, 'r', encoding='utf-8') as f:
            existing_data = json.load(f)

        print(f"🚀 Memperdalam data untuk {len(existing_data)} label...")

        updated_data = []
        for item in existing_data:
            # Cek jika data masih zonk atau pendek
            if "belum ditemukan" in item['raw_text'] or len(item['raw_text']) < 300:
                print(f"🔍 Patching data mendalam: {item['label']}...")
                deep_text = self.fetch_deep_data(item['label'], item.get('scientific_ref', 'N/A'))
                item['raw_text'] = deep_text
                item['source_type'] = "Deep Journal Mining"

            updated_data.append(item)
            time.sleep(random.uniform(3, 5))

        # Simpan ke file V2 agar data lama ngga hilang
        output_file = os.path.join(self.raw_path, "master_dataset_hama_v2.json")
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(updated_data, f, indent=4, ensure_ascii=False)
        print(f"\n✅ SUCCESS! Dataset V2 (lebih lengkap) disimpan di: {output_file}")


if __name__ == "__main__":
    miner = JournalDeepMiner()
    miner.run()