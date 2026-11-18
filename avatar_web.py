import os
import re
import json
import urllib.parse
from http.server import HTTPServer, BaseHTTPRequestHandler
import numpy as np

BASE_DIR = r"D:\imoishora"
DATASET_DIR = os.path.join(BASE_DIR, "dataset_npy")
METADATA_FILE = os.path.join(BASE_DIR, "labels_map.json")
HTML_FILE = os.path.join(BASE_DIR, "index.html")
JS_DIR = os.path.join(BASE_DIR, "js")
PORT = 8080

WORD_INDEX = {}
DISPLAY_LIST = []

def load_dictionary():
    if not os.path.exists(METADATA_FILE):
        print(f"XATO: {METADATA_FILE} topilmadi!")
        return

    with open(METADATA_FILE, "r", encoding="utf-8") as f:
        labels_map = json.load(f)

    for unique_key, info in labels_map.items():
        cat = info["category"]
        raw_word = info["word"]
        clean_word = re.sub(r"\s*\(\d+\)$", "", raw_word).strip()
        npy_file = info.get("npy_file", f"{raw_word}.npy")
        npy_path = os.path.join(DATASET_DIR, cat, npy_file)

        if os.path.exists(npy_path):
            key_lower = clean_word.lower()
            if key_lower not in WORD_INDEX:
                WORD_INDEX[key_lower] = {
                    "word": clean_word,
                    "category": cat,
                    "path": npy_path
                }
                DISPLAY_LIST.append({"word": clean_word, "category": cat})

    DISPLAY_LIST.sort(key=lambda x: x["word"])
    print(f"Bazadan {len(WORD_INDEX)} ta noyob imo-ishora so'zi yuklandi.")

class AvatarRequestHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def do_GET(self):
        parsed = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        path = urllib.parse.urlparse(self.path).path

        if path == "/":
            with open(HTML_FILE, "rb") as f:
                content = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(content)

        elif path.startswith("/js/"):
            js_name = os.path.basename(path)
            js_path = os.path.join(JS_DIR, js_name)
            if os.path.exists(js_path):
                with open(js_path, "rb") as f:
                    content = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "application/javascript; charset=utf-8")
                self.end_headers()
                self.wfile.write(content)
            else:
                self.send_response(404)
                self.end_headers()

        elif path == "/api/words":
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(json.dumps(DISPLAY_LIST, ensure_ascii=False).encode("utf-8"))

        elif path == "/api/word":
            query = parsed.get("q", [""])[0].strip().lower()
            entry = WORD_INDEX.get(query)

            if not entry:
                norm_q = query.replace("'", "‘").replace("`", "‘")
                entry = WORD_INDEX.get(norm_q)

            if not entry:
                self.send_response(404)
                self.end_headers()
                return

            with open(entry["path"], "rb") as f:
                seq = np.load(f)
            seq = np.nan_to_num(seq, nan=0.0, posinf=0.0, neginf=0.0)

            payload = {
                "word": entry["word"],
                "category": entry["category"],
                "frames": np.round(seq, 4).tolist()
            }
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
        else:
            self.send_response(404)
            self.end_headers()

if __name__ == "__main__":
    load_dictionary()
    print("=" * 60)
    print(f"3D Avatar Server (Lokal/Offline): http://localhost:{PORT}")
    print("=" * 60)
    server = HTTPServer(("127.0.0.1", PORT), AvatarRequestHandler)
    server.serve_forever()