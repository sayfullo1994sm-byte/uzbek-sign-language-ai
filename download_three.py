import os
import urllib.request

BASE_DIR = r"D:\imoishora"
JS_DIR = os.path.join(BASE_DIR, "js")
os.makedirs(JS_DIR, exist_ok=True)

# Ishonchli CDN (jsdelivr yoki cloudflare) orqali lokalga tortib olamiz
FILES = {
    "three.module.js": "https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js",
    "OrbitControls.js": "https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/controls/OrbitControls.js"
}

for name, url in FILES.items():
    save_path = os.path.join(JS_DIR, name)
    print(f"Yuklanmoqda: {name} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as resp:
        content = resp.read().decode("utf-8")
    
    # OrbitControls ichidagi 'three' importini lokal './three.module.js' ga to'g'rilab qo'yamiz
    if name == "OrbitControls.js":
        content = content.replace("from 'three';", "from './three.module.js';")
        content = content.replace('from "three";', 'from "./three.module.js";')

    with open(save_path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"Saqlandi: {save_path}")

print("\nBarcha 3D kutubxonalar D:\\imoishora\\js ichiga muvaffaqiyatli yuklandi!")