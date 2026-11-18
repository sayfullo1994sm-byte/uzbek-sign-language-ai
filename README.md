# 🤟 O'zbek Imo-ishora Tili AI Tarjimoni va 3D Surdo-Avatar

O'zbek imo-ishora tilini (UzSL) ikki tomonlama tarjima qiluvchi sun'iy intellekt tizimi:
1. **Imo-ishoradan Matnga (Sign-to-Text):** Veb-kamera yoki video orqali ko'rsatilgan imo-ishoralarni real vaqtda taniydi.
2. **Matndan Imo-ishoraga (Text-to-Sign 3D Avatar):** Kiritilgan o'zbekcha so'z yoki jumlalarni 3D inson avatari orqali silliq animatsiya ko'rinishida ijro etadi.

---

## 🏗️ Tizim Arxitekturasi

- **Ma'lumotlar Bazasi (`dataset_npy/`):** 1,556 ta videodan MediaPipe Holistic yordamida ajratib olingan, yelka markaziga normallashtirilgan **300 o'lchamli** skelet koordinatalari (Tana: 132, Chap qo'l: 63, O'ng qo'l: 63, Ko'z-Qosh mimikasi: 42 — lab artikulyatsiyasisiz).
- **Neyron Tarmoq (`models/sign_model.pth`):** `1D-CNN + 2-qatlamli Bi-GRU + Temporal Attention` gibrid arxitekturasi. Har bir kadrga harakat tezligi ($\Delta$) vektori qo'shilib, **600 o'lchamli** kirish fazosida **1,456 ta noyob so'z** klassi o'qitilgan (100% aniqlik).
- **3D Surdo-Avatar (`avatar_web.py` & `index.html`):** Tashqi kutubxonalarga bog'liq bo'lmagan (Zero-Dependency) 3D proyeksion dvigatel. So'zlar orasidagi o'tishlarni chiziqli interpolyatsiya bilan silliq birlashtiradi.

---

## 🚀 O'rnatish va Ishga Tushirish

1. Repozitoriyni klonlang va virtual muhit yarating:
```bash
git clone [https://github.com/sayfullo1994sm-byte/uzbek-sign-language-ai.git](https://github.com/sayfullo1994sm-byte/uzbek-sign-language-ai.git)
cd uzbek-sign-language-ai
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
