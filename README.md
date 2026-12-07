# 🤟 Uzbek Sign Language (UzSL) AI Translator & 3D Avatar

An open-source, bidirectional artificial intelligence system for **Uzbek Sign Language (UzSL)** — built to bridge communication gaps for the Deaf and hard-of-hearing community in Uzbekistan and across Central Asia.

Uzbek Sign Language is a critically low-resource language with almost no open datasets, pretrained models, or accessible developer tooling. This project provides an end-to-end open-source foundation covering both **Sign-to-Text recognition** and **Text-to-Sign 3D avatar synthesis**.

## ✨ Key Capabilities

1. **Sign-to-Text (Real-Time Recognition):** Recognizes Uzbek sign language gestures from webcam or video input using normalized body, hand, and facial landmarks.
2. **Text-to-Sign (Zero-Dependency 3D Avatar):** Translates Uzbek words and phrases into smooth 3D human avatar animations directly in the browser—no heavy external 3D game engines required.

## 🏗️ System Architecture

- **Landmark Dataset (`dataset_npy/` & `extract_dataset.py`):** Extracted from **1,556 sign language videos** using MediaPipe Holistic. Each frame is normalized relative to shoulder center and shoulder width into **300 spatial coordinates**:
  - Pose landmarks: `132`
  - Left hand landmarks: `63`
  - Right hand landmarks: `63`
  - Eye & eyebrow expressions: `42` *(mouth/lip landmarks are intentionally excluded to prevent speech articulation noise)*
- **Neural Network (`train_model.py`, `models/sign_model.pth`, `labels_map.json`):** A hybrid **`1D-CNN + 2-layer Bi-GRU + Temporal Attention`** architecture. Frame-to-frame velocity (`Δ`) vectors are concatenated with spatial coordinates, forming a **600-dimensional** temporal feature space trained across **1,456 unique Uzbek sign classes**.
- **3D Surdo-Avatar (`avatar_web.py` & `index.html`):** A lightweight, zero-dependency 3D projection engine that smoothly chains multi-word sign sequences together via linear interpolation.

## 📁 Repository Structure

```text
uzbek-sign-language-ai/
├── dataset_npy/          # Extracted MediaPipe landmark sequences (.npy)
├── models/               # Trained PyTorch weights (sign_model.pth)
├── extract_dataset.py    # Video-to-landmark extraction pipeline
├── preview_skeleton.py   # Skeleton visualization & QA utility
├── train_model.py        # 1D-CNN + Bi-GRU + Attention training script
├── test_model.py         # Model evaluation & inference script
├── avatar_web.py         # Local web server for the 3D avatar
├── index.html            # Zero-dependency 3D avatar frontend
├── labels_map.json       # Mapping of 1,456 Uzbek sign classes
└── requirements.txt      # Python dependencies
```

## 🚀 Quick Start

1. Clone the repository and create a virtual environment:

```bash
git clone [https://github.com/sayfullo1994sm-byte/uzbek-sign-language-ai.git](https://github.com/sayfullo1994sm-byte/uzbek-sign-language-ai.git)
cd uzbek-sign-language-ai
python -m venv venv
```

2. Activate the virtual environment and install dependencies:

```bash
# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

3. Run inference or launch the 3D avatar interface:

```bash
python test_model.py
python avatar_web.py
```

## 🗺️ Roadmap

- [ ] Continuous sentence-level sign recognition (beyond isolated words)
- [ ] Real-time inference optimization and ONNX / WebAssembly export for low-end devices
- [ ] REST / WebSocket API and pip-installable Python package for third-party apps
- [ ] Comprehensive test suite, CI pipeline, and contributor documentation
- [ ] Community-driven dialect and vocabulary expansion

## 🤝 Contributing

Contributions are warmly welcome—whether you are an ML engineer, frontend developer, linguist, or member of the UzSL community. Feel free to open an issue or submit a pull request.

## 📄 License

This project is released under the [MIT License](LICENSE).

---

*O'zbekcha qisqacha:* **O'zbek Imo-ishora Tili (UzSL) AI Tarjimoni va 3D Surdo-Avatar** — 1 456 ta so‘zni taniydigan (`1D-CNN + Bi-GRU + Temporal Attention`) va matndan 3D avatar animatsiyasini yaratadigan ochiq kodli sun'iy intellekt tizimi.
