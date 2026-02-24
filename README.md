# 🎭 Real-Time Face Recognition with Anti-Spoofing

[![CI](https://github.com/yourusername/face-recognition-antispoofing/actions/workflows/ci.yml/badge.svg)](https://github.com/yourusername/face-recognition-antispoofing/actions)
[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://python.org)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green)](https://opencv.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A production-ready system that performs **real-time face detection, recognition, and liveness verification** to prevent photo and video spoofing attacks — all running locally with no cloud dependency.

---

## ✨ Features

| Feature | Description |
|---|---|
| 🔍 Face Detection | HOG or CNN-based detection via `face_recognition` |
| 🧠 Face Recognition | 128-D encoding with configurable similarity threshold |
| 🛡️ Anti-Spoofing | Multi-method liveness pipeline (see below) |
| 💾 Persistent DB | SQLite storage for face encodings + recognition logs |
| 🎥 Real-time | 30 FPS capable with frame-skip optimization |
| 📊 Benchmarking | Evaluate accuracy on your own labeled dataset |
| 🖥️ CLI Tools | Register, delete, export/import faces from terminal |

### Anti-Spoofing Methods

The liveness pipeline combines 5 independent signals:

```
┌─────────────────────────────────────────────────┐
│           Liveness Score (0–1)                  │
│                                                 │
│  Texture (LBP)    30%  ████████                 │
│  Frequency (FFT)  25%  ██████                   │
│  Motion (Optical) 20%  █████                    │
│  Color (YCrCb)    15%  ████                     │
│  Blink (EAR)      10%  ███                      │
└─────────────────────────────────────────────────┘
```

1. **LBP Texture Analysis** — Real skin has rich micro-texture; printed photos are flat
2. **FFT Frequency Analysis** — Detects moiré patterns from screens/printers
3. **Optical Flow** — Real faces have subtle natural movement; photos are static
4. **YCrCb Color Analysis** — Validates natural skin tone distribution
5. **Blink Detection** (optional, requires dlib) — Real people blink naturally

---

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- Webcam

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/face-recognition-antispoofing.git
cd face-recognition-antispoofing

# Install dependencies
pip install -r requirements.txt
```

> **Windows users:** `face-recognition` requires CMake and Visual C++ build tools.
> Install via: `pip install cmake` then `pip install dlib face-recognition`

> **macOS:** `brew install cmake` before `pip install dlib`

### Optional: Better Blink Detection

```bash
# Install dlib
pip install dlib

# Download landmark predictor (65MB)
wget http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2
bunzip2 shape_predictor_68_face_landmarks.dat.bz2
mv shape_predictor_68_face_landmarks.dat models/
```

---

## 💻 Usage

### 1. Register a Face (via live camera)

```bash
python main.py --register "Alice"
```
- Align your face in the green box
- Press **SPACE** to capture
- Press **Q** to cancel

### 2. Register a Face (from image file)

```bash
python manage_faces.py add --name "Bob" --image /path/to/photo.jpg
```

### 3. Run Real-Time Recognition

```bash
# Default webcam
python main.py

# Different camera
python main.py --camera 1

# Stricter anti-spoofing
python main.py --spoof-threshold 0.65

# Save output video
python main.py --save-video output.mp4

# Headless mode (no display)
python main.py --no-display --save-video output.mp4
```

**Hotkeys during recognition:**
| Key | Action |
|-----|--------|
| `Q` | Quit |
| `R` | Register new face |

### 4. Manage Faces

```bash
# List all registered faces
python manage_faces.py list

# Delete a face
python manage_faces.py delete --name "Bob"

# Export all faces
python manage_faces.py export --output backup.json

# Import from backup
python manage_faces.py import --input backup.json

# View recognition stats
python manage_faces.py stats --hours 48
```

---

## 📁 Project Structure

```
face-recognition-antispoofing/
├── main.py                  # Entry point — real-time recognition loop
├── manage_faces.py          # CLI for face database management
├── requirements.txt
├── setup.py
│
├── utils/
│   ├── face_recognizer.py   # Face detection + recognition
│   ├── anti_spoof.py        # Multi-method liveness detection
│   ├── database.py          # SQLite face storage + logging
│   └── logger.py            # Logging configuration
│
├── models/
│   └── shape_predictor_68_face_landmarks.dat  # (download separately)
│
├── data/
│   ├── faces.db             # SQLite database (auto-created)
│   └── known_faces/         # Optional: static face images
│
├── tests/
│   ├── test_system.py       # Unit tests
│   └── benchmark_antispoofing.py  # Accuracy benchmarking
│
└── logs/
    └── app.log
```

---

## ⚙️ Configuration

| Parameter | CLI Flag | Default | Description |
|-----------|----------|---------|-------------|
| Camera index | `--camera` | `0` | Webcam device ID |
| Recognition threshold | `--threshold` | `0.6` | Lower = stricter matching |
| Liveness threshold | `--spoof-threshold` | `0.5` | Higher = stricter liveness |
| Detection model | — | `hog` | Change in `face_recognizer.py`: `hog` (fast) or `cnn` (GPU) |

---

## 🧪 Benchmarking

Evaluate on your own dataset:

```bash
# Directory structure expected:
# data/real/  → images of real faces
# data/spoof/ → images of printed/screen spoofs

python tests/benchmark_antispoofing.py \
  --real-dir data/real \
  --spoof-dir data/spoof \
  --threshold 0.5
```

Example output:
```
==================================================
  ANTI-SPOOFING BENCHMARK RESULTS
==================================================
  Threshold:     0.50
  Total tested:  200
  TP: 87  |  FN: 13
  TN: 82  |  FP: 18
==================================================
  Accuracy:  84.5%
  F1 Score:  83.2%
  FAR (False Acceptance Rate): 18.0%
  FRR (False Rejection Rate):  13.0%
==================================================
```

---

## 🔧 Extending the System

### Add a Deep Learning Spoof Detector

Replace or augment `anti_spoof.py` with a trained model:

```python
# In utils/anti_spoof.py — add to check() method
def _dl_score(self, face_roi):
    # Load ONNX/TensorFlow model
    # e.g., MiniFASNet: https://github.com/minivision-ai/Silent-Face-Anti-Spoofing
    pass
```

### Add Face Tracking

Integrate SORT or DeepSORT for multi-face tracking across frames.

### REST API

Wrap `main.py` in FastAPI for network-based recognition.

---

## 🚨 Limitations

- **LBP/FFT methods** work well for printed photos; high-quality 3D masks may require deep learning models
- **Blink detection** requires dlib's 68-point predictor (optional download)
- **Low lighting** reduces recognition and liveness accuracy
- Not intended as a security-critical standalone system — pair with additional authentication for high-security use cases

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgments

- [face_recognition](https://github.com/ageitgey/face_recognition) by Adam Geitgey
- [OpenCV](https://opencv.org/) — computer vision library
- [dlib](http://dlib.net/) — facial landmark detection
