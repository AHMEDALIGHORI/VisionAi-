<div align="center">

<!-- Animated SVG Header -->
<img src="https://capsule-render.vercel.app/api?type=waving&color=0:00ff88,100:00d4ff&height=300&section=header&text=VisionAI%20Pro&fontSize=80&fontColor=ffffff&animation=fadeIn&fontAlignY=35&desc=Product%20Recognition%20%7C%20Gesture%20Control%20%7C%20Sign%20Language&descAlignY=55&descSize=18" width="100%"/>

<!-- Animated Typing SVG -->
<a href="https://git.io/typing-svg"><img src="https://readme-typing-svg.herokuapp.com?font=JetBrains+Mono&weight=700&size=28&pause=1000&color=00FF88&center=true&vCenter=true&multiline=true&repeat=true&width=800&height=100&lines=%F0%9F%94%8D+Product+Recognition+Engine;%E2%9C%8B+Gesture+%26+Sign+Language+Detection;%F0%9F%9A%80+Powered+by+OpenCV+%2B+MediaPipe+%2B+YOLOv8" alt="Typing SVG" /></a>

<br/>

<!-- Badges -->
![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10%2B-00897B?style=for-the-badge&logo=google&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-FF6F00?style=for-the-badge&logo=yolo&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13%2B-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)

<br/>

![License](https://img.shields.io/badge/License-MIT-00ff88?style=flat-square)
![Stars](https://img.shields.io/github/stars/yourusername/visionai-pro?style=flat-square&color=00d4ff)
![Issues](https://img.shields.io/github/issues/yourusername/visionai-pro?style=flat-square&color=ff6b6b)
![PRs Welcome](https://img.shields.io/badge/PRs-welcome-00ff88?style=flat-square)
![Maintenance](https://img.shields.io/badge/Maintained-Yes-00ff88?style=flat-square)

<br/>

<!-- Animated Wave Divider -->
<img src="https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/rainbow.png" width="100%">

</div>

## 🎯 About

**VisionAI Pro** is a production-grade computer vision system that combines **product recognition**, **finger gesture detection**, and **sign language interpretation** into one unified, real-time application. Built with OpenCV, MediaPipe, and YOLOv8 — it's fast, modular, and visually stunning.

<div align="center">

```
╔══════════════════════════════════════════════════════════════╗
║                    🔍 PRODUCT DETECTION                      ║
║     Identify any product using YOLOv8 + Feature Matching     ║
╠══════════════════════════════════════════════════════════════╣
║                    ✋ GESTURE RECOGNITION                     ║
║     15+ finger gestures with action mapping & smoothing      ║
╠══════════════════════════════════════════════════════════════╣
║                    🤟 SIGN LANGUAGE (ASL)                     ║
║     Full A-Z alphabet detection with word building           ║
╚══════════════════════════════════════════════════════════════╝
```

</div>

<img src="https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/rainbow.png" width="100%">

## ✨ Features

<div align="center">

| Module | Features | Status |
|:------:|:---------|:------:|
| 🔍 **Product Detection** | YOLOv8 real-time detection, Feature matching (ORB/SIFT/AKAZE), Custom product database, Multi-scale detection, NMS filtering | ✅ Active |
| ✋ **Gesture Recognition** | 15+ gestures supported, Finger state analysis, Joint angle computation, Temporal smoothing, Action mapping system | ✅ Active |
| 🤟 **Sign Language** | Full ASL A-Z alphabet, Word & sentence building, Auto-commit with cooldown, Configurable timeout, Multi-hand support | ✅ Active |
| 🎨 **UI System** | Cyberpunk/Neon/Dark themes, Animated HUD overlay, Real-time FPS display, Notification toasts, Help screen | ✅ Active |
| 📸 **Camera** | Threaded capture, Auto-reconnect, Performance metrics, Multi-device support | ✅ Active |

</div>

<img src="https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/rainbow.png" width="100%">

## 🏗️ Architecture

<div align="center">

```mermaid
graph TB
    subgraph Input["📸 Input Layer"]
        CAM[Camera Manager<br/>Threaded Capture]
    end

    subgraph Processing["🧠 Processing Layer"]
        PD[Product Detector<br/>YOLOv8 + Features]
        HT[Hand Tracker<br/>MediaPipe Hands]
        GC[Gesture Classifier<br/>15+ Gestures]
        SL[Sign Language<br/>ASL A-Z]
    end

    subgraph Output["🎨 Output Layer"]
        VIZ[Visualization Engine<br/>Themes & Effects]
        OVR[Overlay Manager<br/>HUD & Panels]
        UI[Display Window<br/>Real-time Render]
    end

    CAM --> PD
    CAM --> HT
    HT --> GC
    HT --> SL
    PD --> VIZ
    GC --> OVR
    SL --> OVR
    VIZ --> UI
    OVR --> UI

    style Input fill:#1a1a2e,stroke:#00ff88,color:#fff
    style Processing fill:#16213e,stroke:#00d4ff,color:#fff
    style Output fill:#0f3460,stroke:#e94560,color:#fff
```

</div>

<img src="https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/rainbow.png" width="100%">

## 📂 Project Structure

```
📦 VisionAI Pro
├── 🎯 main.py                          # Application entry point
├── 📋 requirements.txt                 # Python dependencies
├── ⚙️ config/
│   └── config.yaml                     # Full configuration
├── 🧠 src/
│   ├── __init__.py
│   ├── 🔍 product_recognition/
│   │   ├── __init__.py
│   │   ├── detector.py                 # YOLOv8 + Feature detection
│   │   └── product_db.py              # Product database manager
│   ├── ✋ gesture_recognition/
│   │   ├── __init__.py
│   │   ├── hand_tracker.py            # MediaPipe hand tracking
│   │   └── gesture_classifier.py      # 15+ gesture classification
│   ├── 🤟 sign_language/
│   │   ├── __init__.py
│   │   └── sign_detector.py           # ASL alphabet detection
│   ├── 🛠️ utils/
│   │   ├── __init__.py
│   │   ├── camera.py                  # Threaded camera manager
│   │   ├── visualization.py           # Rendering engine
│   │   └── app_logger.py             # Structured logging
│   └── 🎨 ui/
│       ├── __init__.py
│       └── overlay.py                 # HUD & overlay system
├── 📊 models/                          # ML models directory
├── 📁 data/                            # Product database & templates
├── 📸 screenshots/                     # Captured screenshots
└── 🧪 tests/
    └── test_core.py                   # Unit tests
```

<img src="https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/rainbow.png" width="100%">

## 🚀 Quick Start

### Prerequisites

<div align="center">

![Python](https://img.shields.io/badge/Python-≥3.9-blue?style=flat-square&logo=python)
![Webcam](https://img.shields.io/badge/Webcam-Required-green?style=flat-square&logo=camera)
![OS](https://img.shields.io/badge/OS-Windows%20|%20Linux%20|%20macOS-purple?style=flat-square)

</div>

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/visionai-pro.git
cd visionai-pro

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate       # Linux/macOS
# venv\Scripts\activate        # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

### Run the Application

```bash
# 🎯 Launch with all modes
python main.py

# 🔍 Product detection only
python main.py --mode product

# ✋ Gesture recognition only
python main.py --mode gesture

# 🤟 Sign language only
python main.py --mode sign_language

# 🎨 With custom theme
python main.py --theme cyberpunk

# 📷 Use specific camera
python main.py --camera 1
```

<img src="https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/rainbow.png" width="100%">

## ⌨️ Keyboard Controls

<div align="center">

| Key | Action | Description |
|:---:|:------:|:------------|
| `1` | 🔍 Product Mode | Switch to product detection |
| `2` | ✋ Gesture Mode | Switch to gesture recognition |
| `3` | 🤟 Sign Mode | Switch to sign language |
| `4` | 🌐 All Modes | Enable all modules |
| `H` | ❓ Help | Toggle help overlay |
| `S` | 📸 Screenshot | Save current frame |
| `C` | 🗑️ Clear | Clear sign language buffer |
| `R` | 📝 Register | Register detected product |
| `T` | 🎨 Theme | Cycle through themes |
| `Q` / `ESC` | 🚪 Quit | Exit application |

</div>

<img src="https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/rainbow.png" width="100%">

## ✋ Supported Gestures

<div align="center">

```
╔═══════════════╦═══════════════╦═══════════════╗
║   👍 Thumbs Up ║  👎 Thumbs Down ║   ✌️ Peace     ║
║   → Confirm    ║   → Reject      ║   → Screenshot ║
╠═══════════════╬═══════════════╬═══════════════╣
║   ✊ Fist      ║   🖐️ Open Palm  ║   👆 Pointing  ║
║   → Pause      ║   → Stop        ║   → Select     ║
╠═══════════════╬═══════════════╬═══════════════╣
║   👌 OK Sign   ║   🤘 Rock       ║   🤙 Call Me   ║
║   → Approve    ║   → Rock On     ║   → Call       ║
╠═══════════════╬═══════════════╬═══════════════╣
║   🤏 Pinch     ║   🔫 Gun        ║   🤟 Love      ║
║   → Zoom       ║   → Bang        ║   → Love       ║
╚═══════════════╩═══════════════╩═══════════════╝
```

</div>

<img src="https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/rainbow.png" width="100%">

## 🤟 ASL Sign Language Alphabet

<div align="center">

```
┌───┬───┬───┬───┬───┬───┬───┬───┬───┐
│ A │ B │ C │ D │ E │ F │ G │ H │ I │
├───┼───┼───┼───┼───┼───┼───┼───┼───┤
│ J │ K │ L │ M │ N │ O │ P │ Q │ R │
├───┼───┼───┼───┼───┼───┼───┼───┼───┤
│ S │ T │ U │ V │ W │ X │ Y │ Z │   │
└───┴───┴───┴───┴───┴───┴───┴───┴───┘

✅ Static letters: High accuracy (85%+)
⚠️ Motion letters (J, Z): Requires movement tracking
📝 Auto word-building with smart timeout
```

</div>

<img src="https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/rainbow.png" width="100%">

## 🎨 Themes

<div align="center">

| Theme | Preview | Colors |
|:-----:|:-------:|:------:|
| 🌑 **Dark** | Default professional theme | `#00FF88` `#FF6400` `#00C8FF` |
| 💚 **Neon** | Vibrant neon glow effects | `#00FF00` `#FF00FF` `#FFFF00` |
| 🟣 **Cyberpunk** | Futuristic cyberpunk aesthetic | `#FF0080` `#00FFFF` `#FFC800` |

</div>

<img src="https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/rainbow.png" width="100%">

## ⚙️ Configuration

All settings are in `config/config.yaml`:

```yaml
# Camera Settings
camera:
  device_id: 0
  width: 1280
  height: 720
  fps: 30

# Product Detection
product_recognition:
  model: "yolov8n.pt"            # yolov8n/s/m/l/x
  confidence_threshold: 0.45
  feature_extractor: "orb"       # orb, sift, akaze

# Gesture Recognition
gesture_recognition:
  max_num_hands: 2
  min_detection_confidence: 0.7
  action_mapping:
    thumbs_up: "confirm"
    peace: "screenshot"

# Sign Language
sign_language:
  mode: "asl"
  min_confidence: 0.6
  word_timeout_ms: 2000

# UI Theme
visualization:
  theme: "cyberpunk"             # dark, neon, cyberpunk
  show_fps: true
  show_landmarks: true
```

<img src="https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/rainbow.png" width="100%">

## 🧠 How It Works

<div align="center">

### Product Recognition Pipeline

```
📷 Frame → 🔍 YOLOv8 Detection → 📊 NMS Filtering → 🏷️ Classification
                                        ↓
                              🔑 Feature Extraction (ORB/SIFT)
                                        ↓
                              🔗 Template Matching → 📋 Product DB
```

### Gesture Recognition Pipeline

```
📷 Frame → 🖐️ MediaPipe Hands → 📍 21 Landmarks → 🤚 Finger States
                                       ↓
                              📐 Joint Angles + Distances
                                       ↓
                              🧮 Pattern Matching → ⏱️ Temporal Smoothing
                                       ↓
                              ✅ Gesture Classification → ⚡ Action Trigger
```

### Sign Language Pipeline

```
📷 Frame → 🖐️ Hand Landmarks → 📐 Geometry Analysis → 🔤 Letter Match
                                       ↓
                              ⏱️ Stability Check → ✍️ Word Buffer
                                       ↓
                              📝 Sentence Building → 🖥️ Display
```

</div>

<img src="https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/rainbow.png" width="100%">

## 📊 Performance

<div align="center">

| Component | Speed | Device |
|:---------:|:-----:|:------:|
| Camera Capture | 30-60 FPS | Threaded |
| YOLOv8 Nano | ~45 FPS | CPU |
| YOLOv8 Nano | ~120 FPS | GPU |
| MediaPipe Hands | ~30 FPS | CPU |
| Gesture Classification | < 1ms | CPU |
| Sign Language | < 1ms | CPU |
| Full Pipeline (All) | 20-30 FPS | CPU |

</div>

<img src="https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/rainbow.png" width="100%">

## 🛠️ Advanced Usage

### Register Custom Products

```python
from src.product_recognition.product_db import ProductDatabase
from src.product_recognition.detector import ProductDetector
import cv2

# Initialize
db = ProductDatabase("data/products.json")
detector = ProductDetector()

# Load product image
template = cv2.imread("my_product.jpg")

# Register
db.add_product(
    name="My Product",
    category="Electronics",
    description="Custom product",
    templates=[template],
)

# Register for feature matching
detector.register_product("My Product", template)
```

### Custom Gesture Actions

```python
from src.gesture_recognition.gesture_classifier import GestureClassifier

classifier = GestureClassifier(
    action_mapping={
        "thumbs_up": "play_video",
        "fist": "mute_audio",
        "peace": "take_photo",
        "open_palm": "emergency_stop",
    }
)
```

### Programmatic API

```python
from src.gesture_recognition.hand_tracker import HandTracker
from src.sign_language.sign_detector import SignLanguageDetector
import cv2

cap = cv2.VideoCapture(0)
tracker = HandTracker(max_num_hands=1)
sign_det = SignLanguageDetector(mode="asl")

while True:
    ret, frame = cap.read()
    hands = tracker.process(frame)

    for hand in hands:
        result = sign_det.detect(hand, tracker)
        if result:
            print(f"Letter: {result.letter} ({result.confidence:.0%})")

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

print(f"Sentence: {sign_det.get_sentence()}")
```

<img src="https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/rainbow.png" width="100%">

## 🧪 Testing

```bash
# Run all tests
python -m pytest tests/ -v

# Run specific test
python -m pytest tests/test_core.py -v

# With coverage
python -m pytest tests/ --cov=src --cov-report=html
```

<img src="https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/rainbow.png" width="100%">

## 🗺️ Roadmap

<div align="center">

```mermaid
timeline
    title VisionAI Pro Development Roadmap
    section v1.0 - Foundation
        Core Engine : Camera Manager : Product Detection : Basic UI
    section v2.0 - Current
        Gesture Recognition : Sign Language ASL : Advanced UI Themes : Feature Matching
    section v3.0 - Planned
        BSL & ISL Support : Voice Feedback : Mobile App : Cloud API
    section v4.0 - Future
        AR Overlay : Multi-Camera : Edge Deployment : Real-time Translation
```

</div>

- [x] Product detection with YOLOv8
- [x] Feature-based product matching (ORB/SIFT/AKAZE)
- [x] Product database with template registration
- [x] 15+ finger gesture recognition
- [x] Action mapping for gestures
- [x] ASL alphabet detection (A-Z)
- [x] Word and sentence building
- [x] Multi-theme UI (Dark/Neon/Cyberpunk)
- [x] Animated HUD with notifications
- [x] Threaded camera with auto-reconnect
- [ ] BSL (British Sign Language) support
- [ ] ISL (Indian Sign Language) support
- [ ] Voice synthesis for sign language
- [ ] Mobile companion app
- [ ] REST API for cloud deployment
- [ ] AR glasses integration
- [ ] Multi-camera fusion

<img src="https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/rainbow.png" width="100%">

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

```bash
# 1. Fork the repository
# 2. Create your feature branch
git checkout -b feature/amazing-feature

# 3. Commit your changes
git commit -m "Add amazing feature"

# 4. Push to the branch
git push origin feature/amazing-feature

# 5. Open a Pull Request
```

<img src="https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/rainbow.png" width="100%">

## 📄 License

<div align="center">

Distributed under the **MIT License**. See `LICENSE` for more information.

</div>

<img src="https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/rainbow.png" width="100%">

## 👨‍💻 Author

<div align="center">

Made with ❤️ and ☕

<br/>

![GitHub Activity Graph](https://github-readme-activity-graph.vercel.app/graph?username=yourusername&theme=react-dark&hide_border=true&custom_title=Development%20Activity)

<br/>

<!-- Animated Footer -->
<img src="https://capsule-render.vercel.app/api?type=waving&color=0:00ff88,100:00d4ff&height=150&section=footer&animation=fadeIn" width="100%"/>

</div>
