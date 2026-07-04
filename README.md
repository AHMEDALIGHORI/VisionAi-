# VisionAI Pro

VisionAI Pro is a real-time computer vision application that combines product recognition, gesture control, and sign-language experiments in one modular Python system.

It uses OpenCV for camera processing, MediaPipe for hand tracking, YOLOv8 for object detection, and a custom overlay layer for live feedback.

## Highlights

- Real-time camera pipeline with threaded capture.
- Product recognition using YOLOv8 plus feature matching.
- Custom product registration through the product database layer.
- Hand tracking through MediaPipe landmarks.
- Gesture classification with smoothing and action mapping.
- ASL alphabet detection experiments with word building.
- HUD-style overlay with themes, FPS display, notifications, and help panels.
- Config-driven behavior through `config/config.yaml`.
- Unit tests for core modules.

## Demo Modes

| Mode | Purpose |
| --- | --- |
| Product recognition | Detect products and match registered templates |
| Gesture recognition | Classify hand gestures and map them to actions |
| Sign language | Detect ASL-style alphabet signs and build text |
| All modes | Run product, gesture, and sign-language modules together |

## Tech Stack

| Layer | Tools |
| --- | --- |
| Language | Python |
| Vision | OpenCV, YOLOv8, feature matching |
| Hand tracking | MediaPipe |
| UI | OpenCV windows, custom HUD overlay |
| Configuration | YAML |
| Testing | Pytest |

## Quick Start

```bash
git clone https://github.com/AHMEDALIGHORI/VisionAi-.git
cd VisionAi-
python -m venv venv
```

Activate the environment:

```bash
# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the full application:

```bash
python main.py
```

Run a specific mode:

```bash
python main.py --mode product
python main.py --mode gesture
python main.py --mode sign_language
python main.py --theme cyberpunk
python main.py --camera 1
```

## Keyboard Controls

| Key | Action |
| --- | --- |
| `1` | Product mode |
| `2` | Gesture mode |
| `3` | Sign-language mode |
| `4` | All modes |
| `H` | Toggle help overlay |
| `S` | Save screenshot |
| `C` | Clear sign-language buffer |
| `R` | Register detected product |
| `T` | Cycle theme |
| `Q` / `Esc` | Quit |

## Architecture

```mermaid
flowchart LR
  Camera["Camera Manager"] --> Product["Product Detector"]
  Camera --> Hands["MediaPipe Hand Tracker"]
  Hands --> Gesture["Gesture Classifier"]
  Hands --> Sign["Sign Language Detector"]
  Product --> Overlay["Visualization + HUD"]
  Gesture --> Overlay
  Sign --> Overlay
  Overlay --> Display["Live Display"]
```

## Project Structure

```text
.
+-- main.py
+-- requirements.txt
+-- setup.py
+-- config/
|   +-- config.yaml
+-- src/
|   +-- product_recognition/
|   +-- gesture_recognition/
|   +-- sign_language/
|   +-- ui/
|   +-- utils/
+-- models/
+-- tests/
```

## Configuration

Most runtime settings live in:

```text
config/config.yaml
```

Common settings include camera device, resolution, YOLO model, confidence thresholds, gesture smoothing, sign-language mode, and UI theme.

## Testing

```bash
python -m pytest tests -v
```

## Notes

This is a learning and prototype project. Sign-language detection is experimental and should not be used as an accessibility-critical translation tool without proper dataset validation, user testing, and expert review.

## Suggested GitHub Topics

```text
python opencv mediapipe yolov8 computer-vision gesture-recognition sign-language machine-learning real-time-ai
```

## License

Distributed under the MIT License. See [LICENSE](LICENSE).
