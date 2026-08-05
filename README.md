# 🌌 OmniVision - AI Multidimensional Mirror

> **Real-Time AI & Computer Vision Engine for Multidimensional Video Transformations**

OmniVision is an ultra-high performance, real-time AI mirror application that transforms live camera feeds across 70+ alternate visual dimensions—ranging from Cyberpunk, Synthwave, and Anime to Thermal Vision, Matrix Code, and Oil Painting—with cinematic wipes and zero-latency performance.

---

## 🚀 Quick Description

**OmniVision** is a python-powered real-time computer vision application that captures video from webcams or video streams, processes every frame through customizable algorithmic and AI-driven dimension filters, and renders high-frame-rate visual mirror experiences with interactive HUD controls.

---

## ✨ Key Features

- **70+ Visual Dimensions**: Cyberpunk, Synthwave, Matrix digital rain, Anime cel-shading, Oil Painting, Hologram, Thermal Heatmap, ASCII art, VHS glitch, and many more.
- **Cinematic Transitions**: Seamless portal wipes, white flashes, RGB glitch bursts, and fade transitions between dimensions.
- **Multi-Backend Camera Support**: Automated camera discovery, video replay, and synthetic pattern generation.
- **GPU Acceleration**: Built-in OpenCV T-API, OpenCL, CUDA, CoreML, and DirectML ONNX runtime acceleration.
- **Interactive Controls**: Instant dimension switching, screenshot capture, HUD toggles, and duration controls via intuitive hotkeys.
- **Flexible Configuration**: YAML-based settings with environment variable support and comprehensive command-line flags.

---

## 📂 Repository Structure

```
Omni-Vision/
├── assets/                  # Pre-trained models, presets, and output media
│   ├── models/              # Neural network models and ONNX weights
│   ├── presets/             # Visual style presets
│   └── screenshots/         # Captured screenshot storage
├── configs/                 # YAML configuration files
│   └── default_config.yaml  # Default application settings
├── docs/                    # Detailed documentation
│   ├── ARCHITECTURE.md      # Technical architecture overview
│   ├── DIMENSIONS.md        # Comprehensive dimension catalog
│   └── HOTKEYS.md           # Interactive hotkey reference
├── logs/                    # Application execution logs
│   └── omnivision.log       # Runtime log file
├── omnivision/              # Core Python source package
│   ├── camera/              # Video capture pipeline and source abstraction
│   ├── config/              # Typed configuration loader and dataclasses
│   ├── core/                # Application controller and scheduler
│   ├── dimensions/          # Filter implementations and registry
│   ├── display/             # Window manager and HUD renderer
│   ├── effects/             # Post-processing filters and color grading
│   ├── models/              # AI model integration layer
│   ├── transitions/         # Dimensional transition blend engines
│   └── utils/               # Frame timing, image math, and logging
├── output/                  # Saved screenshots and recordings
├── scripts/                 # Utility execution scripts
│   ├── list_cameras.py      # Device discovery script
│   └── run_synthetic.py     # Test mode runner (no webcam needed)
├── tests/                   # Pytest test suite
│   ├── test_config.py       # Configuration tests
│   └── test_dimensions.py   # Dimension discovery & execution tests
├── main.py                  # Main CLI entry point
├── pyproject.toml           # Package configuration
├── requirements.txt         # Project dependencies
└── README.md                # Project documentation
```

---

## ⚙️ Installation & Setup

1. **Clone the Repository**:
   ```bash
   git clone https://github.com/ArshPathan/Omni-Vision.git
   cd Omni-Vision
   ```

2. **Set up Virtual Environment**:
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # Linux / macOS:
   source .venv/bin/activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## 🎮 Quickstart & Usage

### 1. Launch Default Mirror Mode
```bash
python main.py
```

### 2. Common CLI Commands
- **Windowed Mode**:
  ```bash
  python main.py --windowed
  ```
- **Pin a Specific Dimension**:
  ```bash
  python main.py --dimension cyberpunk
  ```
- **Test Pattern (No Webcam Required)**:
  ```bash
  python main.py --synthetic
  ```
- **Custom Duration Per Dimension**:
  ```bash
  python main.py --duration 10
  ```
- **List All Available Dimensions**:
  ```bash
  python main.py --list-dimensions
  ```

---

## ⌨️ Hotkeys Reference

| Key | Action |
|---|---|
| `Space` / `N` | Jump to next dimension |
| `B` | Go back to previous dimension |
| `P` | Pause dimension cycling |
| `R` | Enable random dimension shuffle |
| `F` | Toggle fullscreen mode |
| `H` | Toggle HUD OSD display |
| `S` | Save high-res screenshot to `output/` |
| `Esc` / `Q` | Exit application |

---

## 🧪 Running Tests

Run the test suite using `pytest`:

```bash
pytest tests/
```

---

## 📄 License

This project is licensed under the MIT License.
