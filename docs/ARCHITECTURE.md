# OmniVision Architecture

OmniVision is an AI-powered multidimensional mirror designed to process real-time webcam video streams and project them into diverse visual dimensions.

## Core Component Diagram

```mermaid
graph TD
    A[Webcam / Video Source] -->|Raw Frame| B[Camera Capture Engine]
    B -->|Bayer/RGB Array| C[Dimension Scheduler]
    C -->|Frame Data| D[Active Dimension Filter]
    D -->|Processed Frame| E[Transition Blending Engine]
    E -->|Final Frame| F[Display / UI Renderer]
    F -->|OpenGL/OpenCV Window| G[Screen Output]
```

## System Modules

1. **`omnivision.camera`**: Multithreaded camera capture pipeline supporting physical webcams, video file replay, and synthetic test patterns.
2. **`omnivision.core`**: The main execution engine, scheduling cycle between dimensions, managing frame rates, and controlling runtime state.
3. **`omnivision.dimensions`**: Modular filter plugins implementing real-time computer vision transformations, neural models, and visual filters.
4. **`omnivision.transitions`**: Cinematic wipes, dissolves, portal glows, and glitch transitions between dimensions.
5. **`omnivision.display`**: Fullscreen and windowed rendering engine with customizable Heads-Up Display (HUD).
6. **`omnivision.config`**: Hierarchical configuration manager supporting YAML files, environment variables, and CLI overrides.
