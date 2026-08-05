#!/usr/bin/env python3
"""Run OmniVision with synthetic test pattern generation (no physical webcam required)."""

import sys
from pathlib import Path

# Add repo root to path
repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root))

from omnivision.config.settings import load_config
from omnivision.core.app import OmniVisionApp

def main():
    print("Launching OmniVision with synthetic test pattern generator...")
    config = load_config(overrides={"camera": {"synthetic": True}})
    app = OmniVisionApp(config)
    app.run()

if __name__ == "__main__":
    main()
