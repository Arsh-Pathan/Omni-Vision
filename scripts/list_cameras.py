#!/usr/bin/env python3
"""List available webcam input devices."""

import sys
from pathlib import Path

# Add repo root to path
repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root))

from omnivision.camera import list_available_cameras

def main():
    print("Scanning available webcam input devices...")
    cameras = list_available_cameras()
    if not cameras:
        print("No physical camera devices detected.")
    else:
        for idx in cameras:
            print(f"  [+] Camera Index {idx}: Available")

if __name__ == "__main__":
    main()
