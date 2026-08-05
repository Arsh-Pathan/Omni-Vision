"""Hacker Source Code - body rendered out of C++ and Python source code text streams."""

from __future__ import annotations

import random
from typing import Any, Mapping

import cv2
import numpy as np

from omnivision.dimensions.base import Dimension, DimensionCategory, DimensionMeta
from omnivision.utils.drawing import FONT, draw_text
from omnivision.utils.image import ensure_bgr
from omnivision.utils.types import Frame


class CodeHackerDimension(Dimension):
    """Hacker Source Code Dimension."""

    meta = DimensionMeta(
        slug="code_hacker",
        name="Hacker Source Code",
        description="Body and posture constructed out of glowing C++ and Python code text streams",
        category=DimensionCategory.DIGITAL,
        work_scale=0.75,
        tags=("code", "hacker", "terminal", "matrix", "source"),
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._code_snippets = [
            "int main() { return 0; }",
            "import cv2, numpy as np",
            "def quantum_matrix():",
            "  tensor = gpu.compute()",
            "if __name__ == '__main__':",
            "for i in range(1024):",
            "  void* ptr = malloc(size);",
            "  std::cout << 'OMNI';",
            "struct Particle { float x; };",
            "0x7FFF9A2C 0x00FF8120",
        ]

    def render(self, frame: Frame, elapsed: float) -> Frame:
        bgr = ensure_bgr(frame)
        height, width = bgr.shape[:2]

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        output = np.zeros_like(bgr)

        step_y = 16
        step_x = 10

        line_idx = int(elapsed * 5.0)
        for y in range(step_y, height, step_y):
            snippet = self._code_snippets[(y // step_y + line_idx) % len(self._code_snippets)]
            char_pos = 0
            for x in range(0, width, step_x):
                val = gray[y, x]
                if val > 30:
                    char = snippet[char_pos % len(snippet)]
                    char_pos += 1

                    # Green / Cyan phosphor code text
                    green = int(val * 0.9)
                    cyan = int(val * 0.7)
                    color = (cyan, green, 40)

                    cv2.putText(output, char, (x, y), FONT, 0.4, color, 1, cv2.LINE_AA)

        # Glow bloom
        bloom = cv2.GaussianBlur(output, (7, 7), 0)
        return cv2.addWeighted(output, 0.85, bloom, 0.4, 0)
