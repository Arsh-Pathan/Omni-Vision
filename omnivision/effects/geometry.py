"""Structural effects: triangulation, wireframes and contour rendering.

These rebuild the frame from geometric primitives rather than filtering pixels,
which is what the low-poly and wireframe dimensions need.
"""

from __future__ import annotations

import cv2
import numpy as np

from omnivision.utils.image import ensure_bgr, to_gray
from omnivision.utils.types import BGRColor, Frame


def feature_points(
    frame: Frame,
    *,
    max_points: int = 320,
    quality: float = 0.01,
    min_distance: int = 18,
    include_corners: bool = True,
) -> np.ndarray:
    """Pick salient points for triangulation.

    Corner features cluster on visual detail, so triangles end up small where
    the image is busy and large in flat areas — exactly the low-poly aesthetic.

    Args:
        frame: Source image.
        max_points: Upper bound on returned points.
        quality: Minimum corner quality relative to the best corner.
        min_distance: Minimum pixel spacing between points.
        include_corners: Append the four frame corners so the triangulation
            covers the entire image with no gaps.

    Returns:
        Float32 array of shape ``(N, 2)`` holding ``(x, y)`` coordinates.
    """
    gray = to_gray(frame)
    height, width = gray.shape[:2]

    detected = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=max(4, max_points),
        qualityLevel=max(1e-4, quality),
        minDistance=max(1, min_distance),
    )
    points = (
        detected.reshape(-1, 2).astype(np.float32)
        if detected is not None
        else np.empty((0, 2), dtype=np.float32)
    )

    if include_corners:
        border = np.array(
            [
                [0, 0],
                [width - 1, 0],
                [0, height - 1],
                [width - 1, height - 1],
                [width / 2, 0],
                [width / 2, height - 1],
                [0, height / 2],
                [width - 1, height / 2],
            ],
            dtype=np.float32,
        )
        points = np.vstack([points, border]) if points.size else border
    return points


def delaunay_triangles(
    points: np.ndarray, size: tuple[int, int]
) -> list[np.ndarray]:
    """Triangulate *points* with Delaunay.

    Args:
        points: ``(N, 2)`` coordinates.
        size: ``(width, height)`` bounding the subdivision.

    Returns:
        A list of ``(3, 2)`` int32 vertex arrays. Triangles touching points
        outside the frame are dropped, since OpenCV's ``Subdiv2D`` adds virtual
        outer vertices that would otherwise produce huge stray polygons.
    """
    width, height = size
    if points.shape[0] < 3:
        return []

    subdiv = cv2.Subdiv2D((0, 0, width, height))
    for point in points:
        x = float(np.clip(point[0], 0, width - 1))
        y = float(np.clip(point[1], 0, height - 1))
        try:
            subdiv.insert((x, y))
        except cv2.error:
            # Duplicate points make Subdiv2D throw; skipping them is harmless.
            continue

    triangles: list[np.ndarray] = []
    for entry in subdiv.getTriangleList():
        vertices = entry.reshape(3, 2)
        if np.any(vertices < -1) or np.any(vertices[:, 0] > width + 1) or np.any(
            vertices[:, 1] > height + 1
        ):
            continue
        triangles.append(np.round(vertices).astype(np.int32))
    return triangles


def low_poly(
    frame: Frame,
    *,
    max_points: int = 260,
    min_distance: int = 20,
    outline: BGRColor | None = None,
) -> Frame:
    """Rebuild *frame* as flat-shaded triangles.

    Each triangle is filled with the mean colour of its region, sampled from the
    centroid area for speed.

    Args:
        frame: Source image.
        max_points: Feature budget; fewer means larger, blockier polygons.
        min_distance: Minimum spacing between feature points.
        outline: Optional triangle edge colour.
    """
    bgr = ensure_bgr(frame)
    height, width = bgr.shape[:2]

    points = feature_points(
        bgr, max_points=max_points, min_distance=min_distance
    )
    triangles = delaunay_triangles(points, (width, height))
    if not triangles:
        return bgr

    canvas = np.zeros_like(bgr)
    # Blur first so centroid sampling reflects the region, not a single pixel.
    sampled = cv2.GaussianBlur(bgr, (9, 9), 0)

    for vertices in triangles:
        centroid = vertices.mean(axis=0).astype(int)
        cx = int(np.clip(centroid[0], 0, width - 1))
        cy = int(np.clip(centroid[1], 0, height - 1))
        color = tuple(int(channel) for channel in sampled[cy, cx])
        cv2.fillConvexPoly(canvas, vertices, color, cv2.LINE_AA)
        if outline is not None:
            cv2.polylines(canvas, [vertices], True, outline, 1, cv2.LINE_AA)
    return canvas


def wireframe(
    frame: Frame,
    *,
    max_points: int = 300,
    min_distance: int = 16,
    line_color: BGRColor = (0, 255, 140),
    background: BGRColor = (8, 10, 14),
    vertex_color: BGRColor | None = (255, 255, 255),
    thickness: int = 1,
) -> Frame:
    """Draw only the triangulation edges over a flat background."""
    bgr = ensure_bgr(frame)
    height, width = bgr.shape[:2]

    points = feature_points(bgr, max_points=max_points, min_distance=min_distance)
    triangles = delaunay_triangles(points, (width, height))

    canvas = np.full_like(bgr, background)
    for vertices in triangles:
        cv2.polylines(canvas, [vertices], True, line_color, thickness, cv2.LINE_AA)

    if vertex_color is not None:
        for point in points:
            cv2.circle(
                canvas,
                (int(point[0]), int(point[1])),
                1,
                vertex_color,
                -1,
                cv2.LINE_AA,
            )
    return canvas


def contour_lines(
    frame: Frame,
    *,
    levels: int = 8,
    line_color: BGRColor = (255, 255, 255),
    background: BGRColor = (0, 0, 0),
    thickness: int = 1,
) -> Frame:
    """Draw luminance iso-contours, like a topographic map.

    Args:
        levels: Number of brightness bands to trace.
        line_color: Contour colour.
        background: Fill colour behind the lines.
        thickness: Line width.
    """
    gray = cv2.GaussianBlur(to_gray(frame), (7, 7), 0)
    canvas = np.full((*gray.shape, 3), background, dtype=np.uint8)

    for level in range(1, max(2, levels)):
        value = int(255 * level / max(2, levels))
        _, binary = cv2.threshold(gray, value, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(
            binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(canvas, contours, -1, line_color, thickness, cv2.LINE_AA)
    return canvas


def voronoi_cells(frame: Frame, *, cell_count: int = 260, seed: int | None = None) -> Frame:
    """Partition the frame into flat-coloured Voronoi cells.

    Implemented with a nearest-seed distance transform rather than an explicit
    Voronoi diagram, which keeps it fast and gives clean cell boundaries.
    """
    bgr = ensure_bgr(frame)
    height, width = bgr.shape[:2]
    rng = np.random.default_rng(seed)

    count = max(4, cell_count)
    seeds_x = rng.integers(0, width, count)
    seeds_y = rng.integers(0, height, count)

    # Mark seeds, then let distanceTransform label each pixel's nearest seed.
    markers = np.ones((height, width), dtype=np.uint8) * 255
    markers[seeds_y, seeds_x] = 0
    _, labels = cv2.distanceTransformWithLabels(
        markers, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL
    )

    # Average the source colour within each label to colour the cell.
    flat_labels = labels.ravel()
    flat_pixels = bgr.reshape(-1, 3).astype(np.float32)
    label_count = int(flat_labels.max()) + 1
    sums = np.zeros((label_count, 3), dtype=np.float32)
    counts = np.zeros(label_count, dtype=np.float32)
    np.add.at(sums, flat_labels, flat_pixels)
    np.add.at(counts, flat_labels, 1.0)
    counts[counts == 0] = 1.0
    palette = (sums / counts[:, None]).astype(np.uint8)

    return palette[flat_labels].reshape(bgr.shape)


def ascii_art(
    frame: Frame,
    *,
    cell: int = 10,
    charset: str = " .:-=+*#%@",
    text_color: BGRColor = (180, 255, 180),
    background: BGRColor = (0, 0, 0),
) -> Frame:
    """Render *frame* as a grid of ASCII characters chosen by cell brightness.

    Kept in the effects library rather than a dimension because it is a reusable
    primitive; the character bitmaps are pre-rendered once and blitted, so cost
    stays independent of the charset size.
    """
    gray = to_gray(frame)
    height, width = gray.shape[:2]
    cell = max(4, cell)

    cols, rows = max(1, width // cell), max(1, height // cell)
    small = cv2.resize(gray, (cols, rows), interpolation=cv2.INTER_AREA)

    glyphs = _glyph_atlas(charset, cell, text_color, background)
    indices = (small.astype(np.float32) / 256.0 * len(charset)).astype(int)
    indices = np.clip(indices, 0, len(charset) - 1)

    canvas = np.full((rows * cell, cols * cell, 3), background, dtype=np.uint8)
    for row in range(rows):
        for col in range(cols):
            top, left = row * cell, col * cell
            canvas[top : top + cell, left : left + cell] = glyphs[indices[row, col]]

    return cv2.resize(canvas, (width, height), interpolation=cv2.INTER_NEAREST)


_ATLAS_CACHE: dict[tuple[str, int, BGRColor, BGRColor], list[np.ndarray]] = {}


def _glyph_atlas(
    charset: str, cell: int, text_color: BGRColor, background: BGRColor
) -> list[np.ndarray]:
    """Pre-render each character to a *cell*-sized tile, cached across frames."""
    key = (charset, cell, text_color, background)
    cached = _ATLAS_CACHE.get(key)
    if cached is not None:
        return cached

    scale = cell / 22.0
    tiles: list[np.ndarray] = []
    for char in charset:
        tile = np.full((cell, cell, 3), background, dtype=np.uint8)
        if char.strip():
            cv2.putText(
                tile,
                char,
                (1, cell - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                text_color,
                1,
                cv2.LINE_AA,
            )
        tiles.append(tile)

    if len(_ATLAS_CACHE) > 4:
        _ATLAS_CACHE.clear()
    _ATLAS_CACHE[key] = tiles
    return tiles
