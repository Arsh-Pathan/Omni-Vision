"""Painterly and illustrative effect primitives.

These are the building blocks the artistic dimensions compose. Each function is
stateless and takes explicit parameters, so a dimension is mostly a short recipe
rather than a pile of OpenCV calls.

Several wrap OpenCV's ``photo`` module (``stylization``, ``pencilSketch``,
``oilPainting``), which is genuinely expensive — 100 ms+ at 720p. Dimensions that
use them process a downscaled frame; see
:class:`omnivision.dimensions.base.Dimension` and its ``work_scale``.
"""

from __future__ import annotations

import cv2
import numpy as np

from omnivision.utils.image import (
    ensure_bgr,
    odd_kernel,
    to_gray,
    to_uint8,
)
from omnivision.utils.types import BGRColor, Frame


def oil_painting(frame: Frame, size: int = 7, dynamic_ratio: int = 1) -> Frame:
    """Apply OpenCV's oil-painting filter.

    Args:
        frame: Source image.
        size: Neighbourhood radius; larger means broader brush strokes.
        dynamic_ratio: Intensity quantisation. Lower values give smoother,
            more painterly colour blocks.

    Returns:
        The painted frame, or a bilateral-filter approximation when the
        ``xphoto`` contrib module is unavailable.
    """
    try:
        return cv2.xphoto.oilPainting(ensure_bgr(frame), size, dynamic_ratio)
    except (AttributeError, cv2.error):
        # opencv-python (non-contrib) lacks xphoto; approximate the look.
        return _oil_fallback(frame, size)


def _oil_fallback(frame: Frame, size: int) -> Frame:
    """Approximate oil painting with heavy edge-preserving smoothing."""
    smoothed = cv2.bilateralFilter(ensure_bgr(frame), 9, 75, 75)
    for _ in range(max(1, size // 4)):
        smoothed = cv2.bilateralFilter(smoothed, 9, 60, 60)
    return smoothed


def stylize(frame: Frame, sigma_s: float = 60.0, sigma_r: float = 0.45) -> Frame:
    """Apply OpenCV's non-photorealistic stylisation (watercolour-like).

    Args:
        frame: Source image.
        sigma_s: Spatial neighbourhood size, 0-200. Larger flattens more.
        sigma_r: Range/edge sensitivity, 0-1. Larger keeps fewer edges.
    """
    try:
        return cv2.stylization(ensure_bgr(frame), sigma_s=sigma_s, sigma_r=sigma_r)
    except cv2.error:
        return cv2.bilateralFilter(ensure_bgr(frame), 9, 100, 100)


def pencil_sketch(
    frame: Frame,
    sigma_s: float = 60.0,
    sigma_r: float = 0.07,
    shade_factor: float = 0.05,
    *,
    colored: bool = False,
) -> Frame:
    """Render *frame* as a pencil drawing.

    Args:
        frame: Source image.
        sigma_s: Spatial smoothing, 0-200.
        sigma_r: Edge preservation, 0-1.
        shade_factor: Output brightness, 0-0.1.
        colored: Return the colour-pencil version instead of graphite.
    """
    try:
        grayscale, coloured = cv2.pencilSketch(
            ensure_bgr(frame),
            sigma_s=sigma_s,
            sigma_r=sigma_r,
            shade_factor=shade_factor,
        )
        return coloured if colored else cv2.cvtColor(grayscale, cv2.COLOR_GRAY2BGR)
    except cv2.error:
        return _sketch_fallback(frame)


def _sketch_fallback(frame: Frame) -> Frame:
    """Classic dodge-blend sketch, used if ``cv2.pencilSketch`` fails."""
    gray = to_gray(frame)
    inverted = 255 - gray
    blurred = cv2.GaussianBlur(inverted, (21, 21), 0)
    # Colour-dodge blend produces the pencil-shading look.
    sketch = cv2.divide(gray, 255 - blurred, scale=256)
    return cv2.cvtColor(sketch, cv2.COLOR_GRAY2BGR)


def edge_preserving(frame: Frame, flags: int = 1, sigma_s: float = 60.0,
                    sigma_r: float = 0.4) -> Frame:
    """Smooth *frame* while keeping edges crisp.

    Args:
        flags: 1 for recursive filtering (faster), 2 for normalised convolution.
    """
    try:
        return cv2.edgePreservingFilter(
            ensure_bgr(frame), flags=flags, sigma_s=sigma_s, sigma_r=sigma_r
        )
    except cv2.error:
        return cv2.bilateralFilter(ensure_bgr(frame), 9, 75, 75)


def detail_enhance(frame: Frame, sigma_s: float = 10.0, sigma_r: float = 0.15) -> Frame:
    """Boost local detail and micro-contrast."""
    try:
        return cv2.detailEnhance(ensure_bgr(frame), sigma_s=sigma_s, sigma_r=sigma_r)
    except cv2.error:
        return frame


def cartoonify(
    frame: Frame,
    *,
    smoothing_passes: int = 2,
    color_levels: int = 8,
    edge_thickness: int = 2,
    edge_color: BGRColor = (0, 0, 0),
    block_size: int = 9,
    detail: int = 7,
) -> Frame:
    """Flatten colours and ink in the outlines, for a cel-shaded look.

    Uses an adaptive threshold rather than Canny for the outlines, since it
    follows shading gradients and produces the continuous contours that read as
    hand-drawn ink.

    Args:
        frame: Source image.
        smoothing_passes: Bilateral filter iterations; more means flatter.
        color_levels: Posterisation steps per channel.
        edge_thickness: Outline width in pixels.
        edge_color: Outline colour.
        block_size: Adaptive-threshold neighbourhood (forced odd).
        detail: Threshold constant; higher suppresses fine texture.
    """
    bgr = ensure_bgr(frame)

    smooth = bgr
    for _ in range(max(1, smoothing_passes)):
        smooth = cv2.bilateralFilter(smooth, 9, 75, 75)

    # Posterise via a LUT: cheap and gives the flat cel-shaded blocks.
    step = 255.0 / max(1, color_levels - 1)
    table = np.array(
        [np.clip(round(round(i / step) * step), 0, 255) for i in range(256)],
        dtype=np.uint8,
    )
    flattened = cv2.LUT(smooth, table)

    gray = cv2.medianBlur(to_gray(bgr), 5)
    outlines = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        odd_kernel(block_size),
        detail,
    )
    if edge_thickness > 1:
        kernel = np.ones((edge_thickness, edge_thickness), np.uint8)
        outlines = cv2.erode(outlines, kernel)

    result = flattened.copy()
    result[outlines == 0] = edge_color
    return result


def posterize_smooth(frame: Frame, levels: int = 6, blur: int = 7) -> Frame:
    """Blur then posterise, giving clean flat regions without speckle."""
    smoothed = cv2.bilateralFilter(ensure_bgr(frame), odd_kernel(blur), 80, 80)
    step = 255.0 / max(1, levels - 1)
    table = np.array(
        [np.clip(round(round(i / step) * step), 0, 255) for i in range(256)],
        dtype=np.uint8,
    )
    return cv2.LUT(smoothed, table)


def halftone(frame: Frame, dot_size: int = 5, *, angle: float = 0.0) -> Frame:
    """Simulate a printed halftone screen.

    Luminance is mapped to dot radius on a regular grid, which is what gives
    comic-book and newsprint dimensions their characteristic texture.

    Args:
        frame: Source image.
        dot_size: Grid spacing in pixels.
        angle: Screen rotation in degrees (classic print uses 45).
    """
    gray = to_gray(frame)
    height, width = gray.shape[:2]
    spacing = max(2, dot_size)

    # Average luminance per cell, so each dot reflects its region's tone.
    cells_x = max(1, width // spacing)
    cells_y = max(1, height // spacing)
    small = cv2.resize(gray, (cells_x, cells_y), interpolation=cv2.INTER_AREA)

    # Per-pixel target radius: nearest-neighbour upscale holds one value per
    # cell. Drawing circles individually would mean tens of thousands of
    # cv2.circle calls per frame, so instead compare a tiled distance field
    # against the radius map -- one vectorised operation for the whole frame.
    radius_map = cv2.resize(
        (1.0 - small.astype(np.float32) / 255.0) * (spacing / 2.0),
        (cells_x * spacing, cells_y * spacing),
        interpolation=cv2.INTER_NEAREST,
    )

    offsets = np.arange(spacing, dtype=np.float32) - (spacing - 1) / 2.0
    cell_distance = np.sqrt(offsets[:, None] ** 2 + offsets[None, :] ** 2)
    distance_field = np.tile(cell_distance, (cells_y, cells_x))

    # Anti-alias the dot edge over one pixel for a smoother print look.
    coverage = np.clip(radius_map - distance_field + 0.5, 0.0, 1.0)
    canvas = np.full((height, width), 255, dtype=np.uint8)
    dots = to_uint8((1.0 - coverage) * 255.0)
    canvas[: dots.shape[0], : dots.shape[1]] = dots[:height, :width]

    if angle:
        matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
        canvas = cv2.warpAffine(
            canvas, matrix, (width, height), borderValue=255, flags=cv2.INTER_LINEAR
        )
    return cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)


def crosshatch(frame: Frame, spacing: int = 6, threshold: int = 110) -> Frame:
    """Shade dark regions with crossed diagonal lines, like pen hatching."""
    gray = to_gray(frame)
    height, width = gray.shape[:2]
    canvas = np.full((height, width), 255, dtype=np.uint8)

    # Two line sets at opposing diagonals; the second only in the darkest areas.
    ys, xs = np.mgrid[0:height, 0:width]
    first = ((xs + ys) % max(2, spacing)) == 0
    second = ((xs - ys) % max(2, spacing)) == 0

    canvas[first & (gray < threshold)] = 40
    canvas[second & (gray < threshold * 0.6)] = 20
    return cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)


def mosaic_tiles(frame: Frame, tile: int = 16, *, grout: int = 1,
                 grout_color: BGRColor = (30, 30, 30)) -> Frame:
    """Rebuild *frame* from flat square tiles separated by grout lines.

    Each tile takes the average colour of its region, which is what makes this
    read as mosaic rather than simple pixelation.
    """
    bgr = ensure_bgr(frame)
    height, width = bgr.shape[:2]
    tile = max(2, tile)

    # Averaging via downscale is far faster than iterating over tiles.
    small = cv2.resize(
        bgr,
        (max(1, width // tile), max(1, height // tile)),
        interpolation=cv2.INTER_AREA,
    )
    tiled = cv2.resize(small, (width, height), interpolation=cv2.INTER_NEAREST)

    if grout > 0:
        # Draw grout by zeroing the pixel rows/columns on the tile boundaries.
        tiled[::tile, :] = grout_color
        tiled[:, ::tile] = grout_color
        if grout > 1:
            for offset in range(1, min(grout, tile)):
                tiled[offset::tile, :] = grout_color
                tiled[:, offset::tile] = grout_color
    return tiled


def stained_glass(frame: Frame, tile: int = 24, *, edge_color: BGRColor = (20, 20, 20)) -> Frame:
    """Segment into irregular cells with dark leading, like stained glass."""
    bgr = ensure_bgr(frame)
    # Mean-shift-style flattening via pyramid + bilateral gives organic regions.
    flattened = cv2.bilateralFilter(bgr, 9, 120, 120)
    flattened = posterize_smooth(flattened, levels=max(3, 255 // max(1, tile)))
    boundaries = cv2.Canny(to_gray(flattened), 30, 90)
    boundaries = cv2.dilate(boundaries, np.ones((2, 2), np.uint8))
    result = flattened.copy()
    result[boundaries > 0] = edge_color
    return result


def pixelate(frame: Frame, pixel_size: int = 8) -> Frame:
    """Reduce *frame* to hard-edged blocks of *pixel_size*."""
    bgr = ensure_bgr(frame)
    height, width = bgr.shape[:2]
    pixel_size = max(1, pixel_size)
    small = cv2.resize(
        bgr,
        (max(1, width // pixel_size), max(1, height // pixel_size)),
        interpolation=cv2.INTER_AREA,
    )
    return cv2.resize(small, (width, height), interpolation=cv2.INTER_NEAREST)


def emboss(frame: Frame, strength: float = 1.0, *, azimuth: float = 45.0) -> Frame:
    """Raise the image into a lit relief, used by the clay/marble dimensions.

    Args:
        frame: Source image.
        strength: Relief depth.
        azimuth: Light direction in degrees.
    """
    radians = np.deg2rad(azimuth)
    dx, dy = np.cos(radians), np.sin(radians)
    # A directional 3x3 gradient kernel; the +128 bias centres it on mid-grey.
    kernel = np.array(
        [
            [-dx - dy, -dy, dx - dy],
            [-dx, 0.0, dx],
            [-dx + dy, dy, dx + dy],
        ],
        dtype=np.float32,
    ) * strength

    gray = to_gray(frame).astype(np.float32)
    relief = cv2.filter2D(gray, -1, kernel) + 128.0
    return cv2.cvtColor(to_uint8(relief), cv2.COLOR_GRAY2BGR)


def normal_from_luminance(frame: Frame, strength: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """Estimate surface gradients from brightness.

    Treating luminance as a height field is a cheap stand-in for real geometry
    and is what lets the material dimensions (clay, marble, ice, chocolate) fake
    convincing lighting.

    Returns:
        ``(dx, dy)`` float32 gradient arrays.
    """
    gray = cv2.GaussianBlur(to_gray(frame), (5, 5), 0).astype(np.float32) / 255.0
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=5) * strength
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=5) * strength
    return dx, dy


def specular_highlight(
    frame: Frame,
    *,
    strength: float = 0.6,
    shininess: float = 24.0,
    light_dir: tuple[float, float] = (-0.6, -0.7),
) -> np.ndarray:
    """Compute a Blinn-Phong-style specular term from *frame*'s luminance.

    Returns:
        A float32 ``(H, W)`` highlight map in ``[0, 1]``, ready to add on top of
        a base colour. Shared by every glossy material dimension.
    """
    dx, dy = normal_from_luminance(frame, strength=2.0)

    lx, ly = light_dir
    lz = 1.0
    light_len = float(np.sqrt(lx * lx + ly * ly + lz * lz))
    lx, ly, lz = lx / light_len, ly / light_len, lz / light_len

    # Half-vector between the light and a viewer looking straight down z.
    hx, hy, hz = lx, ly, lz + 1.0
    half_len = float(np.sqrt(hx * hx + hy * hy + hz * hz))
    hx, hy, hz = hx / half_len, hy / half_len, hz / half_len

    # N.H for unit normals built from the gradients, without materialising the
    # normal components: N = (-dx, -dy, 1) / |(-dx, -dy, 1)|.
    length = cv2.sqrt(dx * dx + dy * dy + 1.0)
    dot = (dx * -hx + dy * -hy + hz) / length
    np.clip(dot, 0.0, 1.0, out=dot)

    # cv2.pow is ~6x faster than np.power here and bit-for-bit equivalent.
    return cv2.multiply(cv2.pow(dot, shininess), strength)
