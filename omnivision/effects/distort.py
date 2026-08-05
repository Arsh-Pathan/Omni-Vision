"""Geometric distortion, warping and glitch effects.

The animated warps (caustics, ripple, swirl) take a ``time`` argument rather than
holding internal state, so they stay pure functions and a dimension can drive
them from its own clock.

Displacement maps are cached per ``(shape, parameters)`` because building the
coordinate grids costs more than the remap itself.
"""

from __future__ import annotations

import cv2
import numpy as np

from omnivision.utils.image import ensure_bgr, odd_kernel, to_uint8
from omnivision.utils.types import Frame

#: Cached coordinate grids, keyed by ``(height, width)``.
_GRID_CACHE: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}


def _base_grid(height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    """Return cached ``(grid_x, grid_y)`` pixel-coordinate arrays."""
    key = (height, width)
    cached = _GRID_CACHE.get(key)
    if cached is None:
        grid_x, grid_y = np.meshgrid(
            np.arange(width, dtype=np.float32),
            np.arange(height, dtype=np.float32),
        )
        if len(_GRID_CACHE) > 8:
            _GRID_CACHE.clear()
        cached = (grid_x, grid_y)
        _GRID_CACHE[key] = cached
    return cached


def remap(frame: Frame, map_x: np.ndarray, map_y: np.ndarray) -> Frame:
    """Remap *frame* through absolute coordinate maps, reflecting at borders."""
    return cv2.remap(
        ensure_bgr(frame),
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )


def ripple(
    frame: Frame,
    *,
    time: float = 0.0,
    amplitude: float = 6.0,
    wavelength: float = 40.0,
    speed: float = 2.0,
) -> Frame:
    """Apply travelling sine waves, as seen through moving water.

    Args:
        frame: Source image.
        time: Animation clock in seconds.
        amplitude: Peak displacement in pixels.
        wavelength: Distance between wave crests in pixels.
        speed: Wave travel rate.
    """
    height, width = frame.shape[:2]
    grid_x, grid_y = _base_grid(height, width)
    phase = time * speed
    # Perpendicular waves on each axis avoid the obvious single-direction look.
    offset_x = amplitude * np.sin(2 * np.pi * (grid_y / wavelength) + phase)
    offset_y = amplitude * 0.6 * np.cos(2 * np.pi * (grid_x / wavelength) + phase * 1.3)
    return remap(frame, (grid_x + offset_x).astype(np.float32),
                 (grid_y + offset_y).astype(np.float32))


def caustics(
    frame: Frame,
    *,
    time: float = 0.0,
    strength: float = 0.35,
    scale: float = 0.02,
) -> Frame:
    """Overlay shifting light bands, like sunlight refracted through waves.

    Built from summed sine fields at different angles and frequencies, which is
    a standard cheap approximation of real caustic patterns.
    """
    height, width = frame.shape[:2]
    grid_x, grid_y = _base_grid(height, width)

    field = (
        np.sin((grid_x * scale) + time * 1.3)
        + np.sin((grid_y * scale * 1.4) - time * 0.9)
        + np.sin(((grid_x + grid_y) * scale * 0.7) + time * 1.7)
    )
    # Sharpen the peaks so bands read as light shafts rather than soft gradients.
    bands = np.power(np.clip((field + 3.0) / 6.0, 0.0, 1.0), 3.0)
    light = (bands * strength).astype(np.float32)
    return to_uint8(ensure_bgr(frame).astype(np.float32) * (1.0 + light[:, :, np.newaxis]))


def swirl(
    frame: Frame,
    *,
    strength: float = 1.2,
    radius: float | None = None,
    center: tuple[float, float] | None = None,
) -> Frame:
    """Twist the frame around a point, falling off with distance.

    Args:
        frame: Source image.
        strength: Peak rotation in radians at the centre.
        radius: Falloff radius in pixels; defaults to half the shortest side.
        center: ``(x, y)`` pivot; defaults to the frame centre.
    """
    height, width = frame.shape[:2]
    grid_x, grid_y = _base_grid(height, width)
    cx, cy = center if center else (width / 2.0, height / 2.0)
    limit = radius if radius else min(width, height) / 2.0

    dx, dy = grid_x - cx, grid_y - cy
    distance = np.sqrt(dx * dx + dy * dy)
    # Linear falloff to zero at the radius keeps the frame edges undistorted.
    angle = strength * np.clip(1.0 - distance / max(limit, 1e-6), 0.0, 1.0)
    cos_a, sin_a = np.cos(angle), np.sin(angle)

    map_x = (cx + dx * cos_a - dy * sin_a).astype(np.float32)
    map_y = (cy + dx * sin_a + dy * cos_a).astype(np.float32)
    return remap(frame, map_x, map_y)


def fisheye(frame: Frame, strength: float = 0.4) -> Frame:
    """Bulge the centre outward, like a wide-angle lens."""
    height, width = frame.shape[:2]
    grid_x, grid_y = _base_grid(height, width)
    cx, cy = width / 2.0, height / 2.0
    norm = max(cx, cy)

    dx, dy = (grid_x - cx) / norm, (grid_y - cy) / norm
    radius = np.sqrt(dx * dx + dy * dy)
    # Scale radially; +1 avoids a singularity at the exact centre.
    factor = 1.0 + strength * (radius**2)
    map_x = (cx + dx / factor * norm).astype(np.float32)
    map_y = (cy + dy / factor * norm).astype(np.float32)
    return remap(frame, map_x, map_y)


def wave_columns(
    frame: Frame, *, time: float = 0.0, amplitude: float = 8.0, frequency: float = 3.0
) -> Frame:
    """Displace columns vertically in a slow wave, for a dreamlike drift."""
    height, width = frame.shape[:2]
    grid_x, grid_y = _base_grid(height, width)
    offset = amplitude * np.sin(2 * np.pi * frequency * grid_x / width + time)
    return remap(frame, grid_x.astype(np.float32), (grid_y + offset).astype(np.float32))


def block_glitch(
    frame: Frame,
    *,
    intensity: float = 0.5,
    block_count: int = 12,
    seed: int | None = None,
) -> Frame:
    """Displace random rectangular blocks, like a corrupted video frame.

    Args:
        frame: Source image.
        intensity: Severity, 0-1, scaling both displacement and block size.
        block_count: Number of blocks to disturb.
        seed: Fixes randomness for reproducible tests.
    """
    if intensity <= 0:
        return frame
    rng = np.random.default_rng(seed)
    out = ensure_bgr(frame).copy()
    height, width = out.shape[:2]

    for _ in range(max(1, block_count)):
        block_h = int(rng.integers(4, max(8, int(height * 0.12 * intensity) + 8)))
        block_w = int(rng.integers(int(width * 0.1), width))
        top = int(rng.integers(0, max(1, height - block_h)))
        left = int(rng.integers(0, max(1, width - block_w)))

        shift = int(rng.integers(-1, 2) * rng.integers(2, max(4, int(width * 0.08 * intensity))))
        if shift == 0:
            continue
        region = out[top : top + block_h, left : left + block_w]
        out[top : top + block_h, left : left + block_w] = np.roll(region, shift, axis=1)
    return out


def pixel_sort(frame: Frame, *, threshold: int = 120, vertical: bool = False) -> Frame:
    """Sort bright pixel runs, producing the classic glitch-art smear.

    A true per-run implementation needs Python loops; this sorts whole
    rows/columns masked to their bright pixels, which is vectorised and reads
    almost identically at video rates.
    """
    bgr = ensure_bgr(frame)
    work = cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE) if vertical else bgr

    luma = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    bright = luma > threshold

    # Sort each row's pixels by luminance, then reinstate only where bright.
    order = np.argsort(luma, axis=1)
    sorted_rows = np.take_along_axis(work, order[:, :, np.newaxis], axis=1)
    result = np.where(bright[:, :, np.newaxis], sorted_rows, work)

    return cv2.rotate(result, cv2.ROTATE_90_COUNTERCLOCKWISE) if vertical else result


def scan_displace(
    frame: Frame, *, time: float = 0.0, amplitude: float = 10.0, band_height: int = 8
) -> Frame:
    """Shift horizontal bands by a rolling amount, like a rolling-shutter tear."""
    bgr = ensure_bgr(frame)
    height, width = bgr.shape[:2]
    band_height = max(1, band_height)

    out = bgr.copy()
    band_index = np.arange(0, height, band_height)
    shifts = (amplitude * np.sin(band_index / max(1, band_height) * 0.7 + time * 4)).astype(int)
    for top, shift in zip(band_index, shifts):
        if shift == 0:
            continue
        bottom = min(height, top + band_height)
        out[top:bottom] = np.roll(bgr[top:bottom], int(shift), axis=1)
    return out


def radial_blur(frame: Frame, *, strength: float = 0.02, steps: int = 6) -> Frame:
    """Zoom-blur outward from the centre, adding a sense of motion.

    Accumulates progressively scaled copies; *steps* trades quality for speed.
    """
    if strength <= 0 or steps < 2:
        return frame
    bgr = ensure_bgr(frame)
    height, width = bgr.shape[:2]
    center = (width / 2.0, height / 2.0)

    accumulator = bgr.astype(np.float32)
    for index in range(1, steps):
        scale = 1.0 + strength * index
        matrix = cv2.getRotationMatrix2D(center, 0, scale)
        accumulator += cv2.warpAffine(
            bgr, matrix, (width, height), borderMode=cv2.BORDER_REFLECT_101
        ).astype(np.float32)
    return to_uint8(accumulator / steps)


def motion_blur(frame: Frame, *, size: int = 15, angle: float = 0.0) -> Frame:
    """Apply directional blur along *angle* degrees."""
    size = odd_kernel(max(3, size))
    kernel = np.zeros((size, size), dtype=np.float32)
    kernel[size // 2, :] = 1.0
    matrix = cv2.getRotationMatrix2D((size / 2 - 0.5, size / 2 - 0.5), angle, 1.0)
    kernel = cv2.warpAffine(kernel, matrix, (size, size))
    total = kernel.sum()
    if total > 0:
        kernel /= total
    return cv2.filter2D(ensure_bgr(frame), -1, kernel)


def kaleidoscope(frame: Frame, segments: int = 6) -> Frame:
    """Mirror a wedge of the frame around the centre.

    Warps to polar coordinates, tiles one angular slice, then warps back — much
    simpler than compositing rotated triangles.
    """
    bgr = ensure_bgr(frame)
    height, width = bgr.shape[:2]
    center = (width / 2.0, height / 2.0)
    max_radius = float(np.hypot(center[0], center[1]))

    polar = cv2.warpPolar(
        bgr, (width, height), center, max_radius, cv2.WARP_POLAR_LINEAR
    )
    # Rows of the polar image are angles; repeat one wedge across the full range.
    segments = max(2, segments)
    wedge = polar[: max(1, height // segments)]
    mirrored = np.concatenate([wedge, wedge[::-1]], axis=0)
    tiled = np.resize(mirrored, polar.shape)

    return cv2.warpPolar(
        tiled,
        (width, height),
        center,
        max_radius,
        cv2.WARP_POLAR_LINEAR | cv2.WARP_INVERSE_MAP,
    )


def tunnel_warp(frame: Frame, *, time: float = 0.0, twist: float = 0.6) -> Frame:
    """Spiral the frame inward, suggesting a portal or wormhole."""
    height, width = frame.shape[:2]
    grid_x, grid_y = _base_grid(height, width)
    cx, cy = width / 2.0, height / 2.0

    dx, dy = grid_x - cx, grid_y - cy
    radius = np.sqrt(dx * dx + dy * dy)
    angle = np.arctan2(dy, dx) + twist * np.log1p(radius) - time
    map_x = (cx + radius * np.cos(angle)).astype(np.float32)
    map_y = (cy + radius * np.sin(angle)).astype(np.float32)
    return remap(frame, map_x, map_y)
