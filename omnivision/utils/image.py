"""Low-level image helpers shared by effects, transitions and the HUD.

Everything here is pure NumPy/OpenCV, works on BGR ``uint8`` frames, and is
deliberately free of OmniVision-specific state so it stays easy to test.
"""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from omnivision.utils.types import BGRColor, Frame

# --------------------------------------------------------------------------- #
# Blending and interpolation
# --------------------------------------------------------------------------- #


def blend(first: Frame, second: Frame, alpha: float) -> Frame:
    """Linearly blend two frames.

    Args:
        first: Frame shown when ``alpha`` is 0.
        second: Frame shown when ``alpha`` is 1.
        alpha: Mix factor, clamped to ``[0, 1]``.

    Returns:
        The blended frame, matching ``first``'s shape.
    """
    alpha = float(np.clip(alpha, 0.0, 1.0))
    if alpha <= 0.0:
        return first.copy()
    if alpha >= 1.0:
        return match_size(second, first)
    aligned = match_size(second, first)
    return cv2.addWeighted(first, 1.0 - alpha, aligned, alpha, 0.0)


def blend_masked(base: Frame, overlay: Frame, mask: np.ndarray) -> Frame:
    """Composite *overlay* onto *base* through a float mask.

    Args:
        base: Background frame.
        overlay: Foreground frame, resized to match if needed.
        mask: Float array in ``[0, 1]``, either ``(H, W)`` or ``(H, W, 1)``.

    Returns:
        The composited frame.
    """
    overlay = match_size(overlay, base)
    if mask.ndim == 2:
        mask = mask[:, :, np.newaxis]
    mask = np.clip(mask, 0.0, 1.0).astype(np.float32)
    blended = base.astype(np.float32) * (1.0 - mask) + overlay.astype(np.float32) * mask
    return to_uint8(blended)


def match_size(frame: Frame, reference: Frame) -> Frame:
    """Resize *frame* to *reference*'s width/height when they differ."""
    if frame.shape[:2] == reference.shape[:2]:
        return frame
    height, width = reference.shape[:2]
    interpolation = cv2.INTER_AREA if frame.shape[0] > height else cv2.INTER_LINEAR
    return cv2.resize(frame, (width, height), interpolation=interpolation)


def lerp(start: float, end: float, factor: float) -> float:
    """Linear interpolation between two scalars, with *factor* clamped."""
    return start + (end - start) * float(np.clip(factor, 0.0, 1.0))


# --------------------------------------------------------------------------- #
# Type/range conversion
# --------------------------------------------------------------------------- #


def to_uint8(array: np.ndarray) -> Frame:
    """Clip a float array to ``[0, 255]`` and cast to ``uint8``."""
    if array.dtype == np.uint8:
        return array
    return np.clip(array, 0, 255).astype(np.uint8)


def to_float(frame: Frame) -> np.ndarray:
    """Convert a ``uint8`` frame to ``float32`` in ``[0, 1]``."""
    return frame.astype(np.float32) / 255.0


def from_float(array: np.ndarray) -> Frame:
    """Convert a ``float32`` array in ``[0, 1]`` back to a ``uint8`` frame."""
    return to_uint8(array * 255.0)


def ensure_bgr(frame: Frame) -> Frame:
    """Return a 3-channel BGR frame, expanding grayscale and dropping alpha."""
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    if frame.shape[2] == 1:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    return frame


def to_gray(frame: Frame) -> np.ndarray:
    """Return a single-channel grayscale view of *frame*."""
    if frame.ndim == 2:
        return frame
    return cv2.cvtColor(ensure_bgr(frame), cv2.COLOR_BGR2GRAY)


# --------------------------------------------------------------------------- #
# Scaling
# --------------------------------------------------------------------------- #


def downscale(frame: Frame, scale: float) -> Frame:
    """Shrink *frame* by *scale* (``<= 0`` or ``>= 1`` returns it unchanged)."""
    if scale >= 1.0 or scale <= 0.0:
        return frame
    height, width = frame.shape[:2]
    new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
    return cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA)


def upscale_to(frame: Frame, size: tuple[int, int], *, smooth: bool = True) -> Frame:
    """Resize *frame* to ``(width, height)``.

    Args:
        frame: Source image.
        size: Target ``(width, height)``.
        smooth: Bilinear when True, nearest-neighbour when False (used by
            pixel-art style dimensions that need hard edges).
    """
    interpolation = cv2.INTER_LINEAR if smooth else cv2.INTER_NEAREST
    return cv2.resize(frame, size, interpolation=interpolation)


def resize_keep_aspect(frame: Frame, size: tuple[int, int], pad: BGRColor = (0, 0, 0)) -> Frame:
    """Letterbox *frame* into ``(width, height)`` without distorting it."""
    target_w, target_h = size
    height, width = frame.shape[:2]
    if width == target_w and height == target_h:
        return frame

    scale = min(target_w / width, target_h / height)
    new_w, new_h = max(1, int(width * scale)), max(1, int(height * scale))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(frame, (new_w, new_h), interpolation=interpolation)

    canvas = np.full((target_h, target_w, 3), pad, dtype=np.uint8)
    offset_x, offset_y = (target_w - new_w) // 2, (target_h - new_h) // 2
    canvas[offset_y : offset_y + new_h, offset_x : offset_x + new_w] = ensure_bgr(resized)
    return canvas


# --------------------------------------------------------------------------- #
# Colour adjustment
# --------------------------------------------------------------------------- #


def adjust_contrast_brightness(
    frame: Frame, contrast: float = 1.0, brightness: float = 0.0
) -> Frame:
    """Apply ``out = frame * contrast + brightness``.

    Args:
        frame: Source image.
        contrast: Multiplier where 1.0 is unchanged.
        brightness: Additive offset in ``[-255, 255]``.
    """
    return cv2.convertScaleAbs(frame, alpha=contrast, beta=brightness)


def adjust_saturation(frame: Frame, factor: float) -> Frame:
    """Scale saturation; 0 is grayscale, 1 is unchanged, >1 boosts.

    Interpolates against the grayscale version rather than round-tripping
    through HSV, which is ~4x faster for the same visual result. Extrapolating
    past the original (``factor > 1``) is exactly what oversaturation means.
    """
    if abs(factor - 1.0) < 1e-3:
        return frame
    bgr = ensure_bgr(frame)
    gray = cv2.cvtColor(to_gray(bgr), cv2.COLOR_GRAY2BGR)
    return cv2.addWeighted(bgr, factor, gray, 1.0 - factor, 0.0)


def shift_hue(frame: Frame, degrees: float) -> Frame:
    """Rotate hue by *degrees*, wrapping around the colour wheel."""
    hsv = cv2.cvtColor(ensure_bgr(frame), cv2.COLOR_BGR2HSV)
    # OpenCV packs hue into 0-179, so a degree is half a unit.
    shift = int(degrees / 2.0) % 180
    hsv[:, :, 0] = (hsv[:, :, 0].astype(np.int16) + shift) % 180
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def apply_gamma(frame: Frame, gamma: float) -> Frame:
    """Apply gamma correction via a cached 256-entry lookup table."""
    if abs(gamma - 1.0) < 1e-3:
        return frame
    table = _gamma_table(round(float(gamma), 3))
    return cv2.LUT(frame, table)


_GAMMA_CACHE: dict[float, np.ndarray] = {}


def _gamma_table(gamma: float) -> np.ndarray:
    """Return (and memoise) the LUT for *gamma*."""
    table = _GAMMA_CACHE.get(gamma)
    if table is None:
        inverse = 1.0 / max(gamma, 1e-6)
        table = np.array(
            [((i / 255.0) ** inverse) * 255 for i in range(256)], dtype=np.uint8
        )
        _GAMMA_CACHE[gamma] = table
    return table


def tint(frame: Frame, color: BGRColor, strength: float = 0.3) -> Frame:
    """Wash *frame* toward a flat *color*.

    Args:
        frame: Source image.
        color: Target BGR colour.
        strength: Blend amount in ``[0, 1]``.
    """
    layer = np.full_like(ensure_bgr(frame), color, dtype=np.uint8)
    return blend(frame, layer, strength)


def duotone(frame: Frame, shadow: BGRColor, highlight: BGRColor) -> Frame:
    """Map luminance onto a two-colour gradient from *shadow* to *highlight*."""
    gray = to_gray(frame).astype(np.float32) / 255.0
    gray = gray[:, :, np.newaxis]
    low = np.array(shadow, dtype=np.float32)
    high = np.array(highlight, dtype=np.float32)
    return to_uint8(low * (1.0 - gray) + high * gray)


def apply_colormap(frame: Frame, colormap: int) -> Frame:
    """Apply an OpenCV colormap to *frame*'s luminance."""
    return cv2.applyColorMap(to_gray(frame), colormap)


def posterize(frame: Frame, levels: int) -> Frame:
    """Quantise each channel to *levels* discrete steps (2-256)."""
    levels = int(np.clip(levels, 2, 256))
    step = 255.0 / (levels - 1)
    table = np.array(
        [np.round(np.round(i / step) * step) for i in range(256)], dtype=np.uint8
    )
    return cv2.LUT(frame, table)


#: Bits per channel used when mapping pixels onto a k-means palette. Five bits
#: gives a 32x32x32 cube (32768 entries) — visually indistinguishable from exact
#: nearest-neighbour assignment, but the lookup is a single fancy-index.
_CUBE_BITS = 5
_CUBE_SIZE = 1 << _CUBE_BITS

#: Palette bytes -> colour-cube LUT. See :func:`build_palette_cube`.
_CUBE_CACHE: dict[bytes, np.ndarray] = {}


def fit_palette(frame: Frame, clusters: int, *, attempts: int = 1) -> np.ndarray:
    """Derive a *clusters*-entry colour palette from *frame* using k-means.

    Fitted on a strided subsample so cost does not scale with frame size.

    Returns:
        A ``(clusters, 3)`` ``uint8`` array of BGR palette entries. May contain
        fewer rows than requested for frames with very few distinct colours.
    """
    clusters = int(np.clip(clusters, 2, 64))
    pixels = ensure_bgr(frame).reshape(-1, 3)

    max_samples = 20_000
    stride = max(1, pixels.shape[0] // max_samples)
    sample = np.ascontiguousarray(pixels[::stride], dtype=np.float32)
    if sample.shape[0] < clusters:
        # Too few samples for k-means; use the distinct colours we do have.
        return np.unique(pixels, axis=0)[:clusters]

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, _, centers = cv2.kmeans(
        sample, clusters, None, criteria, attempts, cv2.KMEANS_PP_CENTERS
    )
    return np.clip(centers, 0, 255).astype(np.uint8)


def build_palette_cube(palette: np.ndarray) -> np.ndarray:
    """Map every cell of a 5-bit colour cube to its nearest *palette* entry.

    Returns:
        A ``(32768, 3)`` ``uint8`` lookup table indexed by the top 5 bits of
        each channel. Cached, since building one costs ~10 ms and dimensions
        reuse the same palette across many frames.
    """
    key = palette.tobytes()
    cached = _CUBE_CACHE.get(key)
    if cached is not None:
        return cached

    axis = (np.arange(_CUBE_SIZE, dtype=np.float32) + 0.5) * (256.0 / _CUBE_SIZE)
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1)
    distances = np.linalg.norm(
        grid.reshape(-1, 1, 3) - palette[None, :, :].astype(np.float32), axis=2
    )
    cube = palette[np.argmin(distances, axis=1)]

    if len(_CUBE_CACHE) > 8:  # bound the cache; palettes churn as scenes change
        _CUBE_CACHE.clear()
    _CUBE_CACHE[key] = cube
    return cube


def apply_palette(frame: Frame, palette: np.ndarray) -> Frame:
    """Snap every pixel of *frame* to its nearest entry in *palette*.

    Uses the cached colour cube from :func:`build_palette_cube`, reducing the
    work to one gather. Assigning pixels exactly would instead need an
    ``(N, K)`` distance matrix — hundreds of megabytes at 1080p.

    The gather is memory-bandwidth bound (~14 ms for a full 720p frame), so
    apply it to a *downscaled* frame where possible. The pixel-art and low-poly
    dimensions already shrink before quantising, which brings this under a
    millisecond.
    """
    bgr = ensure_bgr(frame)
    if palette.size == 0:
        return bgr
    cube = build_palette_cube(palette)
    keys = (bgr.reshape(-1, 3) >> (8 - _CUBE_BITS)).astype(np.int32)
    flat = (keys[:, 0] * _CUBE_SIZE + keys[:, 1]) * _CUBE_SIZE + keys[:, 2]
    return cube[flat].reshape(bgr.shape)


def quantize_colors(frame: Frame, clusters: int, *, attempts: int = 1) -> Frame:
    """Reduce *frame* to *clusters* colours, fitting a fresh palette.

    Convenience wrapper over :func:`fit_palette` + :func:`apply_palette`. Real-
    time callers should hold a palette across frames instead of refitting every
    one — see :class:`omnivision.effects.color.PaletteQuantizer`.
    """
    return apply_palette(frame, fit_palette(frame, clusters, attempts=attempts))


# --------------------------------------------------------------------------- #
# Noise, vignette and gradients
# --------------------------------------------------------------------------- #


def add_noise(frame: Frame, amount: float, *, monochrome: bool = False) -> Frame:
    """Add zero-mean Gaussian noise.

    Args:
        frame: Source image.
        amount: Standard deviation in 0-255 units.
        monochrome: Share one noise value across channels (film-grain look).
    """
    if amount <= 0:
        return frame
    height, width = frame.shape[:2]
    shape = (height, width, 1) if monochrome else (height, width, 3)
    noise = np.random.normal(0.0, amount, shape).astype(np.float32)
    return to_uint8(frame.astype(np.float32) + noise)


def add_salt_pepper(frame: Frame, probability: float) -> Frame:
    """Randomly force pixels to pure black or white."""
    if probability <= 0:
        return frame
    out = frame.copy()
    rand = np.random.random(frame.shape[:2])
    out[rand < probability / 2] = 0
    out[rand > 1 - probability / 2] = 255
    return out


def vignette(frame: Frame, strength: float = 0.5, *, radius: float = 1.0) -> Frame:
    """Darken the corners.

    Args:
        frame: Source image.
        strength: 0 leaves the frame alone, 1 fully blacks out the corners.
        radius: Larger values push the falloff outward.
    """
    if strength <= 0:
        return frame
    height, width = frame.shape[:2]
    mask = _vignette_mask(height, width, radius, strength)
    # cv2.multiply on a pre-merged 3-channel float mask is ~15x faster than the
    # equivalent NumPy broadcast, which matters since this runs on every frame
    # of several dimensions.
    return cv2.multiply(ensure_bgr(frame), mask, dtype=cv2.CV_8U)


_GRADIENT_CACHE: dict[tuple[int, int, float], np.ndarray] = {}

#: Cached 3-channel vignette multipliers, keyed by size/radius/strength.
_VIGNETTE_CACHE: dict[tuple[int, int, float, float], np.ndarray] = {}


def _vignette_mask(
    height: int, width: int, radius: float, strength: float
) -> np.ndarray:
    """Return a cached 3-channel float32 vignette multiplier."""
    key = (height, width, round(radius, 3), round(strength, 3))
    cached = _VIGNETTE_CACHE.get(key)
    if cached is None:
        falloff = 1.0 - strength * (1.0 - _radial_gradient(height, width, radius))
        cached = cv2.merge([falloff.astype(np.float32)] * 3)
        if len(_VIGNETTE_CACHE) > 8:
            _VIGNETTE_CACHE.clear()
        _VIGNETTE_CACHE[key] = cached
    return cached


def _radial_gradient(height: int, width: int, radius: float) -> np.ndarray:
    """Cached centre-bright radial falloff in ``[0, 1]``."""
    key = (height, width, round(radius, 3))
    cached = _GRADIENT_CACHE.get(key)
    if cached is not None:
        return cached

    ys, xs = np.ogrid[:height, :width]
    center_y, center_x = (height - 1) / 2.0, (width - 1) / 2.0
    # Normalise so the frame corners sit at distance 1.0.
    norm = np.sqrt(center_x**2 + center_y**2) * max(radius, 1e-6)
    distance = np.sqrt((xs - center_x) ** 2 + (ys - center_y) ** 2) / norm
    gradient = np.clip(1.0 - distance, 0.0, 1.0).astype(np.float32)

    if len(_GRADIENT_CACHE) > 12:  # keep the cache from growing unbounded
        _GRADIENT_CACHE.clear()
    _GRADIENT_CACHE[key] = gradient
    return gradient


def radial_mask(shape: tuple[int, int], center: tuple[float, float], radius: float,
                softness: float = 0.25) -> np.ndarray:
    """Soft-edged circular mask in ``[0, 1]``.

    Args:
        shape: ``(height, width)``.
        center: ``(x, y)`` in pixels.
        radius: Radius in pixels where the mask reaches zero.
        softness: Fraction of the radius used for the feathered edge.
    """
    height, width = shape
    ys, xs = np.ogrid[:height, :width]
    distance = np.sqrt((xs - center[0]) ** 2 + (ys - center[1]) ** 2)
    inner = radius * (1.0 - np.clip(softness, 0.0, 0.99))
    mask = np.clip((radius - distance) / max(radius - inner, 1e-6), 0.0, 1.0)
    return mask.astype(np.float32)


def linear_gradient(shape: tuple[int, int], *, vertical: bool = True,
                    reverse: bool = False) -> np.ndarray:
    """Linear ramp from 0 to 1 across the frame."""
    height, width = shape
    ramp = np.linspace(1.0, 0.0, height if vertical else width, dtype=np.float32)
    if reverse:
        ramp = ramp[::-1]
    if vertical:
        return np.repeat(ramp[:, np.newaxis], width, axis=1)
    return np.repeat(ramp[np.newaxis, :], height, axis=0)


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #


def mirror_horizontal(frame: Frame) -> Frame:
    """Flip left-to-right, which is what makes the output feel like a mirror."""
    return cv2.flip(frame, 1)


def displace(frame: Frame, dx: np.ndarray, dy: np.ndarray) -> Frame:
    """Remap pixels by per-pixel offsets.

    Args:
        frame: Source image.
        dx: Horizontal offsets in pixels, shape ``(H, W)``.
        dy: Vertical offsets in pixels, shape ``(H, W)``.
    """
    height, width = frame.shape[:2]
    grid_x, grid_y = np.meshgrid(
        np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32)
    )
    map_x = (grid_x + dx).astype(np.float32)
    map_y = (grid_y + dy).astype(np.float32)
    return cv2.remap(
        frame, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT
    )


def shift_channels(frame: Frame, offsets: Sequence[tuple[int, int]]) -> Frame:
    """Translate each BGR channel independently for chromatic aberration.

    Args:
        frame: Source image.
        offsets: Three ``(dx, dy)`` pairs, one per channel in B, G, R order.
    """
    bgr = ensure_bgr(frame)
    channels = list(cv2.split(bgr))
    for index, (dx, dy) in enumerate(offsets[:3]):
        if dx == 0 and dy == 0:
            continue
        matrix = np.float32([[1, 0, dx], [0, 1, dy]])
        channels[index] = cv2.warpAffine(
            channels[index],
            matrix,
            (bgr.shape[1], bgr.shape[0]),
            borderMode=cv2.BORDER_REFLECT,
        )
    return cv2.merge(channels)


def barrel_distort(frame: Frame, strength: float = 0.1) -> Frame:
    """Apply barrel (positive) or pincushion (negative) lens distortion."""
    if abs(strength) < 1e-4:
        return frame
    height, width = frame.shape[:2]
    ys, xs = np.meshgrid(
        np.linspace(-1, 1, height, dtype=np.float32),
        np.linspace(-1, 1, width, dtype=np.float32),
        indexing="ij",
    )
    radius_sq = xs**2 + ys**2
    factor = 1.0 + strength * radius_sq
    map_x = ((xs * factor + 1) * 0.5 * (width - 1)).astype(np.float32)
    map_y = ((ys * factor + 1) * 0.5 * (height - 1)).astype(np.float32)
    return cv2.remap(
        frame, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT
    )


# --------------------------------------------------------------------------- #
# Edges and structure
# --------------------------------------------------------------------------- #


def edges(frame: Frame, low: int = 60, high: int = 160, *, blur: int = 5) -> np.ndarray:
    """Single-channel Canny edge map."""
    gray = to_gray(frame)
    if blur > 1:
        gray = cv2.GaussianBlur(gray, _odd(blur), 0)
    return cv2.Canny(gray, low, high)


def edge_overlay(frame: Frame, color: BGRColor = (0, 0, 0), thickness: int = 1,
                 low: int = 60, high: int = 160) -> Frame:
    """Draw Canny edges over *frame* in a flat colour."""
    edge_map = edges(frame, low, high)
    if thickness > 1:
        kernel = np.ones((thickness, thickness), np.uint8)
        edge_map = cv2.dilate(edge_map, kernel)
    out = ensure_bgr(frame).copy()
    out[edge_map > 0] = color
    return out


def sharpen(frame: Frame, amount: float = 1.0) -> Frame:
    """Unsharp-mask *frame*; *amount* 0 is a no-op."""
    if amount <= 0:
        return frame
    blurred = cv2.GaussianBlur(frame, (0, 0), 3)
    return cv2.addWeighted(frame, 1.0 + amount, blurred, -amount, 0)


def glow(frame: Frame, strength: float = 0.5, blur: int = 21,
         threshold: int = 180) -> Frame:
    """Add a bloom around the brightest regions.

    Args:
        frame: Source image.
        strength: Intensity of the added bloom.
        blur: Gaussian kernel size (forced odd).
        threshold: Luminance above which pixels bloom.
    """
    if strength <= 0:
        return frame
    gray = to_gray(frame)
    _, bright = cv2.threshold(gray, threshold, 255, cv2.THRESH_TOZERO)
    bloom = cv2.GaussianBlur(ensure_bgr(frame) * (bright[:, :, None] > 0), _odd(blur), 0)
    return to_uint8(frame.astype(np.float32) + bloom.astype(np.float32) * strength)


def bloom_all(frame: Frame, strength: float = 0.4, blur: int = 31) -> Frame:
    """Screen a blurred copy over the frame for an all-over hazy glow."""
    if strength <= 0:
        return frame
    blurred = cv2.GaussianBlur(frame, _odd(blur), 0).astype(np.float32) / 255.0
    base = frame.astype(np.float32) / 255.0
    # Screen blend: 1 - (1-a)(1-b), weighted by strength.
    screened = 1.0 - (1.0 - base) * (1.0 - blurred * strength)
    return from_float(screened)


def _odd(value: int) -> tuple[int, int]:
    """Coerce *value* to a positive odd kernel tuple for OpenCV blurs."""
    size = max(1, int(value))
    if size % 2 == 0:
        size += 1
    return size, size


def odd_kernel(value: int) -> int:
    """Return the nearest odd integer >= 1 (public form of :func:`_odd`)."""
    size = max(1, int(value))
    return size if size % 2 else size + 1
