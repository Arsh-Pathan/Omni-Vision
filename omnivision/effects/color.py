"""Colour grading, palettes and retro-media artefacts.

Grouped here because they share a theme: reshaping the colour of a frame rather
than its structure. The retro effects (scanlines, VHS tracking, chromatic
aberration) are the ones that sell the vintage/VHS/cyberpunk dimensions.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from omnivision.utils.image import (
    add_noise,
    apply_palette,
    ensure_bgr,
    fit_palette,
    from_float,
    odd_kernel,
    to_float,
    to_gray,
    to_uint8,
)
from omnivision.utils.types import BGRColor, Frame


@dataclass(slots=True)
class PaletteQuantizer:
    """Stateful colour quantiser that reuses its palette across frames.

    Refitting k-means every frame is both slow and visually unstable — the
    palette shifts frame to frame and the output shimmers. This refits only
    every *refresh_interval* frames and reuses the palette in between, which is
    faster *and* looks better.

    Args:
        colors: Palette size.
        refresh_interval: Frames between refits. 0 fits once and never again.
    """

    colors: int = 16
    refresh_interval: int = 45
    _palette: np.ndarray | None = field(default=None, init=False, repr=False)
    _counter: int = field(default=0, init=False, repr=False)

    def apply(self, frame: Frame) -> Frame:
        """Quantise *frame* to the current palette, refitting when due."""
        needs_fit = self._palette is None or (
            self.refresh_interval > 0 and self._counter % self.refresh_interval == 0
        )
        if needs_fit:
            # Fit on a small copy: the palette is a global property of the image,
            # so full resolution adds cost without changing the result.
            sample = cv2.resize(
                ensure_bgr(frame), (160, 90), interpolation=cv2.INTER_AREA
            )
            self._palette = fit_palette(sample, self.colors)
        self._counter += 1
        assert self._palette is not None
        return apply_palette(frame, self._palette)

    def reset(self) -> None:
        """Forget the fitted palette, forcing a refit on the next frame."""
        self._palette = None
        self._counter = 0


def color_grade(
    frame: Frame,
    *,
    shadows: BGRColor = (0, 0, 0),
    highlights: BGRColor = (255, 255, 255),
    strength: float = 1.0,
) -> Frame:
    """Tint shadows and highlights independently, like a film LUT.

    Args:
        frame: Source image.
        shadows: Colour pushed into the dark end.
        highlights: Colour pushed into the bright end.
        strength: Blend against the original, 0-1.
    """
    luminance = to_gray(frame).astype(np.float32) / 255.0
    luminance = luminance[:, :, np.newaxis]
    low = np.array(shadows, dtype=np.float32)
    high = np.array(highlights, dtype=np.float32)
    graded = low * (1.0 - luminance) + high * luminance

    if strength >= 1.0:
        return to_uint8(graded)
    base = ensure_bgr(frame).astype(np.float32)
    return to_uint8(base * (1.0 - strength) + graded * strength)


def channel_curves(
    frame: Frame,
    *,
    blue: tuple[float, float] = (1.0, 0.0),
    green: tuple[float, float] = (1.0, 0.0),
    red: tuple[float, float] = (1.0, 0.0),
) -> Frame:
    """Apply a per-channel ``(gain, offset)`` curve via a single LUT.

    Building one 256x3 table and calling ``cv2.LUT`` once is much cheaper than
    doing float maths across the whole frame.
    """
    ramp = np.arange(256, dtype=np.float32)
    table = np.empty((256, 1, 3), dtype=np.uint8)
    for index, (gain, offset) in enumerate((blue, green, red)):
        table[:, 0, index] = np.clip(ramp * gain + offset * 255.0, 0, 255)
    return cv2.LUT(ensure_bgr(frame), table)


def sepia(frame: Frame, strength: float = 1.0) -> Frame:
    """Apply the standard sepia matrix, blended by *strength*."""
    # Rows/columns are BGR-ordered, matching OpenCV's channel layout.
    matrix = np.array(
        [
            [0.272, 0.534, 0.131],
            [0.349, 0.686, 0.168],
            [0.393, 0.769, 0.189],
        ],
        dtype=np.float32,
    )
    toned = cv2.transform(ensure_bgr(frame), matrix)
    if strength >= 1.0:
        return to_uint8(toned)
    return cv2.addWeighted(ensure_bgr(frame), 1.0 - strength, to_uint8(toned), strength, 0)


def technicolor(frame: Frame, strength: float = 0.7) -> Frame:
    """Exaggerate colour separation, evoking three-strip Technicolor."""
    blue, green, red = cv2.split(ensure_bgr(frame).astype(np.float32))
    # Subtract a fraction of the competing channels to deepen each primary.
    new_red = red + strength * (red - (green + blue) / 2.0)
    new_green = green + strength * (green - (red + blue) / 2.0)
    new_blue = blue + strength * (blue - (red + green) / 2.0)
    return to_uint8(cv2.merge([new_blue, new_green, new_red]))


def duotone_gradient(frame: Frame, stops: list[tuple[float, BGRColor]]) -> Frame:
    """Map luminance through an arbitrary multi-stop colour ramp.

    Args:
        frame: Source image.
        stops: ``(position, colour)`` pairs with position in ``[0, 1]``. Order
            does not matter; they are sorted internally.

    Returns:
        The remapped frame. Used by thermal, alien and golden dimensions, which
        differ only in their stops.
    """
    if len(stops) < 2:
        raise ValueError("duotone_gradient needs at least two stops")

    ordered = sorted(stops, key=lambda item: item[0])
    positions = np.array([max(0.0, min(1.0, pos)) for pos, _ in ordered])
    colors = np.array([color for _, color in ordered], dtype=np.float32)

    # Build a 256-entry LUT by interpolating each channel across the stops.
    ramp = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    table = np.empty((256, 1, 3), dtype=np.uint8)
    for channel in range(3):
        table[:, 0, channel] = np.clip(
            np.interp(ramp, positions, colors[:, channel]), 0, 255
        )
    return cv2.LUT(cv2.cvtColor(to_gray(frame), cv2.COLOR_GRAY2BGR), table)


def scanlines(
    frame: Frame,
    *,
    strength: float = 0.35,
    thickness: int = 2,
    offset: int = 0,
) -> Frame:
    """Darken alternating horizontal bands, like a CRT raster.

    Args:
        frame: Source image.
        strength: How much the dark lines are dimmed, 0-1.
        thickness: Period of the pattern in pixels.
        offset: Vertical shift; animate it to make the lines crawl.
    """
    if strength <= 0:
        return frame
    bgr = ensure_bgr(frame)
    height = bgr.shape[0]
    period = max(2, thickness * 2)

    rows = (np.arange(height) + offset) % period
    mask = np.where(rows < thickness, 1.0 - strength, 1.0).astype(np.float32)
    return to_uint8(bgr.astype(np.float32) * mask[:, np.newaxis, np.newaxis])


def rgb_shift(frame: Frame, amount: int = 4, *, vertical: bool = False) -> Frame:
    """Split the colour channels apart for chromatic aberration.

    Args:
        frame: Source image.
        amount: Peak channel displacement in pixels.
        vertical: Shift along y instead of x.
    """
    if amount == 0:
        return frame
    bgr = ensure_bgr(frame)
    blue, green, red = cv2.split(bgr)

    def translate(channel: np.ndarray, delta: int) -> np.ndarray:
        if delta == 0:
            return channel
        matrix = (
            np.float32([[1, 0, 0], [0, 1, delta]])
            if vertical
            else np.float32([[1, 0, delta], [0, 1, 0]])
        )
        return cv2.warpAffine(
            channel,
            matrix,
            (channel.shape[1], channel.shape[0]),
            borderMode=cv2.BORDER_REPLICATE,
        )

    # Red and blue move in opposite directions; green stays as the anchor.
    return cv2.merge([translate(blue, -amount), green, translate(red, amount)])


def vhs_tracking(
    frame: Frame,
    *,
    intensity: float = 0.6,
    band_count: int = 3,
    seed: int | None = None,
) -> Frame:
    """Add horizontal tearing bands, as if the tape tracking were off.

    Args:
        frame: Source image.
        intensity: Overall severity, 0-1.
        band_count: Number of displaced bands.
        seed: Fixes the randomness, for reproducible tests.
    """
    if intensity <= 0:
        return frame
    rng = np.random.default_rng(seed)
    bgr = ensure_bgr(frame).copy()
    height, width = bgr.shape[:2]

    for _ in range(max(1, band_count)):
        band_height = int(rng.integers(4, max(8, int(height * 0.06))))
        top = int(rng.integers(0, max(1, height - band_height)))
        shift = int(rng.integers(-1, 2) * rng.integers(4, max(6, int(width * 0.05))) * intensity)
        if shift == 0:
            continue
        band = bgr[top : top + band_height]
        bgr[top : top + band_height] = np.roll(band, shift, axis=1)

    # A faint bright streak sells the analogue dropout.
    if rng.random() < 0.35 * intensity:
        streak_y = int(rng.integers(0, height))
        streak_h = max(1, int(rng.integers(1, 4)))
        region = bgr[streak_y : streak_y + streak_h]
        bgr[streak_y : streak_y + streak_h] = np.clip(
            region.astype(np.int16) + int(70 * intensity), 0, 255
        ).astype(np.uint8)
    return bgr


def color_bleed(frame: Frame, amount: int = 5) -> Frame:
    """Smear chroma horizontally while keeping luma sharp.

    This mimics how analogue video allocated far less bandwidth to colour than
    to brightness, and is the single most recognisable VHS artefact.
    """
    if amount <= 0:
        return frame
    ycrcb = cv2.cvtColor(ensure_bgr(frame), cv2.COLOR_BGR2YCrCb)
    luma, cr, cb = cv2.split(ycrcb)
    kernel = (odd_kernel(amount * 2 + 1), 1)
    cr = cv2.blur(cr, kernel)
    cb = cv2.blur(cb, kernel)
    return cv2.cvtColor(cv2.merge([luma, cr, cb]), cv2.COLOR_YCrCb2BGR)


def film_grain(frame: Frame, amount: float = 8.0, *, scale: float = 1.0) -> Frame:
    """Add luminance-weighted monochrome grain.

    Real film grain is coarser than per-pixel noise and most visible in the
    midtones, both of which this reproduces.
    """
    if amount <= 0:
        return frame
    bgr = ensure_bgr(frame)
    height, width = bgr.shape[:2]

    if scale > 1.0:
        # Generate coarse noise then upscale, giving larger grain clumps.
        small = (
            max(1, int(height / scale)),
            max(1, int(width / scale)),
        )
        noise = np.random.normal(0.0, amount, small).astype(np.float32)
        noise = cv2.resize(noise, (width, height), interpolation=cv2.INTER_LINEAR)
    else:
        noise = np.random.normal(0.0, amount, (height, width)).astype(np.float32)

    # Weight by a midtone-peaked curve so highlights/shadows stay clean.
    luma = to_gray(bgr).astype(np.float32) / 255.0
    weight = 4.0 * luma * (1.0 - luma)
    return to_uint8(bgr.astype(np.float32) + (noise * weight)[:, :, np.newaxis])


def bleach_bypass(frame: Frame, strength: float = 0.6) -> Frame:
    """High-contrast, desaturated grade from the bleach-bypass film process."""
    bgr = ensure_bgr(frame)
    gray = cv2.cvtColor(to_gray(bgr), cv2.COLOR_GRAY2BGR).astype(np.float32) / 255.0
    base = bgr.astype(np.float32) / 255.0
    # Overlay the luma over the colour, which lifts contrast and kills saturation.
    overlay = np.where(
        gray < 0.5, 2.0 * base * gray, 1.0 - 2.0 * (1.0 - base) * (1.0 - gray)
    )
    return from_float(base * (1.0 - strength) + overlay * strength)


def neon_edges(
    frame: Frame,
    *,
    color: BGRColor = (255, 60, 220),
    secondary: BGRColor | None = (255, 220, 60),
    thickness: int = 2,
    glow_radius: int = 21,
    intensity: float = 1.6,
) -> Frame:
    """Trace edges in glowing neon over a darkened frame.

    Args:
        frame: Source image.
        color: Primary neon colour.
        secondary: Optional second colour applied to the strongest edges, which
            keeps the result from looking flatly monochrome.
        thickness: Edge width in pixels.
        glow_radius: Blur radius of the halo.
        intensity: Glow brightness multiplier.
    """
    gray = to_gray(frame)
    strong = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 80, 190)
    weak = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 30, 90)

    if thickness > 1:
        kernel = np.ones((thickness, thickness), np.uint8)
        strong = cv2.dilate(strong, kernel)
        weak = cv2.dilate(weak, kernel)

    lines = np.zeros((*gray.shape, 3), dtype=np.uint8)
    lines[weak > 0] = color
    if secondary is not None:
        lines[strong > 0] = secondary

    # Blur the halo at quarter size: it is a wide soft glow, so the lost detail
    # is invisible and the cost drops by more than an order of magnitude.
    height, width = gray.shape[:2]
    small = cv2.resize(
        lines, (max(1, width // 4), max(1, height // 4)), interpolation=cv2.INTER_AREA
    )
    small = cv2.GaussianBlur(
        small, (odd_kernel(glow_radius // 4), odd_kernel(glow_radius // 4)), 0
    )
    halo = cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)

    # Dark base makes the neon pop, as with a long-exposure night shot.
    base = cv2.convertScaleAbs(ensure_bgr(frame), alpha=0.18, beta=0)
    return cv2.add(cv2.add(base, lines), cv2.convertScaleAbs(halo, alpha=intensity))


def bloom_highlights(
    frame: Frame, *, threshold: int = 170, strength: float = 0.8, radius: int = 31
) -> Frame:
    """Bleed light out of the brightest areas.

    The halo is built at quarter resolution and scaled back up. A bloom is a wide
    low-frequency blur by definition, so downsampling first is visually
    indistinguishable while being roughly 20x cheaper — this runs on most
    dimensions, so it matters.

    Args:
        threshold: Luminance above which pixels bloom.
        strength: Bloom intensity.
        radius: Blur radius of the bleed, in full-resolution pixels.
    """
    if strength <= 0:
        return frame
    bgr = ensure_bgr(frame)
    height, width = bgr.shape[:2]

    # Isolate the highlights, keeping everything in uint8 for speed.
    luma = to_gray(bgr)
    mask = cv2.threshold(luma, threshold, 255, cv2.THRESH_TOZERO)[1]
    bright = cv2.bitwise_and(bgr, bgr, mask=(mask > 0).astype(np.uint8))

    small_w, small_h = max(1, width // 4), max(1, height // 4)
    small = cv2.resize(bright, (small_w, small_h), interpolation=cv2.INTER_AREA)
    blurred = cv2.GaussianBlur(small, (odd_kernel(radius // 4), odd_kernel(radius // 4)), 0)
    halo = cv2.resize(blurred, (width, height), interpolation=cv2.INTER_LINEAR)

    return cv2.addWeighted(bgr, 1.0, halo, strength, 0.0)


def chromatic_vignette(
    frame: Frame, *, strength: float = 0.35, dispersion: int = 3
) -> Frame:
    """Increase channel divergence toward the frame edges, like a cheap lens."""
    if dispersion <= 0:
        return frame
    bgr = ensure_bgr(frame)
    height, width = bgr.shape[:2]

    # Scale each channel slightly differently about the centre.
    def scaled(channel: np.ndarray, factor: float) -> np.ndarray:
        matrix = cv2.getRotationMatrix2D((width / 2, height / 2), 0, factor)
        return cv2.warpAffine(
            channel, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE
        )

    blue, green, red = cv2.split(bgr)
    delta = dispersion / max(width, height)
    merged = cv2.merge(
        [scaled(blue, 1.0 - delta * 2), green, scaled(red, 1.0 + delta * 2)]
    )
    if strength >= 1.0:
        return merged
    return cv2.addWeighted(bgr, 1.0 - strength, merged, strength, 0)


def invert(frame: Frame) -> Frame:
    """Photographic negative."""
    return cv2.bitwise_not(ensure_bgr(frame))


def threshold_bw(frame: Frame, *, adaptive: bool = True, block: int = 15) -> Frame:
    """Reduce to pure black and white.

    Args:
        adaptive: Use a local threshold, which preserves detail across uneven
            lighting far better than a global Otsu cut.
        block: Neighbourhood size for the adaptive path.
    """
    gray = to_gray(frame)
    if adaptive:
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
            odd_kernel(block), 5,
        )
    else:
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
