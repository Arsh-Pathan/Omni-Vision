"""The built-in transition library.

All seven live in one module because each is only a few lines — splitting them
into separate files would add ceremony without aiding navigation. Discovery scans
by class, not by file, so adding one here or in a new file works identically.
"""

from __future__ import annotations

import cv2
import numpy as np

from omnivision.transitions.base import Easing, Transition, TransitionMeta, ease
from omnivision.utils.image import (
    blend,
    blend_masked,
    ensure_bgr,
    odd_kernel,
    radial_mask,
    shift_channels,
    to_uint8,
)
from omnivision.utils.types import Frame


class FadeTransition(Transition):
    """A straight cross-dissolve, eased so it does not feel mechanical."""

    meta = TransitionMeta(
        slug="fade",
        name="Fade",
        description="Smooth eased cross-dissolve",
        preferred_duration=1.2,
    )

    def blend(self, before: Frame, after: Frame, progress: float) -> Frame:
        return blend(before, after, ease(progress, Easing.EASE_IN_OUT))


class WhiteFlashTransition(Transition):
    """Blows out to white at the midpoint, then resolves into the new world.

    Two-phase: the outgoing frame ramps to white over the first half, the
    incoming frame emerges from white over the second. The flash conveniently
    hides the actual switch, so no cross-dissolve is needed at all.
    """

    meta = TransitionMeta(
        slug="white_flash",
        name="White Flash",
        description="Blinding flash that conceals the switch",
        preferred_duration=1.0,
    )

    def blend(self, before: Frame, after: Frame, progress: float) -> Frame:
        white = np.full_like(before, 255)

        if progress < 0.5:
            # Accelerate into the flash.
            local = ease(progress * 2.0, Easing.EASE_IN)
            return blend(before, white, local)
        # Decelerate out of it, which reads as the eye adjusting.
        local = ease((progress - 0.5) * 2.0, Easing.EASE_OUT)
        return blend(white, after, local)


class PortalGlowTransition(Transition):
    """A glowing circular portal opens from the centre and swallows the frame.

    The bright rim at the expanding boundary is what makes this feel like a
    portal rather than a plain circular wipe — energy at the edge implies
    something is being torn open.
    """

    meta = TransitionMeta(
        slug="portal_glow",
        name="Portal Glow",
        description="Glowing portal expands from the centre",
        preferred_duration=1.6,
        # Soft radial gradients upscale cleanly.
        work_scale=0.6,
    )

    #: Cached centre-distance fields in pixels, keyed by frame shape.
    _DISTANCE_CACHE: dict[tuple[int, int], np.ndarray] = {}

    def blend(self, before: Frame, after: Frame, progress: float) -> Frame:
        height, width = before.shape[:2]
        # Overshoot the diagonal so the portal fully clears the corners.
        max_radius = float(np.hypot(width, height)) * 0.62
        radius = ease(progress, Easing.EASE_IN_OUT) * max_radius

        if radius <= 1.0:
            return before

        # One cached distance field serves both the wipe mask and the rim, which
        # avoids rebuilding three coordinate grids on every frame.
        distance = self._distance_field(height, width)
        feather = max(2.0, radius * 0.3)
        mask = np.clip((radius - distance) / feather, 0.0, 1.0)

        combined = cv2.blendLinear(
            before.astype(np.float32), after.astype(np.float32), 1.0 - mask, mask
        )

        # Bright rim: a band centred on the expanding boundary.
        rim_width = max(6.0, max_radius * 0.06)
        rim = np.clip(1.0 - np.abs(distance - radius) / rim_width, 0.0, 1.0)

        # Fade the rim out at the very end so it does not linger on the new world.
        rim_strength = float(np.sin(np.pi * min(1.0, progress * 1.05)))
        weighted = rim * rim_strength
        combined[:, :, 0] += weighted * 255.0
        combined[:, :, 1] += weighted * 220.0
        combined[:, :, 2] += weighted * 150.0
        return to_uint8(combined)

    @classmethod
    def _distance_field(cls, height: int, width: int) -> np.ndarray:
        """Return a cached per-pixel distance-from-centre map, in pixels."""
        key = (height, width)
        cached = cls._DISTANCE_CACHE.get(key)
        if cached is None:
            ys, xs = np.ogrid[:height, :width]
            cy, cx = (height - 1) / 2.0, (width - 1) / 2.0
            cached = np.sqrt(
                (xs - cx) ** 2 + (ys - cy) ** 2, dtype=np.float32
            ).astype(np.float32)
            if len(cls._DISTANCE_CACHE) > 4:
                cls._DISTANCE_CACHE.clear()
            cls._DISTANCE_CACHE[key] = cached
        return cached


class RgbGlitchTransition(Transition):
    """Tears the channels apart, peaking mid-transition.

    Displacement follows a sine envelope so the corruption grows and then
    resolves; a linear ramp would leave the new dimension arriving still broken.
    """

    meta = TransitionMeta(
        slug="rgb_glitch",
        name="RGB Glitch",
        description="Chromatic channel separation with horizontal tearing",
        preferred_duration=1.1,
    )

    def blend(self, before: Frame, after: Frame, progress: float) -> Frame:
        # Peaks at progress 0.5, zero at both ends.
        envelope = float(np.sin(np.pi * progress))
        mixed = blend(before, after, ease(progress, Easing.EASE_IN_OUT))

        width = before.shape[1]
        offset = int(envelope * width * 0.035)
        if offset < 1:
            return mixed

        torn = shift_channels(mixed, [(-offset, 0), (0, 0), (offset, 0)])

        # Add a few displaced scanline bands at the peak of the glitch.
        if envelope > 0.4:
            torn = torn.copy()
            height = torn.shape[0]
            rng = np.random.default_rng(int(progress * 1000))
            for _ in range(int(envelope * 7)):
                band_h = int(rng.integers(3, max(6, int(height * 0.05))))
                top = int(rng.integers(0, max(1, height - band_h)))
                shift = int(rng.integers(-offset * 3, offset * 3 + 1))
                torn[top : top + band_h] = np.roll(
                    torn[top : top + band_h], shift, axis=1
                )
        return torn


class DigitalDistortionTransition(Transition):
    """Pixel blocks grow, scramble, then resolve into the new dimension.

    Reads as a compressed video stream losing and then regaining sync.
    """

    meta = TransitionMeta(
        slug="digital_distortion",
        name="Digital Distortion",
        description="Blocky pixelation that scrambles and reassembles",
        preferred_duration=1.3,
    )

    def blend(self, before: Frame, after: Frame, progress: float) -> Frame:
        height, width = before.shape[:2]
        envelope = float(np.sin(np.pi * progress))

        mixed = blend(before, after, ease(progress, Easing.EASE_IN_OUT))

        # Block size peaks in the middle of the transition.
        block = int(1 + envelope * min(height, width) * 0.06)
        if block <= 1:
            return mixed

        small = cv2.resize(
            mixed,
            (max(1, width // block), max(1, height // block)),
            interpolation=cv2.INTER_AREA,
        )
        # Scramble a few low-resolution rows: cheap, and reads as data loss.
        if envelope > 0.5 and small.shape[0] > 4:
            rng = np.random.default_rng(int(progress * 997))
            for _ in range(int(envelope * 4)):
                row = int(rng.integers(0, small.shape[0]))
                small[row] = np.roll(small[row], int(rng.integers(-6, 7)), axis=0)

        return cv2.resize(small, (width, height), interpolation=cv2.INTER_NEAREST)


class BlurDissolveTransition(Transition):
    """Both frames blur into an unreadable haze, then the new one sharpens.

    Feels like a lens racking focus through infinity — a soft, dreamlike switch.
    """

    meta = TransitionMeta(
        slug="blur_dissolve",
        name="Blur Dissolve",
        description="Defocus into haze, then resolve into the new world",
        preferred_duration=1.5,
        # Both inputs get heavily blurred, so full resolution is wasted work.
        work_scale=0.5,
    )

    def blend(self, before: Frame, after: Frame, progress: float) -> Frame:
        envelope = float(np.sin(np.pi * progress))
        # Sigma in proportion to frame size, so the effect is resolution-independent.
        sigma = envelope * before.shape[1] * 0.02

        mixed = blend(before, after, ease(progress, Easing.EASE_IN_OUT))
        if sigma < 0.6:
            return mixed
        return cv2.GaussianBlur(mixed, (0, 0), sigma)


class ParticleDissolveTransition(Transition):
    """The old frame breaks into particles that scatter, revealing the new one.

    The dissolve threshold sweeps across a static noise field, so particles
    disappear in a stable spatial order rather than flickering randomly — the
    difference between a dissolve and mere per-frame noise.
    """

    meta = TransitionMeta(
        slug="particle_dissolve",
        name="Particle Dissolve",
        description="Old reality crumbles into drifting particles",
        preferred_duration=1.7,
        # Particles are coarse clumps by design, so half resolution is invisible.
        work_scale=0.6,
    )

    #: Cached noise fields, keyed by frame shape.
    _NOISE_CACHE: dict[tuple[int, int], np.ndarray] = {}

    def blend(self, before: Frame, after: Frame, progress: float) -> Frame:
        height, width = before.shape[:2]
        noise = self._noise_field(height, width)

        eased = ease(progress, Easing.EASE_IN_OUT)
        # Sweep a soft threshold across the noise so particles vanish in clumps.
        edge = 0.18
        mask = np.clip((noise - (eased * (1.0 + edge) - edge)) / edge, 0.0, 1.0)

        # mask == 1 keeps `before`, 0 shows `after`. blendLinear keeps the whole
        # composite in one pass instead of several full-frame NumPy temporaries.
        combined = cv2.blendLinear(
            after.astype(np.float32), before.astype(np.float32), 1.0 - mask, mask
        )

        # Brighten the dissolving boundary so particles appear to glow as they go.
        boundary = np.clip(1.0 - np.abs(mask - 0.5) * 4.0, 0.0, 1.0)
        boundary *= float(np.sin(np.pi * progress)) * 140.0
        combined += boundary[:, :, np.newaxis]
        return to_uint8(combined)

    @classmethod
    def _noise_field(cls, height: int, width: int) -> np.ndarray:
        """Return a cached blurred noise field driving the dissolve order."""
        key = (height, width)
        cached = cls._NOISE_CACHE.get(key)
        if cached is None:
            rng = np.random.default_rng(41)
            # Coarse noise upscaled gives particle *clumps* rather than
            # single-pixel speckle, which looks like debris instead of static.
            coarse = rng.random(
                (max(2, height // 12), max(2, width // 12))
            ).astype(np.float32)
            field = cv2.resize(coarse, (width, height), interpolation=cv2.INTER_CUBIC)
            field = cv2.GaussianBlur(field, (odd_kernel(5), odd_kernel(5)), 0)
            field = cv2.normalize(field, None, 0.0, 1.0, cv2.NORM_MINMAX)

            if len(cls._NOISE_CACHE) > 4:
                cls._NOISE_CACHE.clear()
            cls._NOISE_CACHE[key] = field
            cached = field
        return cached
