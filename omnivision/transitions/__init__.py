"""Cinematic transitions between dimensions.

Adding a transition takes one new class with a ``meta`` attribute and a
``blend`` method — it is discovered automatically, in this module or a new file.
"""

from __future__ import annotations

from omnivision.transitions.base import (
    Easing,
    Transition,
    TransitionMeta,
    ease,
)
from omnivision.transitions.effects import (
    BlurDissolveTransition,
    DigitalDistortionTransition,
    FadeTransition,
    ParticleDissolveTransition,
    PortalGlowTransition,
    RgbGlitchTransition,
    WhiteFlashTransition,
)
from omnivision.transitions.registry import TransitionRegistry, get_registry

__all__ = [
    "BlurDissolveTransition",
    "DigitalDistortionTransition",
    "Easing",
    "FadeTransition",
    "ParticleDissolveTransition",
    "PortalGlowTransition",
    "RgbGlitchTransition",
    "Transition",
    "TransitionMeta",
    "TransitionRegistry",
    "WhiteFlashTransition",
    "ease",
    "get_registry",
]
