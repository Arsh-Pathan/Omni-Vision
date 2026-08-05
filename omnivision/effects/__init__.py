"""Reusable effect primitives.

Dimensions compose these rather than calling OpenCV directly, which keeps each
dimension short and stops the same filter recipe being reimplemented five times.

Grouped by concern:

* :mod:`~omnivision.effects.stylize` - painterly and illustrative looks
* :mod:`~omnivision.effects.color` - grading, palettes, retro-media artefacts
* :mod:`~omnivision.effects.distort` - geometric warps and glitches
* :mod:`~omnivision.effects.geometry` - triangulation, wireframes, contours
"""

from __future__ import annotations

from omnivision.effects.color import (
    PaletteQuantizer,
    bleach_bypass,
    bloom_highlights,
    channel_curves,
    chromatic_vignette,
    color_bleed,
    color_grade,
    duotone_gradient,
    film_grain,
    invert,
    neon_edges,
    rgb_shift,
    scanlines,
    sepia,
    technicolor,
    threshold_bw,
    vhs_tracking,
)
from omnivision.effects.distort import (
    block_glitch,
    caustics,
    fisheye,
    kaleidoscope,
    motion_blur,
    pixel_sort,
    radial_blur,
    remap,
    ripple,
    scan_displace,
    swirl,
    tunnel_warp,
    wave_columns,
)
from omnivision.effects.hand_tracker import (
    HandPosition,
    detect_hands,
    draw_hand_energy_rings,
)
from omnivision.effects.geometry import (
    ascii_art,
    contour_lines,
    delaunay_triangles,
    feature_points,
    low_poly,
    voronoi_cells,
    wireframe,
)
from omnivision.effects.stylize import (
    cartoonify,
    crosshatch,
    detail_enhance,
    edge_preserving,
    emboss,
    halftone,
    mosaic_tiles,
    normal_from_luminance,
    oil_painting,
    pencil_sketch,
    pixelate,
    posterize_smooth,
    specular_highlight,
    stained_glass,
    stylize,
)

__all__ = [
    "PaletteQuantizer",
    "ascii_art",
    "bleach_bypass",
    "block_glitch",
    "bloom_highlights",
    "cartoonify",
    "caustics",
    "channel_curves",
    "chromatic_vignette",
    "color_bleed",
    "color_grade",
    "contour_lines",
    "crosshatch",
    "delaunay_triangles",
    "detail_enhance",
    "duotone_gradient",
    "edge_preserving",
    "emboss",
    "feature_points",
    "film_grain",
    "fisheye",
    "halftone",
    "invert",
    "kaleidoscope",
    "low_poly",
    "mosaic_tiles",
    "motion_blur",
    "neon_edges",
    "normal_from_luminance",
    "oil_painting",
    "pencil_sketch",
    "pixel_sort",
    "pixelate",
    "posterize_smooth",
    "radial_blur",
    "remap",
    "ripple",
    "rgb_shift",
    "scan_displace",
    "scanlines",
    "sepia",
    "specular_highlight",
    "stained_glass",
    "stylize",
    "swirl",
    "technicolor",
    "threshold_bw",
    "tunnel_warp",
    "vhs_tracking",
    "voronoi_cells",
    "wave_columns",
    "wireframe",
]
