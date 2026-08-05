#!/usr/bin/env python3
"""OmniVision - AI Multidimensional Mirror.

Entry point and command-line interface.

Examples:
    python main.py                        # run with the default configuration
    python main.py --windowed             # start in a window rather than fullscreen
    python main.py --camera 1             # use the second webcam
    python main.py --duration 10          # spend 10s in each dimension
    python main.py --dimension cyberpunk  # pin a single dimension
    python main.py --list-dimensions      # show everything available
    python main.py --synthetic            # run with a test pattern, no webcam
"""

from __future__ import annotations

import argparse
import signal
import sys
from pathlib import Path
from types import FrameType

# Make the package importable when run from a source checkout.
repo_root = Path(__file__).resolve().parent
sys.path.insert(0, str(repo_root))

# Automatically switch to the local .venv Python if invoked with system Python
venv_python = repo_root / ".venv" / "Scripts" / "python.exe"
if not venv_python.exists():
    venv_python = repo_root / ".venv" / "bin" / "python"
if venv_python.exists() and Path(sys.executable).resolve() != venv_python.resolve():
    import subprocess
    sys.exit(subprocess.call([str(venv_python), str(Path(__file__).resolve())] + sys.argv[1:]))

from omnivision import __version__
from omnivision.camera import list_available_cameras
from omnivision.camera.capture import CameraError
from omnivision.config.settings import ConfigError, load_config
from omnivision.core.app import OmniVisionApp
from omnivision.utils.logger import configure_logging, get_logger

logger = get_logger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Construct the argument parser."""
    parser = argparse.ArgumentParser(
        prog="omnivision",
        description="OmniVision - a real-time AI mirror onto alternate dimensions.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Hotkeys while running:\n"
            "  Space / N   next dimension          P   pause\n"
            "  B           previous dimension      R   random order\n"
            "  F           toggle fullscreen       L   sequential loop\n"
            "  H           hide the HUD            S   save a screenshot\n"
            "  Esc / Q     exit\n"
        ),
    )

    parser.add_argument("--version", action="version", version=f"OmniVision {__version__}")
    parser.add_argument(
        "-c", "--config", type=Path, default=None,
        help="path to a YAML config file (defaults to the bundled one)",
    )

    camera = parser.add_argument_group("camera")
    camera.add_argument("--camera", type=int, default=None, metavar="INDEX",
                        help="webcam index (default: 0)")
    camera.add_argument("--resolution", type=str, default=None, metavar="WxH",
                        help="capture resolution, e.g. 1920x1080")
    camera.add_argument("--fps", type=int, default=None, metavar="N",
                        help="target frames per second")
    camera.add_argument("--no-mirror", action="store_true",
                        help="do not flip the image horizontally")
    camera.add_argument("--synthetic", action="store_true",
                        help="use a generated test pattern instead of a webcam")
    camera.add_argument("--video", type=Path, default=None, metavar="FILE",
                        help="replay a video file instead of a webcam")

    display = parser.add_argument_group("display")
    display.add_argument("--windowed", action="store_true",
                         help="start windowed instead of fullscreen")
    display.add_argument("--no-ui", action="store_true", help="start with the HUD hidden")
    display.add_argument("--ui-scale", type=float, default=None, metavar="F",
                         help="HUD size multiplier")

    timing = parser.add_argument_group("timing")
    timing.add_argument("--duration", type=float, default=None, metavar="SEC",
                        help="seconds spent in each dimension (default: 30)")
    timing.add_argument("--transition", type=float, default=None, metavar="SEC",
                        help="transition length in seconds (default: 1.5)")
    timing.add_argument("--announce", type=float, default=None, metavar="SEC",
                        help='seconds to show the "Entering..." card (0 disables)')

    dimensions = parser.add_argument_group("dimensions")
    dimensions.add_argument("--dimension", type=str, default=None, metavar="SLUG",
                            help="show only this dimension")
    dimensions.add_argument("--dimensions", type=str, default=None, metavar="A,B,C",
                            help="comma-separated dimensions to cycle through")
    dimensions.add_argument("--exclude", type=str, default=None, metavar="A,B",
                            help="comma-separated dimensions to skip")
    dimensions.add_argument("--start-with", type=str, default=None, metavar="SLUG",
                            help="dimension to open on")
    dimensions.add_argument("--random", action="store_true",
                            help="start in random order")

    performance = parser.add_argument_group("performance")
    performance.add_argument("--no-gpu", action="store_true",
                             help="disable GPU acceleration")
    performance.add_argument("--scale", type=float, default=None, metavar="F",
                             help="process at this fraction of capture size (0.1-1.0)")

    logging_group = parser.add_argument_group("logging")
    logging_group.add_argument("--log-level", type=str, default=None,
                               choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                               help="console log verbosity")
    logging_group.add_argument("--no-log-file", action="store_true",
                               help="disable writing a log file")

    info = parser.add_argument_group("information")
    info.add_argument("--list-dimensions", action="store_true",
                      help="list available dimensions and exit")
    info.add_argument("--list-transitions", action="store_true",
                      help="list available transitions and exit")
    info.add_argument("--list-cameras", action="store_true",
                      help="probe for connected cameras and exit")
    info.add_argument("--max-frames", type=int, default=None, metavar="N",
                      help="exit after N frames (for benchmarking)")

    return parser


def overrides_from_args(args: argparse.Namespace) -> dict:
    """Translate CLI flags into a nested config override mapping.

    ``None`` values are pruned by the loader, so unset flags never clobber file
    or environment values.
    """
    enabled: list[str] | None = None
    if args.dimension:
        enabled = [args.dimension]
    elif args.dimensions:
        enabled = [part.strip() for part in args.dimensions.split(",") if part.strip()]

    disabled = (
        [part.strip() for part in args.exclude.split(",") if part.strip()]
        if args.exclude
        else None
    )

    return {
        "camera": {
            "index": args.camera,
            "resolution": args.resolution,
            "target_fps": args.fps,
            "mirror": False if args.no_mirror else None,
        },
        "display": {
            "fullscreen": False if args.windowed else None,
            "show_ui": False if args.no_ui else None,
            "ui_scale": args.ui_scale,
        },
        "dimensions": {
            "duration": args.duration,
            "enabled": enabled,
            "disabled": disabled,
            "start_with": args.start_with,
            "random_order": True if args.random else None,
        },
        "transition": {
            "duration": args.transition,
            "announce_duration": args.announce,
        },
        "gpu": {"enabled": False if args.no_gpu else None},
        "performance": {"processing_scale": args.scale},
        "logging": {
            "level": args.log_level,
            "file": None if args.no_log_file else None,
        },
    }


def print_dimensions() -> int:
    """List every discovered dimension."""
    from omnivision.dimensions.registry import get_registry

    registry = get_registry()
    entries = registry.describe()
    if not entries:
        print("No dimensions found.")
        return 1

    print(f"\n{len(entries)} dimensions available:\n")
    width = max(len(slug) for slug, _, _ in entries)
    for slug, name, description in entries:
        print(f"  {slug:<{width}}  {name}")
        if description:
            print(f"  {'':<{width}}  {description}")
    print("\nUse --dimension SLUG to show one, or --dimensions A,B,C for a subset.\n")
    return 0


def print_transitions() -> int:
    """List every discovered transition."""
    from omnivision.transitions.registry import get_registry

    entries = get_registry().describe()
    if not entries:
        print("No transitions found.")
        return 1

    print(f"\n{len(entries)} transitions available:\n")
    width = max(len(slug) for slug, _, _ in entries)
    for slug, name, description in entries:
        print(f"  {slug:<{width}}  {name}")
        if description:
            print(f"  {'':<{width}}  {description}")
    print()
    return 0


def print_cameras() -> int:
    """Probe for available cameras."""
    print("\nProbing camera indices 0-7 (this can take a moment)...\n")
    found = list_available_cameras(8)
    if not found:
        print("  No cameras detected.")
        print("  Check the device is connected and not in use by another app.\n")
        return 1
    for index in found:
        print(f"  index {index}  available")
    print(f"\nUse --camera INDEX to select one.\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, configure logging and run the mirror.

    Returns:
        A process exit code.
    """
    parser = build_parser()
    args = parser.parse_args(argv)

    # Information modes need logging but no camera or window.
    if args.list_cameras:
        configure_logging()
        return print_cameras()

    try:
        config = load_config(args.config, overrides=overrides_from_args(args))
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    if args.no_log_file:
        # Rebuild the logging section with file output off.
        from dataclasses import replace

        config = replace(config, logging=replace(config.logging, file=None))

    configure_logging(config.logging, root=config.root)

    if args.list_dimensions:
        return print_dimensions()
    if args.list_transitions:
        return print_transitions()

    # Select the frame source.
    source = None
    if args.video is not None:
        from omnivision.camera.sources import VideoFileCamera

        source = VideoFileCamera(args.video, config.camera)
    elif args.synthetic:
        from omnivision.camera.sources import SyntheticCamera

        source = SyntheticCamera(config.camera)

    app = OmniVisionApp(config, source=source)

    # Ctrl-C and SIGTERM should shut down cleanly, releasing the camera.
    def handle_signal(signum: int, frame: FrameType | None) -> None:
        logger.info("Received signal %d; shutting down", signum)
        app.stop()

    signal.signal(signal.SIGINT, handle_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, handle_signal)

    try:
        app.run(max_frames=args.max_frames)
    except CameraError as exc:
        print(f"\nCamera error: {exc}\n", file=sys.stderr)
        print("Try: python main.py --list-cameras", file=sys.stderr)
        print("Or run without a webcam: python main.py --synthetic\n", file=sys.stderr)
        return 3
    except RuntimeError as exc:
        logger.error("Cannot start: %s", exc)
        print(f"\nError: {exc}\n", file=sys.stderr)
        return 4
    except Exception as exc:  # pragma: no cover - unexpected
        logger.critical("Unhandled error: %s", exc, exc_info=True)
        print(f"\nUnexpected error: {exc}", file=sys.stderr)
        print("See the log file for the full traceback.\n", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
