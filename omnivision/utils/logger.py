"""Central logging setup.

One call to :func:`configure_logging` wires up console + rotating-file handlers;
everything else in the codebase just calls :func:`get_logger`. Console output is
colourised when the stream is a TTY, and the file log is always plain text.
"""

from __future__ import annotations

import logging
import logging.handlers
import os
import sys
from pathlib import Path
from typing import Final

from omnivision.config.settings import LoggingConfig

_LOGGER_ROOT: Final = "omnivision"
_configured = False

#: ANSI colour per level, used only when stderr is a terminal.
_LEVEL_COLOURS: Final[dict[int, str]] = {
    logging.DEBUG: "\033[38;5;244m",     # grey
    logging.INFO: "\033[38;5;39m",       # blue
    logging.WARNING: "\033[38;5;214m",   # amber
    logging.ERROR: "\033[38;5;203m",     # red
    logging.CRITICAL: "\033[1;38;5;199m",  # magenta, bold
}
_RESET: Final = "\033[0m"
_DIM: Final = "\033[38;5;240m"

_FILE_FORMAT: Final = "%(asctime)s %(levelname)-8s %(name)-34s %(message)s"
_DATE_FORMAT: Final = "%Y-%m-%d %H:%M:%S"


class _ColourFormatter(logging.Formatter):
    """Console formatter that tints the level name and dims the logger name."""

    def __init__(self, *, colour: bool) -> None:
        super().__init__(datefmt="%H:%M:%S")
        self._colour = colour

    def format(self, record: logging.LogRecord) -> str:
        timestamp = self.formatTime(record, self.datefmt)
        # Show the module path without the redundant "omnivision." prefix.
        name = record.name
        if name.startswith(f"{_LOGGER_ROOT}."):
            name = name[len(_LOGGER_ROOT) + 1 :]
        message = record.getMessage()

        if record.exc_info:
            message = f"{message}\n{self.formatException(record.exc_info)}"

        if not self._colour:
            return f"{timestamp} {record.levelname:<8} {name:<28} {message}"

        colour = _LEVEL_COLOURS.get(record.levelno, "")
        return (
            f"{_DIM}{timestamp}{_RESET} "
            f"{colour}{record.levelname:<8}{_RESET} "
            f"{_DIM}{name:<28}{_RESET} {message}"
        )


def _supports_colour(stream: object) -> bool:
    """True when *stream* is an interactive terminal that likely honours ANSI."""
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    if not hasattr(stream, "isatty") or not stream.isatty():  # type: ignore[union-attr]
        return False
    if sys.platform == "win32":
        # Windows Terminal / VS Code set these; legacy conhost does not.
        return bool(os.environ.get("WT_SESSION") or os.environ.get("TERM_PROGRAM"))
    return True


def configure_logging(config: LoggingConfig | None = None, *, root: Path | None = None) -> logging.Logger:
    """Install handlers on the ``omnivision`` logger and return it.

    Safe to call more than once; later calls replace the existing handlers so
    tests and repeated runs do not accumulate duplicates.

    Args:
        config: Logging settings. Defaults are used when omitted.
        root: Directory that relative log paths resolve against.
    """
    global _configured
    config = config or LoggingConfig()
    base = root or Path.cwd()

    logger = logging.getLogger(_LOGGER_ROOT)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    level = getattr(logging, config.level.upper(), logging.INFO)
    logger.setLevel(level)
    # Keep records inside our own handlers rather than the (possibly noisy) root.
    logger.propagate = False

    if config.console:
        console = logging.StreamHandler(stream=sys.stderr)
        console.setLevel(level)
        console.setFormatter(_ColourFormatter(colour=_supports_colour(sys.stderr)))
        logger.addHandler(console)

    if config.file:
        log_path = Path(config.file)
        if not log_path.is_absolute():
            log_path = base / log_path
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.handlers.RotatingFileHandler(
                log_path,
                maxBytes=config.max_bytes,
                backupCount=config.backup_count,
                encoding="utf-8",
            )
            file_handler.setLevel(level)
            file_handler.setFormatter(logging.Formatter(_FILE_FORMAT, _DATE_FORMAT))
            logger.addHandler(file_handler)
        except OSError as exc:
            # A read-only working directory must not stop the mirror from running.
            logger.warning("File logging disabled (%s): %s", log_path, exc)

    if not logger.handlers:
        logger.addHandler(logging.NullHandler())

    _configured = True
    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger, configuring defaults on first use.

    Pass ``__name__``; the ``omnivision.`` prefix is added when missing so
    loggers always nest under the package root.
    """
    if not _configured:
        configure_logging()
    if name == _LOGGER_ROOT or name.startswith(f"{_LOGGER_ROOT}."):
        return logging.getLogger(name)
    return logging.getLogger(f"{_LOGGER_ROOT}.{name}")


def is_configured() -> bool:
    """True once :func:`configure_logging` has run."""
    return _configured
