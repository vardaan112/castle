"""Turning a recorded demo video into a GIF small enough to put in a README.

ffmpeg's default GIF encoder quantises every frame against the fixed web palette, which bands a
dark chat UI badly. Building one palette from the clip and encoding against it costs a single
filter graph and is the difference between a readable GIF and a muddy one. The binary comes from
``imageio_ffmpeg``, which ships a static build, so a reader needs nothing installed by hand.

**That import is inside the function on purpose.** ``imageio_ffmpeg`` pulls in ``random``, which
this package keeps out of its import graph, and a module-level import would put it there for every
module that imports anything under ``cli``. It is also a dev dependency, so an install without it
should still be able to import the rest of the package.
"""

from __future__ import annotations

import pathlib
import subprocess

__all__ = [
    "DEFAULT_FPS",
    "DEFAULT_MAX_SECONDS",
    "DEFAULT_WIDTH",
    "MAX_GIF_BYTES",
    "GifConversionError",
    "gif_filter_graph",
    "webm_to_gif",
]

DEFAULT_FPS = 12

DEFAULT_WIDTH = 960

DEFAULT_MAX_SECONDS = 30

MAX_GIF_BYTES = 8 * 1024 * 1024
"""The cap Phase F's done-when sets for the committed GIF."""


class GifConversionError(Exception):
    """ffmpeg would not convert the recording, and carries what it said about why."""


def gif_filter_graph(fps: int, width: int) -> str:
    """Return the filter graph that builds a palette from the clip and encodes against it.

    Args:
        fps: Frames per second to sample the recording at.
        width: Output width in pixels; the height follows the source's aspect ratio.

    Returns:
        One ffmpeg filter graph string.
    """
    resampled = f"fps={fps},scale={width}:-1:flags=lanczos"

    palette = "split[a][b];[a]palettegen=stats_mode=diff[p]"

    encode = "[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle"

    graph = f"{resampled},{palette};{encode}"

    return graph


def webm_to_gif(
    source: pathlib.Path,
    destination: pathlib.Path,
    fps: int = DEFAULT_FPS,
    width: int = DEFAULT_WIDTH,
    max_seconds: int = DEFAULT_MAX_SECONDS,
) -> pathlib.Path:
    """Convert one recording to a GIF, refusing a source that is missing or unreadable.

    Args:
        source: The recording to read, as Playwright left it.
        destination: Where to write the GIF; its parent is created.
        fps: Frames per second to sample at.
        width: Output width in pixels.
        max_seconds: How much of the recording to keep.

    Returns:
        The path written.

    Raises:
        GifConversionError: If the source is missing, or ffmpeg refused the conversion.
    """
    if not source.is_file():
        missing_message = f"no recording at {source}"

        raise GifConversionError(missing_message)

    destination.parent.mkdir(parents=True, exist_ok=True)

    import imageio_ffmpeg

    executable = imageio_ffmpeg.get_ffmpeg_exe()

    graph = gif_filter_graph(fps, width)

    command = [
        executable,
        "-y",
        "-loglevel",
        "error",
        "-t",
        str(max_seconds),
        "-i",
        str(source),
        "-vf",
        graph,
        "-loop",
        "0",
        str(destination),
    ]

    finished = subprocess.run(command, capture_output=True, text=True, check=False)

    if finished.returncode != 0:
        refusal = finished.stderr.strip()

        refused_message = f"ffmpeg could not convert {source}: {refusal}"

        raise GifConversionError(refused_message)

    if not destination.is_file():
        silent_message = f"ffmpeg reported success but wrote no file at {destination}"

        raise GifConversionError(silent_message)

    return destination
