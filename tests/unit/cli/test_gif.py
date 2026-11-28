"""The GIF conversion, against a recording this test makes itself.

Nothing here reads a committed artifact. ``docs/demo.webm`` is replaced in Phase F and
``docs/demo.gif`` is not recorded until then, so a test resting on either would break for a reason
that has nothing to do with the converter. A handful of synthesised frames exercise the same
filter graph as the real clip and run in well under a second.
"""

import pathlib
import subprocess

import pytest

from chatagent.cli.gif import (
    DEFAULT_FPS,
    MAX_GIF_BYTES,
    GifConversionError,
    gif_filter_graph,
    webm_to_gif,
)

SAMPLE_WIDTH = 320

SAMPLE_HEIGHT = 240

SAMPLE_SECONDS = 1

GIF_MAGIC = b"GIF89a"


def write_sample_recording(destination: pathlib.Path) -> pathlib.Path:
    """Write a one-second webm with motion in it, so a palette has something to quantise.

    ffmpeg's own test pattern stands in for a recording. The alternative, pushing raw frames
    through ``imageio_ffmpeg.write_frames``, is an untyped generator that pyright cannot check in
    strict mode, and this exercises the same binary the converter uses.

    Args:
        destination: Where to write the recording.

    Returns:
        The path written.
    """
    import imageio_ffmpeg

    executable = imageio_ffmpeg.get_ffmpeg_exe()

    pattern = f"testsrc=size={SAMPLE_WIDTH}x{SAMPLE_HEIGHT}:rate={DEFAULT_FPS}"

    command = [
        executable,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        pattern,
        "-t",
        str(SAMPLE_SECONDS),
        "-c:v",
        "libvpx-vp9",
        str(destination),
    ]

    finished = subprocess.run(command, capture_output=True, text=True, check=False)

    assert finished.returncode == 0, f"could not write a sample recording: {finished.stderr}"

    return destination


def test_a_recording_converts_to_a_gif(tmp_path: pathlib.Path) -> None:
    """The whole point: a webm in, a GIF out, with the magic bytes to prove what it is."""
    source = write_sample_recording(tmp_path / "sample.webm")

    destination = tmp_path / "out" / "sample.gif"

    written = webm_to_gif(source, destination, width=SAMPLE_WIDTH)

    assert written == destination

    assert destination.is_file()

    first_bytes = destination.read_bytes()[: len(GIF_MAGIC)]

    assert first_bytes == GIF_MAGIC


def test_the_converted_gif_is_under_the_cap_phase_f_sets(tmp_path: pathlib.Path) -> None:
    """A GIF over the cap cannot be committed, so the converter's defaults have to come under it."""
    source = write_sample_recording(tmp_path / "sample.webm")

    destination = tmp_path / "sample.gif"

    webm_to_gif(source, destination, width=SAMPLE_WIDTH)

    assert destination.stat().st_size <= MAX_GIF_BYTES


def test_a_missing_recording_is_refused_by_name(tmp_path: pathlib.Path) -> None:
    """Letting ffmpeg report this would bury the one fact that matters in its own usage text."""
    absent = tmp_path / "never-recorded.webm"

    with pytest.raises(GifConversionError, match="no recording at"):
        webm_to_gif(absent, tmp_path / "out.gif")


def test_a_source_that_is_not_a_video_is_refused_with_what_ffmpeg_said(
    tmp_path: pathlib.Path,
) -> None:
    """A truncated or wrong-format recording has to fail loudly rather than write half a GIF."""
    not_a_video = tmp_path / "sample.webm"

    not_a_video.write_text("this is not a video", encoding="utf-8")

    with pytest.raises(GifConversionError, match="could not convert"):
        webm_to_gif(not_a_video, tmp_path / "out.gif")


def test_ffmpeg_reporting_success_without_writing_anything_is_still_a_refusal(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Returning a path that is not there would hand the caller a file it cannot open.

    No real ffmpeg invocation reaches this, so the exit status is faked rather than provoked: the
    guard exists because a zero exit is not by itself evidence that a file was written.
    """
    source = write_sample_recording(tmp_path / "sample.webm")

    destination = tmp_path / "never-written.gif"

    def succeed_without_writing(
        command: list[str], **keywords: object
    ) -> subprocess.CompletedProcess[str]:
        finished = subprocess.CompletedProcess(args=command, returncode=0, stdout="", stderr="")

        return finished

    monkeypatch.setattr(subprocess, "run", succeed_without_writing)

    with pytest.raises(GifConversionError, match="wrote no file"):
        webm_to_gif(source, destination)


def test_the_filter_graph_builds_a_palette_before_it_encodes() -> None:
    """Encoding against the fixed web palette is what bands a dark UI, so the order is the point."""
    graph = gif_filter_graph(DEFAULT_FPS, SAMPLE_WIDTH)

    palette_at = graph.index("palettegen")

    use_at = graph.index("paletteuse")

    assert palette_at < use_at

    assert f"fps={DEFAULT_FPS}" in graph

    assert f"scale={SAMPLE_WIDTH}" in graph
