"""ffmpeg / ffprobe helpers: probing, frame streaming, thumbnails, encoding."""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
FFPROBE = shutil.which("ffprobe") or "ffprobe"

FILMSTRIP_COUNT = 12

# Audio codecs that can be stream-copied into each container untouched.
_COPYABLE_AUDIO = {
    "mp4": {"aac", "mp3", "alac", "ac3", "eac3", "opus", "flac"},
    "mov": {"aac", "mp3", "alac", "ac3", "eac3", "pcm_s16le", "pcm_s24le", "pcm_f32le"},
    "webm": {"opus", "vorbis"},
}


class MediaError(RuntimeError):
    pass


@dataclass
class VideoInfo:
    width: int
    height: int
    fps: float
    duration: float
    frame_count: int
    video_codec: str
    has_audio: bool
    audio_codec: str | None


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        tail = proc.stderr.decode(errors="replace")[-800:]
        raise MediaError(f"{Path(cmd[0]).name} failed: {tail}")
    return proc


def probe(path: Path) -> VideoInfo:
    proc = _run([FFPROBE, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)])
    data = json.loads(proc.stdout)
    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video is None:
        raise MediaError("No video stream found")
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)

    rate = video.get("avg_frame_rate") or video.get("r_frame_rate") or "0/1"
    try:
        fps = float(Fraction(rate)) if rate != "0/0" else 0.0
    except (ValueError, ZeroDivisionError):
        fps = 0.0
    if fps <= 0:
        fps = float(Fraction(video.get("r_frame_rate", "30/1")))

    duration = float(video.get("duration") or data.get("format", {}).get("duration") or 0)
    nb = video.get("nb_frames")
    frame_count = int(nb) if nb and nb.isdigit() else int(round(duration * fps))

    width, height = int(video["width"]), int(video["height"])
    rotation = _rotation(video)
    if rotation in (90, 270):
        width, height = height, width

    return VideoInfo(
        width=width,
        height=height,
        fps=round(fps, 3),
        duration=round(duration, 3),
        frame_count=frame_count,
        video_codec=video.get("codec_name", "unknown"),
        has_audio=audio is not None,
        audio_codec=audio.get("codec_name") if audio else None,
    )


def container_ext(path: Path) -> str | None:
    """Guess mp4 / mov / webm from the container, for downloads without a usable name or type."""
    try:
        proc = _run([FFPROBE, "-v", "error", "-show_entries", "format=format_name", "-of", "json", str(path)])
    except MediaError:
        return None
    fmt = json.loads(proc.stdout).get("format", {}).get("format_name", "")
    if "webm" in fmt or "matroska" in fmt:
        return "webm"
    if "mp4" in fmt or "mov" in fmt:
        return "mp4"
    return None


def _rotation(stream: dict) -> int:
    for side in stream.get("side_data_list", []) or []:
        if "rotation" in side:
            return abs(int(side["rotation"])) % 360
    tag = (stream.get("tags") or {}).get("rotate")
    return abs(int(tag)) % 360 if tag else 0


def iter_frames(
    path: Path,
    width: int,
    height: int,
    *,
    gray: bool = False,
    start: float | None = None,
    duration: float | None = None,
    select_every: int = 1,
    crop: tuple[int, int, int, int] | None = None,
) -> Iterator[np.ndarray]:
    """Stream decoded frames (RGB uint8, or gray) scaled to width x height, optionally cropped to (x, y, w, h)."""
    cmd = [FFMPEG, "-v", "error", "-nostdin"]
    if start:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(path)]
    if duration:
        cmd += ["-t", f"{duration:.3f}"]
    filters = []
    if select_every > 1:
        filters.append(f"select=not(mod(n\\,{select_every}))")
    filters.append(f"scale={width}:{height}:flags=area")
    if crop:
        cx, cy, width, height = crop
        filters.append(f"crop={width}:{height}:{cx}:{cy}")
    cmd += ["-vf", ",".join(filters), "-fps_mode", "passthrough", "-an"]
    cmd += ["-f", "rawvideo", "-pix_fmt", "gray" if gray else "rgb24", "pipe:1"]

    channels = 1 if gray else 3
    frame_bytes = width * height * channels
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=frame_bytes * 2)
    try:
        assert proc.stdout is not None
        while True:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            arr = np.frombuffer(buf, np.uint8)
            yield arr.reshape((height, width)) if gray else arr.reshape((height, width, 3))
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()


def read_frames_at(
    path: Path, width: int, height: int, indices: list[int], crop: tuple[int, int, int, int] | None = None
) -> dict[int, np.ndarray]:
    """Decode only the given frame indices (RGB), optionally cropped to (x, y, w, h)."""
    if not indices:
        return {}
    wanted = sorted(set(indices))
    expr = "+".join(f"eq(n\\,{i})" for i in wanted)
    vf = f"select='{expr}',scale={width}:{height}"
    if crop:
        x, y, width, height = crop
        vf += f",crop={width}:{height}:{x}:{y}"
    cmd = [
        FFMPEG, "-v", "error", "-nostdin", "-i", str(path),
        "-vf", vf,
        "-fps_mode", "passthrough", "-an", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]  # fmt: skip
    proc = _run(cmd)
    frame_bytes = width * height * 3
    raw = proc.stdout
    out: dict[int, np.ndarray] = {}
    for k, idx in enumerate(wanted):
        chunk = raw[k * frame_bytes : (k + 1) * frame_bytes]
        if len(chunk) < frame_bytes:
            break
        out[idx] = np.frombuffer(chunk, np.uint8).reshape((height, width, 3)).copy()
    return out


def make_thumbnails(path: Path, out_dir: Path, duration: float) -> None:
    """thumb.jpg (poster) and filmstrip_00..11.jpg evenly spaced."""
    t = min(1.0, duration / 2) if duration else 0
    _run([FFMPEG, "-v", "error", "-y", "-ss", f"{t:.2f}", "-i", str(path),
          "-frames:v", "1", "-vf", "scale=320:-2", str(out_dir / "thumb.jpg")])  # fmt: skip
    rate = FILMSTRIP_COUNT / duration if duration > 0 else 1
    _run([FFMPEG, "-v", "error", "-y", "-i", str(path), "-vf", f"fps={rate:.6f},scale=200:-2",
          "-frames:v", str(FILMSTRIP_COUNT), "-q:v", "5", str(out_dir / "filmstrip_%02d.jpg")])  # fmt: skip


def output_spec(source_ext: str, fmt: str) -> tuple[str, list[str]]:
    """Return (container ext, video codec args) for an output format setting."""
    if fmt == "mp4_hevc":
        return "mp4", ["-c:v", "libx265", "-preset", "fast", "-crf", "20", "-tag:v", "hvc1"]
    if fmt == "mp4_h264" or source_ext == "mp4":
        return "mp4", ["-c:v", "libx264", "-preset", "fast", "-crf", "17"]
    if source_ext == "mov":
        return "mov", ["-c:v", "libx264", "-preset", "fast", "-crf", "17"]
    if source_ext == "webm":
        return "webm", ["-c:v", "libvpx-vp9", "-crf", "24", "-b:v", "0", "-row-mt", "1", "-deadline", "good", "-cpu-used", "4"]
    return "mp4", ["-c:v", "libx264", "-preset", "fast", "-crf", "17"]


class FrameWriter:
    """Pipe raw RGB frames into ffmpeg, muxing the source audio stream back in."""

    def __init__(
        self,
        out_path: Path,
        *,
        width: int,
        height: int,
        fps: float,
        container: str,
        codec_args: list[str],
        audio_source: Path | None,
        audio_codec: str | None,
        start: float | None = None,
        duration: float | None = None,
        out_size: tuple[int, int] | None = None,
    ):
        cmd = [FFMPEG, "-v", "error", "-y", "-nostdin",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", f"{fps}", "-i", "pipe:0"]  # fmt: skip
        if audio_source is not None:
            if start:
                cmd += ["-ss", f"{start:.3f}"]
            if duration:
                cmd += ["-t", f"{duration:.3f}"]
            cmd += ["-i", str(audio_source), "-map", "0:v:0", "-map", "1:a:0?"]
            if audio_codec in _COPYABLE_AUDIO.get(container, set()):
                cmd += ["-c:a", "copy"]
            else:
                cmd += ["-c:a", "libopus" if container == "webm" else "aac", "-b:a", "192k"]
        else:
            cmd += ["-an"]
        if out_size and out_size != (width, height):
            cmd += ["-vf", f"scale={out_size[0]}:{out_size[1]}:flags=lanczos"]
        elif width % 2 or height % 2:  # yuv420p needs even dimensions
            cmd += ["-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2:0:0"]
        cmd += codec_args + ["-pix_fmt", "yuv420p"]
        if container in ("mp4", "mov"):
            cmd += ["-movflags", "+faststart"]
        cmd += ["-shortest", str(out_path)]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def write(self, frame: np.ndarray) -> None:
        assert self._proc.stdin is not None
        try:
            self._proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        except BrokenPipeError as exc:
            raise MediaError(self._stderr()) from exc

    def _stderr(self) -> str:
        err = self._proc.stderr.read().decode(errors="replace") if self._proc.stderr else ""
        return f"ffmpeg encode failed: {err[-800:]}"

    def close(self) -> None:
        if self._proc.stdin:
            self._proc.stdin.close()
        code = self._proc.wait()
        if code != 0:
            raise MediaError(self._stderr())

    def abort(self) -> None:
        if self._proc.poll() is None:
            self._proc.kill()
        self._proc.wait()


def transcode_scaled(src: Path, dst: Path, width: int, height: int, codec_args: list[str]) -> None:
    """Re-encode `src` at width x height (Lanczos), copying its audio. Writes atomically."""
    tmp = dst.with_name(f".tmp_{dst.name}")
    cmd = [FFMPEG, "-v", "error", "-y", "-nostdin", "-i", str(src), "-map", "0:v:0", "-map", "0:a:0?",
           "-vf", f"scale={width}:{height}:flags=lanczos", *codec_args, "-pix_fmt", "yuv420p", "-c:a", "copy"]  # fmt: skip
    if dst.suffix in (".mp4", ".mov"):
        cmd += ["-movflags", "+faststart"]
    try:
        _run(cmd + [str(tmp)])
        tmp.replace(dst)
    finally:
        tmp.unlink(missing_ok=True)


def scaled_size(width: int, height: int, max_long_edge: int) -> tuple[int, int]:
    long_edge = max(width, height)
    if long_edge <= max_long_edge:
        return width, height
    s = max_long_edge / long_edge
    return int(round(width * s / 2) * 2), int(round(height * s / 2) * 2)
