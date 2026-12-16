"""Download a video from a pasted link.

Supports direct file URLs (…/clip.mp4) and public Google Drive share links.
Safety: http(s) only, every redirect hop is re-checked, and hosts that resolve to
loopback / private / link-local / reserved addresses are refused so a pasted link
can't be used to reach services on this machine or the local network.
"""

from __future__ import annotations

import ipaddress
import re
import socket
from pathlib import Path
from urllib.parse import unquote, urljoin, urlparse

import httpx

from . import media

MAX_REDIRECTS = 5
CHUNK = 1024 * 1024
TIMEOUT = httpx.Timeout(connect=15.0, read=60.0, write=30.0, pool=15.0)
USER_AGENT = "Clearframe/0.1 (+video import)"

_CONTENT_TYPES = {
    "video/mp4": "mp4",
    "video/quicktime": "mov",
    "video/webm": "webm",
}
_DRIVE = re.compile(r"^https?://drive\.google\.com/(?:file/d/([\w-]+)|open\?id=([\w-]+)|uc\?(?:.*&)?id=([\w-]+))")


class FetchError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def normalize(url: str) -> str:
    url = url.strip()
    m = _DRIVE.match(url)
    if m:
        file_id = next(g for g in m.groups() if g)
        return f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
    return url


def _check_host(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise FetchError(400, "Paste an http(s) link to a video file")
    try:
        infos = socket.getaddrinfo(parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80))
    except socket.gaierror as exc:
        raise FetchError(400, f"Couldn't resolve {parsed.hostname}") from exc
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if not ip.is_global or ip.is_multicast:
            raise FetchError(400, "Links to local or private network addresses aren't allowed")


def _filename(url: str, resp: httpx.Response) -> str:
    cd = resp.headers.get("content-disposition", "")
    m = re.search(r"filename\*=(?:UTF-8'')?([^;]+)", cd, re.I) or re.search(r'filename="?([^";]+)"?', cd, re.I)
    if m:
        return Path(unquote(m.group(1).strip())).name
    name = Path(unquote(urlparse(url).path)).name
    return name or "video"


def _ext_for(name: str, content_type: str) -> str | None:
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if ext in ("mp4", "mov", "webm"):
        return ext
    return _CONTENT_TYPES.get(content_type.split(";")[0].strip().lower())


async def download(url: str, dest_dir: Path, max_bytes: int) -> tuple[Path, str, str, int]:
    """Stream the link to dest_dir/source.<ext>. Returns (path, display name, ext, size)."""
    url = normalize(url)
    tmp = dest_dir / "download.part"
    async with httpx.AsyncClient(timeout=TIMEOUT, follow_redirects=False, headers={"User-Agent": USER_AGENT}) as client:
        for _ in range(MAX_REDIRECTS + 1):
            _check_host(url)
            async with client.stream("GET", url) as resp:
                if resp.is_redirect:
                    url = urljoin(url, resp.headers.get("location", ""))
                    continue
                if resp.status_code in (401, 403):
                    raise FetchError(400, "That link needs a sign-in. Make it public, or download the file and upload it")
                if resp.status_code >= 400:
                    raise FetchError(400, f"The link returned HTTP {resp.status_code}")
                ctype = resp.headers.get("content-type", "")
                if ctype.startswith("text/html"):
                    raise FetchError(415, "That link is a web page, not a video file. Use a direct link to an MP4, MOV or WebM")
                length = int(resp.headers.get("content-length") or 0)
                if length > max_bytes:
                    raise FetchError(413, f"The video is larger than {max_bytes // (1024 * 1024)} MB")
                name = _filename(url, resp)
                size = 0
                with tmp.open("wb") as fh:
                    async for chunk in resp.aiter_bytes(CHUNK):
                        size += len(chunk)
                        if size > max_bytes:
                            raise FetchError(413, f"The video is larger than {max_bytes // (1024 * 1024)} MB")
                        fh.write(chunk)
                break
        else:
            raise FetchError(400, "Too many redirects")

    ext = _ext_for(name, ctype) or media.container_ext(tmp)
    if ext is None:
        raise FetchError(415, "Only MP4, MOV or WebM videos are supported")
    if "." not in name:
        name = f"{name}.{ext}"
    dest = dest_dir / f"source.{ext}"
    tmp.rename(dest)
    return dest, name, ext, size
