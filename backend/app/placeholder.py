"""Build local header/metadata-only placeholders from remote model links. No weights are downloaded."""
import io
import json
import logging
import os
import re
import struct
import subprocess
import time
import zipfile
from pathlib import Path

import httpx

from . import config

log = logging.getLogger(__name__)
_ZIP_WEIGHTS = (".bin", ".pt", ".pth", ".ckpt", ".ptl", ".zip")


def get_range(url: str, start: int, end: int, token: str = "") -> bytes:
    if end < start:
        return b""
    expected = end - start + 1
    headers = {"Range": f"bytes={start}-{end}"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    for attempt in range(3):
        data = bytearray()
        try:
            with httpx.stream("GET", url, headers=headers,
                              follow_redirects=True, timeout=60) as r:
                if r.status_code != 206:  # never pull the whole file by accident
                    if r.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                        time.sleep(0.5 * (attempt + 1))
                        continue
                    raise RuntimeError(f"Range request not honoured: HTTP {r.status_code}")
                for chunk in r.iter_bytes():
                    data.extend(chunk)
                    if len(data) >= expected:
                        return bytes(data[:expected])
            return bytes(data)
        except httpx.HTTPError:
            if attempt == 2:
                raise
            time.sleep(0.5 * (attempt + 1))


def remote_size(url: str, token: str = "") -> int:
    """Ask the server for total byte size via Content-Range without downloading the file."""
    headers = {"Range": "bytes=0-0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    with httpx.stream("GET", url, headers=headers,
                      follow_redirects=True, timeout=60) as r:
        if r.status_code != 206:
            raise RuntimeError(f"Range request not honoured: HTTP {r.status_code}")
        cr = r.headers.get("Content-Range", "")
        if "/" in cr:
            total = cr.rsplit("/", 1)[1]
            if total.isdigit():
                return int(total)
    raise RuntimeError("Could not determine remote file size")


def fetch_header(url: str, fetch=get_range) -> bytes:
    size = struct.unpack("<Q", fetch(url, 0, 7))[0]
    if size <= 0 or (config.MAX_HEADER and size > config.MAX_HEADER):
        raise RuntimeError(f"Unusable header size: {size}")
    return fetch(url, 8, 7 + size)


def tensors(header: bytes) -> list[dict]:
    """Tensor entries of a header. The header is untrusted, so check its shape."""
    parsed = json.loads(header)
    if not isinstance(parsed, dict):
        raise RuntimeError("Bad safetensors header")
    entries = [v for k, v in parsed.items() if k != "__metadata__"]
    for v in entries:
        try:
            numbers = [*v["data_offsets"], *v["shape"]]
            ok = (len(v["data_offsets"]) == 2 and isinstance(v["dtype"], str)
                  and all(type(n) is int and n >= 0 for n in numbers))
        except (KeyError, TypeError):
            ok = False
        if not ok:
            raise RuntimeError("Bad tensor entry in safetensors header")
    return entries


def data_size(header: bytes) -> int:
    size = max((v["data_offsets"][1] for v in tensors(header)), default=0)
    if config.MAX_DATA and size > config.MAX_DATA:
        raise RuntimeError(f"Declared weight size is too large: {size}")
    return size


def write_placeholder(path: Path, header: bytes) -> Path:
    total = 8 + len(header) + data_size(header)
    return write_sparse(path, struct.pack("<Q", len(header)) + header, total)


def write_sparse(path: Path, start: bytes, total: int) -> Path:
    """A file of `total` bytes holding only its first bytes; the rest reads as zero."""
    path.write_bytes(start)
    if os.name == "nt":  # NTFS: keep the empty weight area off the disk
        subprocess.run(["fsutil", "sparse", "setflag", str(path)],
                       check=True, capture_output=True)
    with path.open("r+b") as f:
        f.truncate(total)
    return path


def safe_name(name: str) -> str:
    """Flatten a repo path into one harmless local file name."""
    flat = re.sub(r"[^A-Za-z0-9._-]", "_", name.replace("/", "__"))
    return flat.lstrip(".")[-150:] or "model.safetensors"


class _RemoteRangeStream(io.RawIOBase):
    """Seekable read-only stream backed by HTTP Range requests with a small block cache."""

    def __init__(self, url: str, size: int, fetch=get_range, block: int = 65536):
        self.url = url
        self.size = size
        self.fetch = fetch
        self.block = block
        self.pos = 0
        self.cache: dict[int, bytes] = {}

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            target = offset
        elif whence == io.SEEK_CUR:
            target = self.pos + offset
        elif whence == io.SEEK_END:
            target = self.size + offset
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        self.pos = max(0, min(target, self.size))
        return self.pos

    def tell(self) -> int:
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        if n is None or n < 0:
            n = self.size - self.pos
        end = min(self.size, self.pos + n)
        out = bytearray()
        while self.pos < end:
            blk = self.pos // self.block
            if blk not in self.cache:
                b_start = blk * self.block
                b_end = min(self.size - 1, b_start + self.block - 1)
                self.cache[blk] = self.fetch(self.url, b_start, b_end)
            chunk = self.cache[blk]
            off = self.pos % self.block
            take = min(len(chunk) - off, end - self.pos)
            if take <= 0:
                break
            out.extend(chunk[off:off + take])
            self.pos += take
        return bytes(out)


def fetch_zip_pickles(url: str, size: int, dest: Path, fetch=get_range) -> bool:
    """Extract only .pkl entries from a remote PyTorch ZIP checkpoint via Range requests."""
    stream = _RemoteRangeStream(url, size, fetch=fetch)
    with zipfile.ZipFile(stream, "r") as remote_zip:
        pkl_infos = [i for i in remote_zip.infolist()
                     if not i.is_dir() and i.filename.lower().endswith(".pkl")]
        if not pkl_infos:
            return False
        with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_STORED) as local_zip:
            for info in pkl_infos:
                local_zip.writestr(info.filename, remote_zip.read(info.filename))
    return True


def make_placeholders(data, folder: Path, url_for, fetch=get_range,
                      size_for=remote_size, token: str = "") -> dict:
    """One placeholder per weights file: {repo file name: (local path, header bytes)}.

    A file that cannot be read is left out; the report then warns about it.
    """
    if token and fetch is get_range:
        fetch = lambda u, s, e: get_range(u, s, e, token=token)
    if token and size_for is remote_size:
        size_for = lambda u: remote_size(u, token=token)
    made = {}
    for index, name in enumerate(data.safetensors[:config.MAX_SHARDS]):
        path = folder / f"{index}_{safe_name(name)}"
        try:
            header = fetch_header(url_for(data.model_id, name, data.sha), fetch)
            made[name] = (write_placeholder(path, header), header)
        except (RuntimeError, ValueError, OSError, struct.error,
                subprocess.CalledProcessError, httpx.HTTPError) as exc:
            log.warning("Skipped %s: %s", name, exc)
    # GGUF keeps its metadata at the start of the file, so the first bytes are enough.
    # The header bytes are None: the size report only counts safetensors.
    for index, name in enumerate(data.gguf[:config.MAX_SHARDS]):
        path = folder / f"g{index}_{safe_name(name)}"
        try:
            start = fetch(url_for(data.model_id, name, data.sha), 0,
                          config.GGUF_PREFIX - 1)
            total = max(data.sizes.get(name, 0), len(start))
            if config.MAX_DATA and total > config.MAX_DATA:
                raise RuntimeError(f"Declared file size is too large: {total}")
            made[name] = (write_sparse(path, start, total), None)
        except (RuntimeError, OSError, subprocess.CalledProcessError,
                httpx.HTTPError) as exc:
            log.warning("Skipped %s: %s", name, exc)
    # PyTorch ZIP checkpoints (.bin/.pt/.pth/.ckpt): fetch only .pkl entries via Range.
    zip_files = [f for f in data.files if f.lower().endswith(_ZIP_WEIGHTS)]
    for index, name in enumerate(zip_files[:config.MAX_SHARDS]):
        path = folder / f"p{index}_{safe_name(name)}"
        url = url_for(data.model_id, name, data.sha)
        try:
            size = data.sizes.get(name) or size_for(url)
            if fetch_zip_pickles(url, size, path, fetch=fetch):
                made[name] = (path, None)
        except (RuntimeError, ValueError, OSError, zipfile.BadZipFile,
                subprocess.CalledProcessError, httpx.HTTPError) as exc:
            log.warning("Skipped %s: %s", name, exc)
    return made
