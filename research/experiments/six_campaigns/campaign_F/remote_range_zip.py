"""List or extract selected ZIP members using HTTP byte ranges only.

This avoids downloading an entire multi-gigabyte QEC archive just to inspect or
retrieve a small member. The server must honor Range requests (HTTP 206).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from collections import OrderedDict
from pathlib import Path
from pathlib import PurePosixPath
from urllib.request import Request, urlopen
import zipfile


class RemoteRangeFile(io.RawIOBase):
    def __init__(self, url: str, size: int, block_size: int = 1024 * 1024, cache_blocks: int = 16):
        self.url, self.size, self.block_size = url, size, block_size
        self.cache_blocks = cache_blocks
        self.position = 0
        self.cache: OrderedDict[int, bytes] = OrderedDict()

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            new_position = offset
        elif whence == io.SEEK_CUR:
            new_position = self.position + offset
        elif whence == io.SEEK_END:
            new_position = self.size + offset
        else:
            raise ValueError("invalid whence")
        if new_position < 0:
            raise ValueError("negative seek position")
        self.position = min(new_position, self.size)
        return self.position

    def _block(self, index: int) -> bytes:
        if index in self.cache:
            self.cache.move_to_end(index)
            return self.cache[index]
        start = index * self.block_size
        end = min(self.size, start + self.block_size) - 1
        if start >= self.size:
            return b""
        request = Request(self.url, headers={"Range": f"bytes={start}-{end}"})
        with urlopen(request, timeout=120) as response:
            if response.status != 206:
                raise RuntimeError(f"server ignored Range request (HTTP {response.status}); refusing full download")
            content_range = response.headers.get("Content-Range", "")
            if not content_range.startswith(f"bytes {start}-"):
                raise RuntimeError(f"unexpected Content-Range: {content_range!r}")
            data = response.read()
        expected = end - start + 1
        if len(data) != expected:
            raise IOError(f"short range response: expected {expected} bytes, received {len(data)}")
        self.cache[index] = data
        self.cache.move_to_end(index)
        while len(self.cache) > self.cache_blocks:
            self.cache.popitem(last=False)
        return data

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            size = self.size - self.position
        size = min(size, self.size - self.position)
        if size <= 0:
            return b""
        parts = []
        remaining = size
        while remaining:
            block_index = self.position // self.block_size
            block = self._block(block_index)
            in_block = self.position % self.block_size
            take = min(remaining, len(block) - in_block)
            parts.append(block[in_block:in_block + take])
            self.position += take
            remaining -= take
        return b"".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", required=True, help="direct download URL for a ZIP archive")
    ap.add_argument("--size", required=True, type=int, help="archive size in bytes from the source record")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--extract", action="append", default=[], help="exact ZIP member name to extract; repeatable")
    ap.add_argument("--output", type=Path, default=None, help="local output path for selected member")
    ap.add_argument("--output-dir", type=Path, default=None,
                    help="directory for extracted members (uses their archive basenames)")
    args = ap.parse_args()

    with zipfile.ZipFile(RemoteRangeFile(args.url, args.size)) as archive:
        members = [{"name": info.filename, "file_size": info.file_size,
                    "compressed_size": info.compress_size, "crc32": f"{info.CRC:08x}",
                    "compression": info.compress_type}
                   for info in archive.infolist()]
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(json.dumps({"source_url": args.url, "archive_bytes": args.size,
                                             "member_count": len(members), "members": members}, indent=2),
                                 encoding="utf-8")
        if args.extract:
            if args.output is None and args.output_dir is None:
                ap.error("--output or --output-dir is required with --extract")
            if args.output is not None and len(args.extract) != 1:
                ap.error("--output can be used with exactly one --extract; use --output-dir for several")
            extracted = []
            for member in args.extract:
                try:
                    info = archive.getinfo(member)
                except KeyError as exc:
                    raise SystemExit(f"ZIP member not found: {member}") from exc
                archive_parts = PurePosixPath(info.filename).parts
                relative_parts = archive_parts[1:] if len(archive_parts) > 1 else archive_parts
                destination_path = args.output if args.output is not None else args.output_dir.joinpath(*relative_parts)
                destination_path.parent.mkdir(parents=True, exist_ok=True)
                digest = hashlib.sha256()
                with archive.open(info) as source, destination_path.open("wb") as destination:
                    while chunk := source.read(1024 * 1024):
                        digest.update(chunk)
                        destination.write(chunk)
                extracted.append({"member": info.filename, "bytes": info.file_size,
                                  "sha256": digest.hexdigest(), "output": str(destination_path.resolve())})
            print(json.dumps({"extracted": extracted}, indent=2))
        else:
            for item in members:
                print(f"{item['file_size']:>12} {item['compressed_size']:>12} {item['name']}")


if __name__ == "__main__":
    main()
