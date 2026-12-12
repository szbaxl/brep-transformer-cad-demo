"""Bounded HTTP range access to official archives; no full-archive fallback."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import urllib.request
import zipfile

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ARCHIVES = {
    "reconstruction": "https://fusion-360-gallery-dataset.s3.us-west-2.amazonaws.com/reconstruction/r1.0.1/r1.0.1.zip",
    "segmentation": "https://fusion-360-gallery-dataset.s3.us-west-2.amazonaws.com/segmentation/s2.0.1/s2.0.1.zip",
}


def session() -> requests.Session:
    s = requests.Session()
    s.trust_env = False
    s.proxies.update(
        {k: v for k, v in urllib.request.getproxies().items() if k in ("http", "https")}
    )
    s.mount("https://", HTTPAdapter(max_retries=Retry(total=3, backoff_factor=1)))
    return s


class RangeReader(io.RawIOBase):
    """Seekable archive reader, limited to 32 MiB per request and 128 MiB total."""

    def __init__(self, url: str, budget: int = 128 * 2**20):
        self.url, self.http, self.pos = url, session(), 0
        self.transferred, self.budget = 0, budget
        r = self.http.get(url, headers={"Range": "bytes=0-0"}, stream=True, timeout=40)
        if r.status_code != 206:
            r.close()
            raise RuntimeError(
                "Server does not support bounded Range requests; full download refused"
            )
        self.size = int(r.headers["Content-Range"].split("/")[-1])
        r.close()

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (
            offset
            if whence == 0
            else self.pos + offset if whence == 1 else self.size + offset
        )
        return self.pos

    def read(self, n=-1):
        n = self.size - self.pos if n < 0 else min(n, self.size - self.pos)
        if n <= 0:
            return b""
        if n > 32 * 2**20 or self.transferred + n > self.budget:
            raise RuntimeError("Sample download byte budget exceeded")
        start = self.pos
        r = self.http.get(
            self.url,
            headers={"Range": f"bytes={start}-{start+n-1}"},
            stream=True,
            timeout=60,
        )
        try:
            if r.status_code != 206 or not r.headers.get(
                "Content-Range", ""
            ).startswith(f"bytes {start}-"):
                raise RuntimeError(
                    "Unexpected range response; archive download stopped"
                )
            data = r.raw.read(n + 1)
            if len(data) != n:
                raise RuntimeError(f"Short or oversized response: {len(data)} != {n}")
        finally:
            r.close()
        self.pos += n
        self.transferred += n
        return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=ARCHIVES, default="reconstruction")
    p.add_argument("--limit", type=int, default=8)
    p.add_argument("--output", type=Path, default=Path("data/raw"))
    p.add_argument("--list-only", action="store_true")
    a = p.parse_args()
    if not 1 <= a.limit <= 512:
        p.error("limit must be 1..512")
    a.output.mkdir(parents=True, exist_ok=True)
    reader = RangeReader(ARCHIVES[a.dataset])
    with zipfile.ZipFile(reader) as archive:
        names = archive.namelist()
        (a.output / f"{a.dataset}_index.json").write_text(
            json.dumps(names), encoding="utf-8"
        )
        print(
            json.dumps(
                {
                    "archive_bytes": reader.size,
                    "members": len(names),
                    "first_members": names[:20],
                }
            ),
            flush=True,
        )
        if a.list_only:
            return
        if a.dataset == "reconstruction":
            selected = sorted(
                n
                for n in names
                if n.endswith(".json") and Path(n).name != "train_test.json"
            )[: a.limit]
            wanted = [
                n
                for n in names
                if n in selected
                or (
                    n.endswith((".step", ".obj"))
                    and n.rsplit(".", 1)[0] + ".json" in selected
                )
            ]
        else:
            selected = sorted(n for n in names if n.endswith(".step"))[: a.limit]
            stems = {Path(n).stem for n in selected}
            wanted = [
                n
                for n in names
                if Path(n).stem in stems
                and n.endswith((".step", ".seg", ".obj", ".fidx", ".json"))
            ]
        manifest = []
        for name in wanted:
            rel = Path(name)
            if rel.is_absolute() or rel.drive or ".." in rel.parts:
                raise ValueError("Unsafe archive member")
            if archive.getinfo(name).file_size > 32 * 2**20:
                raise ValueError(
                    "Archive member exceeds the 32 MiB uncompressed sample limit"
                )
            target = a.output / a.dataset / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            content = archive.read(name)
            target.write_bytes(content)
            manifest.append(
                {
                    "member": name,
                    "bytes": len(content),
                    "sha256": hashlib.sha256(content).hexdigest(),
                }
            )
            print(name, len(content), flush=True)
    (a.output / f"{a.dataset}_manifest.json").write_text(
        json.dumps(
            {
                "source": ARCHIVES[a.dataset],
                "transferred_bytes": reader.transferred,
                "files": manifest,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
