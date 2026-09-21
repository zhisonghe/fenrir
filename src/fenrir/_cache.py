"""Download/cache helpers."""
import os
import urllib.request
from pathlib import Path


def cache_dir() -> Path:
    d = Path(os.environ.get("FENRIR_CACHE_DIR", Path.home() / ".cache" / "fenrir"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def download(url: str, refresh: bool = False) -> Path:
    """Download ``url`` into the cache (once) and return the local path."""
    path = cache_dir() / url.split("://", 1)[1].replace("/", "_")
    if refresh or not path.exists():
        tmp = path.with_suffix(path.suffix + ".part")
        req = urllib.request.Request(url, headers={"User-Agent": "fenrir/0.1"})
        with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
            f.write(r.read())
        tmp.replace(path)
    return path
