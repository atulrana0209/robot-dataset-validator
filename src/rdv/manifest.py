"""Dataset version manifest: content hashes that make a validated snapshot traceable."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .loader import Dataset
from .registry import Embodiment


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def build_manifest(ds: Dataset, report: dict, emb: Embodiment | None) -> dict:
    files = {}
    for sub in ("meta", "data"):
        for p in sorted((ds.root / sub).rglob("*")):
            if p.is_file():
                files[p.relative_to(ds.root).as_posix()] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
    # snapshot id depends only on content, so identical data => identical id
    snapshot = hashlib.sha256("\n".join(f"{k}:{v['sha256']}" for k, v in sorted(files.items())).encode()).hexdigest()
    return {
        "manifest_version": 1,
        "snapshot_id": snapshot,
        "source": ds.source,
        "hub_revision": ds.revision,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "validator_version": __version__,
        "robot_type": ds.robot_type,
        "fps": ds.fps,
        "episodes": report["dataset"]["episodes"],
        "frames": report["dataset"]["frames"],
        "embodiment": None if emb is None else {
            "name": emb.name,
            "registry_sha256": sha256_file(Path(emb.source_path)) if emb.source_path else None,
        },
        "validation": report["summary"],
        "files": files,
    }


def write_manifest(manifest: dict, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    p = out / "manifest.json"
    p.write_text(json.dumps(manifest, indent=2))
    return p
