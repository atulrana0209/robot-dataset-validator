"""Load a LeRobot-format dataset from a local folder or the Hugging Face Hub."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

WANTED_COLUMNS = ["timestamp", "frame_index", "episode_index", "index", "observation.state", "action"]


class LoadError(RuntimeError):
    pass


@dataclass
class Dataset:
    root: Path
    source: str
    revision: str | None
    info: dict
    frames: pd.DataFrame
    data_files: list[Path]

    @property
    def fps(self) -> float | None:
        return self.info.get("fps")

    @property
    def robot_type(self) -> str | None:
        return self.info.get("robot_type")


def feature_names(info: dict, key: str) -> list[str] | None:
    """LeRobot stores names as a list, or a dict like {'motors': [...]}, or None."""
    names = (info.get("features", {}).get(key) or {}).get("names")
    if isinstance(names, dict):
        names = next(iter(names.values()), None)
    return list(names) if isinstance(names, list) else None


def feature_shape(info: dict, key: str) -> list[int] | None:
    shape = (info.get("features", {}).get(key) or {}).get("shape")
    return list(shape) if shape else None


def _download(repo_id: str, revision: str | None) -> tuple[Path, str | None]:
    try:
        from huggingface_hub import HfApi, snapshot_download
    except ImportError as e:  # pragma: no cover
        raise LoadError("Install Hub support: pip install 'robot-dataset-validator[hub]'") from e
    path = snapshot_download(
        repo_id=repo_id, repo_type="dataset", revision=revision,
        allow_patterns=["meta/*", "data/**"],
    )
    try:
        sha = HfApi().dataset_info(repo_id, revision=revision).sha
    except Exception:  # offline / rate-limited: fall back to the snapshot folder name
        sha = Path(path).name
    return Path(path), sha


def find_data_files(root: Path, info: dict) -> list[Path]:
    """Find parquet data files matching info.json data_path or chunk hierarchy, avoiding auxiliary files."""
    data_path = info.get("data_path")
    if data_path:
        pattern = re.sub(r"\{[^}]+\}", "*", data_path)
        files = sorted(root.glob(pattern))
        if files:
            return files
    # Try chunk directory if present
    chunk_files = sorted((root / "data").glob("chunk-*/*.parquet"))
    if chunk_files:
        return chunk_files
    return sorted((root / "data").rglob("*.parquet"))


def load(source: str | Path, revision: str | None = None, max_episodes: int | None = None) -> Dataset:
    """`source` is a local dataset folder or a Hub repo id such as 'lerobot/pusht'."""
    src = str(source)
    if Path(src).exists():
        root, rev = Path(src).resolve(), revision
    else:
        root, rev = _download(src, revision)

    info_path = root / "meta" / "info.json"
    if not info_path.exists():
        raise LoadError(f"{info_path} not found - not a LeRobot dataset folder?")
    info = json.loads(info_path.read_text())

    files = find_data_files(root, info)
    if not files:
        raise LoadError(f"No parquet files under {root / 'data'}")

    try:
        from tqdm import tqdm
        file_iter = tqdm(files, desc=f"Loading {Path(src).name}", unit="file", leave=False) if len(files) > 1 else files
    except ImportError:
        file_iter = files

    parts = []
    seen_episodes: set[int] = set()
    for f in file_iter:
        cols = [c for c in WANTED_COLUMNS if c in pq.read_schema(f).names]
        df_part = pq.read_table(f, columns=cols).to_pandas()
        if max_episodes is not None and "episode_index" in df_part.columns:
            part_eps = df_part["episode_index"].unique()
            remaining_quota = max_episodes - len(seen_episodes)
            allowed = set(part_eps[:remaining_quota]) | seen_episodes
            df_part = df_part[df_part["episode_index"].isin(allowed)]
            seen_episodes.update(df_part["episode_index"].unique())
            parts.append(df_part)
            if len(seen_episodes) >= max_episodes:
                break
        else:
            parts.append(df_part)

    frames = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=WANTED_COLUMNS)
    return Dataset(root=root, source=src, revision=rev, info=info, frames=frames, data_files=files)
