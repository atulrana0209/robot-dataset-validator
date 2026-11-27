import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def make_dataset(root: Path, *, episodes=3, length=60, fps=30, robot_type="so101", dof=6,
                 amplitude=40.0, names=None, declared_shape=None):
    """Write a tiny LeRobot-style dataset (v3-like layout) with clean sinusoidal data."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "meta").mkdir(exist_ok=True)
    (root / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    rows = []
    for ep in range(episodes):
        for i in range(length):
            t = i / fps
            state = [amplitude * np.sin(t + k) for k in range(dof)]
            rows.append({"timestamp": np.float32(t), "frame_index": i, "episode_index": ep,
                         "index": ep * length + i, "observation.state": state, "action": list(state)})
    pd.DataFrame(rows).to_parquet(root / "data" / "chunk-000" / "file-000.parquet")
    feat = {"observation.state": {"dtype": "float32", "shape": [declared_shape or dof], "names": names},
            "action": {"dtype": "float32", "shape": [declared_shape or dof], "names": names}}
    (root / "meta" / "info.json").write_text(json.dumps(
        {"codebase_version": "v3.0", "robot_type": robot_type, "fps": fps, "features": feat}))
    return root


def rewrite(root: Path, fn):
    """Load the parquet, apply fn(df) -> df, write back."""
    p = root / "data" / "chunk-000" / "file-000.parquet"
    df = pd.read_parquet(p)
    res = fn(df)
    if res is not None:
        df = res
    df.to_parquet(p)


@pytest.fixture
def clean(tmp_path):
    return make_dataset(tmp_path / "clean")
