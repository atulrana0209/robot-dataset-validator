"""Automated validation checks. Each check returns a list of Findings."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .loader import Dataset, feature_names, feature_shape
from .registry import Embodiment, normalise_name

VECTOR_KEYS = ("observation.state", "action")
ERROR, WARNING, INFO = "error", "warning", "info"


@dataclass
class Finding:
    check: str
    severity: str
    message: str
    episode: int | None = None
    details: dict = field(default_factory=dict)


@dataclass
class Config:
    fps_tolerance: float = 0.02        # relative error allowed between declared and measured fps
    gap_factor: float = 1.5            # dt > gap_factor / fps counts as a gap
    jitter_warn: float = 0.25          # std(dt)/median(dt) above this -> warning
    limit_margin: float = 0.05         # fraction of range tolerated beyond limits
    limit_violation_fraction: float = 0.005
    rad_as_deg_threshold: float = 2 * math.pi * 1.25  # |x| above this in a 'rad' joint -> likely degrees


# ---------------------------------------------------------------- helpers
def episode_slices(ep: np.ndarray) -> list[tuple[int, int, int]]:
    """(episode_id, start, end) for each contiguous run of rows, preserving file order."""
    if len(ep) == 0:
        return []
    cuts = np.flatnonzero(np.diff(ep) != 0) + 1
    starts = np.r_[0, cuts]
    ends = np.r_[cuts, len(ep)]
    return [(int(ep[s]), int(s), int(e)) for s, e in zip(starts, ends)]


def _vector(ds: Dataset, key: str) -> np.ndarray | None:
    """2-D float array (rows x dims), or None if column missing / ragged."""
    if key not in ds.frames.columns:
        return None
    col = ds.frames[key].to_numpy()
    try:
        lens = {len(v) for v in col}
    except TypeError:  # scalar column -> 1-D feature
        return np.asarray(col, dtype=float).reshape(-1, 1)
    if len(lens) != 1:
        return None
    return np.vstack(col).astype(float)


def _joint_label(i: int, names: list[str] | None) -> str:
    return names[i] if names and i < len(names) else f"dim{i}"


# ---------------------------------------------------------------- checks
def check_structure(ds: Dataset, emb: Embodiment | None, cfg: Config) -> list[Finding]:
    out: list[Finding] = []
    f = ds.frames
    for col in ("timestamp", "episode_index"):
        if col not in f.columns:
            out.append(Finding("structure", ERROR, f"Required column '{col}' is missing"))
    if out:
        return out
    if len(f) == 0:
        return [Finding("structure", ERROR, "Dataset has zero frames")]
    runs = episode_slices(f["episode_index"].to_numpy())
    ids = [r[0] for r in runs]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        out.append(Finding("structure", ERROR, f"Episodes appear in several non-contiguous blocks: {dup[:10]}"))
    uniq = sorted(set(ids))
    missing = sorted(set(range(uniq[0], uniq[-1] + 1)) - set(uniq))
    if missing:
        out.append(Finding("structure", WARNING, f"Episode indices are not contiguous; missing {missing[:10]}"))
    if emb is None:
        out.append(Finding("structure", INFO, "No embodiment registry entry matched; embodiment checks skipped",
                           details={"robot_type": ds.robot_type}))
    return out


def check_timestamps(ds: Dataset, emb: Embodiment | None, cfg: Config) -> list[Finding]:
    out: list[Finding] = []
    f = ds.frames
    if "timestamp" not in f.columns or "episode_index" not in f.columns:
        return out
    ts = f["timestamp"].to_numpy(dtype=float)
    fidx = f["frame_index"].to_numpy() if "frame_index" in f.columns else None
    fps = ds.fps
    for ep, s, e in episode_slices(f["episode_index"].to_numpy()):
        t = ts[s:e]
        dt = np.diff(t)
        bad = np.flatnonzero(~(dt > 0))  # also catches NaN
        if bad.size:
            out.append(Finding("timestamps", ERROR,
                               f"Episode {ep}: {bad.size} non-increasing timestamp step(s)", ep,
                               {"first_bad_rows": (bad[:5] + s).tolist()}))
            continue
        if fps:
            gap_idx = np.flatnonzero(dt > cfg.gap_factor / fps)
            if gap_idx.size:
                dropped = int(np.sum(np.round(dt[gap_idx] * fps) - 1))
                out.append(Finding("timestamps", WARNING,
                                   f"Episode {ep}: {gap_idx.size} gap(s), ~{dropped} dropped frame(s)", ep,
                                   {"largest_gap_s": float(dt.max()), "expected_dt_s": 1 / fps}))
        if fidx is not None:
            step = np.diff(fidx[s:e])
            if np.any(step != 1):
                out.append(Finding("timestamps", WARNING,
                                   f"Episode {ep}: frame_index is not contiguous (+1 steps)", ep,
                                   {"bad_steps": int(np.sum(step != 1))}))
    return out


def check_sampling_rate(ds: Dataset, emb: Embodiment | None, cfg: Config) -> list[Finding]:
    out: list[Finding] = []
    f = ds.frames
    declared = ds.fps
    if not declared:
        return [Finding("sampling_rate", WARNING, "info.json declares no fps")]
    if "timestamp" not in f.columns or "episode_index" not in f.columns:
        return out
    ts = f["timestamp"].to_numpy(dtype=float)
    all_dt = []
    for ep, s, e in episode_slices(f["episode_index"].to_numpy()):
        dt = np.diff(ts[s:e])
        dt = dt[dt > 0]
        if dt.size:
            all_dt.append(dt)
            actual = 1.0 / float(np.median(dt))
            if abs(actual - declared) / declared > cfg.fps_tolerance:
                out.append(Finding("sampling_rate", ERROR,
                                   f"Episode {ep}: measured {actual:.2f} Hz vs declared {declared} Hz", ep))
    if all_dt:
        dts = np.concatenate(all_dt)
        med = float(np.median(dts))
        actual = 1.0 / med
        jitter = float(np.std(dts) / med)
        if jitter > cfg.jitter_warn:
            out.append(Finding("sampling_rate", WARNING, f"High timing jitter (std/median = {jitter:.2f})"))
        out.append(Finding("sampling_rate", INFO, f"Measured {actual:.2f} Hz (declared {declared} Hz)",
                           details={"measured_hz": actual, "declared_hz": declared, "jitter": jitter}))
    if emb and emb.fps and abs(emb.fps - declared) / emb.fps > cfg.fps_tolerance:
        out.append(Finding("sampling_rate", WARNING,
                           f"Declared fps {declared} differs from registry fps {emb.fps} for '{emb.name}'"))
    return out


def check_nan(ds: Dataset, emb: Embodiment | None, cfg: Config) -> list[Finding]:
    out: list[Finding] = []
    f = ds.frames
    eps = f["episode_index"].to_numpy() if "episode_index" in f.columns else np.zeros(len(f), int)
    if "timestamp" in f.columns:
        n = int((~np.isfinite(f["timestamp"].to_numpy(dtype=float))).sum())
        if n:
            out.append(Finding("nan_inf", ERROR, f"timestamp contains {n} NaN/inf value(s)"))
    for key in VECTOR_KEYS:
        X = _vector(ds, key)
        if X is None:
            continue
        bad = ~np.isfinite(X)
        if bad.any():
            names = feature_names(ds.info, key) or (emb.joint_names if emb else None)
            per_joint = {_joint_label(j, names): int(bad[:, j].sum()) for j in np.flatnonzero(bad.any(axis=0))}
            bad_eps = sorted({int(e) for e in eps[bad.any(axis=1)]})
            out.append(Finding("nan_inf", ERROR,
                               f"'{key}' has {int(bad.sum())} NaN/inf value(s) in episodes {bad_eps[:10]}",
                               details={"per_joint": per_joint}))
    return out


def check_dimensions(ds: Dataset, emb: Embodiment | None, cfg: Config) -> list[Finding]:
    out: list[Finding] = []
    for key in VECTOR_KEYS:
        if key not in ds.frames.columns:
            out.append(Finding("dimensions", WARNING, f"Column '{key}' not found"))
            continue
        col = ds.frames[key].to_numpy()
        try:
            lens = np.array([len(v) for v in col])
        except TypeError:
            lens = np.ones(len(col), dtype=int)
        uniq, counts = np.unique(lens, return_counts=True)
        if len(uniq) > 1:
            out.append(Finding("dimensions", ERROR, f"'{key}' has inconsistent vector lengths",
                               details={"length_counts": {int(u): int(c) for u, c in zip(uniq, counts)}}))
            continue
        dim = int(uniq[0])
        shape = feature_shape(ds.info, key)
        if shape and shape[0] != dim:
            out.append(Finding("dimensions", ERROR,
                               f"'{key}' has dim {dim} but info.json declares shape {shape}"))
        if emb and dim != emb.dof:
            out.append(Finding("dimensions", ERROR,
                               f"'{key}' has dim {dim} but embodiment '{emb.name}' expects {emb.dof}"))
        declared = feature_names(ds.info, key)
        if emb and declared:
            a = [normalise_name(n) for n in declared]
            b = [normalise_name(n) for n in emb.joint_names]
            if a != b:
                if sorted(a) == sorted(b):
                    out.append(Finding("dimensions", ERROR,
                                       f"'{key}' joint ORDER differs from registry '{emb.name}'",
                                       details={"dataset": declared, "registry": emb.joint_names}))
                else:
                    out.append(Finding("dimensions", WARNING,
                                       f"'{key}' joint names differ from registry '{emb.name}'",
                                       details={"dataset": declared, "registry": emb.joint_names}))
    return out


def check_units_and_limits(ds: Dataset, emb: Embodiment | None, cfg: Config) -> list[Finding]:
    out: list[Finding] = []
    if emb is None:
        return out
    for key in VECTOR_KEYS:
        X = _vector(ds, key)
        if X is None or X.shape[1] != emb.dof:
            continue  # dimension problems are reported by check_dimensions
        finite_X = X[np.isfinite(X)]
        vector_is_deg = bool(finite_X.size and np.max(np.abs(finite_X)) > cfg.rad_as_deg_threshold)
        for j, joint in enumerate(emb.joints):
            x = X[:, j]
            x = x[np.isfinite(x)]
            if x.size == 0:
                continue
            amax = float(np.max(np.abs(x)))
            flagged = False
            if joint.unit == "rad" and amax > cfg.rad_as_deg_threshold:
                out.append(Finding("units", ERROR,
                                   f"'{key}' joint '{joint.name}' is declared rad but max|x|={amax:.1f}: "
                                   "values look like DEGREES",
                                   details={"max_abs": amax, "registry_unit": "rad"}))
                flagged = True
            elif joint.unit == "deg" and not vector_is_deg and amax < 2 * math.pi and (joint.max - joint.min) > 8 * math.pi:
                out.append(Finding("units", WARNING,
                                   f"'{key}' joint '{joint.name}' is declared deg but max|x|={amax:.2f}: "
                                   "values may be RADIANS",
                                   details={"max_abs": amax, "registry_unit": "deg"}))
                flagged = True
            if flagged:
                continue
            margin = cfg.limit_margin * (joint.max - joint.min)
            frac = float(np.mean((x < joint.min - margin) | (x > joint.max + margin)))
            if frac > cfg.limit_violation_fraction:
                out.append(Finding("limits", WARNING,
                                   f"'{key}' joint '{joint.name}': {frac:.1%} of samples outside "
                                   f"[{joint.min}, {joint.max}] {joint.unit}",
                                   details={"fraction": frac, "min_seen": float(x.min()), "max_seen": float(x.max())}))
    return out


ALL_CHECKS: dict[str, Callable] = {
    "structure": check_structure,
    "timestamps": check_timestamps,
    "sampling_rate": check_sampling_rate,
    "nan_inf": check_nan,
    "dimensions": check_dimensions,
    "units_and_limits": check_units_and_limits,
}


def run_all(ds: Dataset, emb: Embodiment | None, cfg: Config | None = None) -> dict[str, list[Finding]]:
    cfg = cfg or Config()
    return {name: fn(ds, emb, cfg) for name, fn in ALL_CHECKS.items()}
