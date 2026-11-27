# robot-dataset-validator

Validates robotics datasets in the [LeRobot](https://github.com/huggingface/lerobot) format and produces a
machine-readable **report**, a human-readable **HTML report**, and a **version manifest** (content hashes) so every
dataset snapshot you train on is traceable.

## Why
Robot-learning data from different sources disagrees about timestamps, sampling rates, units (deg vs rad),
joint order and vector sizes. Silent mismatches corrupt training and make evaluation irreproducible.
This tool catches them before a dataset is released.

## Install
```bash
pip install -e ".[dev]"        # core + tests
pip install -e ".[hub]"        # adds huggingface_hub to validate Hub datasets by repo id
```

## Usage
```bash
rdv validate lerobot/pusht --out reports/pusht          # Hub repo id (needs [hub] extra + internet)
rdv validate ./my_dataset --embodiment so101            # local folder, explicit embodiment
rdv validate ./my_dataset --fail-on warning             # stricter exit code for CI
rdv list-embodiments
```
Outputs in `--out`: `report.json`, `report.html`, `manifest.json`. Exit code: `0` ok, `1` findings at/above the
`--fail-on` level, `2` load/usage error.

## Checks
| Check | What it catches |
|---|---|
| structure | missing columns, non-contiguous / missing episodes, no registry match |
| timestamps | non-increasing timestamps, gaps and estimated dropped frames, non-contiguous `frame_index` |
| sampling_rate | measured Hz vs `fps` in `info.json` (per episode), timing jitter, registry fps mismatch |
| nan_inf | NaN/inf in timestamps, state, action (reported per joint) |
| dimensions | ragged vectors, shape vs `info.json`, dim vs embodiment, joint name/**order** vs registry |
| units_and_limits | degrees in a `rad` joint (and the reverse), samples outside joint limits |

## Embodiment registry
One YAML per robot in `src/rdv/registry/` (or pass `--registry-dir`):
```yaml
name: so101
aliases: [so101_follower, so100]     # matched against info.json "robot_type"
fps: 30
frames: {base: base_link}
joints:
  - {name: shoulder_pan, unit: deg, min: -180, max: 180}
```
**The shipped limits are placeholders** - replace them with calibration/datasheet values for your hardware.

## Design notes
- The snapshot id in `manifest.json` is a SHA-256 over all `meta/` and `data/` files, so identical content gives the
  identical id and any edit changes it.
- Unit detection is heuristic (magnitude-based). A degree joint that barely moves can look like radians, so that
  case is a *warning*, while degrees in a radian joint is an *error*.
- Videos are not hashed or decoded; only `meta/` and `data/` are read.

## Tests
```bash
pytest -q
```
Tests build tiny synthetic datasets and inject one fault at a time (duplicate timestamp, dropped frames, 2x time
stretch, NaN, degrees-as-radians, wrong dim, swapped joints, ...).

## Limitations / roadmap
- Tested on synthetic LeRobot-style fixtures; run it on real Hub datasets and adjust thresholds per dataset.
- Next: video/frame-count consistency, action-vs-state delta sanity (teleop lag), parallel validation of many repos,
  coordinate-frame checks using the registry `frames` field, CI (GitHub Actions).
