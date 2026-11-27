# Real Dataset Finding Triage Report

This document details the triage and classification of all errors, warnings, and heuristics issues discovered when evaluating `rdv` against real public robotics datasets from the Hugging Face Hub.

Each issue is classified into:
- **(a) REAL data issue**: Legitimate defect or corruption in the underlying robotics dataset.
- **(b) FALSE POSITIVE caused by tool**: Bug or flawed heuristic in `rdv`'s loader or validation logic.
- **(c) Registry problem**: Incorrect placeholder limits, missing aliases, or mismatch in joint naming in embodiment registry YAMLs.

---

## Triage Classification Table

| Dataset | Check | Severity | Raw Finding / Observation | Evidence & Values Seen | Classification | Resolution / Fix |
|---|---|---|---|---|---|---|
| `pdd46465/so100_test` | `structure` | ERROR | `Episodes appear in several non-contiguous blocks: [0, 1]` | File glob `data/**/*.parquet` loaded both `chunk-000/episode_000000.parquet` (596 rows) & `episode_000001.parquet` (659 rows) AND `data/train-00000-of-00001.parquet` (816 rows), creating duplicate episode slices [0, 1, 0, 1] with 2071 rows vs 1255 true rows. | **(b) FALSE POSITIVE (Tool Loader)** | Updated `loader.py` to respect `data_path` pattern from `meta/info.json` and chunk directory hierarchy, ignoring auxiliary Hub-exported train parquets. |
| `lerobot/pusht` | `structure` | INFO | `No embodiment registry entry matched; embodiment checks skipped (robot_type: unknown)` | `lerobot/pusht` `meta/info.json` defines `"robot_type": "unknown"`, causing `reg.get(ds.robot_type)` to return `None`. | **(b) FALSE POSITIVE (Tool CLI)** | Added fallback in `cli.py` to auto-detect embodiment from dataset repository name/path (`pusht` matched `lerobot/pusht`) when `robot_type` is unknown or unspecified. |
| `lerobot/pusht` | `dimensions` | WARNING | `'observation.state' joint names differ from registry 'pusht'` | `lerobot/pusht` `meta/info.json` features define names `["motor_0", "motor_1"]`, while placeholder `pusht.yaml` specified `["x", "y"]`. | **(c) Registry Problem** | Updated `pusht.yaml` joint names to `motor_0` and `motor_1` (documenting they map to 2D agent pixel positions on the 512x512 canvas). |
| `kaiserbuffle/so101_test` | `dimensions` | WARNING | `'observation.state' joint names differ from registry 'so101'` | Features declare `['main_shoulder_pan', 'main_shoulder_lift', 'main_elbow_flex', 'main_wrist_flex', 'main_wrist_roll', 'main_gripper']`, while registry had `['shoulder_pan', ...]` without the `main_` single-arm namespace prefix. | **(b) FALSE POSITIVE (Tool Normaliser)** | Extended `normalise_name()` in `registry.py` to strip single-arm namespace prefixes `^(main|follower|leader)_` alongside existing `.pos`/`.vel`/`.torque` suffix stripping. |
| `pdd46465/so100_test` | `dimensions` | WARNING | `'observation.state' joint names differ from registry 'so101'` | Identical single-arm `main_` prefix in LeRobot recording pipeline. | **(b) FALSE POSITIVE (Tool Normaliser)** | Resolved by prefix stripping in `normalise_name()`. |
| `Towa25/so101_camera_calibration_apriltag` | `units` | WARNING | `'observation.state' joint 'gripper' is declared deg but max\|x\|=1.97: values may be RADIANS` | Gripper was kept nearly stationary (opening ~1.97°) during AprilTag camera calibration, while arm joints were at 50.3° and 104.2°. Heuristic triggered solely because `amax < 2*pi`. | **(b) FALSE POSITIVE (Tool Heuristic)** | Updated `check_units_and_limits` to verify whether the vector already operates in degrees (`max|X| > rad_as_deg_threshold`). If the arm is confirmed in degrees, a stationary/small-motion joint is not flagged as radians. |
| `BasedLukas/so101_test_2` | `limits` | WARNING | `'observation.state' joint 'shoulder_lift': 27.7% of samples outside [-180.0, 180.0] deg` (action: 46.2%) | In episode 0 & 1, `shoulder_lift` reached max 198.9° (state) and 201.27° (action) due to Feetech STS3215 calibrated zero offset. Registry had placeholder `[-180, 180]`. | **(c) Registry Problem** | Feetech STS3215 magnetic servos support 360° rotation. Adjusted `shoulder_lift` limit to `[-180.0, 215.0]` deg with observed citation and hardware reference in `so101.yaml`. |
| `BasedLukas/so101_test_6` | `sampling_rate` | WARNING | `Declared fps 60 differs from registry fps 30 for 'so101'` | Dataset declared 60 Hz and measured 60.00 Hz (dt = 0.01667 s). Perfectly self-consistent data; warning occurred because `so101.yaml` had hardcoded `fps: 30`. | **(a) REAL Config Variation / (c) Registry Limitation** | SO-ARM100 can be recorded at 30 Hz or 60 Hz. The registry's single `fps` field does not accommodate multiple valid camera/teleoperation sampling rates. |
| `lerobot/aloha_static_coffee` | `limits` | N/A (PASS) | All 14 joints within placeholder `[-pi, pi]` | Observed ranges: shoulder in `[-0.969, 0.396]` rad, elbow in `[0.107, 1.304]` rad, grippers in `[-0.053, 0.950]`. Registry previously had uniform `[-3.14159, 3.14159]` placeholders. | **(c) Registry Problem** | Updated `aloha.yaml` with official Interbotix ViperX 300 URDF joint limits and observed gripper ranges. |

---

## Detailed Evidence and Root Cause Analysis

### 1. Parquet Duplication on Hugging Face Datasets (`pdd46465/so100_test`)
When datasets are uploaded or converted on Hugging Face, the Hub often places a merged `data/train-00000-of-00001.parquet` directly in the `data/` directory, in addition to the LeRobot standard `data/chunk-000/episode_*.parquet`.
Calling `(root / "data").rglob("*.parquet")` loaded both:
- `data/chunk-000/episode_000000.parquet` (596 frames, ep 0)
- `data/chunk-000/episode_000001.parquet` (659 frames, ep 1)
- `data/train-00000-of-00001.parquet` (816 frames, overlapping ep 0 & 1)
Total concatenated rows became 2,071 instead of the declared 1,255 rows in `meta/info.json`. This triggered a false-positive structure error:
`Episodes appear in several non-contiguous blocks: [0, 1]`
**Fix:** The loader now parses `meta/info.json`'s `data_path` field (e.g., `"data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"`), converting format placeholders to a glob pattern, and falls back to `chunk-*/*.parquet`.

### 2. Single-Arm Namespace Prefixes (`kaiserbuffle/so101_test`, `pdd46465/so100_test`)
In LeRobot telemetry configurations, single-arm setups designate motors with namespaces such as `main_shoulder_pan` or `follower_shoulder_pan`.
Previously, `normalise_name()` only stripped suffixes (`.pos`, `.vel`, `.torque`).
**Fix:** Added prefix stripping for `^(main|follower|leader)_`.

### 3. False Positive Radian Detection on Stationary Joints (`Towa25/so101_camera_calibration_apriltag`)
The radian heuristic previously checked each joint independently:
```python
elif joint.unit == "deg" and amax < 2 * math.pi and (joint.max - joint.min) > 8 * math.pi:
    out.append(Finding("units", WARNING, "... values may be RADIANS"))
```
In `Towa25/so101_camera_calibration_apriltag`, joint 0 was at 50.3° and joint 1 was at 104.2°, clearly establishing that angles are recorded in degrees. However, joint 5 (gripper) only moved up to 1.97° during camera calibration. Because 1.97 < 6.28, the check falsely reported that joint 5 might be in radians.
**Fix:** We check if the vector overall has any joint with `|x| > rad_as_deg_threshold`. If the vector is already confirmed degrees, small-displacement joints are not warned.

### 4. Hardware Calibration vs Ideal Joint Limits (`BasedLukas/so101_test_2`)
The SO-100 uses Feetech STS3215 magnetic servos capable of 360° position control. When homing calibrations are set, the arm's physical range for `shoulder_lift` routinely spans from -104° up to +201.3° (which exceeded the initial ±180° placeholder limit).
**Fix:** Updated `so101.yaml` to allow calibrated shoulder lift up to 215° and elbow flex up to 195°, with links to the official URDF and hardware documentation.
