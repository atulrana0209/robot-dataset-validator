import numpy as np

from conftest import make_dataset, rewrite
from rdv.checks import Config, run_all
from rdv.loader import load
from rdv.registry import Registry

REG = Registry()


def run(root, embodiment=None):
    ds = load(root)
    return run_all(ds, REG.get(embodiment or ds.robot_type), Config())


def errors(results, check):
    return [f for f in results[check] if f.severity == "error"]


def warnings(results, check):
    return [f for f in results[check] if f.severity == "warning"]


def test_clean_dataset_has_no_errors_or_warnings(clean):
    res = run(clean)
    assert all(f.severity == "info" for fs in res.values() for f in fs)


def test_non_monotonic_timestamps(clean):
    def bad(df):
        df.loc[10, "timestamp"] = df.loc[9, "timestamp"]  # duplicate -> dt == 0
    rewrite(clean, bad)
    assert len(errors(run(clean), "timestamps")) == 1


def test_gap_reports_dropped_frames(clean):
    def gap(df):
        return df.drop(index=[20, 21, 22]).reset_index(drop=True)  # remove 3 frames from episode 0
    rewrite(clean, gap)
    w = warnings(run(clean), "timestamps")
    assert any("gap" in f.message and "3 dropped" in f.message for f in w)


def test_declared_vs_actual_sampling_rate(tmp_path):
    root = make_dataset(tmp_path / "d", fps=30)
    rewrite(root, lambda df: df.__setitem__("timestamp", (df["timestamp"] * 2).astype("float32")))  # now ~15 Hz
    errs = errors(run(root), "sampling_rate")
    assert errs and "declared 30" in errs[0].message


def test_nan_detected_with_joint_name(tmp_path):
    root = make_dataset(tmp_path / "d", names=["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos",
                                               "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"])
    def inject(df):
        v = np.array(df.loc[5, "observation.state"], dtype=float)
        v[2] = np.nan
        df.at[5, "observation.state"] = v
    rewrite(root, inject)
    errs = errors(run(root), "nan_inf")
    assert errs and errs[0].details["per_joint"] == {"elbow_flex.pos": 1}


def test_degrees_in_radian_embodiment_is_flagged(tmp_path):
    root = make_dataset(tmp_path / "d", robot_type="aloha", dof=14, fps=50, amplitude=90.0)  # degrees!
    errs = errors(run(root), "units_and_limits")
    assert errs and "DEGREES" in errs[0].message


def test_radians_in_degree_embodiment_is_warned(tmp_path):
    root = make_dataset(tmp_path / "d", amplitude=1.0)  # so101 is 'deg', values ~1 rad
    w = warnings(run(root), "units_and_limits")
    assert w and "RADIANS" in w[0].message


def test_wrong_dimension_vs_embodiment(tmp_path):
    root = make_dataset(tmp_path / "d", robot_type="so101", dof=7)
    errs = errors(run(root), "dimensions")
    assert any("expects 6" in f.message for f in errs)


def test_info_shape_mismatch(tmp_path):
    root = make_dataset(tmp_path / "d", declared_shape=5)
    assert any("declares shape" in f.message for f in errors(run(root), "dimensions"))


def test_ragged_vectors(clean):
    def ragged(df):
        df.at[3, "action"] = [0.0, 1.0]
    rewrite(clean, ragged)
    assert any("inconsistent" in f.message for f in errors(run(clean), "dimensions"))


def test_joint_order_mismatch(tmp_path):
    swapped = ["shoulder_lift", "shoulder_pan", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    root = make_dataset(tmp_path / "d", names=swapped)
    assert any("ORDER" in f.message for f in errors(run(root), "dimensions"))


def test_unknown_embodiment_skips_embodiment_checks(tmp_path):
    root = make_dataset(tmp_path / "d", robot_type="mystery_bot")
    res = run(root)
    assert any("No embodiment registry" in f.message for f in res["structure"])
    assert not errors(res, "units_and_limits")


def test_prefixed_joint_names_normalised(tmp_path):
    prefixed = ["main_shoulder_pan", "main_shoulder_lift", "main_elbow_flex",
                "main_wrist_flex", "main_wrist_roll", "main_gripper"]
    root = make_dataset(tmp_path / "d", names=prefixed)
    res = run(root)
    assert not any("differ from registry" in f.message for f in warnings(res, "dimensions"))


def test_small_movement_gripper_not_flagged_as_radians_when_arm_is_deg(tmp_path):
    root = make_dataset(tmp_path / "d", amplitude=50.0)
    # Set joint 5 (gripper) to small values (e.g. 1.5 deg) while arm operates at ~50 deg
    def dampen_gripper(df):
        for col in ("observation.state", "action"):
            vecs = [list(v) for v in df[col]]
            for v in vecs:
                v[5] = 1.5
            df[col] = vecs
    rewrite(root, dampen_gripper)
    res = run(root)
    # Gripper should not be warned as RADIANS because the vector is already confirmed to be degrees
    assert not any("RADIANS" in f.message for f in warnings(res, "units_and_limits"))


def test_action_state_consistency_flags_wild_deviation(clean):
    def corrupt_action(df):
        actions = [list(v) for v in df["action"]]
        actions[10][0] = 9999.0  # wild spike far beyond joint span
        df["action"] = actions
    rewrite(clean, corrupt_action)
    res = run(clean)
    errs = errors(res, "action_state_consistency")
    assert errs and any("wildly out of range" in f.message for f in errs)


def test_action_state_consistency_flags_abnormal_lag(clean):
    # Shift state so it severely leads action by 8 frames
    def shift_state(df):
        states = [list(v) for v in df["observation.state"]]
        # Roll states backward so state occurs earlier
        shifted = states[8:] + states[:8]
        df["observation.state"] = shifted
    rewrite(clean, shift_state)
    res = run(clean)
    w = warnings(res, "action_state_consistency")
    assert any("abnormal action/state lag" in f.message for f in w)


def test_video_frames_metadata_mismatch_detected(tmp_path):
    root = make_dataset(tmp_path / "vids")
    # Add video feature
    info_path = root / "meta" / "info.json"
    import json
    info = json.loads(info_path.read_text())
    info["features"]["observation.images.wrist"] = {"dtype": "video"}
    info_path.write_text(json.dumps(info))
    # Write meta/episodes.jsonl with mismatched length
    episodes_meta = root / "meta" / "episodes.jsonl"
    episodes_meta.write_text('{"episode_index": 0, "length": 999}\n{"episode_index": 1, "length": 60}\n')
    res = run(root)
    errs = errors(res, "video_frames")
    assert any("metadata frame count (999) != data rows (60)" in f.message for f in errs)
