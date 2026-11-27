import json

import pytest

from conftest import make_dataset, rewrite
from rdv.cli import main
from rdv.manifest import build_manifest
from rdv.loader import load
from rdv.registry import Registry, RegistryError, normalise_name
from rdv.checks import run_all
from rdv.report import build_report


def test_builtin_registry_loads_and_resolves_aliases():
    reg = Registry()
    assert reg.get("so101_follower").name == "so101"
    assert reg.get("ALOHA").dof == 14
    assert reg.get("nope") is None


def test_normalise_name():
    assert normalise_name("Shoulder-Pan.pos") == "shoulder_pan"
    assert normalise_name("main_shoulder_pan") == "shoulder_pan"
    assert normalise_name("follower_elbow_flex") == "elbow_flex"
    assert normalise_name("leader-wrist-roll") == "wrist_roll"


def test_invalid_registry_rejected(tmp_path):
    (tmp_path / "bad.yaml").write_text("name: x\njoints:\n  - {name: a, unit: furlongs, min: 0, max: 1}\n")
    with pytest.raises(RegistryError):
        Registry(tmp_path)


def test_manifest_is_deterministic_and_content_sensitive(tmp_path):
    root = make_dataset(tmp_path / "d")
    reg = Registry()

    def snap():
        ds = load(root)
        emb = reg.get(ds.robot_type)
        return build_manifest(ds, build_report(ds, emb, run_all(ds, emb)), emb)["snapshot_id"]

    a, b = snap(), snap()
    assert a == b
    rewrite(root, lambda df: df.__setitem__("timestamp", df["timestamp"] + 1))
    assert snap() != a


def test_cli_writes_all_outputs_and_exit_codes(tmp_path):
    good = make_dataset(tmp_path / "good")
    out = tmp_path / "out"
    assert main(["validate", str(good), "--out", str(out)]) == 0
    assert {p.name for p in out.iterdir()} == {"report.json", "report.html", "manifest.json"}
    assert json.loads((out / "report.json").read_text())["summary"]["status"] == "PASS"
    assert "<html" in (out / "report.html").read_text()

    bad = make_dataset(tmp_path / "bad")
    rewrite(bad, lambda df: df.__setitem__("timestamp", 0.0))  # all timestamps equal -> non-monotonic
    assert main(["validate", str(bad), "--out", str(tmp_path / "out2")]) == 1


def test_cli_missing_dataset_returns_2(tmp_path, capsys):
    (tmp_path / "empty").mkdir()
    assert main(["validate", str(tmp_path / "empty")]) == 2


def test_loader_ignores_auxiliary_parquet_files(tmp_path):
    root = make_dataset(tmp_path / "ds")
    # Simulate Hub auto-exported train split in data root
    aux = root / "data" / "train-00000-of-00001.parquet"
    import pandas as pd
    pd.DataFrame({"timestamp": [999.0], "episode_index": [99], "frame_index": [0]}).to_parquet(aux)
    # Update info.json to specify data_path as in LeRobot v2/v3
    info_path = root / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info["data_path"] = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
    info_path.write_text(json.dumps(info))

    ds = load(root)
    assert len(ds.data_files) == 1
    assert aux not in ds.data_files
    assert 99 not in ds.frames["episode_index"].values


def test_cli_autodetects_embodiment_from_source_name(tmp_path):
    root = make_dataset(tmp_path / "pusht", robot_type="unknown", dof=2, names=["motor_0", "motor_1"])
    out = tmp_path / "out_pusht"
    assert main(["validate", str(root), "--out", str(out)]) == 0
    report = json.loads((out / "report.json").read_text())
    assert report["embodiment"]["name"] == "pusht"
