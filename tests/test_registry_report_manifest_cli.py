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
