"""Command line interface:  rdv validate <repo_id|path> [options]"""
from __future__ import annotations

import argparse
import sys

from .checks import Config, run_all
from .loader import LoadError, load
from .manifest import build_manifest, write_manifest
from .registry import Registry
from .report import build_report, write_reports


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="rdv", description="Validate LeRobot-format robotics datasets")
    sub = p.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate", help="validate a dataset (local path or Hub repo id)")
    v.add_argument("source")
    v.add_argument("--revision")
    v.add_argument("--embodiment", help="registry name; default: auto-detect from info.json robot_type")
    v.add_argument("--registry-dir")
    v.add_argument("--out", default="rdv_out")
    v.add_argument("--fail-on", choices=["error", "warning"], default="error")
    v.add_argument("--fps-tolerance", type=float, default=Config.fps_tolerance)
    l = sub.add_parser("list-embodiments")
    l.add_argument("--registry-dir")
    a = p.parse_args(argv)

    reg = Registry(a.registry_dir)
    if a.cmd == "list-embodiments":
        for e in reg.embodiments.values():
            print(f"{e.name}\t{e.dof} joints\taliases={e.aliases}")
        return 0

    try:
        ds = load(a.source, a.revision)
    except LoadError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    emb = reg.get(a.embodiment) if a.embodiment else reg.get(ds.robot_type)
    if emb is None and not a.embodiment and ds.source:
        from pathlib import Path
        src_name = Path(ds.source).name.lower()
        emb = reg.get(src_name)
    if a.embodiment and emb is None:
        print(f"error: embodiment '{a.embodiment}' not in registry ({reg.names()})", file=sys.stderr)
        return 2
    results = run_all(ds, emb, Config(fps_tolerance=a.fps_tolerance))
    report = build_report(ds, emb, results)
    jp, hp = write_reports(report, a.out)
    mp = write_manifest(build_manifest(ds, report, emb), a.out)
    s = report["summary"]
    print(f"{s['status']}: {s['errors']} errors, {s['warnings']} warnings  ->  {jp}, {hp}, {mp}")
    if s["errors"] or (a.fail_on == "warning" and s["warnings"]):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
