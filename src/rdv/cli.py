"""Command line interface:  rdv validate <repo_id|path> [options]"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .checks import Config, run_all
from .loader import LoadError, load
from .manifest import build_manifest, write_manifest
from .registry import Registry
from .report import build_report, write_reports


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="rdv", description="Validate LeRobot-format robotics datasets")
    sub = p.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate", help="validate a dataset (local path or Hub repo id)")
    v.add_argument("source", nargs="+", help="one or more datasets (local path or Hub repo id)")
    v.add_argument("--revision")
    v.add_argument("--max-episodes", type=int, default=None, help="limit validation to first N episodes")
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

    sources = a.source
    is_multi = len(sources) > 1
    total_exit = 0
    all_reports = []

    for src in sources:
        try:
            ds = load(src, a.revision, max_episodes=a.max_episodes)
        except LoadError as e:
            print(f"error loading '{src}': {e}", file=sys.stderr)
            total_exit = max(total_exit, 2)
            continue

        emb = reg.get(a.embodiment) if a.embodiment else reg.get(ds.robot_type)
        if emb is None and not a.embodiment and ds.source:
            src_name = Path(ds.source).name.lower()
            emb = reg.get(src_name)
        if a.embodiment and emb is None:
            print(f"error: embodiment '{a.embodiment}' not in registry ({reg.names()})", file=sys.stderr)
            return 2

        results = run_all(ds, emb, Config(fps_tolerance=a.fps_tolerance))
        report = build_report(ds, emb, results)
        all_reports.append((src, report, emb))

        target_out = (Path(a.out) / Path(src).name) if is_multi else Path(a.out)
        jp, hp = write_reports(report, target_out)
        mp = write_manifest(build_manifest(ds, report, emb), target_out)
        s = report["summary"]
        prefix = f"[{src}] " if is_multi else ""
        print(f"{prefix}{s['status']}: {s['errors']} errors, {s['warnings']} warnings  ->  {jp}, {hp}, {mp}")
        if s["errors"] or (a.fail_on == "warning" and s["warnings"]):
            total_exit = max(total_exit, 1)

    if is_multi and all_reports:
        out_dir = Path(a.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        summary_md = out_dir / "summary.md"
        lines = [
            "# Dataset Validation Summary\n",
            "| Dataset | Status | Embodiment | FPS (decl/meas) | Episodes | Frames | Errors | Warnings | Report |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for src, rep, emb in all_reports:
            d = rep["dataset"]
            s = rep["summary"]
            sr_info = rep.get("checks", {}).get("sampling_rate", {})
            meas_hz = "-"
            for f in rep.get("findings", []):
                if f.get("check") == "sampling_rate" and "measured_hz" in f.get("details", {}):
                    meas_hz = f"{f['details']['measured_hz']:.2f}"
                    break
            emb_name = emb.name if emb else "none"
            folder = Path(src).name
            fps_str = f"{d['fps']} / {meas_hz}" if d['fps'] else f"- / {meas_hz}"
            lines.append(
                f"| `{src}` | **{s['status']}** | {emb_name} | {fps_str} | {d['episodes']} | {d['frames']} | {s['errors']} | {s['warnings']} | [{folder}/report.html]({folder}/report.html) |"
            )
        summary_md.write_text("\n".join(lines) + "\n")
        print(f"Combined summary written to {summary_md}")

    return total_exit


if __name__ == "__main__":
    sys.exit(main())
