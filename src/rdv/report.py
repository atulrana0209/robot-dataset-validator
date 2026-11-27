"""Build JSON + HTML validation reports."""
from __future__ import annotations

import html
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .checks import ERROR, INFO, WARNING, Finding
from .loader import Dataset
from .registry import Embodiment

_RANK = {INFO: 0, WARNING: 1, ERROR: 2}


def _status(findings: list[Finding]) -> str:
    worst = max((_RANK[f.severity] for f in findings), default=0)
    return {2: "FAIL", 1: "WARN", 0: "PASS"}[worst]


def build_report(ds: Dataset, emb: Embodiment | None, results: dict[str, list[Finding]]) -> dict:
    all_findings = [f for fs in results.values() for f in fs]
    n = lambda sev: sum(f.severity == sev for f in all_findings)  # noqa: E731
    return {
        "validator_version": __version__,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": {
            "source": ds.source, "revision": ds.revision, "robot_type": ds.robot_type,
            "fps": ds.fps, "frames": int(len(ds.frames)),
            "episodes": int(ds.frames["episode_index"].nunique()) if "episode_index" in ds.frames else None,
        },
        "embodiment": None if emb is None else {"name": emb.name, "dof": emb.dof, "registry_file": emb.source_path},
        "summary": {"status": _status(all_findings), "errors": n(ERROR), "warnings": n(WARNING), "infos": n(INFO)},
        "checks": {name: {"status": _status(fs), "findings": len(fs)} for name, fs in results.items()},
        "findings": [asdict(f) for f in all_findings],
    }


_CSS = """body{font-family:system-ui,sans-serif;margin:2rem;max-width:980px;color:#1a1a1a}
table{border-collapse:collapse;width:100%;margin:1rem 0}
td,th{border:1px solid #ddd;padding:6px 10px;text-align:left;font-size:14px}
th{background:#f4f4f4}
.PASS{color:#0a7d2c;font-weight:600}.WARN{color:#b36b00;font-weight:600}.FAIL{color:#b00020;font-weight:600}
.error{color:#b00020}.warning{color:#b36b00}.info{color:#555}code{background:#f4f4f4;padding:1px 4px}"""


def render_html(report: dict, max_rows: int = 300) -> str:
    e = html.escape
    d, s = report["dataset"], report["summary"]
    rows_checks = "".join(
        f"<tr><td>{e(name)}</td><td class='{c['status']}'>{c['status']}</td><td>{c['findings']}</td></tr>"
        for name, c in report["checks"].items()
    )
    shown = report["findings"][:max_rows]
    rows_f = "".join(
        f"<tr><td class='{f['severity']}'>{e(f['severity'])}</td><td>{e(f['check'])}</td>"
        f"<td>{'' if f['episode'] is None else f['episode']}</td><td>{e(f['message'])}</td></tr>"
        for f in shown
    )
    rem = len(report["findings"]) - max_rows
    more = f"<p>{rem} more findings in report.json</p>" if rem > 0 else ""
    emb = report["embodiment"]["name"] if report["embodiment"] else "none matched"
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Validation report</title><style>{_CSS}</style></head><body>
<h1>Dataset validation: <code>{e(str(d['source']))}</code></h1>
<p>Status: <span class="{s['status']}">{s['status']}</span> &middot;
{s['errors']} errors &middot; {s['warnings']} warnings</p>
<table><tr><th>Revision</th><th>Robot type</th><th>Embodiment</th><th>FPS</th><th>Episodes</th><th>Frames</th></tr>
<tr><td>{e(str(d['revision']))}</td><td>{e(str(d['robot_type']))}</td><td>{e(emb)}</td>
<td>{d['fps']}</td><td>{d['episodes']}</td><td>{d['frames']}</td></tr></table>
<h2>Checks</h2><table><tr><th>Check</th><th>Status</th><th>Findings</th></tr>{rows_checks}</table>
<h2>Findings</h2><table><tr><th>Severity</th><th>Check</th><th>Episode</th><th>Message</th></tr>{rows_f}</table>{more}
<p style="color:#777;font-size:12px">
Generated {e(report['generated_at'])} by robot-dataset-validator {e(report['validator_version'])}
</p>
</body></html>"""


def write_reports(report: dict, out_dir: str | Path) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    jp, hp = out / "report.json", out / "report.html"
    jp.write_text(json.dumps(report, indent=2, default=str))
    hp.write_text(render_html(report))
    return jp, hp
