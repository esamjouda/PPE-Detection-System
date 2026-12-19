"""Pin every headline number to a model hash and an evaluation config.

The project has been quoting whichever run was most recent. The review caught
vest at 0.972 and 0.951, and eye_protection at 0.902 and 0.888 -- each pair is
two different models, both correctly measured, neither labelled. That is a
reporting defect, not a measurement one, and it is fixed by making the identity
of a number mechanical rather than remembered.

A number is identified by:
  model      sha256[:12] of the weights file
  dataset    the built artifact's config hash
  eval       the settings that produced it (split, conf, IoU, thresholds)

`register()` records one; `table()` prints them all. Anything quoted in a report
without a row here should be treated as unattributed.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from ppe.assemble import REPO

LEDGER = REPO / "runs" / "provenance.json"


def file_hash(path: Path, n: int = 12) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def _load() -> dict:
    if LEDGER.exists():
        return json.loads(LEDGER.read_text())
    return {"entries": []}


def register(key: str, value, *, model: Path | str | None = None,
             dataset: str | None = None, eval_cfg: dict | None = None,
             note: str = "", superseded: bool = False) -> dict:
    """Record one headline number with everything needed to reproduce it."""
    led = _load()
    entry = {
        "key": key,
        "value": value,
        "model": None,
        "model_hash": None,
        "dataset": dataset,
        "eval": eval_cfg or {},
        "note": note,
        "superseded": superseded,
        "recorded": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if model is not None:
        p = Path(model)
        if not p.is_absolute():
            p = REPO / p
        entry["model"] = str(p.relative_to(REPO)) if p.exists() else str(model)
        entry["model_hash"] = file_hash(p) if p.exists() else None
    led["entries"] = [e for e in led["entries"] if e["key"] != key] + [entry]
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    LEDGER.write_text(json.dumps(led, indent=2), encoding="utf-8")
    return entry


def table(show_superseded: bool = True) -> None:
    led = _load()
    rows = led["entries"]
    if not rows:
        print("no entries")
        return
    w = max(len(r["key"]) for r in rows) + 2
    print(f"{'number':<{w}}{'value':>10}  {'model hash':<14}{'dataset':<16}eval")
    for r in sorted(rows, key=lambda r: r["key"]):
        if r["superseded"] and not show_superseded:
            continue
        v = r["value"]
        vs = f"{v:.4f}" if isinstance(v, float) else str(v)
        ev = " ".join(f"{k}={vv}" for k, vv in (r["eval"] or {}).items())
        mark = " [SUPERSEDED]" if r["superseded"] else ""
        print(f"{r['key']:<{w}}{vs:>10}  {(r['model_hash'] or '-'):<14}"
              f"{(r['dataset'] or '-'):<16}{ev}{mark}")
        if r["note"]:
            print(f"{'':<{w}}{'':>10}  -> {r['note']}")


if __name__ == "__main__":
    table()
