"""Run every research note on the latest Kenneth French data.

    python -m qtr.pipeline [note ...]      # e.g. python -m qtr.pipeline 001 003

Writes tables to results/, charts to docs/ and key numbers to
results/summary.json. GitHub Actions runs it monthly and commits outputs.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from qtr import data
from qtr.research import note001, note002, note003, note004, note005


def main(root: str = ".", only: list[str] | None = None) -> dict:
    wanted = set(only or ["001", "002", "003", "004", "005"])
    mkt = data.market_daily()
    out: dict = {"generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
                 "market_data_through": str(mkt.index[-1].date())}
    if "001" in wanted:
        out["note001"] = note001.run(mkt, root)
    if "002" in wanted:
        out["note002"] = note002.run(mkt, root)
    if "003" in wanted:
        out["note003"] = note003.run(data.industries_daily(49), mkt, root)
    if "004" in wanted:
        out["note004"] = note004.run(data.industries_monthly(49), root)
    if "005" in wanted:
        out["note005"] = note005.run(data.industries_monthly(10), data.rf_monthly(), root)
    path = Path(root) / "results" / "summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    previous = json.loads(path.read_text()) if path.exists() else {}
    previous.update(out)
    path.write_text(json.dumps(previous, indent=2, default=str) + "\n")
    print(json.dumps(out, indent=2, default=str)[:4000])
    return out


if __name__ == "__main__":
    main(only=sys.argv[1:] or None)
