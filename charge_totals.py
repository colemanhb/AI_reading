"""Print total OpenAI API expenses from charges.csv, by trigger and overall.

Usage::

    python charge_totals.py            # reads charges.csv (or $CHARGES_CSV)
    python charge_totals.py other.csv  # reads another charges file

Rows with a blank ``cost_usd`` (models with no configured price) are not
added to any total; their count is reported at the end.
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

from charges import CHARGES_PATH


def summarize(path: Path) -> tuple[dict[str, float], dict[str, int], int]:
    """Return (cost by trigger, call count by trigger, number of unpriced rows)."""
    costs: dict[str, float] = defaultdict(float)
    calls: dict[str, int] = defaultdict(int)
    unpriced = 0
    # utf-8-sig skips the byte-order mark that record_charge writes.
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            trigger = row.get("triggered_by") or "(no trigger)"
            calls[trigger] += 1
            cost = (row.get("cost_usd") or "").strip()
            # Always add, so a trigger with only unpriced calls still gets a row.
            costs[trigger] += float(cost) if cost else 0.0
            if not cost:
                unpriced += 1
    return dict(costs), dict(calls), unpriced


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else CHARGES_PATH
    if not path.exists():
        print(f"No charges file at {path}.")
        return
    costs, calls, unpriced = summarize(path)
    if not costs:
        print(f"No charges recorded in {path}.")
        return

    print(f"{'Cost (USD)':>12}  {'Calls':>5}  Triggered by")
    for trigger, cost in sorted(costs.items(), key=lambda item: item[1], reverse=True):
        print(f"{cost:>12.6f}  {calls[trigger]:>5}  {trigger}")
    print("-" * 40)
    print(f"{sum(costs.values()):>12.6f}  {sum(calls.values()):>5}  TOTAL")
    if unpriced:
        print(f"\n{unpriced} call(s) had no configured price and are not included in the totals.")


if __name__ == "__main__":
    main()
