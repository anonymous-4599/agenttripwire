from __future__ import annotations

import json
from pathlib import Path


def main() -> int:
    path = Path("artifacts/results.json")
    if not path.exists():
        raise SystemExit("artifacts/results.json not found; run the experiment first")

    payload = json.loads(path.read_text(encoding="utf-8"))
    print("Methods:")
    for method in ["tripwire", "heuristic", "majority"]:
        print(f"- {method}")
        for horizon_name, metrics in payload["results"][method].items():
            print(f"  {horizon_name}: auc={metrics['roc_auc']:.3f}, auprc={metrics['average_precision']:.3f}, ece={metrics['ece']:.3f}")
    print("\nAblations:")
    for name, metrics in payload["results"]["ablations"].items():
        print(name, metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
