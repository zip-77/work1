import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FOLDS = ["dalle", "sdxl", "sd35"]
BRANCHES = ["spatial", "both", "freq"]


def read_metrics(fold: str, branch: str):
    path = ROOT / "runs" / f"openset_{fold}_{branch}" / "open_set" / "metrics.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


rows = []
for branch in BRANCHES:
    per_fold = []
    for fold in FOLDS:
        m = read_metrics(fold, branch)
        if m is None:
            continue
        per_fold.append({
            "fold": fold,
            "closed_acc": m["closed_set"]["accuracy"],
            "closed_f1": m["closed_set"]["macro_f1"],
            "unknown_auc": m["open_set"]["unknown_auc"],
            "oscr": m["open_set"]["oscr"],
            "ccr5": m["open_set"]["ccr_at_fpr_5"],
            "real_unknown_auc": m["real_vs_unknown"]["auc"],
        })
    if not per_fold:
        continue
    row = {"branch": branch, "folds": per_fold}
    for key in ["closed_acc", "closed_f1", "unknown_auc", "oscr", "ccr5", "real_unknown_auc"]:
        values = [x[key] for x in per_fold]
        row[key] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        }
    rows.append(row)

print(f"{'branch':10s} {'closed_acc':>16s} {'unknown_auc':>16s} {'OSCR':>16s} {'CCR@FPR5':>16s} {'real/unk AUC':>16s}")
for r in rows:
    def cell(key):
        v = r[key]
        return f"{v['mean']:.4f}±{v['std']:.4f}"
    print(
        f"{r['branch']:10s} {cell('closed_acc'):>16s} {cell('unknown_auc'):>16s} "
        f"{cell('oscr'):>16s} {cell('ccr5'):>16s} {cell('real_unknown_auc'):>16s}"
    )
    for f in r["folds"]:
        print(
            f"  {f['fold']:6s} closed {f['closed_acc']:.4f} | "
            f"unknown AUC {f['unknown_auc']:.4f} | OSCR {f['oscr']:.4f} | "
            f"CCR@FPR5 {f['ccr5']:.4f} | real/unknown AUC {f['real_unknown_auc']:.4f}"
        )

out = ROOT / "runs" / "open_set_summary.json"
out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"saved: {out}")
