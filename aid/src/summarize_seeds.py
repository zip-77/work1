import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

CONFIGS = {
    "spatial": [
        "convnext_spatial_robust",
        "convnext_spatial_robust_s43",
        "convnext_spatial_robust_s44",
    ],
    "dual": [
        "convnext_legacy_robust",
        "convnext_legacy_robust_s43",
        "convnext_legacy_robust_s44",
    ],
    "freq": [
        "convnext_freq_robust_s42",
        "convnext_freq_robust_s43",
        "convnext_freq_robust_s44",
    ],
}


def read_run(name: str):
    m_path = ROOT / "runs" / name / "test" / "metrics.json"
    if not m_path.exists():
        return None
    m = json.loads(m_path.read_text(encoding="utf-8"))
    rob_path = ROOT / "runs" / name / "robustness" / "robustness.json"
    rob = json.loads(rob_path.read_text(encoding="utf-8")) if rob_path.exists() else {}
    rob_acc = [v["accuracy"] for v in rob.values()] if rob else []
    return {
        "run": name,
        "accuracy": m["accuracy"],
        "macro_f1": m["macro_f1"],
        "auc": m["binary_real_vs_fake"]["auc"],
        "robust_acc": float(np.mean(rob_acc)) if rob_acc else None,
        "jpeg50": rob.get("jpeg50", {}).get("accuracy"),
    }


def mean_std(values):
    values = [v for v in values if v is not None]
    if not values:
        return None, None
    return float(np.mean(values)), float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


rows = []
for config, runs in CONFIGS.items():
    items = [r for r in (read_run(name) for name in runs) if r is not None]
    if not items:
        continue
    row = {"config": config, "n": len(items), "runs": [r["run"] for r in items]}
    for key in ["accuracy", "macro_f1", "auc", "robust_acc", "jpeg50"]:
        mean, std = mean_std([r[key] for r in items])
        row[key] = {"mean": mean, "std": std}
    rows.append(row)

print(f"{'config':10s} {'n':>2s} {'acc':>15s} {'macroF1':>15s} {'AUC':>15s} {'robust':>15s} {'jpeg50':>15s}")
for r in rows:
    def cell(key):
        v = r[key]
        return f"{v['mean']:.4f}±{v['std']:.4f}" if v["mean"] is not None else "-"
    print(
        f"{r['config']:10s} {r['n']:2d} {cell('accuracy'):>15s} {cell('macro_f1'):>15s} "
        f"{cell('auc'):>15s} {cell('robust_acc'):>15s} {cell('jpeg50'):>15s}"
    )

out = ROOT / "runs" / "seed_summary.json"
out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"saved: {out}")
