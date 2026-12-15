import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from model import DualBranchNet

ROOT = Path(__file__).resolve().parents[1]
RUNS = [
    ("resnet18_both", "ResNet18 dual"),
    ("resnet18_spatial", "ResNet18 spatial"),
    ("resnet18_freq", "ResNet18 freq"),
    ("convnext_spatial", "ConvNeXt-T spatial"),
    ("convnext_both", "ConvNeXt-T dual"),
    ("convnext_lap", "ConvNeXt Lap"),
    ("convnext_lap_aux", "ConvNeXt Lap+aux"),
    ("convnext_spatial_robust", "ConvNeXt spatial+aug"),
    ("convnext_legacy_robust", "ConvNeXt legacy+aug"),
    ("convnext_robust", "ConvNeXt Lap+aug"),
    ("convnext_gate_basic", "ConvNeXt Gated+basic"),
    ("convnext_gate_noaux", "ConvNeXt Gated+aug"),
    ("convnext_gate", "ConvNeXt Gated+aug+aux"),
    ("convnext_srm_gate", "ConvNeXt SRM+aug+aux"),
    ("convnext_block_dct", "ConvNeXt block-DCT"),
]

rows = []
for key, label in RUNS:
    metrics_path = ROOT / "runs" / key / "test" / "metrics.json"
    ckpt_path = ROOT / "runs" / key / "best.pt"
    if not metrics_path.exists():
        continue
    m = json.loads(metrics_path.read_text(encoding="utf-8"))
    params = None
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        a = ckpt["args"]
        use_spatial = a.get("branch", "both") != "freq"
        use_freq = a.get("branch", "both") != "spatial"
        use_aux = a.get("aux_weight", 0.0) > 0
        model = DualBranchNet(
            n_classes=len(ckpt["class_names"]),
            backbone=a.get("backbone", "convnext_tiny"),
            pretrained=False,
            use_spatial=use_spatial,
            use_freq=use_freq,
            freq_mode=a.get("freq_mode", "legacy"),
            fusion=a.get("fusion", "concat"),
            use_aux=use_aux,
            freq_l2=a.get("freq_l2", False),
        )
        # 只统计实际参与前向的参数，不含 BN running stats 等 buffer
        params = 0
        for name, p in model.named_parameters():
            if name.startswith("spatial.") and not use_spatial:
                continue
            if name.startswith("freq.") and not use_freq:
                continue
            if name.startswith("aux_head.") and not use_aux:
                continue
            if name.startswith("proj_s.") and not use_spatial:
                continue
            if name.startswith("proj_f.") and not use_freq:
                continue
            if name.startswith("gate.") and not (use_spatial and use_freq):
                continue
            params += p.numel()
        params /= 1e6

    rob_path = ROOT / "runs" / key / "robustness" / "robustness.json"
    rob = json.loads(rob_path.read_text(encoding="utf-8")) if rob_path.exists() else {}
    rob_acc = [v["accuracy"] for v in rob.values()] if rob else []
    rob_auc = [v["auc"] for v in rob.values()] if rob else []

    rows.append({
        "key": key,
        "label": label,
        "accuracy": m["accuracy"],
        "balanced_accuracy": m.get("balanced_accuracy", m["accuracy"]),
        "macro_f1": m["macro_f1"],
        "auc": m["binary_real_vs_fake"]["auc"],
        "ap": m["binary_real_vs_fake"].get("ap"),
        "params_m": params,
        "real_recall": m["per_class"]["real"]["recall"],
        "robust_acc": sum(rob_acc) / len(rob_acc) if rob_acc else None,
        "robust_auc": sum(rob_auc) / len(rob_auc) if rob_auc else None,
        "worst_class": min(
            ((k, v["f1"]) for k, v in m["per_class"].items()),
            key=lambda kv: kv[1],
        ),
    })

if not rows:
    raise SystemExit("no metrics found; run evaluate.py first")

print(
    f"{'model':20s} {'acc':>7s} {'bal_acc':>8s} {'macroF1':>8s} "
    f"{'AUC':>7s} {'AP':>7s} {'rob_acc':>8s} {'real_rec':>9s} {'params(M)':>10s}"
)
for r in rows:
    ap = f"{r['ap']:.4f}" if r["ap"] is not None else "   -  "
    rob_acc = f"{r['robust_acc']:.4f}" if r["robust_acc"] is not None else "   -  "
    print(
        f"{r['label']:20s} {r['accuracy']:7.4f} {r['balanced_accuracy']:8.4f} "
        f"{r['macro_f1']:8.4f} {r['auc']:7.4f} {ap:>7s} {rob_acc:>8s} "
        f"{r['real_recall']:9.4f} {r['params_m']:10.2f}"
    )

out = ROOT / "runs" / "ablation_summary.json"
out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

labels = [r["label"] for r in rows]
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, metric, title in zip(
    axes,
    ["accuracy", "macro_f1", "auc"],
    ["6-class accuracy", "6-class macro-F1", "binary real-vs-fake AUC"],
):
    values = [r[metric] for r in rows]
    bars = ax.bar(labels, values, color=[plt.cm.tab10(i % 10) for i in range(len(rows))])
    ax.set_title(title)
    ax.set_ylim(0, 1.05)
    ax.tick_params(axis="x", rotation=15)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.01, f"{value:.3f}",
                ha="center", va="bottom", fontsize=9)
fig.tight_layout()
fig.savefig(ROOT / "runs" / "ablation_summary.png", dpi=180)
plt.close(fig)
print(f"saved: {out}")
print(f"saved: {ROOT / 'runs' / 'ablation_summary.png'}")
