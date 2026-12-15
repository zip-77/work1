import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "runs" / "cross_dataset"


def load(name):
    p = ROOT / name / "metrics.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))["results"]


def main():
    clean = {name: load(name) for name in ["spatial_clean", "dual_clean", "freq_clean", "block_dct_clean"]}
    gens = []
    for r in clean.values():
        if r:
            for g in r:
                if g not in gens:
                    gens.append(g)
    gens = sorted(gens)

    names = ["spatial_clean", "dual_clean", "freq_clean", "block_dct_clean"]
    labels = ["spatial", "dual", "freq", "block_dct"]
    print("=== L2/L3/L5 clean: AUC (accuracy) ===")
    print(f"{'generator':24s}" + "".join(f"{x:>18s}" for x in labels))
    summary = {"clean": {}, "midjourney_degraded": {}}
    for gen in gens:
        cells = []
        for name in names:
            m = clean[name].get(gen, {}).get("clean") if clean[name] else None
            cells.append(f"{m['auc']:.4f} ({m['accuracy']:.4f})" if m else "-")
        print(f"{gen:24s}" + "".join(f"{c:>18s}" for c in cells))
        summary["clean"][gen] = {
            label: (clean[name].get(gen, {}).get("clean") if clean[name] else None)
            for label, name in zip(labels, names)
        }

    mid = load("dual_midjourney_degraded")
    if mid and "Midjourney" in mid:
        print("\n=== L4 Midjourney recompression (dual) ===")
        print(f"{'condition':10s} {'AUC':>8s} {'AP':>8s} {'acc':>8s}")
        for cond, m in mid["Midjourney"].items():
            print(f"{cond:10s} {m['auc']:8.4f} {m['ap']:8.4f} {m['accuracy']:8.4f}")
        summary["midjourney_degraded"] = mid["Midjourney"]

    out = ROOT / "summary.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
