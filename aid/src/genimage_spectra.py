import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from radial_svm import radial_spectrum, EVAL_TF


def mean_spectrum(files, bins):
    feats = []
    for p in files:
        feats.append(radial_spectrum(str(p), bins))
    return np.mean(feats, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/genimage")
    ap.add_argument("--generators", nargs="+", default=["BigGAN", "VQDM"])
    ap.add_argument("--bins", type=int, default=64)
    ap.add_argument("--max-per-class", type=int, default=500)
    ap.add_argument("--out", default="runs/cross_dataset/genimage_spectra.png")
    args = ap.parse_args()

    root = Path(args.root)
    freqs = np.linspace(0, np.sqrt(0.5), args.bins)
    fig, axes = plt.subplots(1, len(args.generators), figsize=(6 * len(args.generators), 4))
    if len(args.generators) == 1:
        axes = [axes]
    for ax, gen in zip(axes, args.generators):
        for cls, style in [("ai", "-"), ("nature", "--")]:
            files = sorted((root / gen / cls).iterdir())[: args.max_per_class]
            curve = mean_spectrum(files, args.bins)
            ax.plot(freqs, curve, style, label=f"{gen} {cls}")
        ax.set_title(gen)
        ax.set_xlabel("normalized frequency (cycles/pixel)")
        ax.set_ylabel("mean log radial power (centered)")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
