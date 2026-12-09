import argparse
import csv
import hashlib
import random
from pathlib import Path

from datasets import load_from_disk
from PIL import Image

COLS = [
    "twitter_image",
    "sd35_image",
    "sd3_image",
    "sd21_image",
    "sdxl_image",
    "dalle_image",
]
NAMES = ["real", "sd35", "sd3", "sd21", "sdxl", "dalle"]
RESAMPLE = getattr(Image, "Resampling", Image).LANCZOS


def resize_center_crop(im: Image.Image, size: int) -> Image.Image:
    im = im.convert("RGB")
    w, h = im.size
    scale = size / min(w, h)
    nw, nh = max(size, round(w * scale)), max(size, round(h * scale))
    im = im.resize((nw, nh), RESAMPLE)
    left, top = (nw - size) // 2, (nh - size) // 2
    return im.crop((left, top, left + size, top + size))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=r"D:\datasets\Twitter_AI")
    ap.add_argument("--out", default=r"D:\0毕设\aid\data\processed_2k")
    ap.add_argument("--rows", type=int, default=2000)
    ap.add_argument("--size", type=int, default=256)
    args = ap.parse_args()

    out = Path(args.out)
    ds = load_from_disk(args.data)
    n = min(args.rows, len(ds))

    captions = ds.select(range(n))["caption"]
    groups: dict[str, list[int]] = {}
    for i, cap in enumerate(captions):
        groups.setdefault(hashlib.md5(cap.encode("utf-8")).hexdigest(), []).append(i)

    groups = list(groups.values())
    random.Random(42).shuffle(groups)
    n_groups = len(groups)
    n_train = int(n_groups * 0.7)
    n_val = int(n_groups * 0.15)

    split_of: dict[int, str] = {}
    for gi, group in enumerate(groups):
        split = "train" if gi < n_train else "val" if gi < n_train + n_val else "test"
        for i in group:
            split_of[i] = split

    counts = {"train": 0, "val": 0, "test": 0}
    meta = []
    for done, i in enumerate(sorted(split_of), start=1):
        row = ds[i]
        split = split_of[i]
        counts[split] += 1
        for col, name in zip(COLS, NAMES):
            src = row[col].convert("RGB")
            width, height = src.size
            dst_dir = out / split / name
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst = dst_dir / f"{i:06d}.jpg"
            resize_center_crop(src, args.size).save(dst, quality=95)
            meta.append((i, split, name, str(dst), width, height))
        if done % 50 == 0 or done == len(split_of):
            print(f"[{done}/{len(split_of)}] rows exported", flush=True)

    with open(out / "meta.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["row_id", "split", "class", "path", "orig_width", "orig_height"])
        writer.writerows(meta)

    print(f"rows: {counts}, images: {len(meta)}")
    print(f"output: {out}")


if __name__ == "__main__":
    main()
