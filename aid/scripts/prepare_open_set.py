import argparse
import os
import shutil
from pathlib import Path

from torchvision import datasets


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def build_fold(src_root: Path, out_root: Path, unknown: str) -> None:
    train_ds = datasets.ImageFolder(src_root / "train")
    classes = train_ds.classes
    if unknown not in classes:
        raise ValueError(f"unknown class {unknown} not in {classes}")
    known = [c for c in classes if c != unknown]

    for split in ["train", "val", "test"]:
        for cls in known:
            src_dir = src_root / split / cls
            for src in src_dir.glob("*"):
                if src.is_file():
                    link_or_copy(src, out_root / split / cls / src.name)

    # test 与 test_known 都只包含已知类，方便 evaluate.py 直接复用
    for split in ["test", "test_known"]:
        for cls in known:
            src_dir = src_root / "test" / cls
            for src in src_dir.glob("*"):
                if src.is_file():
                    link_or_copy(src, out_root / split / cls / src.name)

    # 未知生成器单独作为开集测试集
    for src in (src_root / "test" / unknown).glob("*"):
        if src.is_file():
            link_or_copy(src, out_root / "test_unknown" / unknown / src.name)

    print(
        f"{out_root.name}: known={known}, unknown={unknown}, "
        f"train={sum(1 for _ in (out_root/'train').rglob('*') if _.is_file())}, "
        f"test_known={sum(1 for _ in (out_root/'test_known').rglob('*') if _.is_file())}, "
        f"test_unknown={sum(1 for _ in (out_root/'test_unknown').rglob('*') if _.is_file())}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed_2k")
    ap.add_argument("--out", default="data/open_set")
    ap.add_argument("--unknowns", nargs="+", default=["dalle", "sdxl", "sd35"])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    src_root = Path(args.data)
    out_root = Path(args.out)
    for unknown in args.unknowns:
        fold_root = out_root / f"without_{unknown}"
        if fold_root.exists():
            if not args.force:
                print(f"skip existing {fold_root} (use --force to rebuild)")
                continue
            shutil.rmtree(fold_root)
        build_fold(src_root, fold_root, unknown)


if __name__ == "__main__":
    main()
