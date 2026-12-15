import argparse
import shutil
import subprocess
from pathlib import Path


def extract_one(gen_dir: Path, gen: str, out_root: Path, tmp_root: Path, sevenza: str):
    dst = out_root / gen
    if (dst / "ai").exists() and (dst / "nature").exists():
        n_ai = len(list((dst / "ai").iterdir()))
        n_nature = len(list((dst / "nature").iterdir()))
        if n_ai > 0 and n_nature > 0:
            print(f"skip {gen}: ai={n_ai}, nature={n_nature}")
            return

    work = tmp_root / gen
    out = tmp_root / f"out_{gen}"
    if work.exists():
        shutil.rmtree(work)
    if out.exists():
        shutil.rmtree(out)
    work.mkdir(parents=True)
    for p in gen_dir.iterdir():
        if p.is_file() and (p.suffix.lower() == ".zip" or ".z0" in p.name):
            shutil.copy2(p, work / p.name)

    archive = next(work.glob("*.zip"))
    top = archive.stem
    subprocess.run([
        sevenza, "x", str(archive), f"{top}\\val\\*",
        f"-o{out}", "-y",
    ], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    val_dir = next(out.glob("*/val"))
    for cls in ["ai", "nature"]:
        (dst / cls).mkdir(parents=True, exist_ok=True)
        src = val_dir / cls
        for f in src.iterdir():
            shutil.move(str(f), str(dst / cls / f.name))
    n_ai = len(list((dst / "ai").iterdir()))
    n_nature = len(list((dst / "nature").iterdir()))
    print(f"{gen}: ai={n_ai}, nature={n_nature}")

    shutil.rmtree(work, ignore_errors=True)
    shutil.rmtree(out, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--genimage", default=r"D:\0毕设\数据\GenImage")
    ap.add_argument("--out", default="data/genimage")
    ap.add_argument("--tmp", default=r"D:\genimage_tmp")
    ap.add_argument("--sevenza", required=True)
    ap.add_argument("--generators", nargs="+", default=None)
    args = ap.parse_args()

    src = Path(args.genimage)
    out = Path(args.out)
    tmp = Path(args.tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    gens = args.generators or sorted(p.name for p in src.iterdir() if p.is_dir())
    for gen in gens:
        extract_one(src / gen, gen, out, tmp, args.sevenza)


if __name__ == "__main__":
    main()
