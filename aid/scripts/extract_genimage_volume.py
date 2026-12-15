import argparse
import mmap
import struct
import zlib
from pathlib import Path


def read_central_directory(final_zip: Path):
    data = final_zip.read_bytes()
    tail = data[-300000:]
    il = tail.rfind(b"PK\x06\x07")
    if il < 0:
        raise RuntimeError("ZIP64 locator not found; not a split ZIP64 archive?")
    _, disk, z64_off, total_disks = struct.unpack("<4sIQI", tail[il:il + 20])
    z = data[z64_off:z64_off + 56]
    (_, _, _, _, _, cd_disk, _, entries, cd_size, cd_off) = struct.unpack(
        "<4sQHHIIQQQQ", z
    )
    cd = data[cd_off:cd_off + cd_size]
    entries_list = []
    pos = 0
    while pos + 46 <= len(cd) and cd[pos:pos + 4] == b"PK\x01\x02":
        (
            _, _, _, flag, method, _, _, _, csize, usize, nlen, elen, clen,
            disk_start, _, _, lhoff,
        ) = struct.unpack("<4sHHHHHHIIIHHHHHII", cd[pos:pos + 46])
        name = cd[pos + 46:pos + 46 + nlen].decode("utf-8", "replace")
        extra = cd[pos + 46 + nlen:pos + 46 + nlen + elen]
        ep = 0
        while ep + 4 <= len(extra):
            hid, hsz = struct.unpack("<HH", extra[ep:ep + 4])
            if hid == 1:
                vals = extra[ep + 4:ep + 4 + hsz]
                q = 0
                if usize == 0xFFFFFFFF:
                    q += 8
                if csize == 0xFFFFFFFF:
                    q += 8
                if lhoff == 0xFFFFFFFF and q + 8 <= len(vals):
                    lhoff = struct.unpack("<Q", vals[q:q + 8])[0]
            ep += 4 + hsz
        entries_list.append({
            "name": name,
            "disk": disk_start,
            "lhoff": lhoff,
            "csize": csize,
            "usize": usize,
            "method": method,
            "flag": flag,
        })
        pos += 46 + nlen + elen + clen
    return entries_list, total_disks


def volume_chain(volume: Path):
    chain = [volume]
    if volume.suffix == ".zip":
        return chain
    if volume.suffix.startswith(".z") and volume.suffix[2:].isdigit():
        n = int(volume.suffix[2:])
        p = volume
        while True:
            nxt = p.with_suffix(f".z{n + 1:02d}")
            if nxt.exists():
                chain.append(nxt)
                p = nxt
                n += 1
                continue
            z = p.with_suffix(".zip")
            if z.exists() and z != p:
                chain.append(z)
            break
    return chain


class ChainReader:
    def __init__(self, paths):
        self.files = []
        self.maps = []
        self.starts = []
        total = 0
        for p in paths:
            f = open(p, "rb")
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            self.files.append(f)
            self.maps.append(mm)
            self.starts.append(total)
            total += len(mm)
        self.total = total

    def read(self, offset: int, length: int) -> bytes:
        if offset < 0 or offset + length > self.total:
            raise RuntimeError(
                f"read out of chain range: off={offset} len={length} total={self.total}"
            )
        out = bytearray()
        end = offset + length
        for start, mm in zip(self.starts, self.maps):
            part_end = start + len(mm)
            if offset < part_end and end > start:
                a = max(offset, start) - start
                b = min(end, part_end) - start
                out += mm[a:b]
        return bytes(out)

    def close(self):
        for mm in self.maps:
            mm.close()
        for f in self.files:
            f.close()


def extract_from_volume(volume: Path, final_zip: Path, out_root: Path, gen: str,
                        disk_index=None, max_per_class=0):
    entries, total_disks = read_central_directory(final_zip)
    if disk_index is None:
        if volume.suffix == ".zip":
            disk_index = total_disks - 1
        elif volume.suffix.startswith(".z") and volume.suffix[2:].isdigit():
            disk_index = int(volume.suffix[2:]) - 1
        else:
            raise ValueError(f"cannot infer disk index for {volume.name}")

    todo = []
    counts = {"ai": 0, "nature": 0}
    for e in entries:
        if e["disk"] != disk_index:
            continue
        if "/val/ai/" in e["name"] and not e["name"].endswith("/"):
            cls = "ai"
        elif "/val/nature/" in e["name"] and not e["name"].endswith("/"):
            cls = "nature"
        else:
            continue
        if max_per_class > 0 and counts[cls] >= max_per_class:
            continue
        counts[cls] += 1
        todo.append((e, cls))

    chain = volume_chain(volume)
    print(f"{volume.name}: chain={[p.name for p in chain]}, disk={disk_index}, entries={len(todo)}")
    reader = ChainReader(chain)
    written = 0
    try:
        for e, cls in todo:
            off = e["lhoff"]
            header = reader.read(off, 30)
            if header[:4] != b"PK\x03\x04":
                raise RuntimeError(
                    f"local header missing at {off} for {e['name']} in {volume.name}"
                )
            nlen, elen = struct.unpack("<HH", header[26:30])
            start = off + 30 + nlen + elen
            raw = reader.read(start, e["csize"])
            if e["method"] == 8:
                raw = zlib.decompress(raw, -15)
            elif e["method"] != 0:
                raise RuntimeError(f"unsupported method {e['method']}")
            dst = out_root / gen / cls / Path(e["name"]).name
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(raw)
            written += 1
    finally:
        reader.close()
    print(f"{volume.name}: extracted={written}, by_class={counts}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--volume", required=True, help="e.g. imagenet_midjourney.z69")
    ap.add_argument("--final-zip", default=None, help="the archive's .zip file")
    ap.add_argument("--generator", required=True, help="output folder name, e.g. Midjourney")
    ap.add_argument("--out", default="data/genimage")
    ap.add_argument("--disk-index", type=int, default=None)
    ap.add_argument("--max-per-class", type=int, default=0)
    args = ap.parse_args()

    volume = Path(args.volume)
    final_zip = Path(args.final_zip) if args.final_zip else volume.with_suffix(".zip")
    extract_from_volume(
        volume, final_zip, Path(args.out), args.generator,
        disk_index=args.disk_index, max_per_class=args.max_per_class,
    )


if __name__ == "__main__":
    main()
