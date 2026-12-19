"""Pack the crop cache into per-region uint8 memmaps.

The classifier is not compute-bound, it is decode-bound: a probe measured ~200
img/s for MobileNetV3-Small at 128px, which is an order of magnitude below what
the GPU can consume. The cost is 355k individual JPEG opens and decodes per epoch,
repeated 30 times.

Decoding once into a contiguous uint8 array turns each __getitem__ into a memmap
slice. The crops are byte-identical to the JPEGs on disk -- this is a storage
format for the same cache, not a different dataset -- and the JPEGs are kept, so
the QA sheets and every verification script still work against them.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from concurrent.futures import ProcessPoolExecutor

from ppe.assemble import REPO
from ppe.labels import HEADS


def _read(args):
    i, path, size = args
    img = cv2.imread(str(path))
    if img is None:
        return i, None
    if img.shape[0] != size or img.shape[1] != size:
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return i, cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def pack(root: Path, region: str, size: int, workers: int = 10) -> Path:
    rows = [r for r in json.loads((root / "crops.json").read_text())
            if r["region"] == region and r.get("path")]
    out = root / f"packed_{region}.npy"
    meta = root / f"packed_{region}.json"
    if out.exists() and meta.exists():
        m = json.loads(meta.read_text())
        if m["n"] == len(rows) and m["size"] == size:
            print(f"  {region}: already packed ({m['n']:,} crops)")
            return out

    arr = np.lib.format.open_memmap(
        out, mode="w+", dtype=np.uint8, shape=(len(rows), size, size, 3))
    jobs = [(i, root / r["path"], size) for i, r in enumerate(rows)]
    t0 = time.perf_counter()
    missing = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for k, (i, img) in enumerate(ex.map(_read, jobs, chunksize=256)):
            if img is None:
                missing += 1
                continue
            arr[i] = img
            if (k + 1) % 50000 == 0:
                print(f"    {k + 1:,}/{len(rows):,}  "
                      f"{(k + 1) / (time.perf_counter() - t0):.0f} crops/s", flush=True)
    arr.flush()
    del arr
    meta.write_text(json.dumps({"n": len(rows), "size": size, "region": region,
                                "missing": missing}), encoding="utf-8")
    print(f"  {region}: {len(rows):,} crops -> {out.name} "
          f"({out.stat().st_size / 2**30:.2f} GB, {missing} unreadable, "
          f"{time.perf_counter() - t0:.0f}s)")
    return out


def main() -> None:
    from ppe.train_cls import cls_cfg, latest_crops
    root = latest_crops()
    size = cls_cfg()["crops"]["input_size"]
    print(f"packing {root.name} at {size}px")
    for region in HEADS:
        pack(root, region, size)


if __name__ == "__main__":
    main()
