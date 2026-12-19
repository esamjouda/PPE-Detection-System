"""Multi-format corpus loader for the merged corpus build.

One adapter per source, each reading that source's real annotation files.  No
class list is taken from documentation -- every name comes out of a data.yaml,
VOC XML, COCO JSON or directory name actually present on disk.

Common record format returned by every adapter:
    images: list of dicts {path, width, height, split}
    boxes:  (N, 6) float array -- img_idx, cls_id, x1, y1, x2, y2  in PIXELS
    names:  list[str] indexed by cls_id
"""
from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
RAW = REPO / "data" / "raw"
CACHE = REPO / "data" / "analysis_cache"
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

SOURCES = [
    "roboflow_ppe_combined", "sh17", "shwd", "chvg", "shel5k",
    "facemask_detection", "cppe5", "pictor_v3",
    "facemask_12k", "facemask_7553",
]
# Sources with no boxes at all -- classification-only, folder per class.
CLASSIFICATION_ONLY = {"facemask_12k", "facemask_7553"}


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _size(path: Path):
    try:
        with Image.open(path) as im:
            return im.size
    except Exception:
        return (0, 0)


def _sizes_parallel(paths, workers=12):
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_size, paths, chunksize=128))


def _voc_objects(xml_path: Path):
    """Parse a VOC XML by TAG NAME (sh17 orders xmin/xmax/ymin/ymax, shel5k
    orders xmin/ymin/xmax/ymax -- positional parsing would silently corrupt)."""
    try:
        root = ET.parse(xml_path).getroot()
    except Exception:
        return None, []
    size = root.find("size")
    wh = (0, 0)
    if size is not None:
        try:
            wh = (int(float(size.findtext("width", "0"))),
                  int(float(size.findtext("height", "0"))))
        except ValueError:
            wh = (0, 0)
    out = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip()
        bb = obj.find("bndbox")
        if bb is None or not name:
            continue
        try:
            x1 = float(bb.findtext("xmin")); y1 = float(bb.findtext("ymin"))
            x2 = float(bb.findtext("xmax")); y2 = float(bb.findtext("ymax"))
        except (TypeError, ValueError):
            continue
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1
        out.append((name, x1, y1, x2, y2))
    return wh, out


def _voc_job(args):
    xml_path, img_path = args
    wh, objs = _voc_objects(xml_path)
    if not wh or wh[0] == 0:
        wh = _size(img_path)
    return wh, objs


def _pack(images, per_image_objs, name_order=None):
    names, idx_of = [], {}
    if name_order:
        names = list(name_order)
        idx_of = {n: i for i, n in enumerate(names)}
    rows = []
    for i, objs in enumerate(per_image_objs):
        for name, x1, y1, x2, y2 in objs:
            if name not in idx_of:
                idx_of[name] = len(names)
                names.append(name)
            rows.append((i, idx_of[name], x1, y1, x2, y2))
    boxes = np.asarray(rows, dtype=np.float64) if rows else np.zeros((0, 6))
    return {"images": images, "boxes": boxes, "names": names}


# --------------------------------------------------------------------------
# adapters
# --------------------------------------------------------------------------
def load_roboflow_ppe_combined():
    root = RAW / "roboflow_ppe_combined"
    names = list(yaml.safe_load((root / "data.yaml").read_text())["names"])
    images, per_image = [], []
    for split in ("train", "valid", "test"):
        lbl_dir, img_dir = root / split / "labels", root / split / "images"
        lbls = sorted(p for p in lbl_dir.iterdir() if p.suffix == ".txt")
        paths = [img_dir / (p.stem + ".jpg") for p in lbls]
        # An earlier pass already measured every image header for this source; reuse it
        # rather than re-decoding 44k JPEG headers.
        stage_a = CACHE / f"{split}.npz"
        sizes = None
        if stage_a.exists():
            z = np.load(stage_a, allow_pickle=True)
            lut = {str(s): tuple(sz) for s, sz in zip(z["stems"], z["sizes"])}
            if all(p.stem in lut for p in lbls):
                sizes = [lut[p.stem] for p in lbls]
        if sizes is None:
            sizes = _sizes_parallel(paths)
        for lp, ip, (w, h) in zip(lbls, paths, sizes):
            objs = []
            for line in lp.read_text().splitlines():
                p = line.split()
                if len(p) < 5:
                    continue
                c, xc, yc, bw, bh = int(float(p[0])), *map(float, p[1:5])
                objs.append((names[c], (xc - bw / 2) * w, (yc - bh / 2) * h,
                             (xc + bw / 2) * w, (yc + bh / 2) * h))
            images.append({"path": ip, "width": w, "height": h, "split": split})
            per_image.append(objs)
    return _pack(images, per_image, names)


def load_sh17():
    """SH17 ships YOLO .txt (numeric) AND VOC XML (named) for every image.
    The VOC files are authoritative for names; the id->name map is recovered by
    matching boxes between the two formats rather than assumed."""
    root = RAW / "sh17"
    xmls = sorted((root / "voc_labels").glob("*.xml"))
    img_dir = root / "images"
    by_stem = {}
    for p in img_dir.iterdir():
        if p.suffix.lower() in IMG_EXT:
            by_stem[p.stem] = p
    pairs, paths = [], []
    for x in xmls:
        ip = by_stem.get(x.stem)
        if ip is None:
            continue
        pairs.append((x, ip))
        paths.append(ip)
    with ProcessPoolExecutor(max_workers=12) as ex:
        res = list(ex.map(_voc_job, pairs, chunksize=64))
    images, per_image = [], []
    for (x, ip), (wh, objs) in zip(pairs, res):
        images.append({"path": ip, "width": wh[0], "height": wh[1], "split": None})
        per_image.append(objs)
    d = _pack(images, per_image)

    # recover YOLO id -> VOC name using per-image box matching
    votes = {}
    lbl_dir = root / "labels"
    for i, im in enumerate(images[:1500]):
        lp = lbl_dir / (im["path"].stem + ".txt")
        if not lp.exists() or im["width"] == 0:
            continue
        w, h = im["width"], im["height"]
        yolo = []
        for line in lp.read_text().splitlines():
            p = line.split()
            if len(p) < 5:
                continue
            c, xc, yc, bw, bh = int(float(p[0])), *map(float, p[1:5])
            yolo.append((c, (xc - bw / 2) * w, (yc - bh / 2) * h,
                         (xc + bw / 2) * w, (yc + bh / 2) * h))
        vocb = d["boxes"][d["boxes"][:, 0] == i]
        for c, x1, y1, x2, y2 in yolo:
            if not len(vocb):
                continue
            dist = (np.abs(vocb[:, 2] - x1) + np.abs(vocb[:, 3] - y1)
                    + np.abs(vocb[:, 4] - x2) + np.abs(vocb[:, 5] - y2))
            k = int(np.argmin(dist))
            if dist[k] < 0.01 * (w + h):
                votes.setdefault(c, {})
                nm = d["names"][int(vocb[k, 1])]
                votes[c][nm] = votes[c].get(nm, 0) + 1
    d["yolo_id_to_name"] = {
        c: max(v.items(), key=lambda t: t[1]) for c, v in sorted(votes.items())
    }
    return d


def _load_voc_dir(img_dir: Path, ann_dir: Path, split=None, img_exts=IMG_EXT):
    by_stem = {}
    for p in img_dir.iterdir():
        if p.suffix.lower() in img_exts:
            by_stem[p.stem] = p
    pairs = []
    for x in sorted(ann_dir.glob("*.xml")):
        ip = by_stem.get(x.stem)
        if ip is not None:
            pairs.append((x, ip))
    with ProcessPoolExecutor(max_workers=12) as ex:
        res = list(ex.map(_voc_job, pairs, chunksize=64))
    images, per_image = [], []
    for (x, ip), (wh, objs) in zip(pairs, res):
        images.append({"path": ip, "width": wh[0], "height": wh[1], "split": split})
        per_image.append(objs)
    return _pack(images, per_image)


def load_shwd():
    """SHWD / VOC2028 -- Pascal VOC layout, classes 'hat' and 'person'
    (where 'person' actually denotes a bare head; verified manually)."""
    root = RAW / "shwd"
    return _load_voc_dir(root / "JPEGImages", root / "Annotations")


def load_chvg():
    d = RAW / "chvg" / "CHVG-Dataset"
    return _load_voc_dir(d, d)


def load_shel5k():
    root = RAW / "shel5k"
    return _load_voc_dir(root / "Images", root / "Annotations")


def load_facemask_detection():
    root = RAW / "facemask_detection"
    return _load_voc_dir(root / "images", root / "annotations")


def load_cppe5():
    root = RAW / "cppe5"
    images, per_image, names = [], [], []
    idx_of, rows, gidx = {}, [], {}
    for split in ("train", "test"):
        jf = root / "annotations" / f"{split}.json"
        if not jf.exists():
            continue
        js = json.loads(jf.read_text())
        cats = {c["id"]: c["name"] for c in js["categories"]}
        for im in js["images"]:
            p = root / "images" / im["file_name"]
            gidx[(split, im["id"])] = len(images)
            images.append({"path": p, "width": int(im["width"]),
                           "height": int(im["height"]), "split": split})
            per_image.append([])
        for an in js["annotations"]:
            i = gidx.get((split, an["image_id"]))
            if i is None:
                continue
            x, y, w, h = an["bbox"]
            per_image[i].append((cats[an["category_id"]], x, y, x + w, y + h))
    return _pack(images, per_image)


def load_pictor_v3():
    """Pictor-v3 labels are aggregated per split/approach:
        <filename>\\t x1,y1,x2,y2,cls \\t ...
    Approach 1 carries the finest-grained boxes; the class meaning is inferred
    empirically rather than assumed."""
    root = RAW / "pictor_v3"
    img_dir = root / "Images"
    by_stem = {p.name: p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT}
    per_file, splits = {}, {}
    for lf in sorted((root / "Labels").glob("*approach-01*.txt")):
        split = re.search(r"_(train|valid|test)\.txt$", lf.name).group(1)
        for line in lf.read_text().splitlines():
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            fn = parts[0].strip()
            objs = []
            for tok in parts[1:]:
                v = tok.strip().split(",")
                if len(v) != 5:
                    continue
                x1, y1, x2, y2, c = map(float, v)
                objs.append((f"class_{int(c)}", x1, y1, x2, y2))
            per_file[fn] = objs
            splits[fn] = split
    fns = [f for f in sorted(per_file) if f in by_stem]
    paths = [by_stem[f] for f in fns]
    sizes = _sizes_parallel(paths)
    images = [{"path": p, "width": w, "height": h, "split": splits[f]}
              for f, p, (w, h) in zip(fns, paths, sizes)]
    return _pack(images, [per_file[f] for f in fns])


def _load_folder_classification(root: Path, split_dirs):
    images, per_image = [], []
    for split, sub in split_dirs:
        d = root / sub if sub else root
        if not d.exists():
            continue
        for cls_dir in sorted(p for p in d.iterdir() if p.is_dir()):
            for p in sorted(cls_dir.iterdir()):
                if p.suffix.lower() in IMG_EXT:
                    images.append({"path": p, "width": 0, "height": 0,
                                   "split": split, "label": cls_dir.name})
                    per_image.append([])
    sizes = _sizes_parallel([im["path"] for im in images])
    for im, (w, h) in zip(images, sizes):
        im["width"], im["height"] = w, h
    d = _pack(images, per_image)
    d["labels"] = sorted({im["label"] for im in images})
    return d


def load_facemask_12k():
    return _load_folder_classification(
        RAW / "facemask_12k",
        [("train", "Train"), ("valid", "Validation"), ("test", "Test")],
    )


def load_facemask_7553():
    return _load_folder_classification(RAW / "facemask_7553", [(None, None)])


LOADERS = {
    "roboflow_ppe_combined": load_roboflow_ppe_combined,
    "sh17": load_sh17,
    "shwd": load_shwd,
    "chvg": load_chvg,
    "shel5k": load_shel5k,
    "facemask_detection": load_facemask_detection,
    "cppe5": load_cppe5,
    "pictor_v3": load_pictor_v3,
    "facemask_12k": load_facemask_12k,
    "facemask_7553": load_facemask_7553,
}


def load(name: str):
    return LOADERS[name]()


def load_cached(name: str, force=False):
    """npz cache of the parsed annotations (paths kept as str)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"corpus_{name}.npz"
    if f.exists() and not force:
        z = np.load(f, allow_pickle=True)
        return {"images": list(z["images"]), "boxes": z["boxes"],
                "names": list(z["names"]),
                "extra": json.loads(str(z["extra"]))}
    d = load(name)
    extra = {k: v for k, v in d.items() if k not in ("images", "boxes", "names")}
    imgs = [{"path": str(i["path"]), "width": i["width"], "height": i["height"],
             "split": i["split"], **({"label": i["label"]} if "label" in i else {})}
            for i in d["images"]]
    np.savez_compressed(
        f, images=np.asarray(imgs, dtype=object), boxes=d["boxes"],
        names=np.asarray(d["names"], dtype=object),
        extra=json.dumps(extra, default=str),
    )
    return {"images": imgs, "boxes": d["boxes"], "names": d["names"], "extra": extra}
