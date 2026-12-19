"""Phase E -- export the cascade for Raspberry Pi 5 and benchmark it.

The 33-41 FPS figure quoted throughout is an RTX 3070 Ti number. The Pi has zero
measurements, and the plan's whole premise is an edge detector feeding a GPU
server, so an unmeasured hardware claim is a specification error, not a gap.

This does two separable jobs:

  export     runs on this machine. YOLO26n -> NCNN for the detector, and
             MobileNetV3-Small -> ONNX for the three classifiers. Produces a
             self-contained bundle under `deploy/pi5/`.
  benchmark  runs ON the Pi. Times the detector, the classifiers and the full
             cascade, records the latency breakdown, and samples SoC temperature
             and clock throughout so a thermally-throttled number cannot be
             mistaken for a steady-state one.

The benchmark deliberately reports the breakdown rather than one FPS: the plan's
deployment splits Stage 1 to the edge and Stage 2 to a server, so the detector
figure alone is the one that decides whether that split is necessary.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

BUNDLE = Path("deploy/pi5")


# ------------------------------------------------------------------ export
def export(imgsz: int = 640) -> dict:
    import torch
    from ultralytics import YOLO
    from ppe.assemble import REPO
    from ppe.labels import HEADS
    from ppe.train_det import det_cfg

    out = REPO / BUNDLE
    out.mkdir(parents=True, exist_ok=True)
    cfg = det_cfg()
    info = {"imgsz": imgsz, "detector": {}, "classifiers": {}}

    w = REPO / cfg["project"] / cfg["name"] / "weights" / "best.pt"
    print(f"detector: {w}")
    m = YOLO(str(w))
    # NCNN is the Ultralytics-recommended ARM CPU target; it beats ONNXRuntime
    # on Pi-class hardware because it ships hand-written NEON kernels.
    p = m.export(format="ncnn", imgsz=imgsz, half=False)
    src = Path(p)
    dst = out / src.name
    if src.resolve() != dst.resolve():
        if src.is_dir():
            import shutil
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            dst.write_bytes(src.read_bytes())
    info["detector"] = {"format": "ncnn", "path": str(dst.relative_to(REPO)),
                        "weights": str(w.relative_to(REPO))}
    print(f"  -> {dst}")

    import timm
    for region in HEADS:
        ck = REPO / "runs" / "cls" / region / "best.pt"
        if not ck.exists():
            print(f"  {region}: no weights, skipped")
            continue
        blob = torch.load(ck, map_location="cpu", weights_only=False)
        net = timm.create_model(blob["backbone"], pretrained=False,
                                num_classes=len(blob["names"]))
        net.load_state_dict(blob["state_dict"])
        net.eval()
        size = blob["input_size"]
        onnx_path = out / f"{region}_cls.onnx"
        torch.onnx.export(
            net, torch.zeros(1, 3, size, size), str(onnx_path),
            input_names=["input"], output_names=["logits"],
            dynamic_axes={"input": {0: "n"}, "logits": {0: "n"}},
            opset_version=17)
        info["classifiers"][region] = {
            "path": str(onnx_path.relative_to(REPO)),
            "input_size": size, "padding": blob["padding"],
            "names": blob["names"],
            "thresholds": {k: v["threshold"] for k, v in blob["thresholds"].items()},
        }
        print(f"  {region}_cls -> {onnx_path.name} ({size}px)")

    (out / "bundle.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    readme = out / "README.md"
    readme.write_text(
        "# Pi 5 deployment bundle\n\n"
        "Copy this whole directory to the Pi, then:\n\n"
        "```\n"
        "pip install ncnn onnxruntime opencv-python-headless numpy\n"
        "python export_edge.py benchmark --images <dir> --n 100\n"
        "```\n\n"
        "`bundle.json` carries the input size, padding and deployed thresholds "
        "for each classifier, so the Pi side needs no access to the training "
        "repo.\n", encoding="utf-8")
    print(f"\nbundle -> {out}")
    return info


# --------------------------------------------------------------- benchmark
def _soc_stats() -> dict:
    """Pi thermal and clock state. Silently degrades on non-Pi hardware."""
    out = {}
    t = Path("/sys/class/thermal/thermal_zone0/temp")
    if t.exists():
        try:
            out["temp_c"] = int(t.read_text().strip()) / 1000.0
        except (OSError, ValueError):
            pass
    for cmd, key in (("measure_clock arm", "arm_hz"),
                     ("get_throttled", "throttled")):
        try:
            r = subprocess.run(["vcgencmd", *cmd.split()], capture_output=True,
                               text=True, timeout=5)
            if r.returncode == 0 and "=" in r.stdout:
                out[key] = r.stdout.strip().split("=")[1]
        except (OSError, subprocess.SubprocessError):
            pass
    return out


def benchmark(images_dir: Path, n: int, bundle_dir: Path, conf: float = 0.15) -> dict:
    import cv2
    import numpy as np

    info = json.loads((bundle_dir / "bundle.json").read_text())
    imgsz = info["imgsz"]
    paths = sorted(p for p in images_dir.iterdir()
                   if p.suffix.lower() in (".jpg", ".jpeg", ".png"))[:n]
    if not paths:
        raise SystemExit(f"no images in {images_dir}")

    from ultralytics import YOLO
    det = YOLO(str((bundle_dir / Path(info["detector"]["path"]).name)))

    import onnxruntime as ort
    sess = {}
    for region, e in info["classifiers"].items():
        sess[region] = (ort.InferenceSession(
            str(bundle_dir / Path(e["path"]).name),
            providers=["CPUExecutionProvider"]), e)

    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)

    t_read = t_det = t_crop = t_cls = 0.0
    n_regions = 0
    samples = []
    print(f"{len(paths)} images, imgsz {imgsz}, conf {conf}", flush=True)
    t_start = time.perf_counter()
    for i, p in enumerate(paths):
        t0 = time.perf_counter()
        img = cv2.imread(str(p))
        t1 = time.perf_counter()
        if img is None:
            continue
        r = det.predict(img, imgsz=imgsz, conf=conf, verbose=False)[0]
        t2 = time.perf_counter()

        H, W = img.shape[:2]
        boxes = r.boxes.xyxy.cpu().numpy() if len(r.boxes) else np.zeros((0, 4))
        cls = r.boxes.cls.cpu().numpy().astype(int) if len(r.boxes) else np.zeros(0, int)
        names = ["person", "head", "hand", "torso"]
        batches = {}
        for region, (_s, e) in sess.items():
            idx = [k for k in range(len(cls)) if names[int(cls[k])] == region]
            if not idx:
                continue
            size, pad = e["input_size"], e["padding"]
            arr = np.empty((len(idx), 3, size, size), np.float32)
            for j, k in enumerate(idx):
                x1, y1, x2, y2 = boxes[k]
                bw, bh = x2 - x1, y2 - y1
                x1 = max(int(x1 - pad * bw), 0)
                y1 = max(int(y1 - pad * bh), 0)
                x2 = min(int(x2 + pad * bw), W)
                y2 = min(int(y2 + pad * bh), H)
                c = img[y1:y2, x1:x2]
                if c.size == 0:
                    c = np.zeros((size, size, 3), np.uint8)
                c = cv2.resize(c, (size, size), interpolation=cv2.INTER_AREA)
                c = cv2.cvtColor(c, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                arr[j] = ((c - mean) / std).transpose(2, 0, 1)
            batches[region] = arr
            n_regions += len(idx)
        t3 = time.perf_counter()
        for region, arr in batches.items():
            s, _e = sess[region]
            s.run(None, {"input": arr})
        t4 = time.perf_counter()

        t_read += t1 - t0
        t_det += t2 - t1
        t_crop += t3 - t2
        t_cls += t4 - t3
        if i % 10 == 0:
            samples.append({"i": i, "t": round(time.perf_counter() - t_start, 1),
                            **_soc_stats()})
    total = time.perf_counter() - t_start
    k = len(paths)

    out = {
        "device": platform.uname()._asdict(),
        "n_images": k, "imgsz": imgsz, "conf": conf,
        "regions_classified": n_regions,
        "regions_per_image": n_regions / max(k, 1),
        "ms_per_image": {
            "read": 1000 * t_read / k, "detector": 1000 * t_det / k,
            "crop": 1000 * t_crop / k, "classifiers": 1000 * t_cls / k,
            "total": 1000 * total / k,
        },
        "fps": {
            "detector_only": k / max(t_det, 1e-9),
            "end_to_end": k / max(total, 1e-9),
        },
        "thermal": samples,
    }
    print(f"\n{'stage':<14}{'ms/image':>10}{'share':>9}")
    for stage, ms in out["ms_per_image"].items():
        if stage == "total":
            continue
        print(f"{stage:<14}{ms:>10.1f}{100 * ms / out['ms_per_image']['total']:>8.0f}%")
    print(f"{'TOTAL':<14}{out['ms_per_image']['total']:>10.1f}")
    print(f"\ndetector alone : {out['fps']['detector_only']:.2f} FPS")
    print(f"full cascade   : {out['fps']['end_to_end']:.2f} FPS")
    print(f"regions/image  : {out['regions_per_image']:.1f}")
    if samples and "temp_c" in samples[0]:
        temps = [s["temp_c"] for s in samples if "temp_c" in s]
        print(f"SoC temp       : {min(temps):.1f} -> {max(temps):.1f} C")
        thr = [s.get("throttled") for s in samples if s.get("throttled")]
        if thr:
            print(f"throttled flag : {thr[-1]}  (0x0 = never throttled)")
    else:
        print("SoC temp       : unavailable (not a Pi)")

    p = bundle_dir / "benchmark.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwrote {p}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--imgsz", type=int, default=640)
    b = sub.add_parser("benchmark")
    b.add_argument("--images", required=True)
    b.add_argument("--n", type=int, default=100)
    b.add_argument("--bundle", default=None)
    b.add_argument("--conf", type=float, default=0.15)
    args = ap.parse_args()

    if args.cmd == "export":
        export(args.imgsz)
    else:
        from ppe.assemble import REPO
        bd = Path(args.bundle) if args.bundle else REPO / BUNDLE
        benchmark(Path(args.images), args.n, bd, args.conf)


if __name__ == "__main__":
    main()
