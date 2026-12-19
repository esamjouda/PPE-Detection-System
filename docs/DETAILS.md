# Real-Time PPE Detection System — technical details

This is the full reference. For the overview, see the [README](../README.md).

**Esam Jouda** · Machine Vision course project · UCSI University · Jun – Aug 2026

A computer vision system that checks whether workers are wearing helmets, masks, eye protection, gloves, and safety vests in photos, videos, and live webcam feeds.

The system uses a fused **YOLO26n detector with 2.51M parameters** to locate body regions and predict PPE use in a single forward pass. It achieved the highest **mean item F1 (0.763)** of the three architectures evaluated at 640 px.

**Tech stack:** Python · PyTorch · Ultralytics YOLO · OpenCV · NumPy

[How it works](#how-it-works) · [Results](#results) · [Run the demo](#run-the-demo) · [Repository structure](#repository-structure)

## How it works

A worker can wear a helmet and goggles while missing a mask. The challenge is representing all three observations on the same head without requiring separate, competing detections.

The fused detector predicts eight scores per anchor. The first three determine the body region, while the remaining five use independent sigmoid outputs to predict PPE attributes.

| Detected region | PPE attributes |
| --- | --- |
| `person` | Safety vest |
| `head` | Helmet, mask, eye protection |
| `hand` | Gloves |

The demo associates detected heads and hands with workers using bounding box containment. It then displays each worker's equipment status, distinguishing between worn, missing, and unchecked items.

![System architecture showing data preparation, model training, fused inference, and per-worker compliance decisions](images/system_architecture.png)

The final "Alert and analytics" box belongs to the original deployment and is not part of this repository.

## Dataset and training

The final dataset contains **34,722 images** and **241,661 bounding boxes** merged from nine public datasets.

| Dataset | Dataset | Dataset |
| --- | --- | --- |
| Roboflow PPE-Combined | SH17 | SHEL5K |
| Ultralytics Construction-PPE | SHWD | CHVG |
| CPPE-5 | Pictor-v3 | Facemask Detection |

### Data preparation

Combining datasets introduced two main challenges. Some sources shared near-duplicate images, while others annotated only a subset of the PPE items.

- **Deduplication** — Perceptual hashing identified near-duplicate images across sources.
- **Leakage prevention** — A scene-level split kept related images together, preventing duplicates from crossing training, validation, and test folds.
- **Annotation normalization** — Different annotation conventions were mapped to a common set of three body regions and five PPE attributes.
- **Partial-label learning** — Each item label was encoded as present, absent, or unknown. Masked binary cross-entropy ensured that unknown labels contributed zero gradient.

For example, a dataset that annotates helmets but provides no mask annotations can still contribute to helmet training without teaching the model that masks are absent.

| Split | Images |
| --- | ---: |
| Training | 24,644 |
| Validation | 5,515 |
| Test | 4,563 |
| **Total** | **34,722** |

### Training strategy

The final YOLO26n model used progressive resizing to improve detection of smaller body regions.

- **Model A** trained for 40 epochs at 640 px.
- **Model B** started from Model A's weights and was fine-tuned for another 20 epochs at 960 px.

## Results

### Architecture comparison

I evaluated three approaches to determine how best to combine body region detection with PPE classification.

- **Single-stage status-pair detector** — An 11-class YOLO detector using paired classes such as `helmet` and `no_helmet`.
- **Detect-then-classify cascade** — A YOLO detector followed by three MobileNetV3-Small classifiers operating on cropped body regions.
- **Fused multi-label detector** — A single network predicting body regions and their PPE attributes simultaneously.

All three architectures used the same data, test fold and benchmark, with pure inference measured at 640 px. The fused arm also enabled region class weighting, a classification gain of 1.0 instead of 0.5 and an assigner top-k of 13 instead of 10 (see `configs/fused.yaml`), so its result reflects the label scheme and those settings together.

| Architecture | Networks | Mean item F1 | FPS | Latency (ms/image) |
| --- | ---: | ---: | ---: | ---: |
| Single-stage status-pair detector | 1 | 0.743 | **106.6** | **9.4** |
| Detect-then-classify cascade | 4 | 0.751 | 41.2 | 24.3 |
| **Fused multi-label detector (selected)** | **1** | **0.763** | 66.3 | 15.1 |

![Mean item F1 comparison across the three architectures](images/architecture_f1.png)

The single-stage detector was the fastest. The fused detector achieved the highest mean item F1 and ran approximately 1.6 times faster than the cascade while requiring only one network.

I selected the fused architecture and subsequently compared YOLO26n with YOLOv8n. **YOLO26n achieved higher F1 on all three body region classes**, making it the final choice.

### Final model speed

Both benchmarks below were measured on an NVIDIA GeForce RTX 3070 Ti Laptop GPU with 8 GB of VRAM.

#### Pure inference

This benchmark measured network inference only, using a batch size of one after warmup.

| Input resolution | Inference speed |
| --- | ---: |
| 640 px | 301 FPS |
| 960 px | 160 FPS |

#### Deployed application

The full application included frame capture, model inference, overlays, compliance decisions, serial output to the microcontroller, dashboard streaming, and event logging.

| Input resolution | Full pipeline speed |
| --- | ---: |
| 960 px | 6.4–7.1 FPS |

The standalone `demo.py` provided in this repository covers detection, PPE assessment, and visualization.

### Limitations

- **Hand detection** had the lowest recall of the three body regions, limiting the system's ability to assess gloves.
- **Missed body regions** prevent the associated equipment from being checked. The demo marks these items as `not seen` to avoid reporting unsupported compliance decisions.
- **Video inference** operates on individual frames without tracking workers across frames.
- **Machine-generated person labels:** person boxes on the 17,242 images that lacked them were pseudo-labelled by a pretrained COCO model, so part of the person ground truth is automatic rather than human.

## Run the demo

### 1. Install prerequisites

- Python 3.11
- Git
- [Git LFS](https://git-lfs.com/)

The trained model weights are stored using Git LFS. **Install and initialize Git LFS before cloning the repository.**

```bash
git lfs install
git clone https://github.com/esamjouda/PPE-Detection-System.git
cd PPE-Detection-System
git lfs pull
```

### 2. Install dependencies

Create a virtual environment.

```bash
python -m venv .venv
```

Activate it on Windows PowerShell.

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on macOS and Linux.

```bash
source .venv/bin/activate
```

Install the required packages.

```bash
python -m pip install -r requirements.txt
```

### 3. Start the interactive demo

```bash
python demo.py
```

The interactive menu lets you select a model, operating mode, and input source.

The demo automatically uses CUDA when available and otherwise runs on the CPU.

### Command-line examples

**Run detection on an image**

```bash
python demo.py --image path/to/photo.jpg
```

**Save an annotated image and export detections as JSON**

```bash
python demo.py --image path/to/photo.jpg --save result.jpg --json detections.json
```

**Process a video**

```bash
python demo.py --video path/to/video.mp4 --model B
```

**Run a webcam in safety mode**

```bash
python demo.py --camera 0 --model B --mode safety
```

**Compare all three checkpoints side by side**

```bash
python demo.py --image path/to/photo.jpg --model all
```

Press `q` in the preview window to stop a video or webcam feed.

### Available models

| Model | Architecture | Default input | Checkpoint |
| --- | --- | ---: | --- |
| `A` | YOLO26n | 640 px | `weights/yolo2026n_640.pt` |
| `B` (default) | YOLO26n | 960 px | `weights/yolo2026n_960.pt` |
| `V8` | YOLOv8n | 640 px | `weights/yolov8n_640.pt` |

### Operating modes

| Mode | Behavior |
| --- | --- |
| `balanced` (default) | Balances precision and recall using the configured detection and item thresholds. |
| `safety` | Prioritizes identifying missing equipment, with a higher risk of false alarms. |

### Command-line options

| Argument | Description |
| --- | --- |
| `--image` | Path to an input image. |
| `--video` | Path to an input video. |
| `--camera` | Webcam index, such as `0`. |
| `--model` | Select `A`, `B`, `V8`, `both` (A and B), or `all`. |
| `--mode` | Select `balanced` or `safety`. |
| `--imgsz` | Override the model's default input resolution. |
| `--save` | Specify the annotated output path for an image. |
| `--json` | Export raw image detections to a JSON file. |
| `--device` | Select an inference device, such as `cpu` or `cuda`. |
| `--no-menu` | Skip the interactive menu. |

Model settings and decision thresholds are defined in [`configs/demo.yaml`](../configs/demo.yaml).

## Repository structure

```text
PPE-Detection-System/
├── README.md
├── LICENSE
├── requirements.txt
├── demo.py                      # Interactive and command-line inference
├── configs/                     # Dataset, training, and inference settings
├── data/                        # Local dataset directory
├── docs/
│   ├── DETAILS.md               # This file
│   ├── PROJECT_SUMMARY.md       # Detailed methodology and experimental results
│   └── images/                  # Architecture diagram and comparison chart
├── scripts/                     # Dataset preparation, training, and evaluation
├── src/
│   └── ppe/                     # Shared data and inference utilities plus training and evaluation modules for all three architectures
└── weights/                     # Trained checkpoints managed by Git LFS
```

The training images are excluded from the repository. The included checkpoints allow the demo to run without downloading the training datasets.

### Training and evaluation code

The training and evaluation modules for all three architectures are in `src/ppe/` and run as `python -m ppe.<module>` with `src` on the Python path (for example, `PYTHONPATH=src python -m ppe.train_fused --help`), while the scripts in `scripts/` add `src` automatically.

Training and evaluation require local training datasets that are not distributed, but the supported entry point, `demo.py`, needs only itself, `configs/demo.yaml` and `weights/`.

The final per-item scoring script was lost and is not included, so this repository cannot regenerate the score files that `scripts/evaluate_metrics.py` and `scripts/generate_figures.py` read.

See [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) for further details on dataset preparation, annotation challenges, architecture experiments, and evaluation.

## License

This project is licensed under the [GNU Affero General Public License v3.0 (AGPL-3.0)](../LICENSE). It uses Ultralytics YOLO, which is also licensed under AGPL-3.0.
