# Real-Time PPE Detection System

**Esam Jouda** · Sole software developer, Machine Vision group project · UCSI University · Jun – Aug 2026

Checks whether each worker in a photo, video or webcam feed is wearing a helmet, mask, eye protection, gloves and a safety vest. One fused **YOLO26n** detector (2.51M parameters) finds the body regions and judges their equipment in a single forward pass.

**Python · PyTorch · Ultralytics YOLO · OpenCV · NumPy**

**[Try the live demo](https://esamjouda.github.io/PPE-Detection-System/)**: the model is exported to ONNX and runs in your browser with ONNX Runtime Web, so photos never leave your device.

## Results

Three architectures were compared on the same data, test fold and 640 px inference benchmark. The fused arm also used region class weighting and two training-setting changes, listed in `configs/fused.yaml`.

| Architecture | Networks | Mean item F1 | FPS |
|---|---:|---:|---:|
| Single-stage status-pair detector | 1 | 0.743 | 106.6 |
| Detect-then-classify cascade | 4 | 0.751 | 41.2 |
| **Fused multi-label detector (selected)** | **1** | **0.763** | 66.3 |

On an RTX 3070 Ti Laptop GPU, the final model runs at 301 FPS at 640 px and 160 FPS at 960 px for the network alone. The full deployed application, including capture, overlays, compliance logic, microcontroller output, dashboard and logging, runs at 6.4–7.1 FPS. The microcontroller output, dashboard and logging belong to the original deployment and are not included in this repository.

![Pipeline from data collection and curation through training to fused inference and per-worker compliance](docs/images/system_architecture.png)

The final "Alert and analytics" box belongs to the original deployment and is not part of this repository.

## How it works

- **Data:** 34,722 images and 241,661 boxes merged from nine public datasets, deduplicated with perceptual hashing and split by scene so detected near-duplicates never cross folds.
- **Partial labels:** every item is present, absent or unknown. Masked binary cross-entropy gives unknown labels zero gradient, so a dataset that labels only helmets still trains helmets without teaching the model that masks are missing.
- **Fused head:** three region channels (person, head, hand) and five independent item sigmoids per anchor. The demo then groups heads and hands under each worker.
- **Limitations:** hand detection is the weakest region (recall 0.585), so gloves are checked least reliably. Person boxes on 17,242 images were pseudo-labelled by a pretrained COCO model, so part of the person ground truth is machine-generated.

## Quick start

Requires Python 3.11 and [Git LFS](https://git-lfs.com/), because the trained weights in `weights/` are stored with LFS.

```bash
git lfs install
git clone https://github.com/esamjouda/PPE-Detection-System.git
cd PPE-Detection-System
python -m pip install -r requirements.txt
python demo.py                                   # interactive menu
python demo.py --image path/to/photo.jpg --mode safety   # one image, safety mode
```

All command-line options, the dataset list and the training strategy are in **[docs/DETAILS.md](docs/DETAILS.md)**. The complete methodology is in **[docs/PROJECT_SUMMARY.md](docs/PROJECT_SUMMARY.md)**.

## License

AGPL-3.0, see [LICENSE](LICENSE). The project uses Ultralytics YOLO, which is AGPL-3.0.
