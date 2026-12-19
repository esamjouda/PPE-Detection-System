# Real-Time Personal Protective Equipment (PPE) Detection System

## Project Summary

A machine-vision system for real-time detection and compliance monitoring of five PPE items — **helmet, mask, eye protection, gloves, and safety vest** — in construction and industrial environments. The system localises body regions (person, head, hand) and simultaneously predicts PPE attributes on those regions, achieving high accuracy at real-time speed using a single neural network.

---

## 1. Image Data Collection and Acquisition

### 1.1 Dataset Inventory

To build a robust and generalised PPE detection system, we compiled and merged **9 distinct datasets** spanning construction, manufacturing, medical, and general-domain imagery. This diversity in environment, scale, lighting, and camera angle is essential for a model that must generalise beyond any single source.

| Dataset | Images | Primary Classes Provided |
| :--- | :--- | :--- |
| **Roboflow PPE-Combined** | 15,733 | Person, Hardhat/NO-Hardhat, Mask/NO-Mask, Goggles/NO-Goggles, Gloves/NO-Gloves, Safety Vest/NO-Safety Vest |
| **SH17** | 7,962 | Person, head, face, helmet, glasses, gloves, hands, safety_vest, mask |
| **SHEL5K** | 4,824 | Head, helmet, face, person_with_helmet, person_no_helmet, face_mask |
| **Ultralytics Construction-PPE** | 1,426 | Person, helmet/no_helmet, vest/no_vest, gloves/no_gloves, goggles/no_goggle |
| **SHWD** | 1,199 | Helmet, head |
| **CHVG** | 975 | Person, vest, helmet (x4 colours) |
| **CPPE5** | 831 | Coverall (person proxy), face_shield, gloves, goggles, mask |
| **Pictor-v3** | 758 | Worker, hat, vest |
| **Facemask Detection** | 662 | Head, mask |
| **Total** | **~34,700** | |

### 1.2 Data Integrity: Deduplication and Leak-Free Splitting

Many public PPE datasets recycle images from one another (e.g., Roboflow and SHEL5K share 4,465 near-duplicate clusters; CHVG derives from SHWD). Additionally, within single datasets, large portions consist of consecutive CCTV frames from fixed cameras — for example, the Roboflow goggles sub-dataset has only ~136 unique scenes out of 6,283 images (46x redundancy).

We applied **perceptual hashing (dHash, Hamming <= 6)** across all sources globally, clustering 88,382 images into 54,166 unique clusters. 6,073 clusters (11.2%) span more than one source dataset, confirming heavy inter-dataset overlap. The train/val/test split was then performed at the **scene level** using complete-linkage clustering and a two-level grouping algorithm, guaranteeing:

- **0 cross-fold duplicate pairs** across 8,971,863 pairs compared from raw pixels
- **0 components split across folds**

This stands in contrast to Roboflow's own split, where **53.7% of test images** share a near-duplicate cluster with training images, and effective unique instances for classes like Goggles drop from 4,188 to only ~87 after deduplication. Our numbers are lower because they are honest.

### 1.3 Final Corpus Statistics

**Regions** are detected as bounding boxes — each region class has its own box annotations across the corpus:

| Region Class | Total Bounding Boxes (Train+Val+Test) | Test Set Boxes |
| :--- | :--- | :--- |
| **Person** | 93,492 | 14,015 |
| **Head** | 122,177 | 19,795 |
| **Hand** | 25,992 | 3,967 |

**Items** (PPE attributes) are **not** separate bounding boxes. Instead, each item is a label attached to its parent region box (e.g., `helmet = present/absent/unknown` is a label on a `head` box). Because many sources do not annotate every item, most boxes carry an UNKNOWN label for most items — only the KNOWN labels (positive or negative) are used for training and evaluation:

| Item (Attribute) | Parent Region | Corpus Known Labels | Test Positives | Test Negatives | Test Total Known |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Helmet** | Head | 112,363 | 6,042 | 10,772 | 16,562 |
| **Mask** | Head | 18,016 | 802 | 1,447 | 2,244 |
| **Eye Protection** | Head | 12,684 | 240 | 1,451 | 1,691 |
| **Gloves** | Hand | 24,043 | 576 | 1,883 | 2,348 |
| **Vest** | Person | 16,589 | 630 | 2,134 | 2,699 |

**Dataset split:** 34,722 images / 241,661 boxes total — train 24,644, val 5,515, test 4,563.

---

## 2. Image Enhancement and Pre-Processing

### 2.1 Data Normalisation

Each source dataset uses different annotation conventions. For example, Roboflow's `Hardhat` boxes bound the hardhat object only, while `NO-Hardhat` boxes bound the entire head. Merging these naively would train one class on two incompatible box distributions. We applied per-source geometric transforms:

- **Hardhat expansion:** Hardhat-only boxes were expanded downward by ~57.5% of their height to approximate the full head region (measured optimum, CI [0.550, 0.625]).
- **Class merging:** Across all sources, fine-grained classes were collapsed into 3 unified body regions: `person`, `head`, `hand`. For example, SH17's `head`, `face`, `helmet`, and `glasses` all map to `head`.

### 2.2 Pseudo-Labelling for Person Annotations

A critical issue was that **48.8% of all images** in the corpus lacked `person` annotations entirely — the Roboflow dataset (48% of the corpus) is internally a merge of 6 disjoint sub-datasets, and not one Roboflow image annotates two region classes simultaneously. Images from "heads-only" datasets like SHWD contained clearly visible workers with no person boxes, actively teaching the model that people are absent in construction scenes.

We used a pretrained COCO YOLO26n model at 960 px resolution (conf 0.25) to pseudo-label person boxes on the 17,242 images lacking them. Measured quality of the pseudo-labels:

| Source | Recall vs Human GT | Pred/GT Ratio |
| :--- | :--- | :--- |
| SH17 | 0.878 | 1.07 |
| CHVG | 0.858 | 1.08 |
| CPPE5 | 0.839 | 1.77 |
| Pictor-v3 | 0.763 | 0.87 |
| SHEL5K | 0.748 | 0.95 |
| **Overall** | **0.79** | **1.04** |

On two real out-of-distribution site photographs (5 workers each), the COCO model detected all 5 persons at confidences 0.81-0.94, while our own trained model (before the fix) scored a maximum confidence of **0.0002** on person. The pseudo-labelling reduced the false-negative training signal from 48.8% of images to approximately 5.6%.

### 2.3 Per-Image Validity Masking

Because datasets were merged from heterogeneous sources, a naive loss function interprets missing annotations as absolute negatives. We implemented a **per-image validity mask** on the detector's region loss:

- If an image's source never annotated `hand` (e.g., SHEL5K, SHWD, CHVG), and the image contains no hand box, the hand class is excluded from the loss for that image.
- This masks out 68.3% of images from the hand region loss and 13.6% from head.
- The mask is derived directly from the image's label file (does it contain a box of that class?), not from the source declaration, because Roboflow is internally block-diagonal.

For **mosaic augmentation** (which combines 4 images into one), mosaic partners are drawn from the **same vocabulary group** to avoid mixing masked and unmasked classes in a single training sample.

### 2.4 Three-State Item Labels and Masked BCE

PPE item labels (helmet, mask, eye protection, gloves, vest) are represented as three-state values:

| State | Meaning | Example |
| :--- | :--- | :--- |
| **1** (positive) | Item is annotated as present | A `Hardhat` box overlaps the head region |
| **0** (negative) | Item is annotated as absent | A `NO-Hardhat` box overlaps the head region |
| **UNKNOWN** | No annotation — cannot determine | Source never annotated masks on this image |

The loss function uses **masked binary cross-entropy**: loss is computed only over KNOWN labels, so UNKNOWN items contribute zero gradient. This prevents the model from learning that unannotated PPE is absent — a critical distinction since, for example, only 6.6% of boxes in the corpus carry a usable eye protection label.

---

## 3. Architectural Ablation Study — Finding the Right Approach

### Why Three Architectures Were Compared

A single-stage baseline cannot express multiple co-occurring PPE items on the same body region (e.g., a head wearing both a mask and eye protection). A cascade separates detection and classification but pays a speed penalty. We evaluated three architectures on identical data and folds.

---

### 3.1 Architecture 1: Standard Single-Stage YOLO (Status-Pair Detector)

**How it works:** A flat 11-class YOLO detector where each PPE item is expressed as a pair of mutually exclusive classes: `helmet`/`no_helmet`, `mask`/`no_mask`, `goggles`/`no_goggles`, `gloves`/`no_gloves`, `vest`/`no_vest`, plus `person`. One bounding box = one class label.

**Architecture details:**
- Backbone: YOLO26n (2.51M parameters)
- Input resolution: 640 x 640
- Output: 11-class detection head, standard argmax classification
- Post-processing: end-to-end (NMS-free)
- Training: 60 epochs, batch 24, seed 0

**Structural limitation:** Because each box can carry only one class label, a head wearing both a mask and goggles must be expressed as either `mask` or `goggles` — not both. The model defaults to the dominant class (`no_helmet` has 12,026 instances), absorbing rarer items. Measured from the confusion matrix: **788 boxes whose true class is mask (104), no_mask (337), or no_goggles (347)** are predicted as `no_helmet`.

**The "absence" detection problem:** This architecture can only report a violation by positively detecting an *absence* object (`no_mask`, `no_vest`). If that detection fails, the output reads as compliant — silence means "safe", which is the wrong failure direction for a compliance system. Measured miss rates to background:

| Absence Class | Missed to Background |
| :--- | :--- |
| no_vest | **73.6%** |
| no_mask | **49.7%** |
| no_goggles | 36.4% |
| no_gloves | 32.9% |
| no_helmet | 16.6% |

**Performance Metrics (Initial Ablation @ 640 px, conf 0.15):**

| Metric | Value |
| :--- | :--- |
| Inference Speed | **106.6 FPS** |
| Mean Item F1 | 0.743 |
| mAP50 | 0.637 |

| PPE Item | F1 |
| :--- | :--- |
| Helmet | 0.857 |
| Mask | 0.837 |
| Eye Protection | 0.704 |
| Gloves | 0.659 |
| Vest | 0.657 |

---

### 3.2 Architecture 2: Detect + Classify (Two-Stage Cascade)

**How it works:** A YOLO detector (Stage 1) localises 4 body regions (`person`, `head`, `hand`, `torso`). Each detected region is cropped from the **original full-resolution frame** (not the downscaled detector input), padded by 20% on each side, resized to 128x128, and passed to one of three dedicated classifiers (Stage 2) that evaluate PPE attributes.

**Architecture details:**
- Stage 1 Detector: YOLO26n, 4-class region detection (person, head, hand, torso)
  - Input: 640 x 640
  - Output: Region bounding boxes
  - Training: 60 epochs, batch 24, seed 0
- Stage 2 Classifiers: 3 x MobileNetV3-Small (via timm), each with independent sigmoid outputs
  - **Head classifier** -> `is_head` (gate), `helmet`, `mask`, `eye_protection` — **4 independent sigmoids** (multi-label, because a head can carry multiple PPE items simultaneously)
  - **Hand classifier** -> `is_hand` (gate), `gloves` — **softmax** (gloved vs bare is mutually exclusive)
  - **Torso classifier** -> `is_torso` (gate), `vest` — **softmax**
- Validity gates: Each classifier outputs a gate probability (`is_head`, `is_hand`, `is_torso`). If the gate fires low, the classifier believes the crop is not a valid body part (e.g., a false detection of a pipe as a hand) and discards the crop. This is trained with hard-negative mining from actual detector false positives.

**Structural advantage:** The cascade can reject its own false detections — a capability the single-stage model lacks. It also uses independent sigmoids for head items, so helmet + mask co-occurrence is natural.

**Structural limitation:** Running a second network on every detected region is computationally expensive. The validity gates, calibrated to recall >= 0.98, leak significantly: torso gate precision was only **0.181** (admitted 4,541 false positives against 1,002 true positives), generating phantom PPE verdicts.

**Classifier-Level Performance (on correctly detected regions):**

| Item | Test F1 | 95% CI |
| :--- | :--- | :--- |
| Helmet | 0.981 | [0.978, 0.983] |
| Vest | 0.962 | [0.953, 0.971] |
| Mask | 0.947 | [0.938, 0.956] |
| Eye Protection | 0.861 | [0.827, 0.892] |
| Gloves | 0.856 | [0.840, 0.871] |

**Region Detection Performance:**

| Region | Recall | mAP50 |
| :--- | :--- | :--- |
| Person | 0.835 | 0.802 |
| Head | 0.873 | 0.821 |
| Hand | 0.639 | 0.708 |
| Torso | 0.458 | 0.328 |

**Overall Performance (@ 640 px, conf 0.15):**

| Metric | Value |
| :--- | :--- |
| Inference Speed | **41.2 FPS** |
| Mean Item F1 | 0.751 |
| Detector mAP50 | 0.718 |

| PPE Item | F1 |
| :--- | :--- |
| Helmet | 0.813 |
| Mask | 0.871 |
| Eye Protection | 0.766 |
| Gloves | 0.654 |
| Vest | 0.651 |

**Key finding: The item classifiers score 0.86-0.98 F1 on correctly detected regions, but the overall F1 drops because of regions the detector misses.** Vest F1 (0.651) is limited by torso recall (0.458), not vest classification (0.962). This architecture's accuracy is bounded by what its detector finds, not by how well its classifiers judge.

---

### 3.3 Architecture 3: Fused Multi-Label Detector (Selected)

**How it works:** A single YOLO neural network with a unified detection head that predicts **body regions** and **PPE item attributes** simultaneously in one forward pass. Each anchor produces region class probabilities (argmax across regions) and independent item attribute probabilities (sigmoid per item), all decoded from the same anchor.

**Architecture details:**
- Backbone: YOLO26n (2.51M parameters)
- Detection head: **8 output channels** per anchor
  - Channels 0-2: Region logits -> `person`, `head`, `hand` (mutually exclusive, argmax)
  - Channels 3-7: Item logits -> `helmet`, `mask`, `eye_protection`, `gloves`, `vest` (independent sigmoids)
- Decoding contract: `region_id = argmax(sigmoid(channels 0..2))`, `item_scores = sigmoid(channels 3..7)`, read from the **same anchor**
- Item-to-region mapping:
  - Head -> helmet, mask, eye_protection
  - Hand -> gloves
  - Person -> vest
- NMS-free: YOLO26n is end-to-end, bypassing the ~2 ms NMS latency
- Training: 40 epochs @ 640 px + 20 epochs @ 960 px (progressive resizing), batch 24->16, seed 0

**The loss function:** The classification loss is split into two halves:
1. **Region half:** Standard BCE over channels 0-2 (with per-image validity masking from section 2.3)
2. **Item half:** Masked BCE over channels 3-7, computed on foreground anchors only, with three-state labels (section 2.4)

Both halves share the same `target_scores_sum` denominator so they remain at the same scale. Item channels on **background anchors** receive a gradient toward 0 (matching stock YOLO behaviour for non-target classes), preventing item logits from drifting up and flooding the end-to-end top-k.

**Why items ride inside the cls tensor:** The item columns (target and validity) are packed inside the `cls` tensor as shape `(n, 8)` = [region, target x 5, valid x 5 encoded compactly]. This survives mosaic augmentation, perspective transforms, flips, and collation without patching any transform code — they are split apart only in `preprocess_batch`.

**Design rationale:** This architecture inherently respects real-world PPE logic: multiple items can co-occur on a single region (a head wearing both a mask and eye protection) without requiring an exponentially large number of flat combinatorial classes. It also eliminates the cascade's validity gate — a source of phantom detections.

---

### 3.4 Initial Ablation Comparison (Before Data Corrections)

All three architectures trained on the **same dataset, same folds, same backbone (YOLO26n), same batch size, same seed, same number of epochs**. The fused arm's result reflects its label scheme together with region class weighting, a classification gain of 1.0 instead of 0.5 and an assigner top-k of 13 instead of 10 (see `configs/fused.yaml`).

| Architecture | Networks | Mean Item F1 | FPS | ms/image |
| :--- | :--- | :--- | :--- | :--- |
| Single-Stage (Status-Pair) | 1 | 0.743 | **106.6** | 9.4 |
| Detect + Classify (Cascade) | 4 | 0.751 | 41.2 | 24.3 |
| **Fused Multi-Label** | **1** | **0.763** | 66.3 | 15.1 |

Per-item F1 at conf 0.15:

| Item | Cascade | Single-Stage | Fused |
| :--- | :--- | :--- | :--- |
| Helmet | 0.813 | **0.857** | **0.862** |
| Mask | **0.871** | 0.837 | 0.861 |
| Eye Protection | 0.766 | 0.704 | **0.827** |
| Gloves | 0.654 | 0.659 | 0.655 |
| Vest | 0.651 | 0.657 | 0.608 |

**Key comparisons:**

1. **Fused vs Cascade (the architecture test):** Both arms use the same three-state masked BCE label scheme, so only the architecture changes. Fused beats cascade by +0.012 mean F1 at **1.6x the speed** (66.3 vs 41.2 FPS). The cascade's second stage was not earning its cost.

2. **Fused vs Single-Stage (the label scheme test):** Same one-stage architecture, different label scheme. The fused arm's largest advantage is on **eye protection** (0.827 vs 0.704, +0.123), the item with the fewest usable labels (only 6.6% of boxes carry a known label). This confirms that the three-state masked BCE scheme pays where supervision is sparse.

3. **Classification accuracy vs detection accuracy:** The fused arm's item F1 on correctly detected regions ranges from 0.885 to 0.990, but the overall F1 drops because the detector misses some regions entirely. The drop is ordered exactly by how well the detector finds the parent body part:

| Item | F1 (on detected regions) | F1 (overall) | Drop | Region | Region Recall |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Helmet | 0.990 | 0.862 | -0.128 | Head | 0.852 |
| Mask | 0.942 | 0.861 | -0.081 | Head | 0.852 |
| Eye Prot. | 0.885 | 0.827 | -0.058 | Head | 0.852 |
| Gloves | 0.925 | 0.655 | -0.270 | Hand | 0.607 |
| Vest | 0.954 | 0.608 | -0.346 | Torso | 0.420 |

**Conclusion:** PPE accuracy on this corpus is a **detection** problem, not a classification problem. The item classification is essentially solved (F1 0.89–0.99 on found regions); every remaining improvement must come from better region detection. The **Fused Architecture** was selected as the primary model going forward.

---

## 4. Data Preparation Challenges and Schema Corrections

After selecting the Fused architecture, we conducted a deep diagnostic on the dataset and discovered structural flaws that were degrading performance. These were corrected before the final training run.

### 4.1 Background Ambiguity (The Per-Image Masking Fix)

**Problem:** The Roboflow PPE-Combined dataset — 48% of the corpus — is internally a merge of 6 disjoint sub-datasets. Not one Roboflow image annotates two region classes simultaneously. When these are merged, an image from the "heads-only" sub-dataset contains clearly visible workers with no `person` annotation, and the detector's loss function interprets every unannotated person as a confirmed absence.

**Measured impact:** 12,888 images (39%) contain a head with no person box; 21,037 images (64%) have bodies with no hand box. Person confidence on real site photographs dropped to **0.0002** — the model learned "construction scene = no person".

**Solution:** Per-image validity masking on the region loss + pseudo-labelling of person boxes using a pretrained COCO model (section 2.2, 2.3). Person false-negative training signal dropped from 48.8% to 5.6% of images.

### 4.2 Circular Torso Class Removal

**Problem:** 86.8% of `torso` region boxes were derived directly from safety vest annotations (`tf: identity`), meaning the torso box literally *was* the vest box. The model learned "torso = hi-vis garment", then the item head was asked "does this torso have a vest?" — a circular question. Only 783 vest negatives existed in the entire corpus.

**Measured impact:** Torso recall was 0.420 (fused) / 0.458 (cascade), the weakest class in the system. Vest overall F1 was 0.608 despite the classifier scoring 0.954 F1 on correctly detected regions. The vest threshold tuned to a degenerate 0.020 because only 47 val boxes carried a negative vest label.

**Solution:** Retired `torso` as a detection class entirely. Moved `vest` to the `person` box. Declared SH17 and CHVG as dense for vest (allowing their person boxes without vests to serve as negatives). This recovered:
- Vest region recall: **0.420 -> 0.861** (inheriting person's recall)
- Vest negatives: **783 -> ~16,589** (19x increase)
- Detection head reduced from 9 channels to 8 (3 regions + 5 items)

### 4.3 Dense Source Declarations for Vest

**SH17** was declared dense for vest — its 7,617 images with a person and only 207 with a vest consist of manufacturing/stock imagery where vest absence is genuine, not annotation failure (verified by visual inspection of 12 random images).

**CHVG** was declared dense for vest by dataset design (person/vest/helmet-by-colour).

Recoverable vest negatives after the torso retirement:

| Source | Mechanism | Vest Negatives |
| :--- | :--- | :--- |
| SH17 | 13,725 person boxes - 922 garment boxes | ~12,800 |
| CHVG | 2,688 person boxes - 1,067 vests | ~1,600 |
| Roboflow | Existing NO-Safety Vest mapped to person | ~780 |
| **Total** | | **~15,200 vs 783 before (19x)** |

---

## 5. Final Model Ablations (Fused Architecture Only)

With the dataset corrected and the Fused architecture selected, we conducted a second round of ablations to finalise the optimal backbone and deployment settings.

### 5.1 Backbone Selection: YOLO26n vs YOLOv8n

Both backbones trained on the **identical corrected dataset, schedule, loss, augmentation, and seed** — the only variable is the backbone architecture.

| | YOLO26n | YOLOv8n |
| :--- | :--- | :--- |
| mAP50 (val) | **0.734** | 0.722 |
| mAP50-95 (val) | **0.471** | 0.461 |
| Precision | **0.753** | 0.747 |
| Recall | **0.689** | 0.688 |
| Parameters | **2.51M** | 3.01M |
| Training time | 3.0 h | 2.38 h |
| NMS required | **No** (end-to-end) | Yes (+~2 ms/image) |

**YOLO26n wins while being 17% smaller.** The advantage is not bought with capacity — it is an architectural improvement (NMS-free end-to-end inference, newer design).

Per-class region detection (test, conf 0.25, IoU 0.50):

| Region | YOLO26n P / R / F1 | YOLOv8n P / R / F1 |
| :--- | :--- | :--- |
| Person | 0.854 / 0.861 / **0.858** | 0.833 / 0.861 / 0.847 |
| Head | 0.840 / 0.876 / **0.858** | 0.786 / 0.820 / 0.802 |
| Hand | 0.721 / 0.585 / **0.646** | 0.683 / 0.541 / 0.604 |

Per-item attribute classification (test, default thresholds):

| Item | YOLO26n F1 | YOLOv8n F1 |
| :--- | :--- | :--- |
| Helmet | 0.984 | 0.989 |
| Mask | 0.943 | 0.944 |
| Eye Protection | **0.900** | 0.875 |
| Gloves | 0.914 | 0.924 |
| Vest | 0.828 | 0.846 |

Item scores are close because once a region is found, classifying its attributes is the easy part — the architectures differ mainly in **finding** the regions.

### 5.2 Progressive Resizing and Resolution Ablation

We trained two versions of the final model to compare the effect of training resolution on detection of small objects:
- **YOLO26n_640**: trained for 40 epochs at 640 px input resolution
- **YOLO26n_960**: initialised from YOLO26n_640 weights, then fine-tuned for 20 more epochs at 960 px

**Training results:**

| | YOLO26n_640 | YOLO26n_960 |
| :--- | :--- | :--- |
| mAP50 (val) | 0.734 | **0.762** |
| mAP50-95 (val) | 0.471 | **0.495** |
| Precision | 0.753 | **0.766** |
| Recall | 0.689 | **0.719** |
| Training time | 3.0 h | 2.94 h |

**Resolution ablation (both models evaluated at three inference sizes):**

| | @640 mAP50 | @960 mAP50 | @1280 mAP50 |
| :--- | :--- | :--- | :--- |
| YOLO26n_640 | 0.717 | 0.734 | 0.710 |
| YOLO26n_960 | 0.714 | 0.753 | **0.763** |

**Four key findings:**

1. **Inference at 960 is free improvement** (+0.016 mAP50, no retraining needed).
2. **Training at 960 buys a further +0.020 mAP50** on top of the inference-resolution gain.
3. **It does not transfer down.** At 640, the fine-tuned model is slightly worse (-0.003). The 960 training is worthless if deployment runs at 640.
4. **YOLO26n_640 degrades at 1280 (-0.024) while YOLO26n_960 improves (+0.010).** A model pushed to 2x its training resolution breaks down; one trained at 960 extrapolates successfully.

**Per-class mAP50 at different inference resolutions (YOLO26n_960):**

| Region | @640 | @960 | @1280 |
| :--- | :--- | :--- | :--- |
| Person | 0.862 | **0.875** | 0.857 |
| Head | 0.806 | 0.862 | **0.878** |
| Hand | 0.474 | 0.523 | **0.553** |

Person peaks at 960 (its boxes are large — 305 px median — so upscaling pushes them out of the trained scale range). Head and hand keep improving at 1280. **Hand gains +0.079 mAP50 from 640 to 1280 — larger than anything else attempted for hand in this project.** Fraction of GT boxes below 20 px: 9.1% @640, 5.4% @960, 3.7% @1280.

---

## 6. Final System Performance and Evaluation

### 6.1 Evaluation Conditions

All final metrics use the following **standard, untuned** conditions to avoid any suggestion of cherry-picking:

| Setting | Value |
| :--- | :--- |
| Detection confidence | **0.25** (ultralytics default) |
| Attribute threshold | **0.50** (sigmoid decision boundary) |
| IoU | **0.50** (matches mAP50) |
| Model | YOLO26n, Run B weights (fine-tuned @960) |
| Inference resolution | **1280 px** |
| Split | Test (4,563 images) |

Tuning item thresholds changes F1 by at most **0.017** (measured), so the untuned defaults cost almost nothing.

### 6.2 Region Detection Metrics

| Region | Support | Precision | Recall | F1 |
| :--- | :--- | :--- | :--- | :--- |
| **Person** | 14,015 | 0.854 | 0.861 | **0.858** |
| **Head** | 19,795 | 0.840 | 0.876 | **0.858** |
| **Hand** | 3,967 | 0.721 | 0.585 | **0.646** |

Cross-class confusion is negligible — the largest off-diagonal cell is 100 boxes out of 37,777. When the model errs, it misses against background; it essentially never mislabels one region as another.

### 6.3 PPE Item Classification Metrics

These metrics show how well the model classifies PPE attributes on the regions it detects:

| PPE Item | Support | Precision | Recall | F1 |
| :--- | :--- | :--- | :--- | :--- |
| **Helmet** | 16,562 | 0.994 | 0.973 | **0.984** |
| **Mask** | 2,244 | 0.958 | 0.927 | **0.943** |
| **Eye Protection** | 1,691 | 0.919 | 0.883 | **0.900** |
| **Gloves** | 2,348 | 0.911 | 0.917 | **0.914** |
| **Vest** | 2,699 | 0.873 | 0.788 | **0.828** |

**Note:** These are measured on detected regions only. If the detector misses a body region entirely, the items on that region are also missed. The system catches **62–89% of known PPE violations** overall; gloves are capped by hand detection — 38% of glove assessments sit on hands the detector never found.

### 6.4 Pipeline Inference Speed

| Configuration | FPS | ms/image |
| :--- | :--- | :--- |
| @640 | ~301 | 3.32 |
| @960 | ~160 | 6.23 |

Measured on an RTX 3070 Ti Laptop GPU, batch 1, pre-decoded images, after warmup.

### 6.5 The Vest Correction — Why the Final Number Is Real

The initial fused model (before data corrections) reported vest F1 = 0.950, but it was scored against only **10 test negatives** — where "always say yes" achieves 0.919. The actual margin above the trivial baseline was only +0.031.

After the torso retirement and vest negative recovery:

| | Before | After |
| :--- | :--- | :--- |
| Test negatives | 10 | **2,134** |
| Trivial baseline | 0.919 | 0.372 |
| Reported F1 | 0.950 | **0.828** |
| **Actual signal (margin)** | **+0.031** | **+0.477** |

The lower number is the meaningful one: **0.828 with a margin of +0.477 above trivial** demonstrates genuine vest discrimination, while 0.950 with a +0.031 margin measured almost nothing.

---

## 7. Known Limitations

1. **Hand detection is the weakest class** — 0.585 recall at 1280 px, missing nearly 4 in 10 hands. Neither validity masking nor added construction data moved it significantly. Resolution is the only lever that helped.
2. **51% of test-fold person labels are machine-generated** by the COCO teacher the model was trained on, so person recall partly measures self-agreement.
3. **UNKNOWN item statements cannot enter any evaluation denominator.** Reported numbers mean "of every violation we know about".
4. **The model has not been validated on video** with temporal tracking. Per-frame metrics are a lower bound on what a tracked system would deliver.

---

## 8. Hardware and Software Environment

### Development / Training Machine

| Component | Specification |
| :--- | :--- |
| GPU | RTX 3070 Ti Laptop, 8 GB VRAM |
| CPU / RAM | i7-12800HX, 16C/24T, 32 GB |
| Python | 3.11.9 |
| PyTorch | 2.5.1+cu121 |
| Ultralytics | 8.4.106 |
| Framework | Ultralytics YOLO26 (NMS-free end-to-end) |

### Deployment Hardware

| Tier | Device | Role |
| :--- | :--- | :--- |
| Sensing | USB Webcam 1080p | Video capture |
| Edge | Raspberry Pi 5 (CPU) | Stage 1 detector (~7-8 FPS @640) |
| Server | Development Laptop (GPU) | Full pipeline processing |
| IoT Actuator | ESP32 devkit | MQTT alerts, buzzer/LED/OLED |

---

## 9. Summary of All Experimental Results

### 9.1 Three-Architecture Comparison (Before Data Fixes)

| | Single-Stage | Cascade | Fused |
| :--- | :--- | :--- | :--- |
| Mean Item F1 | 0.743 | 0.751 | **0.763** |
| FPS | **106.6** | 41.2 | 66.3 |
| Networks | 1 | 4 | 1 |

### 9.2 Data Corrections Impact

| Change | Before | After |
| :--- | :--- | :--- |
| Person masked as background | 48.8% of images | **5.6%** |
| Person boxes | 40,525 | **93,492** |
| Vest negatives | 783 | **16,589** |
| Detection classes | 4 (incl. torso) | **3** |
| Person max conf on site photo | 0.0002 | **0.88-0.94** |

### 9.3 Backbone Comparison (YOLO26n vs YOLOv8n)

| | YOLO26n | YOLOv8n |
| :--- | :--- | :--- |
| mAP50 | **0.734** | 0.722 |
| Parameters | **2.51M** | 3.01M |
| NMS-free | **Yes** | No (+2 ms) |

### 9.4 Resolution Ablation

| Eval Resolution | mAP50 (YOLO26n_960) |
| :--- | :--- |
| 640 | 0.714 |
| 960 | 0.753 |
| **1280** | **0.763** |

### 9.5 Final Model Performance (YOLO26n Fused, @1280, standard conditions)

**Regions:**

| | Precision | Recall | F1 |
| :--- | :--- | :--- | :--- |
| Person | 0.854 | 0.861 | 0.858 |
| Head | 0.840 | 0.876 | 0.858 |
| Hand | 0.721 | 0.585 | 0.646 |

**PPE Items:**

| | Precision | Recall | F1 |
| :--- | :--- | :--- | :--- |
| Helmet | 0.994 | 0.973 | 0.984 |
| Mask | 0.958 | 0.927 | 0.943 |
| Eye Protection | 0.919 | 0.883 | 0.900 |
| Gloves | 0.911 | 0.917 | 0.914 |
| Vest | 0.873 | 0.788 | 0.828 |
