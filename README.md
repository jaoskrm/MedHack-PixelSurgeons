# MedHack PixelSurgeons

## Project Name

MedHack PixelSurgeons — Surgical Scene Segmentation for Gynecologic Laparoscopy

A two-stage deep learning pipeline that segments anatomical structures in laparoscopic surgery videos. A U-Net with a ResNet34 encoder is trained first on the GynSurg Anatomy Dataset to learn gynecologic organs (uterus, ovary, fallopian tube), then fine-tuned on the Dresden Surgical Anatomy Dataset (DSAD) to add critical-structure detection (ureter, vessels, liver, colon, and more). The final model runs on surgical video and renders color overlays that highlight the ureter — the most critical structure for ureteral injury prevention — in bright green.

## Tech Stack

- Python 3.10
- PyTorch, TorchVision (ResNet34 backbone)
- OpenCV (video I/O, preprocessing, overlays)
- NumPy, tqdm, Pillow (augmentation)

## Features

- **Two-stage training**:
  - Stage 1 — GynSurg organ learning: 40 epochs, class-weighted Dice + Cross-Entropy loss, 10x dataset repetition to avoid epoch starvation, best-loss checkpointing (`models/stage1_gynsurg.pth`).
  - Stage 2 — Dresden fine-tuning for ureter detection: very low learning rate (5e-6) to preserve gynecologic features, ReduceLROnPlateau scheduling, early stopping on validation loss (`models/stage2_dresden_finetuned.pth`).
- **Unified 13-class label space** merging both datasets: background, ureter, uterus, ovary, fallopian tube, vessels, liver, colon, small intestine, stomach, pancreas, spleen, abdominal wall.
- **UResNet34 architecture**: ResNet34 encoder stages + ConvBlock decoder with skip connections and a 1x1 output head.
- **DiceCELoss**: weighted combination of Cross-Entropy (0.3) and per-class Dice (0.7); uterus and ovary weighted 2x (small organs), background down-weighted 0.5x.
- **Dataset remapping**: dataset-specific masks are mapped into the unified label space in the loaders (`GYNSURG_TO_UNIFIED`, `DSAD_TO_UNIFIED`); GynSurg instrument labels are ignored (mapped to background).
- **Fast video inference (`updated_infer.py`)**: FP16 half precision, CLAHE contrast enhancement, horizontal-flip test-time augmentation, confidence thresholding (0.30), batched processing (batch 16) with a reader thread + bounded queue and `cudnn.benchmark`.
- **Color overlay visualization**: per-class BGR colors; ureter rendered bright green for at-a-glance risk awareness.
- **Debug tooling**: stage-wise debug scripts, mask value inspection, dataset structure and joint-frame checks.

## Architecture

```
                ┌──────────────────────────────┐
                │  label_config.py             │
                │  13-class unified label map  │
                │  COLOR_MAP (BGR)             │
                │  GYNSURG_TO_UNIFIED          │
                │  DSAD_TO_UNIFIED             │
                └──────────────┬───────────────┘
                               │
     ┌─────────────────────────┼──────────────────────────┐
     │                         │                          │
┌────▼────────┐         ┌──────▼──────┐         ┌─────────▼───────┐
│ GynSurg     │         │ DSADDataset │         │ UResNet34      │
│ Dataset     │         │ (Dresden    │         │ ResNet34 enc   │
│ (frames +   │         │  NPZ)       │         │ + ConvBlock    │
│  masks)     │         │             │         │ decoder        │
└────┬────────┘         └──────┬──────┘         └─────────┬───────┘
     └─────────────┬───────────┘                          │
                   │ remapped unified masks               │
┌──────────────────▼───────────────┐        ┌─────────────▼───────┐
│ Stage 1: train_stage1_improved   │        │ DiceCELoss          │
│ GynSurg only, weighted loss,     │        │ CE 0.3 + Dice 0.7   │
│ 40 epochs, best checkpoint       │        └─────────────────────┘
└──────────────────┬───────────────┘
                   │ stage1_gynsurg.pth
┌──────────────────▼───────────────┐
│ Stage 2: run_stage2_only         │
│ Dresden fine-tune (lr 5e-6,      │
│ early stopping, val checkpoint)  │
└──────────────────┬───────────────┘
                   │ stage2_dresden_finetuned.pth
┌──────────────────▼───────────────┐
│ Inference: infer_video.py        │
│ updated_infer.py (FP16 + CLAHE + │
│ TTA + threading, batch 16)       │
└──────────────────┬───────────────┘
                   │ overlay video output
```

## Project Structure

```
MedHack-PixelSurgeons/
├── src/
│   ├── label_config.py           # unified labels, colors, dataset remaps
│   ├── model.py                  # UResNet34 (U-Net + ResNet34 encoder)
│   ├── losses.py                 # DiceCELoss (weighted)
│   ├── dataset_gynsurg.py        # GynSurg frames + mask loader
│   ├── dataset_dsad.py           # Dresden DSAD NPZ loader
│   ├── train_stage1_improved.py  # Stage 1: GynSurg training
│   ├── run_stage2_only.py        # Stage 2: Dresden fine-tuning
│   ├── infer_video.py            # frame-by-frame video inference
│   ├── updated_infer.py          # optimized inference (FP16, TTA, threading)
│   ├── infer_stage1_only.py      # verify Stage 1 model
│   ├── debug_*.py                # stage/debug scripts
│   ├── check_dresden_visual.py   # DSAD visual checks
│   └── old/                      # earlier iterations (dataset_combined, two-stage, etc.)
├── jupyter-src/
│   └── src.zip                   # zipped source archive
├── src.rar                       # source archive
└── (data lives outside the repo)
```

## Getting Started

### Prerequisites
- Python 3.10
- CUDA GPU recommended (training is batch-4 heavy; inference tuned for high-end GPUs)

### Installation

```bash
pip install torch torchvision opencv-python numpy tqdm pillow
```

### Dataset preparation

Download and extract outside the repository, then update the hardcoded paths in the scripts:

- GynSurg Anatomy Dataset — expected layout `ganseg/<case>/<video>/*.png` and `ganseg_mask/<case>/<video>/*_mask.png` (set `GYNSURG_ROOT` in `train_stage1_improved.py`)
- Dresden Surgical Anatomy Dataset (DSAD) — NPZ format under `npz/train` and `npz/val` (set `dsad_root` in `run_stage2_only.py`)

### Training

Stage 1 (GynSurg):

```bash
python src/train_stage1_improved.py
# saves models/stage1_gynsurg.pth
```

Stage 2 (Dresden fine-tune):

```bash
python src/run_stage2_only.py
# loads models/stage1_gynsurg.pth, saves models/stage2_dresden_finetuned.pth
```

### Inference

```bash
python src/infer_video.py       # simple frame-by-frame overlay
python src/updated_infer.py     # fast path: FP16 + CLAHE + TTA + threaded batching
```

Both write an overlaid MP4 next to the input video. Update `VIDEO_IN` / `VIDEO_OUT` / `MODEL_PATH` at the top of each script.

## Configuration

Hyperparameters are plain constants at the top of each script:

| Script | Settings |
| --- | --- |
| `train_stage1_improved.py` | `BATCH_SIZE=4`, `EPOCHS=40`, `LEARNING_RATE=1e-4`, `DEVICE`, `GYNSURG_ROOT`, `SAVE_PATH`, class weights (background 0.5, uterus 2.0, ovary 2.0) |
| `run_stage2_only.py` | `lr=5e-6`, `weight_decay=1e-5`, up to 30 epochs, `patience=10` early stopping |
| `updated_infer.py` | `BATCH_SIZE=16`, `USE_CLAHE=True`, `USE_TTA=True`, `CONF_THRESH=0.30`, `ALPHA=0.4`, `QUEUE_SIZE=4`, `MODEL_PATH`, `VIDEO_IN`, `VIDEO_OUT` |

Label maps and overlay colors are centralized in `src/label_config.py`.

## Notes

- Hackathon project (MedHack) built against gynecologic laparoscopy — the explicit goal is preventing ureteral injury during uterine fibroid surgery by keeping the ureter visible at all times.
- The label config documents a hard-won correction: GynSurg masks encode classes as pixel values [0, 85, 170, 255], which were mapped to background, uterus, ovary, and ignored instruments respectively; the DSAD (Dresden) class IDs are remapped into the same unified space.
- Stage 2 uses an intentionally tiny learning rate so the ureter and abdominal classes learned from Dresden do not destroy the gynecologic organ knowledge from GynSurg.
- `src/old/` preserves earlier iterations (combined datasets, older two-stage training, debug inference) — useful for reproducing the experiment log.
- `jupyter-src/src.zip` and `src.rar` are archives of the same source tree.
