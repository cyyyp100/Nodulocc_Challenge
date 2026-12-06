# Nodulocc Challenge 2026

### Pulmonary nodule detection and localization on chest radiographs

> Hackathon entry, Nodulocc Challenge 2026. Coursework project at **IMT Alès**, Institut Mines-Télécom.
> Multi-task chest X-ray model: does this radiograph contain a nodule, and where.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![RAD-DINO](https://img.shields.io/badge/encoder-RAD--DINO-5C3EE8?style=flat-square)
![Task](https://img.shields.io/badge/task-classification_%2B_localization-0467DF?style=flat-square)
![Context](https://img.shields.io/badge/context-hackathon_%2F_coursework-6E7681?style=flat-square)

---

## The problem

Two questions on the same radiograph, answered by one model:

1. **Classification.** Is a pulmonary nodule present?
2. **Localization.** Where is it, as a spatial probability map rather than a bounding box?

The hard part is not the architecture. It is the data. Nodule annotations with coordinates are extremely scarce: the LIDC subset used here has **113 annotated images** (179 nodule points), against 63,066 weakly labelled NIH ChestX-ray images. A naive training run drowns the 113 useful examples and the localization head learns nothing.

Most of the work below is a response to that imbalance.

---

## Approach

```mermaid
flowchart LR
    A["NIH ChestX-ray<br/>weak labels, large"] --> B["RAD-DINO<br/>frozen encoder"]
    B --> C[("Feature cache<br/>cls + patch tokens")]
    D["LIDC<br/>113 images with coords"] --> E["Aggressive<br/>augmentation"]
    E --> F["RAD-DINO<br/>frozen, live extraction"]
    C --> G["Shared projections"]
    F --> G
    G --> H["Classification head"]
    G --> I["Localization head"]
    I --> J["Gaussian heatmap"]
```

**A domain-specific frozen encoder.** RAD-DINO, a vision transformer pretrained on chest radiographs, produces a 768-dimensional CLS token and a 37×37 grid of patch tokens. Keeping it frozen for most of training means the small annotated set never has to teach a backbone how to read an X-ray, only how to answer the two questions.

**Feature caching where the data is plentiful.** NIH features are extracted once and cached to disk, so epochs on the large dataset cost almost nothing and the encoder never has to sit in memory during phase 1.

**Live extraction where the data is scarce.** LIDC images cannot be cached, because caching would freeze the augmentation. They go through the encoder on every batch instead, so each epoch genuinely sees different images.

**Aggressive augmentation on the 113.** Geometric (flips, rotation up to 30°, translation, zoom) and photometric (brightness 0.4 to 2.2, contrast 0.3 to 3.5, gamma, Gaussian noise, salt and pepper, blur, sharpen), with a repeat factor of 15, so every annotated example is seen 15 times per epoch. Coordinates are transformed alongside the image so the heatmap targets stay correct.

**Batch interleaving with a weighted loss.** Every NIH batch is followed by a LIDC batch, and the LIDC loss is weighted 3× so the rare annotated examples actually move the gradients.

**Gaussian heatmaps instead of boxes.** Nodule annotations are points, not extents. Targets are generated as Gaussian blobs at the annotated coordinates and combined with `max` when several nodules appear on one image, which suits a spatial-probability output better than a box regressor.

---

## Training

Two phases, cost-ordered rather than convenience-ordered.

| | Phase 1 | Phase 2 |
|---|---|---|
| Encoder | Frozen, absent from memory for NIH | Last two blocks unfrozen (`blocks.10`, `blocks.11`) |
| Trained | Shared projections and both heads | Everything unfrozen, end to end |
| Learning rate | `1e-3` on heads | `1e-4` on heads, `1e-5` on backbone |
| Epochs | 15 | 5 |

Common to both: AdamW with weight decay 0.01, cosine annealing, mixed precision through `torch.amp`, gradient clipping at 1.0, stratified sampling on NIH.

> **Note on the current state of the code.** `train.py` covers phase 1 only. Phase 2 is implemented in `FastTrainer.train_phase2` and called by the `FastV2.py` entry point, not by `train.py`. No result is published yet: see Results and Known gaps.

---

## Results

<!-- À REMPLIR. Sans chiffres, un README de challenge ne convainc personne.
     Donne au minimum : AUROC classification, et une métrique de localisation
     (distance moyenne au point annoté, ou taux de hits dans un rayon donné).
     Ajoute ton classement au hackathon s'il était public. -->

| Metric | Value |
|---|---|
| Classification AUROC | _to fill_ |
| Localization (mean distance to annotation) | _to fill_ |
| Hackathon ranking | _to fill_ |

A qualitative figure carries more weight than the table here: overlay a few predicted heatmaps on their radiographs, including one failure case. `Visualize.py` already produces these.

---

## Repository

| File | Role |
|---|---|
| `FastV2.py` | Core: `ChestXRayMultiTask`, `MultiTaskLoss`, `GaussianHeatmapGenerator`, `FastTrainer`, `Augmentor`, dataset classes |
| `train.py` | Two-phase training script, dual-source dataloading, LIDC augmentation |
| `extract_features.py` | Pre-computes and caches RAD-DINO features for NIH |
| `Stratified_sampler.py` | Stratified NIH train and validation loaders |
| `Evaluate.py` | Metrics and evaluation loops |
| `Visualize.py` | Heatmap overlays and qualitative inspection |
| `config.py` | Single configuration read by all scripts |

---

## Running it

```bash
git clone https://github.com/cyyyp100/Nodulocc_Challenge.git
cd Nodulocc_Challenge
pip install -r requirements.txt
```

`rad_dino` is the PyPI package `rad-dino`, the wrapper around the `microsoft/rad-dino` encoder. It needs Python 3.10 or later.

Expected data layout, set through `LIDC_DIR`, `NIH_DIR`, `LOCALIZATION_CSV` and `CLASSIFICATION_CSV` in `FastV2.py`:

```
NIH_DIR/                 chest radiographs, weak labels
LIDC_DIR/                113 radiographs with nodule coordinates
LOCALIZATION_CSV         filename + nodule coordinates
CLASSIFICATION_CSV       filename + binary label
```

```bash
python extract_features.py   # build the NIH feature cache first
python train.py              # phase 1
python Evaluate.py
```

A CUDA GPU is strongly recommended. Live feature extraction on the LIDC branch is the bottleneck.

---

## Known gaps

Kept deliberately visible, because this was written against a hackathon deadline.

- **`train.py` does not run end to end yet.** This is the first thing to fix:
  - cached NIH batches carry no patch tokens, but `forward_from_features` requires them;
  - cached labels have shape `(B,)`, but the loss expects `(B, 1)`;
  - `train.py` calls `self.validate`, which `FastTrainer` does not define;
  - the entry point feeds cached LIDC features to `_step_lidc_batch`, which expects raw images, so the live extraction described above is not wired in.
- **Phase 2 is not called by `train.py`**, so that script never fine-tunes the backbone.
- **Dependency versions are not pinned** in `requirements.txt`.
- **Paths are hardcoded** in `FastV2.py` rather than read from config or environment.
- **Seeds are fixed** (`set_seed`, seed 42 in `config.py`), but GPU runs are not bit-for-bit reproducible.

---

## Context

Coursework project carried out at IMT Alès (Institut Mines-Télécom) as an entry to the Nodulocc Challenge 2026. The scope, the deadline and the roughness of the repository all follow from that. What it was for was learning to build a full multi-task medical imaging pipeline under a real constraint: almost no labelled data.
