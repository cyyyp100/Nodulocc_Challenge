"""
Script d'évaluation détaillée du modèle multi-task.
Compatible avec le pipeline :
  - NIH  : features pré-cachées (CachedFeatureDataset)
  - LIDC : images brutes sans augmentation (AugmentedLIDCDataset)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix,
)
from typing import Dict, List, Tuple, Optional
import os
import json
import argparse
from tqdm import tqdm

from FastV2 import (
    ChestXRayMultiTask,
    GaussianHeatmapGenerator,
    CachedFeatureDataset,
    cached_collate_fn,
    MultiTaskLoss,
)

from rad_dino import RadDino

# ============================================================================
# MÉTRIQUES DE LOCALISATION
# ============================================================================

def compute_iou_heatmap(
    pred_heatmap: np.ndarray,
    gt_heatmap: np.ndarray,
    threshold: float = 0.5,
) -> float:
    """IoU binaire entre heatmap prédite et GT après seuillage."""
    pred_bin = (pred_heatmap > threshold).astype(np.float32)
    gt_bin   = (gt_heatmap   > threshold).astype(np.float32)

    intersection = (pred_bin * gt_bin).sum()
    union        = np.clip(pred_bin + gt_bin, 0, 1).sum()

    return float(intersection / union) if union > 0 else 0.0


def compute_localization_error(
    pred_heatmap: torch.Tensor,
    gt_coords: List[Tuple[float, float]],
) -> float:
    """
    Distance euclidienne (en pixels normalisés [0,1]) entre
    le pic de la heatmap prédite et le nodule GT le plus proche.
    """
    hm = pred_heatmap.squeeze().cpu().numpy()
    H, W = hm.shape

    pred_y, pred_x = np.unravel_index(np.argmax(hm), hm.shape)
    pred_xn = pred_x / W
    pred_yn = pred_y / H

    min_dist = min(
        np.sqrt((pred_xn - gx) ** 2 + (pred_yn - gy) ** 2)
        for gx, gy in gt_coords
    )
    return float(min_dist)   # normalisé [0,1]


def compute_froc(
    pred_heatmaps: np.ndarray,     # (N, H, W)
    gt_heatmaps:   np.ndarray,     # (N, H, W)
    thresholds:    np.ndarray = np.linspace(0.1, 0.9, 9),
) -> Tuple[np.ndarray, np.ndarray]:
    """
    FROC simplifié : sensitivity vs faux-positifs/image.
    Retourne (fp_per_image, sensitivity) pour chaque seuil.
    """
    fps_list, sens_list = [], []

    for thr in thresholds:
        pred_bin = (pred_heatmaps > thr).astype(np.float32)
        gt_bin   = (gt_heatmaps   > thr).astype(np.float32)

        tp = ((pred_bin * gt_bin).sum(axis=(1, 2)) > 0).sum()
        fp = ((pred_bin * (1 - gt_bin)).sum(axis=(1, 2)) > 0).sum()
        n_pos = (gt_bin.sum(axis=(1, 2)) > 0).sum()

        sensitivity = tp / n_pos if n_pos > 0 else 0.0
        fp_per_img  = fp / len(pred_heatmaps)

        fps_list.append(fp_per_img)
        sens_list.append(sensitivity)

    return np.array(fps_list), np.array(sens_list)


# ============================================================================
# ÉVALUATEUR PRINCIPAL
# ============================================================================

class ModelEvaluator:
    """
    Évaluateur complet compatible avec le pipeline augmenté.
    
    Gère deux sources :
      - NIH  : CachedFeatureDataset  → forward_from_features
      - LIDC : AugmentedLIDCDataset  → extraction live + forward_from_features
    """

    def __init__(
        self,
        model: ChestXRayMultiTask,
        encoder: nn.Module,
        device: torch.device,
        heatmap_generator: GaussianHeatmapGenerator,
        heatmap_output_size: int = 224,
    ):
        self.model     = model.to(device)
        self.encoder   = encoder.to(device)
        self.device    = device
        self.heatmap_gen = heatmap_generator
        self.heatmap_size = heatmap_output_size

        self.model.eval()
        self.encoder.eval()

    # ------------------------------------------------------------------
    # Extraction features (identique à AugmentedFastTrainer)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _extract_features(
        self, images: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        images = images.to(self.device)
        with torch.cuda.amp.autocast():
            outputs = self.encoder(images)

        if isinstance(outputs, tuple):
            cls_tokens, patch_tokens = outputs[0], outputs[1]
        elif hasattr(outputs, 'last_hidden_state'):
            hidden       = outputs.last_hidden_state
            cls_tokens   = hidden[:, 0, :]
            patch_tokens = hidden[:, 1:, :]
        else:
            raise ValueError(f"Format RadDino inconnu : {type(outputs)}")

        return cls_tokens, patch_tokens

    # ------------------------------------------------------------------
    # Génération heatmaps GT depuis coords
    # ------------------------------------------------------------------
    def _make_gt_heatmaps(
        self, coords_batch: List[List[Tuple]]
    ) -> torch.Tensor:
        B = len(coords_batch)
        heatmaps = torch.zeros(B, 1, self.heatmap_size, self.heatmap_size)

        for i, coords in enumerate(coords_batch):
            for (cx, cy) in coords:
                if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0):
                    continue
                hm = self.heatmap_gen.generate([(cx, cy)], self.device)
                heatmaps[i] = torch.max(heatmaps[i], hm)

        return heatmaps   # (B, 1, H, W)

    # ------------------------------------------------------------------
    # Évaluation NIH (features pré-cachées)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def evaluate_nih(self, loader: DataLoader) -> Dict:
        """Évalue sur les features NIH pré-cachées."""
        print("\n[NIH] Évaluation sur features pré-cachées...")
        return self._run_eval_loop(loader, source="nih")

    # ------------------------------------------------------------------
    # Évaluation LIDC (images brutes, extraction live)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def evaluate_lidc(self, loader: DataLoader) -> Dict:
        """Évalue sur images LIDC brutes (extraction features live)."""
        print("\n[LIDC] Évaluation sur images brutes (extraction live)...")
        return self._run_eval_loop(loader, source="lidc")

    # ------------------------------------------------------------------
    # Boucle d'évaluation générique
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _run_eval_loop(self, loader: DataLoader, source: str) -> Dict:
        """
        Boucle commune NIH / LIDC.

        Format batch unifié (CachedFeatureDataset) :
        {
            "cls_token"  : (B, 768)         float16
            "label"      : (B,)             int
            "has_spatial": bool             True si LIDC
            "spatial"    : (B, 1369, 768)   float16  — présent si has_spatial
            "heatmap"    : (B, 14, 14)      float32  — présent si has_spatial
            "coords"     : list[list]       coordonnées brutes
        }
        """
        all_probs, all_preds, all_labels = [], [], []
        all_pred_hm, all_gt_hm           = [], []
        loc_errors, loc_ious             = [], []

        for batch in tqdm(loader, desc=source.upper()):

            # ----------------------------------------------------------------
            # Extraction features — plus d'encoder, tout vient du cache
            # ----------------------------------------------------------------
            cls_tok     = batch["cls_token"].to(self.device)          # (B, 768)
            labels      = batch["label"].to(self.device)              # (B,)
            has_spatial = batch["has_spatial"]                        # bool
            coords      = batch["coords"]                             # list[list]

            if has_spatial:
                pat_tok = batch["spatial"].to(self.device)            # (B, 1369, 768)
                gt_hm   = batch["heatmap"].to(self.device)            # (B, 14, 14)
                gt_hm   = gt_hm.unsqueeze(1)                          # (B, 1, 14, 14)
            else:
                pat_tok = None
                # NIH : pas de heatmap GT → tenseur vide pour uniformiser
                B       = cls_tok.shape[0]
                gt_hm   = torch.zeros(B, 1, 14, 14, device=self.device)

            # ----------------------------------------------------------------
            # Forward (features pré-cachées → plus d'autocast obligatoire
            # mais on le garde pour cohérence avec le train)
            # ----------------------------------------------------------------
            with torch.amp.autocast(
                device_type=self.device.type,
                enabled=(self.device.type == "cuda"),
            ):
                logits, pred_hm = self.model.forward_from_features(cls_tok, pat_tok)
                # logits  : (B, 1)
                # pred_hm : (B, 1, 14, 14)  — None si pat_tok is None

            # pred_hm peut être None quand pat_tok=None (NIH)
            if pred_hm is None:
                B       = cls_tok.shape[0]
                pred_hm = torch.zeros(B, 1, 14, 14, device=self.device)

            probs = torch.sigmoid(logits)       # (B, 1)
            preds = (probs > 0.5).float()

            # ----------------------------------------------------------------
            # Collecte classification
            # ----------------------------------------------------------------
            all_probs.extend(probs.cpu().numpy().flatten().tolist())
            all_preds.extend(preds.cpu().numpy().flatten().tolist())
            all_labels.extend(labels.cpu().numpy().flatten().tolist())

            # ----------------------------------------------------------------
            # Collecte heatmaps
            # ----------------------------------------------------------------
            all_pred_hm.append(pred_hm.squeeze(1).cpu().numpy())     # (B, 14, 14)
            all_gt_hm.append(gt_hm.squeeze(1).cpu().numpy())         # (B, 14, 14)

            # ----------------------------------------------------------------
            # Métriques localisation — seulement sur LIDC (has_spatial=True)
            # ----------------------------------------------------------------
            if has_spatial:
                for i, c in enumerate(coords):
                    if len(c) == 0:
                        continue

                    # Erreur distance uniquement si positif prédit
                    if preds[i].item() > 0.5:
                        err = compute_localization_error(
                            pred_hm[i],     # (1, 14, 14) tensor
                            c,
                        )
                        loc_errors.append(err)

                    # IoU sur tous les positifs GT
                    iou = compute_iou_heatmap(
                        pred_hm[i].squeeze().cpu().numpy(),   # (14, 14)
                        gt_hm[i].squeeze().cpu().numpy(),     # (14, 14)
                        threshold=0.3,
                    )
                    loc_ious.append(iou)

        # ----------------------------------------------------------------
        # Agrégation
        # ----------------------------------------------------------------
        all_pred_hm = np.concatenate(all_pred_hm, axis=0)    # (N, 14, 14)
        all_gt_hm   = np.concatenate(all_gt_hm,   axis=0)

        return self._compute_metrics(
            probs         = np.array(all_probs),
            preds         = np.array(all_preds),
            labels        = np.array(all_labels),
            pred_heatmaps = all_pred_hm,
            gt_heatmaps   = all_gt_hm,
            loc_errors    = loc_errors,
            loc_ious      = loc_ious,
            source        = source,
        )


    # ------------------------------------------------------------------
    # Calcul métriques
    # ------------------------------------------------------------------
    def _compute_metrics(
        self,
        probs: np.ndarray,
        preds: np.ndarray,
        labels: np.ndarray,
        pred_heatmaps: np.ndarray,
        gt_heatmaps: np.ndarray,
        loc_errors: List[float],
        loc_ious: List[float],
        source: str,
    ) -> Dict:

        m = {"source": source, "n_samples": len(labels)}

        # ---- Classification ----
        m["accuracy"]    = float(accuracy_score(labels, preds))
        m["precision"]   = float(precision_score(labels, preds, zero_division=0))
        m["recall"]      = float(recall_score(labels, preds, zero_division=0))
        m["f1"]          = float(f1_score(labels, preds, zero_division=0))
        m["sensitivity"] = m["recall"]

        try:
            m["auc_roc"] = float(roc_auc_score(labels, probs))
        except ValueError:
            m["auc_roc"] = 0.0

        try:
            cm = confusion_matrix(labels, preds)
            if cm.shape == (2, 2):
                tn, fp, fn, tp = cm.ravel()
                m["tn"], m["fp"], m["fn"], m["tp"] = int(tn), int(fp), int(fn), int(tp)
                m["specificity"] = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
            else:
                m["specificity"] = 0.0
        except Exception:
            m["specificity"] = 0.0

        # ---- Localisation : erreur distance ----
        if loc_errors:
            arr = np.array(loc_errors)
            m["loc_mean_error"]   = float(arr.mean())
            m["loc_median_error"] = float(np.median(arr))
            m["loc_std_error"]    = float(arr.std())
            m["loc_n_samples"]    = len(arr)

            # Accuracy par seuil (en fraction de l'image, [0,1])
            for thr in [0.02, 0.05, 0.10, 0.15, 0.20]:
                pct = float((arr < thr).mean() * 100)
                m[f"loc_acc_{int(thr*100)}pct"] = pct

        # ---- Localisation : IoU ----
        if loc_ious:
            arr_iou = np.array(loc_ious)
            m["loc_mean_iou"]   = float(arr_iou.mean())
            m["loc_median_iou"] = float(np.median(arr_iou))

        # ---- FROC ----
        fps, sens = compute_froc(pred_heatmaps, gt_heatmaps)
        m["froc_fp_per_image"] = fps.tolist()
        m["froc_sensitivity"]  = sens.tolist()

        # Sensitivity @ 1 FP/image
        idx_1fp = np.argmin(np.abs(fps - 1.0))
        m["froc_sens_at_1fp"] = float(sens[idx_1fp])

        return m

    # ------------------------------------------------------------------
    # Affichage
    # ------------------------------------------------------------------
    def print_metrics(self, metrics: Dict, title: str = ""):
        src = metrics.get("source", "").upper()
        n   = metrics.get("n_samples", "?")

        print(f"\n{'='*70}")
        print(f"  {title or src} — {n} samples")
        print(f"{'='*70}")

        # Classification
        print("\n📊 CLASSIFICATION")
        print(f"  Accuracy    : {metrics.get('accuracy',    0):.4f}")
        print(f"  Precision   : {metrics.get('precision',   0):.4f}")
        print(f"  Recall      : {metrics.get('recall',      0):.4f}")
        print(f"  F1-Score    : {metrics.get('f1',          0):.4f}")
        print(f"  AUC-ROC     : {metrics.get('auc_roc',     0):.4f}")
        print(f"  Sensitivity : {metrics.get('sensitivity', 0):.4f}")
        print(f"  Specificity : {metrics.get('specificity', 0):.4f}")

        if "tp" in metrics:
            print(f"\n  Confusion Matrix:")
            print(f"    TN={metrics['tn']}  FP={metrics['fp']}")
            print(f"    FN={metrics['fn']}  TP={metrics['tp']}")

        # Localisation
        if "loc_mean_error" in metrics:
            print(f"\n📍 LOCALISATION (erreur distance normalisée [0,1])")
            print(f"  Mean   : {metrics['loc_mean_error']:.4f}")
            print(f"  Median : {metrics['loc_median_error']:.4f}")
            print(f"  Std    : {metrics['loc_std_error']:.4f}")
            print(f"  N      : {metrics['loc_n_samples']}")

            print(f"\n  Accuracy par seuil :")
            for thr in [2, 5, 10, 15, 20]:
                key = f"loc_acc_{thr}pct"
                if key in metrics:
                    print(f"    < {thr:2d}% image : {metrics[key]:.2f}%")

        if "loc_mean_iou" in metrics:
            print(f"\n  IoU heatmap :")
            print(f"    Mean   : {metrics['loc_mean_iou']:.4f}")
            print(f"    Median : {metrics['loc_median_iou']:.4f}")

        if "froc_sens_at_1fp" in metrics:
            print(f"\n📈 FROC — Sensitivity @ 1 FP/image : "
                  f"{metrics['froc_sens_at_1fp']:.4f}")

        print(f"{'='*70}\n")


# ============================================================================
# CHARGEMENT MODÈLE
# ============================================================================

def load_model(checkpoint_path: str, device: torch.device):
    """Charge le modèle complet (encoder + heads) depuis un checkpoint."""
    
    encoder = RadDino()
    for p in encoder.parameters():
        p.requires_grad = False
    encoder.eval()

    model = ChestXRayMultiTask(
        encoder=encoder,
        embed_dim=768,
        num_patches=37 * 37,
        output_size=224,
    )

    ckpt = torch.load(checkpoint_path, map_location=device)
    state = ckpt.get("model_state_dict", ckpt)
    missing, unexpected = model.load_state_dict(state, strict=False)

    if missing:
        print(f"  ⚠ Clés manquantes  : {missing[:3]}")
    if unexpected:
        print(f"  ⚠ Clés inattendues : {unexpected[:3]}")
    if not missing and not unexpected:
        print("  ✓ Poids chargés parfaitement")

    model.to(device).eval()
    encoder.to(device).eval()

    print(f"  ✓ Checkpoint : {os.path.basename(checkpoint_path)}")
    print(f"  ✓ Epoch      : {ckpt.get('epoch', 'N/A')}")
    print(f"  ✓ Val loss    : {ckpt.get('best_val_loss', 'N/A')}")

    return model, encoder

# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint",   type=str, required=True)
    parser.add_argument("--cache_dir",    type=str, default="feature_cache/features")
    parser.add_argument("--lidc_csv",     type=str, default="../nodulocc_dataset/localization_labels.csv")
    parser.add_argument("--lidc_dir",     type=str, default="../nodulocc_dataset/lidc_png_16_bit")
    parser.add_argument("--split",        type=str, default="val", choices=["train", "val", "test"])
    parser.add_argument("--batch_size",   type=int, default=32)
    parser.add_argument("--lidc_batch",   type=int, default=8)
    parser.add_argument("--num_workers",  type=int, default=4)
    parser.add_argument("--output",       type=str, default="evaluation_results.json")
    parser.add_argument("--no_lidc",      action="store_true", help="Évaluer uniquement NIH")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}")

    # Chargement
    model, encoder = load_model(args.checkpoint, device)

    heatmap_gen = GaussianHeatmapGenerator(image_size=224, sigma=10.0)
    evaluator   = ModelEvaluator(model, encoder, device, heatmap_gen)

    all_results = {}

    # ---- NIH (features pré-cachées) ----
    nih_ds = CachedFeatureDataset(args.cache_dir, args.split)
    nih_loader = DataLoader(
        nih_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=cached_collate_fn,
    )
    nih_metrics = evaluator.evaluate_nih(nih_loader)
    evaluator.print_metrics(nih_metrics, title=f"NIH — {args.split}")
    all_results["nih"] = nih_metrics

    # ---- LIDC (images brutes, sans augmentation) ----
    if not args.no_lidc:
        lidc_ds = CachedFeatureDataset(
            cache_dir=args.cache_dir,
            split="lidc_val"          
        )
        lidc_loader = DataLoader(
            lidc_ds,
            batch_size=args.lidc_batch,
            shuffle=False,
            num_workers=2,
            pin_memory=True,
            collate_fn=cached_collate_fn,
        )
        lidc_metrics = evaluator.evaluate_lidc(lidc_loader)
        evaluator.print_metrics(lidc_metrics, title=f"LIDC — {args.split}")
        all_results["lidc"] = lidc_metrics

    # Sauvegarde
    with open(args.output, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"✓ Résultats sauvegardés → {args.output}")


if __name__ == "__main__":
    main()
