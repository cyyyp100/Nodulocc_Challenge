"""
visualize.py
Visualisation qualitative du modèle multi-task :
  - Images avec annotations GT (cercles nodules)
  - Heatmaps gaussiennes prédites vs GT
  - Exemples de classifications TP / TN / FP / FN
  - Grille de résumé
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from torch.utils.data import DataLoader
import argparse
import os
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm
import warnings

warnings.filterwarnings("ignore")

from FastV2 import (
    ChestXRayMultiTask,
    GaussianHeatmapGenerator,
    CachedFeatureDataset,
    cached_collate_fn,
)
from train import AugmentedLIDCDataset, lidc_collate_fn
from rad_dino import RadDino

# ============================================================================
# STYLE GLOBAL
# ============================================================================

plt.rcParams.update(
    {
        "figure.facecolor": "#0d1117",
        "axes.facecolor": "#161b22",
        "axes.edgecolor": "#30363d",
        "axes.labelcolor": "#c9d1d9",
        "text.color": "#c9d1d9",
        "xtick.color": "#8b949e",
        "ytick.color": "#8b949e",
        "grid.color": "#21262d",
        "grid.alpha": 0.5,
        "font.family": "monospace",
    }
)

# Palette
C_TP = "#3fb950"  # vert
C_TN = "#58a6ff"  # bleu
C_FP = "#f85149"  # rouge
C_FN = "#d29922"  # orange
C_GT = "#79c0ff"  # bleu clair (GT annotations)
C_PRD = "#ff7b72"  # rouge clair (prédictions)


# ============================================================================
# CHARGEMENT MODÈLE
# ============================================================================


def load_model_and_encoder(
    checkpoint_path: str,
    device: torch.device,
) -> Tuple[ChestXRayMultiTask, nn.Module]:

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
    print(f"  ✓ Epoch : {ckpt.get('epoch', 'N/A')}")
    return model, encoder


# ============================================================================
# COLLECTE DES PRÉDICTIONS
# ============================================================================


@torch.no_grad()
def collect_predictions(
    model: ChestXRayMultiTask,
    encoder: nn.Module,
    nih_loader: Optional[DataLoader],
    lidc_loader: Optional[DataLoader],
    heatmap_gen: GaussianHeatmapGenerator,
    device: torch.device,
    max_samples: int = 200,
) -> List[Dict]:
    """
    Retourne une liste de dicts par sample :
    {
        image       : np.ndarray (H, W) — image en niveaux de gris
        label       : int
        pred_label  : int
        prob        : float
        coords      : list of (x, y) normalisés
        pred_heatmap: np.ndarray (H, W)
        gt_heatmap  : np.ndarray (H, W)
        source      : "nih" | "lidc"
        outcome     : "TP" | "TN" | "FP" | "FN"
        filename    : str
    }
    """
    results = []

    def _process_batch(batch, source):
        nonlocal results

        # ---- Extraction features ----
        if source == "nih":
            cls_tok = batch["cls_token"].to(device)
            pat_tok = batch["spatial"].to(device)
            labels = batch["label"]
            coords = batch.get("coords", [[] for _ in range(cls_tok.shape[0])])
            filenames = batch.get("filename", ["" for _ in range(cls_tok.shape[0])])
            images_np = None  # pas d'image brute en NIH caché
        else:
            imgs = batch["image"].to(device)
            with torch.amp.autocast(device_type=device.type):
                out = encoder(imgs)
            if isinstance(out, tuple):
                cls_tok, pat_tok = out[0], out[1]
            else:
                hidden = out.last_hidden_state
                cls_tok = hidden[:, 0, :]
                pat_tok = hidden[:, 1:, :]
            labels = batch["label"]
            coords = batch["coords"]
            filenames = batch.get("filename", ["" for _ in range(cls_tok.shape[0])])
            # Convertir images en numpy (H, W) niveaux de gris
            images_np = imgs.cpu().numpy()  # (B, 3, H, W)

        # ---- Forward ----
        with torch.amp.autocast(device_type=device.type):
            logits, pred_hm = model.forward_from_features(cls_tok, pat_tok)

        probs = torch.sigmoid(logits).cpu().numpy().flatten()  # (B,)
        preds = (probs > 0.5).astype(int)
        labels_np = labels.cpu().numpy().flatten().astype(int)

        B = len(probs)

        for i in range(B):
            if len(results) >= max_samples:
                return

            label = int(labels_np[i])
            pred = int(preds[i])
            prob = float(probs[i])
            c = coords[i] if i < len(coords) else []
            fname = filenames[i] if i < len(filenames) else ""

            # Outcome
            if label == 1 and pred == 1:
                outcome = "TP"
            elif label == 0 and pred == 0:
                outcome = "TN"
            elif label == 0 and pred == 1:
                outcome = "FP"
            else:
                outcome = "FN"

            # Image numpy (H, W) normalisée [0,1]
            if images_np is not None:
                img_np = images_np[i].transpose(1, 2, 0).mean(axis=2)  # (H,W)
                img_np = np.clip(img_np, 0, 1)
            else:
                img_np = None

            # Heatmap prédite
            ph = pred_hm[i].squeeze().cpu().numpy()  # (H, W)

            # Heatmap GT
            if len(c) > 0:
                gh = heatmap_gen.generate(c, device)
                if isinstance(gh, torch.Tensor):
                    gh = gh.squeeze().numpy()
            else:
                gh = np.zeros_like(ph)

            results.append(
                {
                    "image": img_np,
                    "label": label,
                    "pred_label": pred,
                    "prob": prob,
                    "coords": c,
                    "pred_heatmap": ph,
                    "gt_heatmap": gh,
                    "source": source,
                    "outcome": outcome,
                    "filename": os.path.basename(str(fname)),
                }
            )

    # ---- NIH ----
    if nih_loader is not None:
        print("  Collecte NIH...")
        for batch in tqdm(nih_loader):
            _process_batch(batch, "nih")
            if len(results) >= max_samples // 2:
                break

    # ---- LIDC ----
    if lidc_loader is not None:
        print("  Collecte LIDC...")
        for batch in tqdm(lidc_loader):
            _process_batch(batch, "lidc")
            if len(results) >= max_samples:
                break

    print(f"  → {len(results)} samples collectés")
    return results


# ============================================================================
# HELPERS DE RENDU
# ============================================================================


def _show_image(ax, img_np, title="", cmap="gray"):
    """Affiche une image (ou un placeholder si None)."""
    if img_np is not None:
        ax.imshow(img_np, cmap=cmap, vmin=0, vmax=1)
    else:
        ax.imshow(np.zeros((224, 224)), cmap=cmap)
        ax.text(
            112,
            112,
            "NIH\n(pas d'image brute)",
            ha="center",
            va="center",
            color="#8b949e",
            fontsize=7,
        )
    ax.set_title(title, fontsize=7, pad=3)
    ax.axis("off")


def _overlay_heatmap(ax, img_np, heatmap, alpha=0.5, cmap="hot"):
    """Superpose une heatmap sur une image."""
    if img_np is not None:
        ax.imshow(img_np, cmap="gray", vmin=0, vmax=1)
    else:
        ax.imshow(np.zeros((224, 224)), cmap="gray")

    masked = np.ma.masked_where(heatmap < 0.05, heatmap)
    ax.imshow(masked, cmap=cmap, alpha=alpha, vmin=0, vmax=1)
    ax.axis("off")


def _draw_nodule_circles(ax, coords, size=224, color=C_GT, radius_frac=0.04):
    """Dessine des cercles sur les coordonnées GT normalisées."""
    for cx, cy in coords:
        px, py = cx * size, cy * size
        circle = plt.Circle(
            (px, py),
            radius=radius_frac * size,
            fill=False,
            edgecolor=color,
            linewidth=1.5,
            linestyle="--",
        )
        ax.add_patch(circle)
        ax.plot(px, py, "+", color=color, markersize=6, markeredgewidth=1.5)


def _draw_pred_peak(ax, heatmap, size=224, color=C_PRD):
    """Marque le pic de la heatmap prédite."""
    H, W = heatmap.shape
    idx = np.argmax(heatmap)
    py, px = np.unravel_index(idx, (H, W))
    # Recentrer sur l'image de taille `size`
    px_s = px * size / W
    py_s = py * size / H
    ax.plot(px_s, py_s, "x", color=color, markersize=8, markeredgewidth=2)


def _outcome_color(outcome):
    return {"TP": C_TP, "TN": C_TN, "FP": C_FP, "FN": C_FN}.get(outcome, "#c9d1d9")


# ============================================================================
# FIGURE 1 : GALERIE LIDC — IMAGE + GT + HEATMAP PRÉDITE
# ============================================================================


def plot_lidc_gallery(
    samples: List[Dict],
    n_cols: int = 5,
    max_rows: int = 4,
    save_path: Optional[str] = None,
):
    """
    Pour chaque sample LIDC, affiche 3 colonnes :
      [Image brute + cercles GT] | [Heatmap GT] | [Heatmap prédite + pic]
    """
    lidc = [s for s in samples if s["source"] == "lidc" and s["image"] is not None]
    if not lidc:
        print("  ⚠ Aucun sample LIDC avec image disponible.")
        return

    n_show = min(len(lidc), n_cols * max_rows)
    n_rows = (n_show + n_cols - 1) // n_cols
    fig_w = n_cols * 3 * 3  # 3 sous-colonnes par sample
    fig_h = n_rows * 3 + 1

    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="#0d1117")
    fig.suptitle(
        "LIDC — Images · GT Heatmap · Heatmap Prédite",
        fontsize=14,
        color="#c9d1d9",
        y=1.01,
        fontweight="bold",
    )

    total_subcols = n_cols * 3
    gs = GridSpec(n_rows, total_subcols, figure=fig, hspace=0.35, wspace=0.05)

    for idx, s in enumerate(lidc[:n_show]):
        row = idx // n_cols
        col = (idx % n_cols) * 3

        # ---- Image + GT cercles ----
        ax1 = fig.add_subplot(gs[row, col])
        _show_image(ax1, s["image"])
        _draw_nodule_circles(ax1, s["coords"])

        outcome_c = _outcome_color(s["outcome"])
        for spine in ax1.spines.values():
            spine.set_edgecolor(outcome_c)
            spine.set_linewidth(2)

        lbl = "+" if s["label"] else "-"
        ax1.set_title(
            f"{s['outcome']} | GT:{lbl} | {s['prob']:.2f}\n{s['filename'][:18]}",
            fontsize=6,
            color=outcome_c,
            pad=2,
        )

        # ---- Heatmap GT ----
        ax2 = fig.add_subplot(gs[row, col + 1])
        _overlay_heatmap(ax2, s["image"], s["gt_heatmap"], cmap="Blues")
        ax2.set_title("GT heatmap", fontsize=6, color=C_GT, pad=2)

        # ---- Heatmap prédite ----
        ax3 = fig.add_subplot(gs[row, col + 2])
        _overlay_heatmap(ax3, s["image"], s["pred_heatmap"], cmap="hot")
        _draw_pred_peak(ax3, s["pred_heatmap"])
        ax3.set_title("Pred heatmap", fontsize=6, color=C_PRD, pad=2)

    # Légende outcomes
    patches = [
        mpatches.Patch(color=C_TP, label="TP"),
        mpatches.Patch(color=C_TN, label="TN"),
        mpatches.Patch(color=C_FP, label="FP"),
        mpatches.Patch(color=C_FN, label="FN"),
        mpatches.Patch(color=C_GT, label="GT cercle"),
        mpatches.Patch(color=C_PRD, label="Pred pic (×)"),
    ]
    fig.legend(
        handles=patches,
        loc="lower center",
        ncol=6,
        fontsize=8,
        framealpha=0.2,
        facecolor="#161b22",
    )

    plt.tight_layout()
    if save_path:
        fig.savefig(
            save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor()
        )
        print(f"  ✓ Sauvegardé → {save_path}")
    plt.show()


# ============================================================================
# FIGURE 2 : GALERIE TP / TN / FP / FN (4 colonnes)
# ============================================================================


def plot_outcome_gallery(
    samples: List[Dict],
    n_per_cat: int = 6,
    save_path: Optional[str] = None,
):
    """
    Grille 4 colonnes (TP, TN, FP, FN) × n_per_cat lignes.
    Pour chaque sample : image + heatmap prédite en overlay.
    """
    cats = ["TP", "TN", "FP", "FN"]
    buckets = {c: [s for s in samples if s["outcome"] == c] for c in cats}

    # Tronquer
    for c in cats:
        buckets[c] = buckets[c][:n_per_cat]

    n_rows = max(len(v) for v in buckets.values())
    if n_rows == 0:
        print("  ⚠ Aucun sample pour la galerie outcomes.")
        return

    fig, axes = plt.subplots(
        n_rows, 4, figsize=(14, n_rows * 3 + 1), facecolor="#0d1117"
    )
    fig.suptitle(
        "Galerie par Outcome — TP · TN · FP · FN",
        fontsize=14,
        color="#c9d1d9",
        y=1.01,
        fontweight="bold",
    )

    if n_rows == 1:
        axes = axes[np.newaxis, :]

    # Titres colonnes
    for ci, (cat, col) in enumerate(zip(cats, [C_TP, C_TN, C_FP, C_FN])):
        axes[0, ci].set_title(
            f"{'─' * 8} {cat} {'─' * 8}",
            fontsize=11,
            color=col,
            pad=6,
            fontweight="bold",
        )

    for ci, cat in enumerate(cats):
        cat_color = _outcome_color(cat)
        for ri, s in enumerate(buckets[cat]):
            ax = axes[ri, ci]
            _overlay_heatmap(ax, s["image"], s["pred_heatmap"], alpha=0.45)

            # Cercles GT si LIDC
            if s["source"] == "lidc" and s["coords"]:
                _draw_nodule_circles(ax, s["coords"], color=C_GT)

            # Contour coloré
            for spine in ax.spines.values():
                spine.set_edgecolor(cat_color)
                spine.set_linewidth(2.5)

            src_tag = "L" if s["source"] == "lidc" else "N"
            ax.set_xlabel(
                f"[{src_tag}] p={s['prob']:.2f}",
                fontsize=7,
                color=cat_color,
                labelpad=2,
            )
            ax.set_xticks([])
            ax.set_yticks([])

        # Remplir les cases vides
        for ri in range(len(buckets[cat]), n_rows):
            axes[ri, ci].axis("off")

    plt.tight_layout()
    if save_path:
        fig.savefig(
            save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor()
        )
        print(f"  ✓ Sauvegardé → {save_path}")
    plt.show()


# ============================================================================
# FIGURE 3 : DISTRIBUTION DES PROBABILITÉS
# ============================================================================


def plot_probability_distribution(
    samples: List[Dict],
    save_path: Optional[str] = None,
):
    """
    Histogramme des probabilités prédites séparé par classe réelle.
    Séparé NIH / LIDC.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor="#0d1117")
    fig.suptitle(
        "Distribution des Probabilités Prédites",
        fontsize=13,
        color="#c9d1d9",
        fontweight="bold",
    )

    for ax, source in zip(axes, ["nih", "lidc"]):
        src_samples = [s for s in samples if s["source"] == source]
        if not src_samples:
            ax.set_title(f"{source.upper()} — aucun sample", color="#8b949e")
            ax.axis("off")
            continue

        probs_pos = [s["prob"] for s in src_samples if s["label"] == 1]
        probs_neg = [s["prob"] for s in src_samples if s["label"] == 0]

        bins = np.linspace(0, 1, 30)

        ax.hist(
            probs_neg,
            bins=bins,
            alpha=0.7,
            color=C_TN,
            label=f"Négatif (n={len(probs_neg)})",
            edgecolor="#0d1117",
        )
        ax.hist(
            probs_pos,
            bins=bins,
            alpha=0.7,
            color=C_TP,
            label=f"Positif (n={len(probs_pos)})",
            edgecolor="#0d1117",
        )

        ax.axvline(
            0.5, color="#f0f0f0", linestyle="--", linewidth=1.5, label="Seuil 0.5"
        )

        # Stats
        if probs_pos:
            ax.axvline(
                np.mean(probs_pos),
                color=C_TP,
                linestyle=":",
                linewidth=1,
                label=f"μ+ = {np.mean(probs_pos):.2f}",
            )
        if probs_neg:
            ax.axvline(
                np.mean(probs_neg),
                color=C_TN,
                linestyle=":",
                linewidth=1,
                label=f"μ- = {np.mean(probs_neg):.2f}",
            )

        ax.set_title(source.upper(), fontsize=11, color="#c9d1d9", fontweight="bold")
        ax.set_xlabel("Probabilité prédite", fontsize=9)
        ax.set_ylabel("Nombre de samples", fontsize=9)
        ax.legend(fontsize=8, framealpha=0.3)
        ax.set_xlim(0, 1)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        fig.savefig(
            save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor()
        )
        print(f"  ✓ Sauvegardé → {save_path}")
    plt.show()


# ============================================================================
# FIGURE 4 : ERREUR DE LOCALISATION — SCATTER
# ============================================================================


def plot_localization_scatter(
    samples: List[Dict],
    save_path: Optional[str] = None,
):
    """
    Pour les samples LIDC positifs : scatter GT coords vs peak prédit.
    + distribution des erreurs.
    """
    lidc_pos = [s for s in samples if s["source"] == "lidc" and len(s["coords"]) > 0]
    if not lidc_pos:
        print("  ⚠ Aucun sample LIDC positif pour le scatter.")
        return

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), facecolor="#0d1117")
    fig.suptitle(
        "Localisation LIDC — GT vs Prédictions",
        fontsize=13,
        color="#c9d1d9",
        fontweight="bold",
    )

    # ---- Scatter GT vs pred peaks ----
    ax_scatter = axes[0]
    gt_xs, gt_ys, pred_xs, pred_ys, errors = [], [], [], [], []

    for s in lidc_pos:
        hm = s["pred_heatmap"]
        H, W = hm.shape
        idx = np.argmax(hm)
        py, px = np.unravel_index(idx, (H, W))
        pxn, pyn = px / W, py / H

        # GT le plus proche
        for gx, gy in s["coords"]:
            gt_xs.append(gx)
            gt_ys.append(gy)
            pred_xs.append(pxn)
            pred_ys.append(pyn)
            err = np.sqrt((pxn - gx) ** 2 + (pyn - gy) ** 2)
            errors.append(err)

    gt_xs, gt_ys = np.array(gt_xs), np.array(gt_ys)
    pred_xs, pred_ys = np.array(pred_xs), np.array(pred_ys)
    errors = np.array(errors)

    sc = ax_scatter.scatter(
        gt_xs,
        gt_ys,
        c=errors,
        cmap="RdYlGn_r",
        s=40,
        alpha=0.8,
        vmin=0,
        vmax=0.3,
        label="GT positions",
    )
    ax_scatter.scatter(
        pred_xs,
        pred_ys,
        marker="x",
        c=C_PRD,
        s=30,
        alpha=0.6,
        linewidths=1.5,
        label="Pred peaks",
    )
    # Relier GT → pred
    for gx, gy, px2, py2 in zip(gt_xs, gt_ys, pred_xs, pred_ys):
        ax_scatter.plot([gx, px2], [gy, py2], color="#444c56", linewidth=0.5, alpha=0.5)

    ax_scatter.set_xlim(0, 1)
    ax_scatter.set_ylim(1, 0)  # y inversé (convention image)
    ax_scatter.set_xlabel("X normalisé", fontsize=9)
    ax_scatter.set_ylabel("Y normalisé", fontsize=9)
    ax_scatter.set_title("GT (cercles) vs Pred peaks (×)", fontsize=9)
    ax_scatter.legend(fontsize=8, framealpha=0.2)
    plt.colorbar(sc, ax=ax_scatter, label="Erreur [0,1]", fraction=0.046)

    # ---- Histogramme erreurs ----
    ax_hist = axes[1]
    ax_hist.hist(errors, bins=25, color=C_PRD, edgecolor="#0d1117", alpha=0.8)
    ax_hist.axvline(
        errors.mean(), color="#f0f0f0", linestyle="--", label=f"μ = {errors.mean():.3f}"
    )
    ax_hist.axvline(
        np.median(errors),
        color=C_TP,
        linestyle=":",
        label=f"med = {np.median(errors):.3f}",
    )

    for thr, color in [(0.05, C_TP), (0.10, C_GT), (0.20, C_FN)]:
        pct = (errors < thr).mean() * 100
        ax_hist.axvline(
            thr,
            color=color,
            linewidth=1,
            alpha=0.6,
            label=f"<{int(thr * 100)}% → {pct:.1f}%",
        )

    ax_hist.set_xlabel("Erreur normalisée [0,1]", fontsize=9)
    ax_hist.set_ylabel("Fréquence", fontsize=9)
    ax_hist.set_title("Distribution erreurs localisation", fontsize=9)
    ax_hist.legend(fontsize=7, framealpha=0.2)
    ax_hist.grid(True, alpha=0.3)

    # ---- CDF des erreurs ----
    ax_cdf = axes[2]
    sorted_err = np.sort(errors)
    cdf = np.arange(1, len(sorted_err) + 1) / len(sorted_err)
    ax_cdf.plot(sorted_err, cdf * 100, color=C_PRD, linewidth=2)
    ax_cdf.fill_between(sorted_err, 0, cdf * 100, alpha=0.2, color=C_PRD)

    for thr, color in [(0.05, C_TP), (0.10, C_GT), (0.15, C_FN), (0.20, C_FP)]:
        pct = (errors < thr).mean() * 100
        ax_cdf.axvline(thr, color=color, linestyle="--", linewidth=1)
        ax_cdf.axhline(
            pct,
            color=color,
            linestyle=":",
            linewidth=0.8,
            label=f"<{int(thr * 100)}% → {pct:.1f}%",
        )

    ax_cdf.set_xlabel("Erreur normalisée [0,1]", fontsize=9)
    ax_cdf.set_ylabel("% samples", fontsize=9)
    ax_cdf.set_title("CDF erreurs localisation", fontsize=9)
    ax_cdf.set_xlim(0, 0.5)
    ax_cdf.legend(fontsize=7, framealpha=0.2)
    ax_cdf.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        fig.savefig(
            save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor()
        )
        print(f"  ✓ Sauvegardé → {save_path}")
    plt.show()


# ============================================================================
# FIGURE 5 : DASHBOARD DE RÉSUMÉ
# ============================================================================


def plot_summary_dashboard(
    samples: List[Dict],
    save_path: Optional[str] = None,
):
    """
    Dashboard condensé :
      - Pie outcomes globaux
      - Pie outcomes par source
      - Heatmap moyenne prédite (LIDC positifs)
      - Heatmap moyenne GT     (LIDC positifs)
    """
    fig = plt.figure(figsize=(16, 10), facecolor="#0d1117")
    fig.suptitle(
        "Dashboard de Résumé", fontsize=15, color="#c9d1d9", fontweight="bold", y=1.01
    )

    gs = GridSpec(2, 4, figure=fig, hspace=0.45, wspace=0.35)

    cats = ["TP", "TN", "FP", "FN"]
    colors = [C_TP, C_TN, C_FP, C_FN]

    # ---- Pie global ----
    ax_pie_global = fig.add_subplot(gs[0, 0])
    counts = [sum(1 for s in samples if s["outcome"] == c) for c in cats]
    nonzero = [(c, v, col) for c, v, col in zip(cats, counts, colors) if v > 0]
    if nonzero:
        ax_pie_global.pie(
            [v for _, v, _ in nonzero],
            labels=[f"{c}\n({v})" for c, v, _ in nonzero],
            colors=[col for _, _, col in nonzero],
            autopct="%1.1f%%",
            textprops={"color": "#c9d1d9", "fontsize": 8},
            wedgeprops={"linewidth": 1, "edgecolor": "#0d1117"},
            startangle=140,
        )
    ax_pie_global.set_title("Outcomes globaux", fontsize=9, color="#c9d1d9")

    # ---- Pie NIH ----
    ax_pie_nih = fig.add_subplot(gs[0, 1])
    nih_counts = [
        sum(1 for s in samples if s["outcome"] == c and s["source"] == "nih")
        for c in cats
    ]
    nonzero_n = [(c, v, col) for c, v, col in zip(cats, nih_counts, colors) if v > 0]
    if nonzero_n:
        ax_pie_nih.pie(
            [v for _, v, _ in nonzero_n],
            labels=[f"{c}\n({v})" for c, v, _ in nonzero_n],
            colors=[col for _, _, col in nonzero_n],
            autopct="%1.1f%%",
            textprops={"color": "#c9d1d9", "fontsize": 8},
            wedgeprops={"linewidth": 1, "edgecolor": "#0d1117"},
            startangle=140,
        )
    ax_pie_nih.set_title("NIH Outcomes", fontsize=9, color=C_TN)

    # ---- Pie LIDC ----
    ax_pie_lidc = fig.add_subplot(gs[0, 2])
    lidc_counts = [
        sum(1 for s in samples if s["outcome"] == c and s["source"] == "lidc")
        for c in cats
    ]
    nonzero_l = [(c, v, col) for c, v, col in zip(cats, lidc_counts, colors) if v > 0]
    if nonzero_l:
        ax_pie_lidc.pie(
            [v for _, v, _ in nonzero_l],
            labels=[f"{c}\n({v})" for c, v, _ in nonzero_l],
            colors=[col for _, _, col in nonzero_l],
            autopct="%1.1f%%",
            textprops={"color": "#c9d1d9", "fontsize": 8},
            wedgeprops={"linewidth": 1, "edgecolor": "#0d1117"},
            startangle=140,
        )
    ax_pie_lidc.set_title("LIDC Outcomes", fontsize=9, color=C_TP)

    # ---- Stats texte ----
    ax_stats = fig.add_subplot(gs[0, 3])
    ax_stats.axis("off")

    n = len(samples)
    n_tp = sum(1 for s in samples if s["outcome"] == "TP")
    n_tn = sum(1 for s in samples if s["outcome"] == "TN")
    n_fp = sum(1 for s in samples if s["outcome"] == "FP")
    n_fn = sum(1 for s in samples if s["outcome"] == "FN")
    acc = (n_tp + n_tn) / n if n > 0 else 0
    prec = n_tp / (n_tp + n_fp) if (n_tp + n_fp) > 0 else 0
    rec = n_tp / (n_tp + n_fn) if (n_tp + n_fn) > 0 else 0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0

    stats_lines = [
        ("N total", f"{n}", "#c9d1d9"),
        ("Accuracy", f"{acc:.3f}", C_GT),
        ("Precision", f"{prec:.3f}", C_TP),
        ("Recall", f"{rec:.3f}", C_TP),
        ("F1", f"{f1:.3f}", C_TP),
        ("", "", "#c9d1d9"),
        ("TP", f"{n_tp}", C_TP),
        ("TN", f"{n_tn}", C_TN),
        ("FP", f"{n_fp}", C_FP),
        ("FN", f"{n_fn}", C_FN),
    ]
    for row_i, (key, val, col) in enumerate(stats_lines):
        ax_stats.text(
            0.05,
            1 - row_i * 0.10,
            key,
            transform=ax_stats.transAxes,
            fontsize=9,
            color="#8b949e",
            va="top",
        )
        ax_stats.text(
            0.55,
            1 - row_i * 0.10,
            val,
            transform=ax_stats.transAxes,
            fontsize=9,
            color=col,
            va="top",
            fontweight="bold",
        )
    ax_stats.set_title("Métriques", fontsize=9, color="#c9d1d9")

    # ---- Heatmap moyenne GT (LIDC positifs) ----
    ax_hm_gt = fig.add_subplot(gs[1, 0:2])
    lidc_pos = [
        s
        for s in samples
        if s["source"] == "lidc" and s["label"] == 1 and s["gt_heatmap"] is not None
    ]
    if lidc_pos:
        mean_gt = np.mean([s["gt_heatmap"] for s in lidc_pos], axis=0)
        im = ax_hm_gt.imshow(mean_gt, cmap="Blues", vmin=0, vmax=mean_gt.max())
        plt.colorbar(im, ax=ax_hm_gt, fraction=0.046, label="Intensité")
        ax_hm_gt.set_title(
            f"Heatmap GT moyenne (LIDC, n={len(lidc_pos)} positifs)",
            fontsize=9,
            color=C_GT,
        )
    else:
        ax_hm_gt.text(
            0.5,
            0.5,
            "Aucun sample LIDC positif",
            ha="center",
            va="center",
            transform=ax_hm_gt.transAxes,
        )
    ax_hm_gt.axis("off")

    # ---- Heatmap moyenne prédite (LIDC positifs) ----
    ax_hm_pred = fig.add_subplot(gs[1, 2:4])
    if lidc_pos:
        mean_pred = np.mean([s["pred_heatmap"] for s in lidc_pos], axis=0)
        im2 = ax_hm_pred.imshow(mean_pred, cmap="hot", vmin=0, vmax=mean_pred.max())
        plt.colorbar(im2, ax=ax_hm_pred, fraction=0.046, label="Intensité")
        ax_hm_pred.set_title(
            "Heatmap Prédite moyenne (LIDC positifs)", fontsize=9, color=C_PRD
        )
    else:
        ax_hm_pred.text(
            0.5,
            0.5,
            "Aucun sample LIDC positif",
            ha="center",
            va="center",
            transform=ax_hm_pred.transAxes,
        )
    ax_hm_pred.axis("off")

    plt.tight_layout()
    if save_path:
        fig.savefig(
            save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor()
        )
        print(f"  ✓ Sauvegardé → {save_path}")
    plt.show()


# ============================================================================
# MAIN
# ============================================================================


def main():
    parser = argparse.ArgumentParser(description="Visualisation qualitative du modèle")
    parser.add_argument(
        "--checkpoint", type=str, required=True, help="Chemin vers le checkpoint .pt"
    )
    parser.add_argument("--cache_dir", type=str, default="feature_cache/features")
    parser.add_argument(
        "--lidc_csv", type=str, default="../nodulocc_dataset/localization_labels.csv"
    )
    parser.add_argument(
        "--lidc_dir", type=str, default="../nodulocc_dataset/lidc_png_16_bit"
    )
    parser.add_argument(
        "--split", type=str, default="val", choices=["train", "val", "test"]
    )
    parser.add_argument(
        "--max_samples", type=int, default=200, help="Nombre max de samples à collecter"
    )
    parser.add_argument(
        "--n_gallery", type=int, default=20, help="Images dans la galerie LIDC"
    )
    parser.add_argument(
        "--n_outcomes", type=int, default=6, help="Images par catégorie outcome"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="visualizations",
        help="Dossier de sauvegarde des figures",
    )
    parser.add_argument(
        "--no_save", action="store_true", help="Ne pas sauvegarder (affichage seul)"
    )
    parser.add_argument("--no_lidc", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice : {device}")

    # ---- Chargement ----
    print("\nChargement du modèle...")
    model, encoder = load_model_and_encoder(args.checkpoint, device)
    heatmap_gen = GaussianHeatmapGenerator(image_size=224, sigma=10.0)

    # ---- Dataloaders ----
    print("\nCréation des dataloaders...")

    nih_ds = CachedFeatureDataset(args.cache_dir, args.split)
    nih_loader = DataLoader(
        nih_ds,
        batch_size=32,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        collate_fn=cached_collate_fn,
    )

    lidc_loader = None
    if not args.no_lidc:
        lidc_ds = AugmentedLIDCDataset(
            localization_csv=args.lidc_csv,
            lidc_dir=args.lidc_dir,
            image_size=224,
            augment=False,  # jamais d'augmentation en visu
            repeat_factor=1,
        )
        lidc_loader = DataLoader(
            lidc_ds,
            batch_size=8,
            shuffle=True,
            num_workers=2,
            pin_memory=True,
            collate_fn=lidc_collate_fn,
        )

    # ---- Collecte ----
    print("\nCollecte des prédictions...")
    samples = collect_predictions(
        model,
        encoder,
        nih_loader,
        lidc_loader,
        heatmap_gen,
        device,
        max_samples=args.max_samples,
    )

    def _path(name):
        return None if args.no_save else os.path.join(args.output_dir, name)

    # ---- Figure 1 : Galerie LIDC ----
    print("\n[1/5] Galerie LIDC...")
    plot_lidc_gallery(
        samples,
        n_cols=5,
        max_rows=(args.n_gallery + 4) // 5,
        save_path=_path("1_lidc_gallery.png"),
    )

    # ---- Figure 2 : Galerie TP/TN/FP/FN ----
    print("[2/5] Galerie outcomes...")
    plot_outcome_gallery(
        samples,
        n_per_cat=args.n_outcomes,
        save_path=_path("2_outcome_gallery.png"),
    )

    # ---- Figure 3 : Distribution probabilités ----
    print("[3/5] Distribution probabilités...")
    plot_probability_distribution(
        samples,
        save_path=_path("3_probability_distribution.png"),
    )

    # ---- Figure 4 : Scatter localisation ----
    print("[4/5] Scatter localisation...")
    plot_localization_scatter(
        samples,
        save_path=_path("4_localization_scatter.png"),
    )

    # ---- Figure 5 : Dashboard ----
    print("[5/5] Dashboard résumé...")
    plot_summary_dashboard(
        samples,
        save_path=_path("5_summary_dashboard.png"),
    )

    print(f"\n✓ Visualisations terminées → {args.output_dir}/\n")


if __name__ == "__main__":
    main()
