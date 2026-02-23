# stratified_sampler.py
"""
Utilitaires de stratification pour CachedFeatureDataset.
Équilibre positifs/négatifs en sous-échantillonnant les négatifs.
"""

import torch
import numpy as np
from torch.utils.data import Sampler, DataLoader, Subset
from typing import List, Optional, Iterator
import os

from FastV2 import CachedFeatureDataset, cached_collate_fn


# ============================================================================
# ANALYSE DU DATASET
# ============================================================================

def analyze_dataset_balance(dataset: CachedFeatureDataset) -> dict:
    """Analyse la distribution des labels dans le dataset."""
    
    print("  Analyse de la distribution des labels...")
    labels = []
    
    for i in range(len(dataset)):
        sample = dataset[i]
        label  = int(sample["label"].item() 
                     if isinstance(sample["label"], torch.Tensor) 
                     else sample["label"])
        labels.append(label)
    
    labels    = np.array(labels)
    n_pos     = int((labels == 1).sum())
    n_neg     = int((labels == 0).sum())
    n_total   = len(labels)
    
    stats = {
        "n_total":    n_total,
        "n_positive": n_pos,
        "n_negative": n_neg,
        "ratio_pos":  n_pos / n_total if n_total > 0 else 0,
        "ratio_neg":  n_neg / n_total if n_total > 0 else 0,
        "imbalance_ratio": n_neg / n_pos if n_pos > 0 else float("inf"),
        "pos_indices": np.where(labels == 1)[0].tolist(),
        "neg_indices": np.where(labels == 0)[0].tolist(),
    }
    
    print(f"    Positifs  : {n_pos:>6} ({stats['ratio_pos']*100:.1f}%)")
    print(f"    Négatifs  : {n_neg:>6} ({stats['ratio_neg']*100:.1f}%)")
    print(f"    Ratio N/P : {stats['imbalance_ratio']:.2f}x")
    
    return stats


# ============================================================================
# STRATIFIED SUBSET — SOUS-ÉCHANTILLONNAGE DES NÉGATIFS
# ============================================================================

class StratifiedBalancedSampler(Sampler):
    """
    Sampler qui :
      1. Garde TOUS les positifs
      2. Sous-échantillonne les négatifs pour égaler les positifs
      3. Re-mélange à chaque époque (shuffle=True)
    
    → Aucun négatif excédentaire n'est jamais vu pendant l'entraînement
    """

    def __init__(
        self,
        pos_indices:    List[int],
        neg_indices:    List[int],
        shuffle:        bool = True,
        seed:           int  = 42,
        oversample_pos: bool = False,   # si True : over-sample pos plutôt que under-sample neg
    ):
        self.pos_indices    = np.array(pos_indices)
        self.neg_indices    = np.array(neg_indices)
        self.shuffle        = shuffle
        self.seed           = seed
        self.oversample_pos = oversample_pos
        self.epoch          = 0

        n_pos = len(self.pos_indices)
        n_neg = len(self.neg_indices)

        if oversample_pos:
            # On garde tous les négatifs, on duplique les positifs
            self.n_per_class = n_neg
        else:
            # On garde tous les positifs, on réduit les négatifs
            self.n_per_class = n_pos

        print(f"  StratifiedBalancedSampler :")
        print(f"    Mode        : {'over-sample pos' if oversample_pos else 'under-sample neg'}")
        print(f"    N par classe: {self.n_per_class}")
        print(f"    Total/époque: {self.n_per_class * 2}")
        print(f"    Négatifs ignorés: {n_neg - self.n_per_class if not oversample_pos else 0}")

    def set_epoch(self, epoch: int):
        """Appelé à chaque époque pour changer les négatifs sélectionnés."""
        self.epoch = epoch

    def __iter__(self) -> Iterator[int]:
        # Seed différent par époque → différents négatifs sélectionnés
        rng = np.random.default_rng(self.seed + self.epoch)

        if self.oversample_pos:
            # Sur-échantillonnage des positifs avec remplacement
            chosen_pos = rng.choice(
                self.pos_indices,
                size=self.n_per_class,
                replace=True,
            )
            chosen_neg = self.neg_indices.copy()
        else:
            # Sous-échantillonnage des négatifs SANS remplacement
            chosen_neg = rng.choice(
                self.neg_indices,
                size=self.n_per_class,
                replace=False,
            )
            chosen_pos = self.pos_indices.copy()

        # Fusion + shuffle
        indices = np.concatenate([chosen_pos, chosen_neg])

        if self.shuffle:
            rng.shuffle(indices)

        return iter(indices.tolist())

    def __len__(self) -> int:
        return self.n_per_class * 2


# ============================================================================
# FACTORY — CRÉATION DES DATALOADERS STRATIFIÉS
# ============================================================================

def create_stratified_nih_loaders(
    cache_dir:      str,
    batch_size:     int  = 32,
    num_workers:    int  = 4,
    seed:           int  = 42,
    oversample_pos: bool = False,
    pin_memory:     bool = True,
) -> tuple:
    """
    Crée train_loader et val_loader pour NIH avec stratification.
    
    - Train : stratifié (équilibré pos/neg)
    - Val   : COMPLET sans stratification (évaluation réelle)
    
    Returns:
        train_loader, val_loader, train_stats, val_stats
    """

    print("\nCréation des dataloaders NIH stratifiés...")

    # ---- Datasets ----
    train_ds = CachedFeatureDataset(cache_dir, "train")
    val_ds   = CachedFeatureDataset(cache_dir, "val")

    # ---- Analyse ----
    print("\n  [Train]")
    train_stats = analyze_dataset_balance(train_ds)

    print("\n  [Val]")
    val_stats = analyze_dataset_balance(val_ds)

    # ---- Sampler stratifié sur TRAIN uniquement ----
    train_sampler = StratifiedBalancedSampler(
        pos_indices    = train_stats["pos_indices"],
        neg_indices    = train_stats["neg_indices"],
        shuffle        = True,
        seed           = seed,
        oversample_pos = oversample_pos,
    )

    # ---- DataLoaders ----
    train_loader = DataLoader(
        train_ds,
        batch_sampler=None,
        sampler=train_sampler,          # ← remplace shuffle=True
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=cached_collate_fn,
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
    )

    # Val : PAS de stratification → distribution réelle
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=cached_collate_fn,
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
    )

    print(f"\n  ✓ Train loader : {len(train_loader)} batches/époque")
    print(f"  ✓ Val   loader : {len(val_loader)} batches/époque")
    print(f"  ✓ Négatifs ignorés par époque : "
          f"{train_stats['n_negative'] - train_sampler.n_per_class}")

    return train_loader, val_loader, train_sampler, train_stats, val_stats
