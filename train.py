"""
Entraînement multi-task sur features pré-extraites.
Phase 1 : heads seulement (pas d'encoder en mémoire)
Phase 2 : fine-tuning end-to-end (encoder chargé à ce moment)
"""
"""
Entraînement multi-task avec augmentation violente sur LIDC.
- Phase 1a : Features NIH pré-cachées (rapide)  
- Phase 1b : Images LIDC augmentées à la volée (avec encoder frozen)
- Phase 2  : Fine-tuning complet
"""
from rad_dino import RadDino
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import os
import gc
import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import defaultdict

from FastV2 import (
    ChestXRayMultiTask,
    MultiTaskLoss,
    GaussianHeatmapGenerator,
    FastTrainer,
    CachedFeatureDataset,
    cached_collate_fn,
    Augmentor,
    LIDC_DIR,
    NIH_DIR,
    LOCALIZATION_CSV,
    CLASSIFICATION_CSV,
    _load_png, 
    _extract_coords_from_row, 
    _resize_tensor_image
)
from Stratified_sampler import create_stratified_nih_loaders

import pandas as pd

# ============================================================================
# DATASET LIDC AUGMENTÉ (images brutes → features à la volée)
# ============================================================================

class AugmentedLIDCDataset(Dataset):
    """
    Dataset LIDC qui applique l'augmentation violente à la volée.
    Les features sont extraites par l'encoder à chaque batch.
    
    Avantage : chaque époque voit des images différentes (vrai augmentation)
    Coût     : extraction features à chaque batch (encoder en mode eval/frozen)
    """

    def __init__(
        self,
        localization_csv: str,
        lidc_dir: str,
        image_size: int = 224,
        augment: bool = True,
        repeat_factor: int = 15,       # Répéter 15x les 260 images → ~3900 samples
        heatmap_size: int = 224,
    ):
        super().__init__()
        self.lidc_dir = lidc_dir
        self.image_size = image_size
        self.augment = augment
        self.heatmap_size = heatmap_size

        # Charger le CSV LIDC
        df = pd.read_csv(localization_csv)
        self.df = df
        self._build_samples(df)

        # Répétition pour équilibrer avec NIH
        base_samples = self.samples.copy()
        self.samples = base_samples * repeat_factor if augment else base_samples

        print(f"AugmentedLIDCDataset:")
        print(f"  Images uniques    : {len(base_samples)}")
        print(f"  Repeat factor     : {repeat_factor if augment else 1}")
        print(f"  Total samples     : {len(self.samples)}")
        print(f"  Augmentation      : {'ON (violente)' if augment else 'OFF'}")

        # Augmenteur agressif
        self.augmentor = Augmentor(
            image_size=image_size,
            # Géométrique
            p_hflip=0.5,
            p_vflip=0.3,
            p_rotate=0.6,
            p_translate=0.4,
            p_zoom=0.4,
            # Photométrique (agressif pour rayon X)
            p_brightness=0.9,
            p_contrast=0.9,
            p_gamma=0.8,
            p_gaussian_noise=0.5,
            p_salt_pepper=0.3,
            p_blur=0.4,
            p_sharpen=0.4,
            # Plages d'intensité
            brightness_range=(0.4, 2.2),
            contrast_range=(0.3, 3.5),
            gamma_range=(0.3, 3.5),
            rotate_range=30.0,
            translate_range=0.15,
            zoom_range=(0.75, 1.3),
            gaussian_noise_std=0.06,
            salt_pepper_ratio=0.02,
            blur_sigma_range=(0.5, 2.5),
        )

    def _build_samples(self, df: pd.DataFrame):
        """Construit la liste des samples depuis le CSV."""
        self.samples = []

        # Trouver colonne filename
        filename_col = self._infer_filename_column(df)

        for _, row in df.iterrows():
            filename = str(row[filename_col]).strip()
            filename = os.path.basename(filename)
            path = os.path.join(self.lidc_dir, filename)

            if not os.path.exists(path):
                continue

            self.samples.append({
                "path": path,
                "filename": filename,
                "row": row,
            })

    def _infer_filename_column(self, df: pd.DataFrame) -> str:
        candidates = [
            "file_name", "filename", "image", "image_name",
            "image_id", "path", "img_path", "image_path"
        ]
        for c in candidates:
            if c in df.columns:
                return c
        raise ValueError(f"Colonne filename introuvable. Colonnes: {list(df.columns)}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        sample = self.samples[idx % len(self.samples)]  # sécurité

        # Chargement image
        x = _load_png(sample["path"])
        h0, w0 = x.shape[1], x.shape[2]
        x = _resize_tensor_image(x, self.image_size)

        # Extraction coordonnées
        row = sample["row"]
        coords = _extract_coords_from_row(row, img_w=w0, img_h=h0)
        y = 1.0 if len(coords) > 0 else 0.0

        # Augmentation violente
        if self.augment:
            x, coords = self.augmentor(x, coords)
            y = 1.0 if len(coords) > 0 else 0.0

        x = torch.clamp(x, 0.0, 1.0)

        return {
            "image": x,                                          # (3, H, W)
            "label": torch.tensor([y], dtype=torch.float32),    # (1,)
            "coords": coords,                                    # List[(x,y)]
            "dataset": "lidc",
            "filename": sample["filename"],
        }


def lidc_collate_fn(batch: List[Dict]) -> Dict:
    """
    Collate function pour AugmentedLIDCDataset.
    Gère les coords de longueur variable.
    """
    images  = torch.stack([b["image"] for b in batch])
    labels  = torch.stack([b["label"] for b in batch])
    coords  = [b["coords"] for b in batch]
    datasets = [b["dataset"] for b in batch]
    filenames = [b["filename"] for b in batch]

    return {
        "image": images,
        "label": labels,
        "coords": coords,
        "dataset": datasets,
        "filename": filenames,
    }


# ============================================================================
# TRAINER AUGMENTÉ
# ============================================================================

class AugmentedFastTrainer(FastTrainer):
    """
    Étend FastTrainer pour gérer deux sources de données :
    1. Features pré-cachées NIH (CachedFeatureDataset)
    2. Images LIDC brutes augmentées (AugmentedLIDCDataset)
    
    Stratégie d'entraînement :
    - Phase 1 : alternance batch NIH (features) ↔ batch LIDC (features extraites live)
    - Phase 2 : fine-tuning complet avec les deux sources
    """

    def __init__(
        self,
        model: ChestXRayMultiTask,
        encoder: nn.Module,               # RadDino pour extraire features LIDC
        criterion: MultiTaskLoss,
        heatmap_gen: GaussianHeatmapGenerator,
        device: torch.device,
        output_dir: str,
        lidc_loss_weight: float = 3.0,   # Pondérer plus les samples LIDC rares
    ):
        super().__init__(model, criterion, heatmap_gen, device, output_dir)
        self.encoder = encoder.to(device).eval()
        self.lidc_loss_weight = lidc_loss_weight

    @torch.no_grad()
    def _extract_lidc_features(
        self, images: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Extrait cls_token + patch_tokens depuis RadDino pour un batch LIDC.
        L'encoder est en eval() et frozen → pas de gradient.
        
        Returns:
            cls_tokens   : (B, 768)
            patch_tokens : (B, N, 768) où N = 37*37
        """
        images = images.to(self.device)

        with torch.amp.autocast(device_type=self.device.type,
                        enabled=(device.type == 'cuda')):
            outputs = self.encoder(images)

        # Adapter selon l'API de RadDino
        if isinstance(outputs, tuple):
            cls_tokens, patch_tokens = outputs[0], outputs[1]
        elif hasattr(outputs, 'last_hidden_state'):
            hidden = outputs.last_hidden_state  # (B, 1+N, D)
            cls_tokens   = hidden[:, 0, :]      # (B, D)
            patch_tokens = hidden[:, 1:, :]     # (B, N, D)
        else:
            raise ValueError(f"Format de sortie RadDino inconnu: {type(outputs)}")

        return cls_tokens, patch_tokens
    
    def _generate_heatmaps(
    self, coords_batch: List[List[Tuple]], size: int
        ) -> torch.Tensor:
        """
        Génère des heatmaps gaussiennes directement à la résolution demandée.
    
        Args:
        coords_batch: Liste de listes de (x_norm, y_norm) en [0,1]
        size: Taille spatiale de sortie (H = W = size)
    
        Returns:
        Tensor (B, 1, size, size) sur self.device
        """
        B = len(coords_batch)
        sigma = self.heatmap_gen.sigma

        # Grille de coordonnées (réutilisable pour tout le batch)
        y = torch.arange(size, device=self.device, dtype=torch.float32).view(-1, 1)
        x = torch.arange(size, device=self.device, dtype=torch.float32).view(1, -1)

        heatmaps = torch.zeros(B, 1, size, size, device=self.device)

        for i, coords in enumerate(coords_batch):
            for (cx, cy) in coords:
                if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0):
                    continue
                g = torch.exp(-(
                    (x - cx * size) ** 2 + (y - cy * size) ** 2
                ) / (2 * sigma ** 2))
                heatmaps[i, 0] = torch.maximum(heatmaps[i, 0], g)

        return heatmaps



    def train_phase1_with_lidc(
        self,
        nih_feat_loader: DataLoader,          # Features NIH pré-cachées
        lidc_img_loader: DataLoader,           # Images LIDC brutes augmentées
        val_feat_loader: DataLoader,           # Validation (features)
        val_lidc_loader: Optional[DataLoader], # Validation LIDC (optionnel)
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler._LRScheduler,
        num_epochs: int,
    ):
        """
        Phase 1 avec deux sources de données.
        
        Stratégie : pour chaque batch NIH, on intercale 1 batch LIDC.
        """
        print(f"\n{'='*60}")
        print(f"PHASE 1 : Heads + Augmentation LIDC")
        print(f"  Epochs    : {num_epochs}")
        print(f"  NIH batch : features pré-cachées")
        print(f"  LIDC batch: images brutes + augmentation violente")
        print(f"  LIDC loss weight: {self.lidc_loss_weight}x")
        print(f"{'='*60}\n")

        scaler = torch.amp.GradScaler('cuda')
        lidc_iter = iter(lidc_img_loader)

        for epoch in range(num_epochs):
            self.model.train()
            self.encoder.eval()  # Encoder toujours frozen

            if hasattr(nih_feat_loader.sampler, 'set_epoch'):
                nih_feat_loader.sampler.set_epoch(epoch)

            metrics = defaultdict(float)
            n_batches = 0

            for nih_batch in nih_feat_loader:
                optimizer.zero_grad()
                total_loss = torch.tensor(0.0, device=self.device)

                # --- Batch NIH (features pré-cachées) ---
                nih_loss, nih_metrics = self._step_cached_batch(nih_batch)
                total_loss = total_loss + nih_loss

                # --- Batch LIDC (images → features live) ---
                try:
                    lidc_batch = next(lidc_iter)
                except StopIteration:
                    lidc_iter = iter(lidc_img_loader)
                    lidc_batch = next(lidc_iter)

                lidc_loss, lidc_metrics = self._step_lidc_batch(lidc_batch, scaler)
                total_loss = total_loss + self.lidc_loss_weight * lidc_loss

                # Backward combiné
                scaler.scale(total_loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()

                # Métriques
                metrics["nih_loss"]  += nih_metrics["loss"]
                metrics["lidc_loss"] += lidc_metrics["loss"]
                metrics["total_loss"] += total_loss.item()
                n_batches += 1

            scheduler.step()

            # Log époque
            avg = {k: v / n_batches for k, v in metrics.items()}
            print(
                f"Epoch {epoch+1}/{num_epochs} | "
                f"Total: {avg['total_loss']:.4f} | "
                f"NIH: {avg['nih_loss']:.4f} | "
                f"LIDC: {avg['lidc_loss']:.4f} | "
                f"LR: {scheduler.get_last_lr()[0]:.2e}"
            )

            # Validation
            val_metrics = self.validate(val_feat_loader)
            print(f"  Val → Loss: {val_metrics['loss']:.4f}")

            self._save_checkpoint(epoch, avg["total_loss"], val_metrics)

    def _step_cached_batch(
        self, batch: Dict
    ) -> Tuple[torch.Tensor, Dict]:
        """Étape sur un batch de features NIH pré-cachées."""
        cls_tokens   = batch["cls_token"].to(self.device)
        patch_tokens = batch["spatial"]
        if patch_tokens is not None:
            patch_tokens = patch_tokens.to(self.device)
        labels       = batch["label"].to(self.device)
        coords       = batch.get("coords", [[] for _ in range(cls_tokens.shape[0])])

        # Heatmaps depuis coords
        heatmaps = self._generate_heatmaps(coords, self.model.output_size)

        with torch.amp.autocast(device_type=self.device.type,
                        enabled=(device.type == 'cuda')):
            logits, pred_heatmaps = self.model.forward_from_features(
                cls_tokens, patch_tokens
            )
            loss, loss_dict = self.criterion(logits, pred_heatmaps, labels, heatmaps)

        return loss, {"loss": loss.item(), **loss_dict}

    def _step_lidc_batch(
        self, batch: Dict, scaler: torch.cuda.amp.GradScaler
    ) -> Tuple[torch.Tensor, Dict]:
        """Étape sur un batch LIDC (extraction features live)."""
        images  = batch["image"].to(self.device)
        labels  = batch["label"].to(self.device)
        coords  = batch["coords"]

        # Extraction features (no_grad car encoder frozen)
        cls_tokens, patch_tokens = self._extract_lidc_features(images)

        # Heatmaps
        heatmaps = self._generate_heatmaps(coords, self.model.output_size)

        with torch.amp.autocast(device_type=self.device.type,
                        enabled=(device.type == 'cuda')):
            logits, pred_heatmaps = self.model.forward_from_features(
                cls_tokens, patch_tokens
            )
            total_loss, loss_dict = self.criterion(
                logits,          # cls_logits      (B, 1)
                pred_heatmaps,   # pred_heatmaps   (B, 1, H, W)
                labels,          # cls_targets     (B,)
                heatmaps,        # target_heatmaps (B, H, W)
            )

        return total_loss, {"loss": total_loss.item(), **loss_dict}

    def _save_checkpoint(
        self, epoch: int, train_loss: float, val_metrics: Dict
    ):
        """Sauvegarde un checkpoint."""
        os.makedirs(self.output_dir, exist_ok=True)
        path = os.path.join(self.output_dir, f"checkpoint_epoch{epoch+1}.pt")
        torch.save({
            "epoch": epoch + 1,
            "model_state_dict": self.model.state_dict(),
            "train_loss": train_loss,
            "val_metrics": val_metrics,
        }, path)


# ============================================================================
# SCRIPT PRINCIPAL
# ============================================================================

if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    config = {
        "batch_size": 8,
        "num_workers": 2,
        "image_size": 224,
        "phase1_epochs": 15,
        "phase2_epochs": 5,
        "lr_head": 1e-3,
        "lr_backbone": 1e-5,
        "data_fraction": 1.0,
        "cache_dir": "feature_cache",
        "output_dir": "checkpoints_multitask_aug",
        # LIDC
        "lidc_repeat_factor": 15,      # 260 × 15 = 3900 samples
        "lidc_loss_weight": 3.0,       # Pondération plus forte sur LIDC
        "lidc_batch_size": 4,          # Plus petit (extraction live = plus lent)
    }

    frac_tag = f"_frac{config['data_fraction']:.2f}" if config["data_fraction"] < 1.0 else ""
    cache_subdir = os.path.join(config["cache_dir"], f"features{frac_tag}")

    # ================================================================
    # MODÈLE
    # ================================================================
    class DummyEncoder(nn.Module):
        def forward(self, x):
            raise RuntimeError("Encoder non chargé — Phase 1 only")

    model = ChestXRayMultiTask(
        encoder=DummyEncoder(),
        embed_dim=768,
        num_patches=37*37,
        output_size=config["image_size"],
    ).to(device)
    model.freeze_encoder()

    # ================================================================
    # ENCODER pour extraction LIDC live
    # ================================================================
    print("Chargement RadDino pour extraction LIDC...")
    rad_dino_encoder = RadDino()
    rad_dino_encoder.eval()
    for p in rad_dino_encoder.parameters():
        p.requires_grad = False
    rad_dino_encoder = rad_dino_encoder.to(device)
    print("RadDino chargé ✓")

    # ================================================================
    # DATALOADERS
    # ================================================================

    # NIH : features pré-cachées STRATIFIÉES
    (
        train_feat_loader,
        val_feat_loader,
        train_sampler,
        train_stats,
        val_stats,
    ) = create_stratified_nih_loaders(
        cache_dir      = cache_subdir,
        batch_size     = config["batch_size"] * 4,
        num_workers    = 4,
        seed           = 42,
        oversample_pos = False,
    )


    lidc_train_ds = CachedFeatureDataset(
        cache_dir=config["cache_dir"],
        split="lidc_train"
    )
    lidc_val_ds = CachedFeatureDataset(
        cache_dir=config["cache_dir"],
        split="lidc_val"
    )
    lidc_train_loader = DataLoader(
        lidc_train_ds,
        batch_size=config["lidc_batch_size"],
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        collate_fn=cached_collate_fn,
        drop_last=True,
    )
    lidc_val_loader = DataLoader(
        lidc_val_ds,
        batch_size=config["lidc_batch_size"],
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        collate_fn=cached_collate_fn,
    )

    print(f"\nDataloaders:")
    # NIH : stats déjà affichées par create_stratified_nih_loaders
    print(f"  LIDC train : {len(lidc_train_ds)} samples (×{config['lidc_repeat_factor']})")
    print(f"  LIDC val   : {len(lidc_val_ds)} samples")


    # ================================================================
    # LOSS, OPTIMIZER, SCHEDULER
    # ================================================================
    criterion   = MultiTaskLoss()
    heatmap_gen = GaussianHeatmapGenerator(image_size=config["image_size"])

    optimizer_p1 = torch.optim.AdamW([
        {'params': model.shared_cls_proj.parameters(),      'lr': config["lr_head"]},
        {'params': model.shared_patch_proj.parameters(),    'lr': config["lr_head"]},
        {'params': model.classification_head.parameters(),  'lr': config["lr_head"]},
        {'params': model.localization_head.parameters(),    'lr': config["lr_head"]},
    ], weight_decay=0.01)

    scheduler_p1 = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer_p1,
        T_max=config["phase1_epochs"],
        eta_min=1e-6
    )

    # ================================================================
    # ENTRAÎNEMENT
    # ================================================================
    trainer = AugmentedFastTrainer(
        model=model,
        encoder=rad_dino_encoder,
        criterion=criterion,
        heatmap_gen=heatmap_gen,
        device=device,
        output_dir=config["output_dir"],
        lidc_loss_weight=config["lidc_loss_weight"],
    )

    trainer.train_phase1_with_lidc(
        nih_feat_loader=train_feat_loader,
        lidc_img_loader=lidc_train_loader,
        val_feat_loader=val_feat_loader,
        val_lidc_loader=lidc_val_loader,
        optimizer=optimizer_p1,
        scheduler=scheduler_p1,
        num_epochs=config["phase1_epochs"],
    )

    # Nettoyage
    del train_feat_loader, val_feat_loader
    del rad_dino_encoder
    torch.cuda.empty_cache()
    gc.collect()

    trainer.save_history()
    print("\nEntraînement Phase 1 terminé ✓")


'''
    # ================================================================
    # PHASE 2 : Charger le VRAI encoder maintenant
    # ================================================================

    # Sauvegarder les poids des heads entraînées
    head_state = {
        k: v for k, v in model.state_dict().items()
        if not k.startswith("encoder.")
    }

    # Reconstruire avec le vrai encoder
    del model
    torch.cuda.empty_cache()

    encoder = RadDino()
    model = ChestXRayMultiTask(
        encoder=encoder, embed_dim=768, num_patches=37*37,
        output_size=config["image_size"],
    ).to(device)

    # Restaurer les heads entraînées en Phase 1
    model.load_state_dict(head_state, strict=False)

    model.unfreeze_encoder(layers_to_unfreeze=["blocks.10", "blocks.11"])

    # Dataloaders images pour Phase 2
    train_loader, val_loader, test_loader = create_optimized_dataloaders(
        batch_size=config["batch_size"],
        num_workers=config["num_workers"],
        image_size=config["image_size"],
        data_fraction=config["data_fraction"],
    )

    optimizer_p2 = torch.optim.AdamW([
        {'params': model.shared_cls_proj.parameters(), 'lr': config["lr_head"] * 0.1},
        {'params': model.shared_patch_proj.parameters(), 'lr': config["lr_head"] * 0.1},
        {'params': model.classification_head.parameters(), 'lr': config["lr_head"] * 0.1},
        {'params': model.localization_head.parameters(), 'lr': config["lr_head"] * 0.1},
        {'params': [p for p in model.encoder.parameters() if p.requires_grad],
         'lr': config["lr_backbone"]},
    ], weight_decay=0.01)

    scheduler_p2 = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer_p2, T_max=config["phase2_epochs"], eta_min=1e-7
    )

    trainer.model = model  # mettre à jour le trainer avec le vrai modèle
    trainer.train_phase2(
        train_loader, val_loader,
        optimizer_p2, scheduler_p2,
        num_epochs=config["phase2_epochs"],
    )

    # Test final
    test_metrics = trainer._validate_e2e(test_loader)
    print(f"\nTest Loss: {test_metrics['val_loss']:.4f}")
   
'''