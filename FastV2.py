"""
Multi-Task Chest X-Ray — VERSION RAPIDE (< 1h sur GPU L4)
==========================================================
Même architecture de modèle, mais optimisé pour itération rapide :
  - Phase 1 : cache les features RadDino (encoder gelé) → entraîne sur features
  - Phase 2 : fine-tuning court avec dégel partiel
  - Heatmaps vectorisées sur GPU
  - Réduction d'epochs (10 + 3 = 13 total)
"""

from rad_dino import RadDino
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, List, Dict
import math
from torch.utils.data import Dataset, DataLoader, random_split
from torch.amp import GradScaler
import torchvision.transforms.functional as TF
import random

import time
import os
import pandas as pd
import numpy as np
from PIL import Image
from collections import defaultdict
import json
import gc
import pickle

from config import config as base_config


LIDC_DIR = "../nodulocc_dataset/lidc_png_16_bit"
NIH_DIR = "../nodulocc_dataset/nih_filtered_images"

LOCALIZATION_CSV = "../nodulocc_dataset/localization_labels.csv"
CLASSIFICATION_CSV = "../nodulocc_dataset/classification_labels.csv"


def set_seed(seed: int) -> None:
    """Fixe les graines de random, numpy et torch pour rendre un run répétable."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ============================================================================
# UTILITAIRES DE CHARGEMENT D'IMAGES (inchangés)
# ============================================================================


def _normalize_csv_path(p: str) -> str:
    p = str(p).strip().strip('"').strip("'")
    return os.path.basename(p)


def _load_png(path: str) -> torch.Tensor:
    img = Image.open(path)
    if img.mode not in {"RGB", "L", "I;16", "I"}:
        img = img.convert("RGB")
    arr = np.array(img)
    if arr.dtype == np.uint16:
        arr = arr.astype(np.float32) / 65535.0
    elif arr.dtype == np.uint8:
        arr = arr.astype(np.float32) / 255.0
    else:
        if arr.max() > 1.0:
            arr = arr / 255.0
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    arr = np.clip(arr, 0.0, 1.0)
    return torch.from_numpy(arr).permute(2, 0, 1)


def load_local_image(dataset: str, filename: str) -> torch.Tensor:
    base = LIDC_DIR if dataset.lower() == "lidc" else NIH_DIR
    img_path = os.path.join(base, filename)
    if not os.path.exists(img_path):
        raise FileNotFoundError(f"Image introuvable: {img_path}")
    return _load_png(img_path).unsqueeze(0)


def _infer_filename_column(df: pd.DataFrame) -> str:
    candidates = [
        "file_name",
        "filename",
        "image",
        "image_name",
        "image_id",
        "path",
        "img_path",
        "image_path",
    ]
    for c in candidates:
        if c in df.columns:
            return c
    raise ValueError(f"Colonne filename introuvable. Colonnes: {list(df.columns)}")


def _extract_coords_from_row(
    row: pd.Series, img_w: int = 224, img_h: int = 224
) -> List[Tuple[float, float]]:
    cols = {k.lower(): k for k in row.index}
    for xk, yk in [("x", "y"), ("x_center", "y_center"), ("xc", "yc")]:
        if xk in cols and yk in cols:
            x, y = float(row[cols[xk]]), float(row[cols[yk]])
            if x > 1.5 or y > 1.5:
                x, y = x / max(img_w, 1), y / max(img_h, 1)
            return [(max(0.0, min(1.0, x)), max(0.0, min(1.0, y)))]
    bbox_keys = [
        ("xmin", "ymin", "xmax", "ymax"),
        ("x_min", "y_min", "x_max", "y_max"),
        ("left", "top", "right", "bottom"),
    ]
    for a, b, c, d in bbox_keys:
        if a in cols and b in cols and c in cols and d in cols:
            xmin, ymin = float(row[cols[a]]), float(row[cols[b]])
            xmax, ymax = float(row[cols[c]]), float(row[cols[d]])
            if max(xmax, ymax) > 1.5:
                xmin, xmax = xmin / max(img_w, 1), xmax / max(img_w, 1)
                ymin, ymax = ymin / max(img_h, 1), ymax / max(img_h, 1)
            x = max(0.0, min(1.0, (xmin + xmax) / 2.0))
            y = max(0.0, min(1.0, (ymin + ymax) / 2.0))
            return [(x, y)]
    return []


def _resize_tensor_image(x: torch.Tensor, size: int = 224) -> torch.Tensor:
    if x.dim() != 3:
        raise ValueError(f"Attendu (C,H,W), reçu: {tuple(x.shape)}")
    return F.interpolate(
        x.unsqueeze(0), size=(size, size), mode="bilinear", align_corners=False
    ).squeeze(0)


# ============================================================================
# DATASET UNIFIÉ LIDC + NIH (inchangé)
# ============================================================================
class Augmentor:
    """
    Augmentation violente pour les images de localisation (LIDC).
    Préserve et adapte les coordonnées de nodules selon les transformations.

    Transformations GÉOMÉTRIQUES (modifient les coords) :
        - Flip horizontal / vertical
        - Rotation (±30°)
        - Translation
        - Zoom / Random Crop

    Transformations PHOTOMÉTRIQUES (ne modifient PAS les coords) :
        - Contraste agressif (CLAHE-like, gamma)
        - Luminosité
        - Bruit gaussien / poivre-sel
        - Flou gaussien
        - Sharpen
        - Simulation épaisseur tissu (multiplicatif)
    """

    def __init__(
        self,
        image_size: int = 224,
        p_hflip: float = 0.5,
        p_vflip: float = 0.3,
        p_rotate: float = 0.5,
        p_translate: float = 0.4,
        p_zoom: float = 0.4,
        p_brightness: float = 0.8,
        p_contrast: float = 0.8,
        p_gamma: float = 0.6,
        p_gaussian_noise: float = 0.5,
        p_salt_pepper: float = 0.3,
        p_blur: float = 0.4,
        p_sharpen: float = 0.3,
        p_elastic: float = 0.2,
        brightness_range: Tuple[float, float] = (0.5, 1.8),
        contrast_range: Tuple[float, float] = (0.4, 2.5),
        gamma_range: Tuple[float, float] = (0.4, 2.5),
        rotate_range: float = 30.0,
        translate_range: float = 0.15,
        zoom_range: Tuple[float, float] = (0.75, 1.25),
        gaussian_noise_std: float = 0.05,
        salt_pepper_ratio: float = 0.02,
        blur_sigma_range: Tuple[float, float] = (0.5, 2.0),
    ):
        self.image_size = image_size
        self.p_hflip = p_hflip
        self.p_vflip = p_vflip
        self.p_rotate = p_rotate
        self.p_translate = p_translate
        self.p_zoom = p_zoom
        self.p_brightness = p_brightness
        self.p_contrast = p_contrast
        self.p_gamma = p_gamma
        self.p_gaussian_noise = p_gaussian_noise
        self.p_salt_pepper = p_salt_pepper
        self.p_blur = p_blur
        self.p_sharpen = p_sharpen
        self.p_elastic = p_elastic

        self.brightness_range = brightness_range
        self.contrast_range = contrast_range
        self.gamma_range = gamma_range
        self.rotate_range = rotate_range
        self.translate_range = translate_range
        self.zoom_range = zoom_range
        self.gaussian_noise_std = gaussian_noise_std
        self.salt_pepper_ratio = salt_pepper_ratio
        self.blur_sigma_range = blur_sigma_range

    # -----------------------------------------------------------------------
    # POINT D'ENTRÉE PRINCIPAL
    # -----------------------------------------------------------------------

    def __call__(
        self, x: torch.Tensor, coords: List[Tuple[float, float]]
    ) -> Tuple[torch.Tensor, List[Tuple[float, float]]]:
        """
        Applique l'augmentation à l'image ET met à jour les coordonnées.

        Args:
            x     : Tenseur image (C, H, W) en [0,1]
            coords: Liste de (x_norm, y_norm) en [0,1]

        Returns:
            x_aug   : Image augmentée (C, H, W)
            new_coords: Coordonnées mises à jour
        """
        new_coords = list(coords)  # copie

        # === TRANSFORMS GÉOMÉTRIQUES (modifient les coords) ===
        if random.random() < self.p_hflip:
            x, new_coords = self._hflip(x, new_coords)

        if random.random() < self.p_vflip:
            x, new_coords = self._vflip(x, new_coords)

        if random.random() < self.p_rotate:
            angle = random.uniform(-self.rotate_range, self.rotate_range)
            x, new_coords = self._rotate(x, new_coords, angle)

        if random.random() < self.p_translate:
            tx = random.uniform(-self.translate_range, self.translate_range)
            ty = random.uniform(-self.translate_range, self.translate_range)
            x, new_coords = self._translate(x, new_coords, tx, ty)

        if random.random() < self.p_zoom:
            zoom = random.uniform(*self.zoom_range)
            x, new_coords = self._zoom(x, new_coords, zoom)

        # === TRANSFORMS PHOTOMÉTRIQUES (ne modifient PAS les coords) ===
        if random.random() < self.p_brightness:
            factor = random.uniform(*self.brightness_range)
            x = self._adjust_brightness(x, factor)

        if random.random() < self.p_contrast:
            factor = random.uniform(*self.contrast_range)
            x = self._adjust_contrast(x, factor)

        if random.random() < self.p_gamma:
            gamma = random.uniform(*self.gamma_range)
            x = self._adjust_gamma(x, gamma)

        if random.random() < self.p_blur:
            sigma = random.uniform(*self.blur_sigma_range)
            x = self._gaussian_blur(x, sigma)

        if random.random() < self.p_sharpen:
            x = self._sharpen(x)

        if random.random() < self.p_gaussian_noise:
            x = self._add_gaussian_noise(x)

        if random.random() < self.p_salt_pepper:
            x = self._add_salt_pepper(x)

        # Clamp final
        x = torch.clamp(x, 0.0, 1.0)

        # Filtrer les coords qui seraient sorties de l'image
        new_coords = [
            (cx, cy) for cx, cy in new_coords if 0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0
        ]

        return x, new_coords

    # -----------------------------------------------------------------------
    # TRANSFORMS GÉOMÉTRIQUES
    # -----------------------------------------------------------------------

    def _hflip(
        self, x: torch.Tensor, coords: List[Tuple[float, float]]
    ) -> Tuple[torch.Tensor, List[Tuple[float, float]]]:
        """Flip horizontal : x_new = 1 - x"""
        x = torch.flip(x, dims=[2])
        new_coords = [(1.0 - cx, cy) for cx, cy in coords]
        return x, new_coords

    def _vflip(
        self, x: torch.Tensor, coords: List[Tuple[float, float]]
    ) -> Tuple[torch.Tensor, List[Tuple[float, float]]]:
        """Flip vertical : y_new = 1 - y"""
        x = torch.flip(x, dims=[1])
        new_coords = [(cx, 1.0 - cy) for cx, cy in coords]
        return x, new_coords

    def _rotate(
        self, x: torch.Tensor, coords: List[Tuple[float, float]], angle: float
    ) -> Tuple[torch.Tensor, List[Tuple[float, float]]]:
        """
        Rotation autour du centre de l'image.
        Transformation des coords : rotation 2D autour de (0.5, 0.5)
        """
        # Rotation image via TF (PIL-based, opère sur tenseur C,H,W)
        # Convertir en PIL pour utiliser TF.rotate
        pil_img = TF.to_pil_image(x.cpu())
        pil_img = TF.rotate(pil_img, angle, interpolation=TF.InterpolationMode.BILINEAR)
        x_rot = TF.to_tensor(pil_img).to(x.device)

        # Rotation des coordonnées
        angle_rad = math.radians(-angle)  # sens trigonométrique inverse
        cos_a = math.cos(angle_rad)
        sin_a = math.sin(angle_rad)

        new_coords = []
        for cx, cy in coords:
            # Centrer autour de (0.5, 0.5)
            dx = cx - 0.5
            dy = cy - 0.5
            # Rotation
            nx = cos_a * dx - sin_a * dy + 0.5
            ny = sin_a * dx + cos_a * dy + 0.5
            new_coords.append((nx, ny))

        return x_rot, new_coords

    def _translate(
        self,
        x: torch.Tensor,
        coords: List[Tuple[float, float]],
        tx: float,  # fraction [-1,1]
        ty: float,
    ) -> Tuple[torch.Tensor, List[Tuple[float, float]]]:
        """
        Translation : décale l'image et les coords.
        tx, ty en fraction de la taille image [-translate_range, translate_range]
        """
        H, W = x.shape[1], x.shape[2]
        tx_px = int(tx * W)
        ty_px = int(ty * H)

        # Translation via affine transform
        pil_img = TF.to_pil_image(x.cpu())
        pil_img = TF.affine(
            pil_img,
            angle=0,
            translate=[tx_px, ty_px],
            scale=1.0,
            shear=0,
            interpolation=TF.InterpolationMode.BILINEAR,
        )
        x_trans = TF.to_tensor(pil_img).to(x.device)

        # Translation des coords (même direction)
        new_coords = [(cx + tx, cy + ty) for cx, cy in coords]

        return x_trans, new_coords

    def _zoom(
        self, x: torch.Tensor, coords: List[Tuple[float, float]], zoom_factor: float
    ) -> Tuple[torch.Tensor, List[Tuple[float, float]]]:
        """
        Zoom centré :
        - zoom > 1 → agrandissement (crop central puis resize)
        - zoom < 1 → rétrécissement (padding puis resize)
        """
        C, H, W = x.shape

        if zoom_factor >= 1.0:
            # Crop central de taille (H/zoom, W/zoom) puis resize
            crop_h = int(H / zoom_factor)
            crop_w = int(W / zoom_factor)
            top = (H - crop_h) // 2
            left = (W - crop_w) // 2

            x_cropped = x[:, top : top + crop_h, left : left + crop_w]
            x_zoomed = F.interpolate(
                x_cropped.unsqueeze(0),
                size=(H, W),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)

            # Coords : ramener dans le crop puis normaliser
            new_coords = []
            for cx, cy in coords:
                # Coord en pixels originaux
                px = cx * W
                py = cy * H
                # Coord dans le crop
                nx = (px - left) / crop_w
                ny = (py - top) / crop_h
                new_coords.append((nx, ny))

        else:
            # Rétrécissement : l'image originale occupe zoom_factor de l'espace
            new_h = int(H * zoom_factor)
            new_w = int(W * zoom_factor)
            x_small = F.interpolate(
                x.unsqueeze(0),
                size=(new_h, new_w),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)

            # Padding pour retrouver H x W
            pad_top = (H - new_h) // 2
            pad_left = (W - new_w) // 2
            x_zoomed = torch.zeros_like(x)
            x_zoomed[:, pad_top : pad_top + new_h, pad_left : pad_left + new_w] = (
                x_small
            )

            # Coords : l'image est réduite et centrée
            new_coords = []
            for cx, cy in coords:
                nx = (cx * new_w + pad_left) / W
                ny = (cy * new_h + pad_top) / H
                new_coords.append((nx, ny))

        return x_zoomed, new_coords

    # -----------------------------------------------------------------------
    # TRANSFORMS PHOTOMÉTRIQUES
    # -----------------------------------------------------------------------

    def _adjust_brightness(self, x: torch.Tensor, factor: float) -> torch.Tensor:
        """Luminosité multiplicative."""
        return x * factor

    def _adjust_contrast(self, x: torch.Tensor, factor: float) -> torch.Tensor:
        """
        Contraste centré sur la moyenne de l'image.
        x_new = mean + factor * (x - mean)
        """
        mean = x.mean()
        return mean + factor * (x - mean)

    def _adjust_gamma(self, x: torch.Tensor, gamma: float) -> torch.Tensor:
        """
        Correction gamma : x_new = x^gamma
        gamma < 1 → éclaircit, gamma > 1 → assombrit
        """
        x = torch.clamp(x, 1e-8, 1.0)
        return x**gamma

    def _gaussian_blur(self, x: torch.Tensor, sigma: float) -> torch.Tensor:
        """Flou gaussien avec kernel calculé dynamiquement."""
        kernel_size = int(6 * sigma + 1)
        if kernel_size % 2 == 0:
            kernel_size += 1
        kernel_size = max(3, kernel_size)

        # Créer kernel gaussien 2D
        coords_1d = torch.arange(kernel_size, dtype=torch.float32) - kernel_size // 2
        g = torch.exp(-(coords_1d**2) / (2 * sigma**2))
        g = g / g.sum()
        kernel_2d = g.outer(g)  # (k, k)

        C = x.shape[0]
        kernel = kernel_2d.unsqueeze(0).unsqueeze(0).expand(C, 1, -1, -1).to(x.device)

        padding = kernel_size // 2
        x_blur = F.conv2d(x.unsqueeze(0), kernel, padding=padding, groups=C).squeeze(0)

        return x_blur

    def _sharpen(self, x: torch.Tensor, strength: float = None) -> torch.Tensor:
        """
        Sharpen via unsharp masking : x + strength * (x - blur(x))
        """
        if strength is None:
            strength = random.uniform(0.5, 2.0)

        x_blur = self._gaussian_blur(x, sigma=1.0)
        x_sharp = x + strength * (x - x_blur)
        return x_sharp

    def _add_gaussian_noise(self, x: torch.Tensor) -> torch.Tensor:
        """Bruit gaussien additif avec std variable."""
        std = random.uniform(0.01, self.gaussian_noise_std)
        noise = torch.randn_like(x) * std
        return x + noise

    def _add_salt_pepper(self, x: torch.Tensor) -> torch.Tensor:
        """Bruit poivre-sel."""
        mask = torch.rand_like(x)
        x = x.clone()
        # Sel (blanc)
        x[mask < self.salt_pepper_ratio / 2] = 1.0
        # Poivre (noir)
        x[mask > 1.0 - self.salt_pepper_ratio / 2] = 0.0
        return x


# ============================================================================
# DATASET UNIFIÉ LIDC + NIH
# ============================================================================


class LungMultiSourceDataset(Dataset):
    def __init__(
        self,
        lidc_dir: str = LIDC_DIR,
        nih_dir: str = NIH_DIR,
        localization_csv: str = LOCALIZATION_CSV,
        classification_csv: str = CLASSIFICATION_CSV,
        image_size: int = 224,
        augment: bool = False,
        augment_lidc_only: bool = True,
        lidc_repeat_factor: int = 10,
    ):
        super().__init__()
        self.lidc_dir = lidc_dir
        self.nih_dir = nih_dir
        self.image_size = image_size
        self.augment = augment
        self.augment_lidc_only = augment_lidc_only

        # Augmenteur agressif pour LIDC
        self.lidc_augmentor = Augmentor(
            image_size=image_size,
            p_hflip=0.5,
            p_vflip=0.3,
            p_rotate=0.6,
            p_translate=0.4,
            p_zoom=0.4,
            p_brightness=0.9,
            p_contrast=0.9,
            p_gamma=0.7,
            p_gaussian_noise=0.5,
            p_salt_pepper=0.3,
            p_blur=0.4,
            p_sharpen=0.3,
            brightness_range=(0.4, 2.0),
            contrast_range=(0.3, 3.0),
            gamma_range=(0.3, 3.0),
            rotate_range=30.0,
        )

        # Augmenteur léger pour NIH
        self.nih_augmentor = Augmentor(
            image_size=image_size,
            p_hflip=0.5,
            p_vflip=0.0,
            p_rotate=0.0,
            p_translate=0.0,
            p_zoom=0.0,
            p_brightness=0.6,
            p_contrast=0.6,
            p_gamma=0.4,
            p_gaussian_noise=0.3,
            p_salt_pepper=0.0,
            p_blur=0.2,
            p_sharpen=0.0,
        )

        # ... (reste du __init__ identique) ...

        # Répétition des samples LIDC pour équilibrer
        lidc_samples = [s for s in self.samples if s["dataset"] == "lidc"]
        nih_samples = [s for s in self.samples if s["dataset"] == "nih"]

        # On répète les LIDC
        self.samples = lidc_samples * lidc_repeat_factor + nih_samples

        print(f"Dataset après répétition LIDC x{lidc_repeat_factor}:")
        print(
            f"  LIDC: {len(lidc_samples) * lidc_repeat_factor} ({len(lidc_samples)} uniques x{lidc_repeat_factor})"
        )
        print(f"  NIH : {len(nih_samples)}")
        print(f"  Total: {len(self.samples)}")

    def __getitem__(self, idx: int) -> Dict:
        sample = self.samples[idx]
        path = sample["path"]
        filename = sample["filename"]
        dataset = sample["dataset"]
        row = sample["row"]

        x = _load_png(path)
        h0, w0 = x.shape[1], x.shape[2]
        x = _resize_tensor_image(x, self.image_size)

        # Labels et coords
        if dataset == "nih":
            label_col = sample["label_col"]
            y_raw = row[label_col]
            if isinstance(y_raw, str):
                y_str = y_raw.strip().lower()
                y = (
                    0.0
                    if y_str in {"0", "false", "no", "no finding", "nofinding"}
                    else 1.0
                )
            else:
                y = float(y_raw)
                y = 1.0 if y >= 0.5 else 0.0
            coords = []

            # Augmentation légère NIH
            if self.augment:
                x, coords = self.nih_augmentor(x, coords)

        else:
            # LIDC
            coords = _extract_coords_from_row(row, img_w=w0, img_h=h0)
            y = 1.0 if len(coords) > 0 else 0.0

            # Augmentation VIOLENTE LIDC
            if self.augment:
                x, coords = self.lidc_augmentor(x, coords)
                # Recalculer le label si toutes les coords sont sorties
                y = 1.0 if len(coords) > 0 else 0.0

        x = torch.clamp(x, 0.0, 1.0)

        return {
            "image": x,
            "label": torch.tensor([y], dtype=torch.float32),
            "coords": coords,
            "dataset": dataset,
            "filename": filename,
            "path": path,
        }


def multitask_collate_fn(batch: List[Dict]):
    images = torch.stack([b["image"] for b in batch])
    labels = torch.stack([b["label"] for b in batch])
    coords_batch = [b["coords"] for b in batch]
    meta = {
        "dataset": [b["dataset"] for b in batch],
        "filename": [b["filename"] for b in batch],
        "path": [b["path"] for b in batch],
    }
    return images, labels, coords_batch, meta


def create_optimized_dataloaders(
    batch_size=64,
    num_workers=8,
    image_size=224,
    val_split=0.15,
    test_split=0.15,
    augment_train=True,
    data_fraction=0.2,
):
    full_ds = LungMultiSourceDataset(image_size=image_size, augment=False)

    # Sous-échantillonnage si data_fraction < 1.0
    n_total = len(full_ds)
    if data_fraction < 1.0:
        n_keep = max(10, int(n_total * data_fraction))
        g_sub = torch.Generator().manual_seed(42)
        indices = torch.randperm(n_total, generator=g_sub)[:n_keep].tolist()
        full_ds = torch.utils.data.Subset(full_ds, indices)
        n_total = n_keep
        print(
            f"⚡ Sous-échantillonnage: {n_keep}/{len(full_ds.dataset)} images ({data_fraction * 100:.0f}%)"
        )

    n_test = max(1, int(n_total * test_split))
    n_val = max(1, int(n_total * val_split))
    n_train = n_total - n_val - n_test

    print(f"Split: train={n_train} | val={n_val} | test={n_test}")
    g = torch.Generator().manual_seed(42)
    train_ds, val_ds, test_ds = random_split(
        full_ds, [n_train, n_val, n_test], generator=g
    )

    if augment_train:
        # Gérer le cas Subset (data_fraction < 1.0)
        base_ds = (
            full_ds.dataset if isinstance(full_ds, torch.utils.data.Subset) else full_ds
        )
        base_ds.augment = True

    kw = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=multitask_collate_fn,
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
    )
    train_loader = DataLoader(train_ds, shuffle=True, **kw)
    val_loader = DataLoader(val_ds, shuffle=False, **kw)
    test_loader = DataLoader(test_ds, shuffle=False, **kw)
    return train_loader, val_loader, test_loader


# ============================================================================
# HEATMAP VECTORISÉE SUR GPU (remplace la boucle Python)
# ============================================================================


class GaussianHeatmapGenerator:
    """Génère des heatmaps gaussiennes — version vectorisée."""

    def __init__(self, image_size: int = 224, sigma: float = 10.0):
        self.image_size = image_size
        self.sigma = sigma
        self._grid_cache: Dict[torch.device, Tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_grid(self, device: torch.device):
        if device not in self._grid_cache:
            H = W = self.image_size
            y = torch.arange(H, device=device, dtype=torch.float32).view(-1, 1)
            x = torch.arange(W, device=device, dtype=torch.float32).view(1, -1)
            self._grid_cache[device] = (y, x)
        return self._grid_cache[device]

    def generate(self, nodule_coords, device):
        H = W = self.image_size
        if len(nodule_coords) == 0:
            return torch.zeros((1, H, W), device=device)
        y_grid, x_grid = self._get_grid(device)
        heatmap = torch.zeros((H, W), device=device)
        for x_n, y_n in nodule_coords:
            g = torch.exp(
                -((x_grid - x_n * W) ** 2 + (y_grid - y_n * H) ** 2)
                / (2 * self.sigma**2)
            )
            heatmap = torch.maximum(heatmap, g)
        return heatmap.unsqueeze(0)

    def batch_generate(self, batch_coords, device):
        return torch.stack([self.generate(c, device) for c in batch_coords])


# ============================================================================
# ARCHITECTURE DU MODÈLE (identique)
# ============================================================================


class SharedProjector(nn.Module):
    def __init__(self, input_dim, output_dim, dropout=0.3):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.proj = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.BatchNorm1d(output_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(output_dim, output_dim),
            nn.BatchNorm1d(output_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        if x.dim() == 3:
            B, N, C = x.shape
            return self.proj(x.reshape(B * N, C)).reshape(B, N, self.output_dim)
        return self.proj(x)


class ClassificationHead(nn.Module):
    def __init__(self, input_dim, hidden_dims=[256, 128], dropout=0.3):
        super().__init__()
        layers = []
        dims = [input_dim] + hidden_dims
        for i in range(len(dims) - 1):
            layers.extend(
                [
                    nn.Linear(dims[i], dims[i + 1]),
                    nn.BatchNorm1d(dims[i + 1]),
                    nn.ReLU(inplace=True),
                    nn.Dropout(dropout),
                ]
            )
        layers.append(nn.Linear(dims[-1], 1))
        self.classifier = nn.Sequential(*layers)

    def forward(self, x):
        return self.classifier(x)


class LocalizationHead(nn.Module):
    def __init__(
        self,
        input_channels=512,
        input_spatial_size=37,
        decoder_channels=[512, 256, 128, 64],
        output_size=224,
        dropout=0.3,
    ):
        super().__init__()
        self.input_channels = input_channels
        self.input_spatial_size = input_spatial_size
        self.output_size = output_size

        decoder_layers = []
        prev_ch = input_channels
        for i, out_ch in enumerate(decoder_channels):
            decoder_layers.extend(
                [
                    nn.Conv2d(prev_ch, out_ch, 3, padding=1),
                    nn.BatchNorm2d(out_ch),
                    nn.GELU(),
                    nn.Dropout2d(dropout),
                ]
            )
            if i < len(decoder_channels) - 1:
                decoder_layers.append(
                    nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
                )
            prev_ch = out_ch
        self.decoder = nn.Sequential(*decoder_layers)
        self.final_conv = nn.Sequential(
            nn.Conv2d(decoder_channels[-1], 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 1, 1),
        )
        self.final_upsample = nn.Upsample(
            size=(output_size, output_size), mode="bilinear", align_corners=False
        )

    def forward(self, x):
        if (
            x.shape[2] != self.input_spatial_size
            or x.shape[3] != self.input_spatial_size
        ):
            x = F.interpolate(
                x,
                size=(self.input_spatial_size, self.input_spatial_size),
                mode="bilinear",
                align_corners=False,
            )
        x = self.decoder(x)
        return self.final_upsample(self.final_conv(x))


class ChestXRayMultiTask(nn.Module):
    """Architecture multi-task complète (identique à l'original)."""

    def __init__(
        self,
        encoder,
        embed_dim=768,
        num_patches=1369,
        output_size=224,
        shared_hidden=512,
        classification_hidden=[256, 128],
        localization_channels=[512, 256, 128, 64],
        dropout=0.3,
    ):
        super().__init__()
        self.encoder = encoder
        self.encoder_frozen = True
        self.embed_dim = embed_dim
        self.num_patches = num_patches
        self.patch_grid_size = int(math.sqrt(num_patches))
        self.output_size = output_size

        self.shared_cls_proj = SharedProjector(embed_dim, shared_hidden, dropout)
        self.shared_patch_proj = SharedProjector(embed_dim, shared_hidden, dropout)
        self.classification_head = ClassificationHead(
            shared_hidden, classification_hidden, dropout
        )
        self.localization_head = LocalizationHead(
            shared_hidden,
            self.patch_grid_size,
            localization_channels,
            output_size,
            dropout,
        )

    def forward(self, x):
        if self.encoder_frozen:
            with torch.no_grad():
                cls_emb, spatial = self.encoder(x)
            cls_emb = cls_emb.clone().detach().requires_grad_(True)
            spatial = spatial.clone().detach().requires_grad_(True)
        else:
            cls_emb, spatial = self.encoder(x)

        if spatial.dim() == 4:
            B, C, H, W = spatial.shape
            patch_emb = spatial.flatten(2).transpose(1, 2)  # (B, N, D)
        else:
            patch_emb = spatial  # (B, N, D)
            N = spatial.shape[1]
            H = W = int(round(N**0.5))

        cls_shared = self.shared_cls_proj(cls_emb)
        patch_shared = self.shared_patch_proj(patch_emb)
        cls_logits = self.classification_head(cls_shared)
        patch_2d = patch_shared.transpose(1, 2).reshape(patch_shared.size(0), -1, H, W)
        heatmap = self.localization_head(patch_2d)
        return cls_logits, heatmap, cls_emb

    def forward_from_features(self, cls_emb, patch_emb):
        """Forward SANS encoder — utilise les features pré-cachées."""
        cls_shared = self.shared_cls_proj(cls_emb)
        patch_shared = self.shared_patch_proj(patch_emb)
        cls_logits = self.classification_head(cls_shared)
        patch_2d = patch_shared.transpose(1, 2).reshape(
            patch_shared.size(0), -1, self.patch_grid_size, self.patch_grid_size
        )
        heatmap = self.localization_head(patch_2d)
        return cls_logits, heatmap

    def freeze_encoder(self):
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.encoder_frozen = True

    def unfreeze_encoder(self, layers_to_unfreeze=None):
        if layers_to_unfreeze is None:
            for p in self.encoder.parameters():
                p.requires_grad = True
        else:
            for name, p in self.encoder.named_parameters():
                if any(layer in name for layer in layers_to_unfreeze):
                    p.requires_grad = True
        self.encoder_frozen = False


# ============================================================================
# LOSS (identique)
# ============================================================================


class MultiTaskLoss(nn.Module):
    def __init__(
        self,
        lambda_cls=1.0,
        lambda_loc=2.0,
        lambda_smooth=0.1,
        use_focal_loss=True,
        focal_alpha=0.9,
        focal_gamma=2.0,
    ):
        super().__init__()
        self.lambda_cls = lambda_cls
        self.lambda_loc = lambda_loc
        self.lambda_smooth = lambda_smooth
        self.use_focal_loss = use_focal_loss
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma

    def forward(self, cls_logits, pred_heatmaps, cls_targets, target_heatmaps):
        # Classification
        if self.use_focal_loss:
            bce = F.binary_cross_entropy_with_logits(
                cls_logits, cls_targets, reduction="none"
            )
            pt = torch.where(
                cls_targets == 1,
                torch.sigmoid(cls_logits),
                1 - torch.sigmoid(cls_logits),
            )
            alpha = torch.where(
                cls_targets == 1, self.focal_alpha, 1 - self.focal_alpha
            )
            cls_loss = (alpha * (1 - pt) ** self.focal_gamma * bce).mean()
        else:
            cls_loss = F.binary_cross_entropy_with_logits(cls_logits, cls_targets)

        # Localisation (positifs seulement)
        pos_mask = (cls_targets > 0.5).squeeze(1)
        if pos_mask.sum() > 0:
            pred_pos, tgt_pos = pred_heatmaps[pos_mask], target_heatmaps[pos_mask]
            loc_loss = F.binary_cross_entropy_with_logits(
                pred_pos, tgt_pos, reduction="mean"
            )
            smooth_loss = (
                torch.abs(pred_pos[:, :, 1:, :] - pred_pos[:, :, :-1, :]).mean()
                + torch.abs(pred_pos[:, :, :, 1:] - pred_pos[:, :, :, :-1]).mean()
            )
        else:
            loc_loss = torch.tensor(0.0, device=cls_logits.device)
            smooth_loss = torch.tensor(0.0, device=cls_logits.device)

        total = (
            self.lambda_cls * cls_loss
            + self.lambda_loc * loc_loss
            + self.lambda_smooth * smooth_loss
        )
        return total, {
            "total": total.item(),
            "classification": cls_loss.item(),
            "localization": loc_loss.item(),
            "smoothness": smooth_loss.item(),
        }


# ============================================================================
# EXTRACTION ET CACHE DES FEATURES — MEMORY-MAPPED SUR DISQUE (float16)
# ============================================================================
#
# Problème : 22K images × 1369 patches × 768 dims × 4 bytes = ~90 GB RAM → OOM
# Solution : écrire directement sur disque en float16 via numpy memmap
#            → ~45 GB sur disque, ~0 GB en RAM (lecture à la demande)
#

#


def extract_and_cache_features(
    encoder: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    cache_dir: str,
    split_name: str = "train",
    embed_dim: int = 768,
    num_patches: int = 1369,
):
    """
    Extrait les features et les écrit directement sur disque en float16 (numpy memmap).
    Ne garde RIEN en RAM.

    Retourne le chemin du cache_dir pour construire le CachedFeatureDataset.
    """
    cls_path = os.path.join(cache_dir, f"{split_name}_cls.npy")
    patch_path = os.path.join(cache_dir, f"{split_name}_patches.npy")
    labels_path = os.path.join(cache_dir, f"{split_name}_labels.npy")
    coords_path = os.path.join(cache_dir, f"{split_name}_coords.pkl")
    meta_path = os.path.join(cache_dir, f"{split_name}_meta.json")

    # Vérifier si cache existe déjà
    if all(
        os.path.exists(p)
        for p in [cls_path, patch_path, labels_path, coords_path, meta_path]
    ):
        with open(meta_path, "r") as f:
            meta = json.load(f)
        n = meta["num_samples"]
        size_gb = (os.path.getsize(cls_path) + os.path.getsize(patch_path)) / 1e9
        print(f"  ⚡ Cache trouvé: {n} samples, {size_gb:.1f} GB sur disque")
        return cache_dir, split_name, n

    # Compter le nombre total d'échantillons
    n_total = 0
    for images, labels, coords_batch, meta in dataloader:
        n_total += images.size(0)
    print(f"    {n_total} échantillons à extraire")

    # Pré-allouer les fichiers memmap
    cls_mmap = np.memmap(
        cls_path, dtype=np.float16, mode="w+", shape=(n_total, embed_dim)
    )
    patch_mmap = np.memmap(
        patch_path, dtype=np.float16, mode="w+", shape=(n_total, num_patches, embed_dim)
    )
    labels_mmap = np.memmap(
        labels_path, dtype=np.float32, mode="w+", shape=(n_total, 1)
    )
    all_coords = []

    encoder.eval()
    offset = 0
    start = time.time()
    total_batches = len(dataloader)

    with torch.no_grad():
        for i, (images, labels, coords_batch, _meta) in enumerate(dataloader):
            B = images.size(0)
            images = images.to(device)

            with torch.amp.autocast("cuda"):
                cls_emb, spatial = encoder(images)

            if spatial.dim() == 4:
                patch_emb = spatial.flatten(2).transpose(1, 2)
            else:
                patch_emb = spatial

            # Écrire directement sur disque en float16
            cls_mmap[offset : offset + B] = cls_emb.cpu().half().numpy()
            patch_mmap[offset : offset + B] = patch_emb.cpu().half().numpy()
            labels_mmap[offset : offset + B] = labels.numpy()
            all_coords.extend(coords_batch)

            offset += B

            if (i + 1) % 50 == 0 or (i + 1) == total_batches:
                elapsed = time.time() - start
                speed = offset / elapsed
                print(
                    f"    [{i + 1}/{total_batches}] {speed:.0f} img/s | {offset}/{n_total}"
                )

    # Flush
    cls_mmap.flush()
    patch_mmap.flush()
    labels_mmap.flush()
    del cls_mmap, patch_mmap, labels_mmap

    # Sauvegarder coords (petit) et metadata
    with open(coords_path, "wb") as f:
        pickle.dump(all_coords, f)
    with open(meta_path, "w") as f:
        json.dump(
            {
                "num_samples": n_total,
                "embed_dim": embed_dim,
                "num_patches": num_patches,
            },
            f,
        )

    elapsed = time.time() - start
    size_gb = (os.path.getsize(cls_path) + os.path.getsize(patch_path)) / 1e9
    print(
        f"  ✓ Features extraites: {n_total} images en {elapsed:.1f}s ({size_gb:.1f} GB sur disque)"
    )

    return cache_dir, split_name, n_total


class CachedFeatureDataset(Dataset):
    """
    Charge les features depuis les fichiers memmap .bin produits
    par feature_extraction.py.

    NIH  : cls_token + label (pas de spatial ni heatmap)
    LIDC : cls_token + spatial + heatmap + label + coords
    """

    def __init__(self, cache_dir: str, split: str):
        self.cache_dir = cache_dir
        self.split = split

        meta_path = os.path.join(cache_dir, f"{split}_meta.json")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(
                f"Meta introuvable : {meta_path}\nLance feature_extraction.py d'abord."
            )

        with open(meta_path) as f:
            self.meta = json.load(f)

        N = self.meta["N"]
        D_cls = self.meta["D_cls"]

        # ── cls_token (commun NIH + LIDC) ────────────────────────────
        self.cls_data = np.memmap(
            os.path.join(cache_dir, f"{split}_cls.bin"),
            dtype="float16",
            mode="r",
            shape=(N, D_cls),
        )
        self.labels = np.memmap(
            os.path.join(cache_dir, f"{split}_labels.bin"),
            dtype="float32",
            mode="r",
            shape=(N,),
        )

        # ── spatial + heatmap (LIDC seulement) ───────────────────────
        self.has_spatial = self.meta.get("has_spatial", False)
        self.has_heatmap = self.meta.get("has_heatmap", False)

        if self.has_spatial:
            N_patch = self.meta["N_patches"]
            D_patch = self.meta["D_patch"]
            self.spatial_data = np.memmap(
                os.path.join(cache_dir, f"{split}_spatial.bin"),
                dtype="float16",
                mode="r",
                shape=(N, N_patch, D_patch),
            )

        if self.has_heatmap:
            H = self.meta["H_heatmap"]
            W = self.meta["W_heatmap"]
            self.heatmap_data = np.memmap(
                os.path.join(cache_dir, f"{split}_heatmaps.bin"),
                dtype="float16",
                mode="r",
                shape=(N, H, W),
            )
            coords_path = os.path.join(cache_dir, f"{split}_coords.json")
            with open(coords_path) as f:
                self.coords_list = json.load(f)
        else:
            self.coords_list = None

        print(
            f"CachedFeatureDataset [{split}] : {N} samples "
            f"| spatial={'✓' if self.has_spatial else '✗'} "
            f"| heatmap={'✓' if self.has_heatmap else '✗'}"
        )

    def __len__(self) -> int:
        return self.meta["N"]

    def __getitem__(self, idx: int) -> dict:
        item = {
            "cls_token": torch.from_numpy(self.cls_data[idx].astype("float32")),
            "label": torch.tensor(float(self.labels[idx]), dtype=torch.float32),
            "has_spatial": self.has_spatial,
        }

        if self.has_spatial:
            item["spatial"] = torch.from_numpy(self.spatial_data[idx].astype("float32"))

        if self.has_heatmap:
            item["heatmap"] = torch.from_numpy(self.heatmap_data[idx].astype("float32"))
            item["coords"] = self.coords_list[idx]
        else:
            item["heatmap"] = torch.zeros(1)  # placeholder
            item["coords"] = []

        return item


def cached_collate_fn(batch: list) -> dict:
    """
    Collate pour CachedFeatureDataset.
    Gère les batches mixtes NIH (sans spatial) et LIDC (avec spatial).
    En pratique les deux sources sont dans des DataLoaders séparés,
    donc tous les items d'un batch ont le même has_spatial.
    """
    cls_tokens = torch.stack([b["cls_token"] for b in batch])
    labels = torch.stack([b["label"] for b in batch])
    has_spatial = batch[0]["has_spatial"]

    out = {
        "cls_token": cls_tokens,
        "label": labels,
        "has_spatial": has_spatial,
    }

    if has_spatial:
        out["spatial"] = torch.stack([b["spatial"] for b in batch])
        out["heatmap"] = torch.stack([b["heatmap"] for b in batch])
        out["coords"] = [b["coords"] for b in batch]
    else:
        out["spatial"] = None
        out["heatmap"] = None
        out["coords"] = [[] for _ in batch]

    return out


# ============================================================================
# TRAINER RAPIDE
# ============================================================================


class FastTrainer:
    """Trainer optimisé : Phase 1 sur features cachées, Phase 2 end-to-end."""

    def __init__(
        self,
        model,
        criterion,
        heatmap_generator,
        device,
        output_dir="checkpoints_multitask_fast",
        grad_clip_norm=1.0,
    ):
        self.model = model
        self.criterion = criterion
        self.heatmap_gen = heatmap_generator
        self.device = device
        self.output_dir = output_dir
        self.grad_clip_norm = grad_clip_norm
        os.makedirs(output_dir, exist_ok=True)

        self.history = defaultdict(list)
        self.best_val_loss = float("inf")
        self.best_epoch = 0

    # ------ PHASE 1 : Entraînement sur features cachées ------

    def train_phase1(
        self,
        train_loader: DataLoader,  # CachedFeatureDataset loader
        val_loader: DataLoader,
        optimizer,
        scheduler=None,
        num_epochs: int = 10,
        early_stopping_patience: int = 7,
    ):
        """Phase 1 : heads seulement, pas d'encoder dans la boucle."""
        print(f"\n{'=' * 70}")
        print(f"PHASE 1 — ENTRAÎNEMENT SUR FEATURES CACHÉES ({num_epochs} epochs)")
        print(f"{'=' * 70}\n")

        scaler = GradScaler()
        patience_ctr = 0

        for epoch in range(1, num_epochs + 1):
            t0 = time.time()

            # Train
            self.model.train()
            # Garder encoder en eval (pas utilisé mais au cas où)
            self.model.encoder.eval()

            train_loss, train_cls, train_loc, n_batches = 0, 0, 0, 0

            for cls_emb, patch_emb, labels, coords in train_loader:
                cls_emb = cls_emb.to(self.device)
                patch_emb = patch_emb.to(self.device)
                labels = labels.to(self.device)

                with torch.amp.autocast("cuda"):
                    cls_logits, heatmap = self.model.forward_from_features(
                        cls_emb, patch_emb
                    )
                    target_hm = self.heatmap_gen.batch_generate(coords, self.device)
                    loss, ld = self.criterion(cls_logits, heatmap, labels, target_hm)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.grad_clip_norm
                )
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

                train_loss += ld["total"]
                train_cls += ld["classification"]
                train_loc += ld["localization"]
                n_batches += 1

            # Validation
            val_metrics = self._validate_cached(val_loader)

            avg_tl = train_loss / n_batches
            elapsed = time.time() - t0

            # Historique
            self.history["train_loss"].append(avg_tl)
            self.history["val_loss"].append(val_metrics["val_loss"])
            self.history["train_cls"].append(train_cls / n_batches)
            self.history["val_cls"].append(val_metrics["val_cls_loss"])
            self.history["train_loc"].append(train_loc / n_batches)
            self.history["val_loc"].append(val_metrics["val_loc_loss"])

            if scheduler:
                if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    scheduler.step(val_metrics["val_loss"])
                else:
                    scheduler.step()

            # Best model
            improved = val_metrics["val_loss"] < self.best_val_loss
            if improved:
                self.best_val_loss = val_metrics["val_loss"]
                self.best_epoch = epoch
                patience_ctr = 0
                self._save("best_model.pt", epoch)
            else:
                patience_ctr += 1

            marker = " ★" if improved else ""
            print(
                f"  Epoch {epoch:2d}/{num_epochs} | "
                f"Train {avg_tl:.4f} | Val {val_metrics['val_loss']:.4f} | "
                f"{elapsed:.0f}s{marker}"
            )

            if patience_ctr >= early_stopping_patience:
                print(f"  ⚠ Early stopping (patience={early_stopping_patience})")
                break

        print(f"\n  Best: epoch {self.best_epoch}, val_loss={self.best_val_loss:.4f}")

    @torch.no_grad()
    def _validate_cached(self, val_loader):
        self.model.eval()
        total, cls_l, loc_l, n = 0, 0, 0, 0
        for cls_emb, patch_emb, labels, coords in val_loader:
            cls_emb = cls_emb.to(self.device)
            patch_emb = patch_emb.to(self.device)
            labels = labels.to(self.device)
            cls_logits, heatmap = self.model.forward_from_features(cls_emb, patch_emb)
            target_hm = self.heatmap_gen.batch_generate(coords, self.device)
            _, ld = self.criterion(cls_logits, heatmap, labels, target_hm)
            total += ld["total"]
            cls_l += ld["classification"]
            loc_l += ld["localization"]
            n += 1
        return {
            "val_loss": total / n,
            "val_cls_loss": cls_l / n,
            "val_loc_loss": loc_l / n,
        }

    # ------ PHASE 2 : Fine-tuning end-to-end ------

    def train_phase2(
        self,
        train_loader: DataLoader,  # DataLoader original (images)
        val_loader: DataLoader,
        optimizer,
        scheduler=None,
        num_epochs: int = 3,
        early_stopping_patience: int = 5,
        log_interval: int = 50,
    ):
        """Phase 2 : dégel partiel encoder, entraînement end-to-end."""
        print(f"\n{'=' * 70}")
        print(f"PHASE 2 — FINE-TUNING END-TO-END ({num_epochs} epochs)")
        print(f"{'=' * 70}\n")

        scaler = GradScaler()
        patience_ctr = 0
        phase2_best = self.best_val_loss

        for epoch in range(1, num_epochs + 1):
            t0 = time.time()
            self.model.train()

            train_loss, n_batches = 0, 0

            for i, (images, labels, coords, meta) in enumerate(train_loader, 1):
                images = images.to(self.device)
                labels = labels.to(self.device)

                with torch.amp.autocast("cuda"):
                    cls_logits, heatmap, _ = self.model(images)
                    target_hm = self.heatmap_gen.batch_generate(coords, self.device)
                    loss, ld = self.criterion(cls_logits, heatmap, labels, target_hm)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.grad_clip_norm
                )
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

                train_loss += ld["total"]
                n_batches += 1

                if i % log_interval == 0:
                    elapsed = time.time() - t0
                    print(
                        f"    [{i}/{len(train_loader)}] loss={ld['total']:.4f} "
                        f"({i * images.size(0) / elapsed:.0f} img/s)"
                    )

            # Validation (end-to-end)
            val_m = self._validate_e2e(val_loader)
            avg_tl = train_loss / n_batches
            elapsed = time.time() - t0

            self.history["train_loss"].append(avg_tl)
            self.history["val_loss"].append(val_m["val_loss"])

            if scheduler:
                scheduler.step()

            improved = val_m["val_loss"] < phase2_best
            if improved:
                phase2_best = val_m["val_loss"]
                self.best_val_loss = phase2_best
                self.best_epoch = epoch + 100  # distinguer Phase 2
                patience_ctr = 0
                self._save("best_model.pt", epoch)
            else:
                patience_ctr += 1

            marker = " ★" if improved else ""
            print(
                f"  Epoch {epoch}/{num_epochs} | "
                f"Train {avg_tl:.4f} | Val {val_m['val_loss']:.4f} | "
                f"{elapsed:.0f}s{marker}"
            )

            if patience_ctr >= early_stopping_patience:
                print("  ⚠ Early stopping")
                break

    @torch.no_grad()
    def _validate_e2e(self, val_loader):
        self.model.eval()
        total, cls_l, loc_l, n = 0, 0, 0, 0
        for images, labels, coords, meta in val_loader:
            images = images.to(self.device)
            labels = labels.to(self.device)
            cls_logits, heatmap, _ = self.model(images)
            target_hm = self.heatmap_gen.batch_generate(coords, self.device)
            _, ld = self.criterion(cls_logits, heatmap, labels, target_hm)
            total += ld["total"]
            cls_l += ld["classification"]
            loc_l += ld["localization"]
            n += 1
        return {
            "val_loss": total / n,
            "val_cls_loss": cls_l / n,
            "val_loc_loss": loc_l / n,
        }

    def _save(self, filename, epoch):
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "best_val_loss": self.best_val_loss,
            },
            os.path.join(self.output_dir, filename),
        )

    def save_history(self):
        path = os.path.join(self.output_dir, "training_history.json")
        with open(path, "w") as f:
            json.dump(dict(self.history), f, indent=2)
        print(f"✓ Historique: {path}")


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("CHEST X-RAY MULTI-TASK — VERSION RAPIDE (< 1h)")
    print("=" * 70 + "\n")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(
            f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB\n"
        )

    # ---- Configuration ----
    # Profil rapide : ce script garde ses quatre valeurs d'origine,
    # différentes de celles de config.py.
    config = {
        **base_config,
        "phase1_epochs": 10,  # Suffisant pour converger sur features
        "phase2_epochs": 3,  # Court fine-tuning
        "output_dir": "checkpoints_multitask_fast",
        "data_fraction": 0.1,  # ← 0.5 = 33K images, 0.25 = 16K, etc.
    }
    set_seed(config["seed"])

    print("Config:")
    for k, v in config.items():
        print(f"  {k}: {v}")
    print()

    # ---- Dataloaders (images) ----
    print("Création des dataloaders...")
    train_loader, val_loader, test_loader = create_optimized_dataloaders(
        batch_size=config["batch_size"],
        num_workers=config["num_workers"],
        image_size=config["image_size"],
        data_fraction=config["data_fraction"],
    )
    print()

    # ---- Modèle ----
    print("Création du modèle...")
    try:
        encoder = RadDino()
        embed_dim = 768
        num_patches = 37 * 37
        print("✓ RadDino chargé")
    except Exception as e:
        print(f"⚠ RadDino error: {e}, utilisation mock")

        class MockRadDino(nn.Module):
            def forward(self, x):
                B = x.size(0)
                return torch.randn(B, 768, device=x.device), torch.randn(
                    B, 768, 37, 37, device=x.device
                )

        encoder = MockRadDino()
        embed_dim, num_patches = 768, 37 * 37

    model = ChestXRayMultiTask(
        encoder=encoder,
        embed_dim=embed_dim,
        num_patches=num_patches,
        output_size=config["image_size"],
        shared_hidden=512,
        classification_hidden=[256, 128],
        localization_channels=[512, 256, 128, 64],
        dropout=0.3,
    ).to(device)
    model.freeze_encoder()

    n_total = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Params: {n_total:,} total, {n_train:,} entraînables\n")

    # ---- Loss & Heatmap ----
    criterion = MultiTaskLoss(
        lambda_cls=config["lambda_cls"],
        lambda_loc=config["lambda_loc"],
        lambda_smooth=config["lambda_smooth"],
    )
    heatmap_gen = GaussianHeatmapGenerator(image_size=config["image_size"], sigma=10.0)

    # ================================================================
    # PHASE 1 : Extraction features + entraînement heads
    # ================================================================
    print("=" * 70)
    print("EXTRACTION DES FEATURES (une seule fois)")
    print("=" * 70 + "\n")

    os.makedirs(config["cache_dir"], exist_ok=True)
    frac_tag = (
        f"_frac{config['data_fraction']:.2f}" if config["data_fraction"] < 1.0 else ""
    )
    cache_subdir = os.path.join(config["cache_dir"], f"features{frac_tag}")
    os.makedirs(cache_subdir, exist_ok=True)

    print("  Train set:")
    extract_and_cache_features(
        encoder=model.encoder,
        dataloader=train_loader,
        device=device,
        cache_dir=cache_subdir,
        split_name="train",
    )
    print("  Val set:")
    extract_and_cache_features(
        encoder=model.encoder,
        dataloader=val_loader,
        device=device,
        cache_dir=cache_subdir,
        split_name="val",
    )

    # Libérer VRAM de l'extraction
    torch.cuda.empty_cache()
    gc.collect()

    # Dataloaders sur features (memmap = quasi-zéro RAM)
    train_feat_ds = CachedFeatureDataset(cache_subdir, "train")
    val_feat_ds = CachedFeatureDataset(cache_subdir, "val")

    feat_batch_size = config["batch_size"] * 4  # 384
    train_feat_loader = DataLoader(
        train_feat_ds,
        batch_size=feat_batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        collate_fn=cached_collate_fn,
    )
    val_feat_loader = DataLoader(
        val_feat_ds,
        batch_size=feat_batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        collate_fn=cached_collate_fn,
    )

    # Optimizer Phase 1
    optimizer_p1 = torch.optim.AdamW(
        [
            {"params": model.shared_cls_proj.parameters(), "lr": config["lr_head"]},
            {"params": model.shared_patch_proj.parameters(), "lr": config["lr_head"]},
            {"params": model.classification_head.parameters(), "lr": config["lr_head"]},
            {"params": model.localization_head.parameters(), "lr": config["lr_head"]},
        ],
        weight_decay=0.01,
    )

    scheduler_p1 = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer_p1, T_max=config["phase1_epochs"], eta_min=1e-6
    )

    trainer = FastTrainer(model, criterion, heatmap_gen, device, config["output_dir"])

    trainer.train_phase1(
        train_loader=train_feat_loader,
        val_loader=val_feat_loader,
        optimizer=optimizer_p1,
        scheduler=scheduler_p1,
        num_epochs=config["phase1_epochs"],
        early_stopping_patience=config["early_stopping"],
    )

    # Libérer les dataloaders features
    del train_feat_ds, val_feat_ds, train_feat_loader, val_feat_loader
    torch.cuda.empty_cache()
    gc.collect()

    # ================================================================
    # PHASE 2 : Fine-tuning end-to-end (court)
    # ================================================================

    model.unfreeze_encoder(layers_to_unfreeze=["blocks.10", "blocks.11"])

    optimizer_p2 = torch.optim.AdamW(
        [
            {
                "params": model.shared_cls_proj.parameters(),
                "lr": config["lr_head"] * 0.1,
            },
            {
                "params": model.shared_patch_proj.parameters(),
                "lr": config["lr_head"] * 0.1,
            },
            {
                "params": model.classification_head.parameters(),
                "lr": config["lr_head"] * 0.1,
            },
            {
                "params": model.localization_head.parameters(),
                "lr": config["lr_head"] * 0.1,
            },
            {
                "params": [p for p in model.encoder.parameters() if p.requires_grad],
                "lr": config["lr_backbone"],
            },
        ],
        weight_decay=0.01,
    )

    scheduler_p2 = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer_p2, T_max=config["phase2_epochs"], eta_min=1e-7
    )

    trainer.train_phase2(
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer_p2,
        scheduler=scheduler_p2,
        num_epochs=config["phase2_epochs"],
        early_stopping_patience=5,
    )

    # ================================================================
    # TEST FINAL
    # ================================================================
    print(f"\n{'=' * 70}")
    print("ÉVALUATION FINALE")
    print(f"{'=' * 70}\n")

    test_metrics = trainer._validate_e2e(test_loader)
    print(f"  Test Loss:     {test_metrics['val_loss']:.4f}")
    print(f"  Test Cls Loss: {test_metrics['val_cls_loss']:.4f}")
    print(f"  Test Loc Loss: {test_metrics['val_loc_loss']:.4f}")

    # Sauvegarde
    trainer.save_history()
    results = {
        "config": config,
        "test_metrics": test_metrics,
        "best_val_loss": trainer.best_val_loss,
        "best_epoch": trainer.best_epoch,
    }
    with open(os.path.join(config["output_dir"], "final_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n✓ Terminé! Best val_loss={trainer.best_val_loss:.4f}")
    print(f"  Checkpoints: {config['output_dir']}/")
