"""
Configuration unique du projet.

Tous les scripts lisent ce dictionnaire. Un script qui s'en écarte l'écrit
à l'endroit où il s'en sert (voir le __main__ de FastV2.py).
"""

config = {
    # Données
    "image_size": 224,
    "data_fraction": 1.0,  # 1.0 = 100% des données, 0.5 = 50%, etc.
    "val_fraction": 0.2,  # part de LIDC gardée pour la validation
    "seed": 42,
    "cache_dir": "feature_cache",
    # Chargement
    "batch_size": 8,
    "num_workers": 2,
    # Entraînement
    "phase1_epochs": 15,
    "phase2_epochs": 5,
    "lr_head": 1e-3,
    "lr_backbone": 1e-5,
    "early_stopping": 7,
    "output_dir": "checkpoints_multitask_aug",
    # Loss
    "lambda_cls": 1.0,
    "lambda_loc": 2.0,
    "lambda_smooth": 0.1,
    # LIDC
    "lidc_repeat_factor": 15,  # répétitions de chaque image LIDC annotée
    "lidc_loss_weight": 3.0,  # pondération plus forte sur LIDC
    "lidc_batch_size": 4,  # plus petit : l'extraction live est plus lente
}
