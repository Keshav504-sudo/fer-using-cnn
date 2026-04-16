"""
dataset/fer_dataset.py
======================
RAF-DB dataset loader with advanced preprocessing pipeline.

RAF-DB folder structure expected:
    DATASET/
        train/
            1/  2/  3/  4/  5/  6/  7/
        test/
            1/  2/  3/  4/  5/  6/  7/

Folder numbers map to RAF-DB emotion labels:
    1 -> Surprise   2 -> Fear    3 -> Disgust
    4 -> Happy      5 -> Sad     6 -> Angry    7 -> Neutral

ImageFolder assigns class indices alphabetically by folder name,
so folder "1" -> index 0, "2" -> index 1, ... "7" -> index 6.
The RAFDB_LABEL_MAP below translates these to human-readable names.
"""

import os
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms
import numpy as np

# -----------------------------------------------------------------------
# RAF-DB label mapping (folder name -> emotion name)
# ImageFolder sorts folders alphabetically: "1","2",...,"7"
# so class index 0 = folder "1" = Surprise, etc.
# -----------------------------------------------------------------------
RAFDB_LABEL_MAP = {
    0: "Surprise",   # folder 1
    1: "Fear",       # folder 2
    2: "Disgust",    # folder 3
    3: "Happy",      # folder 4
    4: "Sad",        # folder 5
    5: "Angry",      # folder 6
    6: "Neutral",    # folder 7
}

# Root dataset directory (update this path if needed)
DATASET_ROOT = r"C:\Users\dixit\Downloads\archive (2)\DATASET"


# -----------------------------------------------------------------------
# Advanced training transforms
# -----------------------------------------------------------------------
def _train_transforms():
    """
    Advanced augmentation pipeline for training.
    Keeps images grayscale 48x48 to match all three model architectures.
    """
    return transforms.Compose([
        transforms.Resize((48, 48)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])


def _test_transforms():
    """
    Deterministic pipeline for validation / test — no augmentation.
    """
    return transforms.Compose([
        transforms.Resize((48, 48)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])


# -----------------------------------------------------------------------
# Class-balanced sampler
# -----------------------------------------------------------------------
def _make_weighted_sampler(dataset):
    """
    Returns a WeightedRandomSampler that oversamples minority classes,
    compensating for the natural class imbalance in RAF-DB.
    """
    targets = [s[1] for s in dataset.samples]
    class_counts = np.bincount(targets)
    # weight per class = 1 / count  (rare classes get higher weight)
    class_weights = 1.0 / np.where(class_counts == 0, 1, class_counts)
    sample_weights = torch.tensor(
        [class_weights[t] for t in targets], dtype=torch.float
    )
    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )


# -----------------------------------------------------------------------
# Public API
# -----------------------------------------------------------------------
def get_dataloaders(
    dataset_root: str = DATASET_ROOT,
    batch_size: int = 64,
    num_workers: int = 2,
    use_weighted_sampler: bool = True,
):
    """
    Build train and test DataLoaders for the RAF-DB dataset.

    Parameters
    ----------
    dataset_root       : path to the folder that contains 'train/' and 'test/'
    batch_size         : images per batch
    num_workers        : parallel data loading workers
    use_weighted_sampler: compensate class imbalance during training

    Returns
    -------
    (train_loader, test_loader)
    """
    train_dir = os.path.join(dataset_root, "train")
    test_dir  = os.path.join(dataset_root, "test")

    # --- Build datasets ---
    train_dataset = datasets.ImageFolder(
        root=train_dir,
        transform=_train_transforms(),
    )
    test_dataset = datasets.ImageFolder(
        root=test_dir,
        transform=_test_transforms(),
    )

    # --- Print dataset info ---
    print("=" * 55)
    print("  RAF-DB Dataset Summary")
    print("=" * 55)
    print(f"  Train dir   : {train_dir}")
    print(f"  Test  dir   : {test_dir}")
    print(f"  Train samples : {len(train_dataset):,}")
    print(f"  Test  samples : {len(test_dataset):,}")
    print(f"  Num classes   : {len(train_dataset.classes)}")
    print()
    print("  Folder -> Index -> Emotion")
    print("  " + "-" * 32)
    for folder_name, idx in sorted(train_dataset.class_to_idx.items(),
                                   key=lambda x: x[1]):
        emotion = RAFDB_LABEL_MAP.get(idx, f"Class {idx}")
        count_train = sum(1 for _, t in train_dataset.samples if t == idx)
        count_test  = sum(1 for _, t in test_dataset.samples  if t == idx)
        print(f"  Folder {folder_name} -> idx {idx} -> {emotion:<10}"
              f"  train={count_train:>4}  test={count_test:>4}")
    print("=" * 55)

    # --- Sampler ---
    if use_weighted_sampler:
        sampler = _make_weighted_sampler(train_dataset)
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=sampler,          # mutually exclusive with shuffle
            num_workers=num_workers,
            pin_memory=True,
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, test_loader
