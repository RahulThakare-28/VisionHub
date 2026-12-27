"""
Dataset and DataLoader utilities for image denoising.

Flow:
    Clean images (CleanImageDataset)
        |
        v
    Split into train / validation / test (split_dataset)
        |
        v
    Generate noisy input from each clean image (DenoisingDataset)
        |
        v
    (noisy_image, clean_image) batches (create_dataloaders)
"""

import os
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision.transforms.functional import to_tensor

try:
    from .config import (
        BATCH_SIZE,
        NOISE_SIGMA,
        NUM_WORKERS,
        RANDOM_SEED,
        TRAIN_RATIO,
        VAL_RATIO,
    )
except ImportError:
    from config import (
        BATCH_SIZE,
        NOISE_SIGMA,
        NUM_WORKERS,
        RANDOM_SEED,
        TRAIN_RATIO,
        VAL_RATIO,
    )


class CleanImageDataset(Dataset):
    """Loads processed clean PNG images as float tensors in [0, 1]."""

    def __init__(self, image_dir):
        self.image_dir = Path(image_dir)
        if not self.image_dir.exists():
            raise FileNotFoundError(
                f"Processed image directory not found: {self.image_dir}. "
                "Run preprocessing first."
            )

        self.image_files = sorted(
            file for file in os.listdir(self.image_dir)
            if file.lower().endswith(".png")
        )

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, index):
        image_path = self.image_dir / self.image_files[index]
        with Image.open(image_path) as image:
            clean_image = to_tensor(image.convert("RGB"))
        return clean_image


def split_dataset(clean_dataset, train_ratio=TRAIN_RATIO, val_ratio=VAL_RATIO, seed=RANDOM_SEED):
    """Splits clean images into train, validation, and test subsets."""
    total_size = len(clean_dataset)
    if total_size == 0:
        raise ValueError("Clean image dataset is empty.")

    train_size = int(train_ratio * total_size)
    val_size = int(val_ratio * total_size)
    test_size = total_size - train_size - val_size

    generator = torch.Generator().manual_seed(seed)
    return random_split(clean_dataset, [train_size, val_size, test_size], generator=generator)


class DenoisingDataset(Dataset):
    """Pairs each clean image with a Gaussian-corrupted noisy version."""

    def __init__(self, clean_dataset, sigma=NOISE_SIGMA, fixed_noise=False):
        self.clean_dataset = clean_dataset
        self.sigma = sigma
        self.fixed_noise = fixed_noise

    def __len__(self):
        return len(self.clean_dataset)

    def __getitem__(self, index):
        clean_image = self.clean_dataset[index]

        if self.fixed_noise:
            # Fixed seed per index keeps validation/test noise consistent across epochs
            generator = torch.Generator().manual_seed(index)
            noise = torch.randn(clean_image.shape, generator=generator) * self.sigma
        else:
            # Fresh random noise every epoch acts as data augmentation during training
            noise = torch.randn_like(clean_image) * self.sigma

        noisy_image = torch.clamp(clean_image + noise, 0.0, 1.0)
        return noisy_image, clean_image


def create_dataloaders( train_clean, val_clean, test_clean, batch_size=BATCH_SIZE, sigma=NOISE_SIGMA, num_workers=NUM_WORKERS,):
    """Wraps clean splits into noisy/clean datasets and returns DataLoaders."""
    train_dataset = DenoisingDataset(train_clean, sigma=sigma, fixed_noise=False)
    val_dataset = DenoisingDataset(val_clean, sigma=sigma, fixed_noise=True)
    test_dataset = DenoisingDataset(test_clean, sigma=sigma, fixed_noise=True)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    return train_loader, val_loader, test_loader
