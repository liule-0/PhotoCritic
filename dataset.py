"""
AVA Dataset - Aesthetic Visual Analysis dataset loader.
Returns (image, mean_score) pairs for regression.
Optimized for CPU:
  - Tensor-level caching (saves re-transform on every epoch)
  - PIL image cache fallback for train (augmentations vary per epoch)
  - CUDA-aware pin_memory, prefetch support
"""

import os
import csv
from pathlib import Path
from collections import OrderedDict
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

import torch
from torch.utils.data import Dataset
from PIL import Image


class AVADataset(Dataset):
    """AVA Aesthetic Quality Assessment Dataset for regression."""

    def __init__(self, csv_path, image_dir, split="train", transform=None,
                 cache_size=1000, tensor_cache=False):
        """
        Args:
            csv_path (str): Path to the CSV file.
            image_dir (str): Directory with all the images.
            split (str): One of 'train', 'val', or 'test'.
            transform: torchvision transforms to apply on images.
            cache_size (int): Max number of raw images to cache in memory.
                              0 = no caching.
            tensor_cache (bool): If True, cache the FINAL transformed tensor
                                 (not just the raw PIL image). Use for val/test
                                 where transforms are deterministic. Saves
                                 re-computing resize+crop+normalize every epoch.
        """
        self.image_dir = Path(image_dir)
        self.transform = transform
        self.samples = []
        self.cache_size = cache_size
        self.tensor_cache = tensor_cache

        # PIL image cache (for disk I/O reduction)
        self._image_cache = {} if cache_size > 0 else None

        # Transformed tensor cache (for reducing re-transform cost across epochs)
        # Only used when tensor_cache=True (val/test with deterministic transforms)
        self._tensor_cache = {} if tensor_cache else None

        with open(csv_path, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row["set"] == split:
                    image_id = row["image_id"]
                    mean_score = float(row["mean_score"])
                    self.samples.append((image_id, mean_score))

        total_mb = len(self.samples) * 224 * 224 * 3 * 4 / 1024 / 1024
        print(f"[AVA Dataset] Loaded {len(self.samples)} samples for split='{split}'"
              f" (approx {total_mb:.0f} MB decoded)")

    def __len__(self):
        return len(self.samples)

    def _load_image(self, image_id: str):
        """Load a PIL image with optional FIFO caching.
        Returns None if the image cannot be loaded (missing or corrupted).
        """
        img_path = self.image_dir / f"{image_id}.jpg"

        # Try PIL image cache first
        if self._image_cache is not None and image_id in self._image_cache:
            return self._image_cache[image_id]

        try:
            image = Image.open(img_path).convert("RGB")
        except Exception:
            print(f"  [Warn] Skipping corrupted/missing image: {img_path}")
            return None

        # Store in cache with FIFO eviction
        if self._image_cache is not None:
            if len(self._image_cache) >= self.cache_size:
                self._image_cache.pop(next(iter(self._image_cache)))
            self._image_cache[image_id] = image

        return image

    def __getitem__(self, idx):
        image_id, mean_score = self.samples[idx]

        try:
            # Tensor cache: bypass transform entirely on cache hit
            if self._tensor_cache is not None:
                if image_id in self._tensor_cache:
                    image = self._tensor_cache[image_id]
                else:
                    image = self._load_image(image_id)
                    if image is None:
                        return None  # corrupted/missing image
                    if self.transform:
                        image = self.transform(image)
                    # Cache the tensor — saves re-transform every epoch
                    if len(self._tensor_cache) >= self.cache_size:
                        self._tensor_cache.pop(next(iter(self._tensor_cache)))
                    self._tensor_cache[image_id] = image
            else:
                # PIL cache path (train with augmentations)
                image = self._load_image(image_id)
                if image is None:
                    return None  # corrupted/missing image
                if self.transform:
                    image = self.transform(image)

            score = torch.tensor(mean_score, dtype=torch.float32)
            return image, score
        except Exception as e:
            img_path = self.image_dir / f"{image_id}.jpg"
            print(f"  [Warn] Error processing image {img_path}: {e}")
            return None


def _is_cuda_available():
    """Check if CUDA is available (used to condition pin_memory)."""
    return torch.cuda.is_available()


def _skip_bad_collate(batch):
    """Custom collate function that filters out None entries (corrupted images)."""
    batch = [item for item in batch if item is not None]
    if len(batch) == 0:
        # Entire batch is bad — return a dummy batch that will be skipped
        return None
    images, targets = zip(*batch)
    images = torch.stack(images, 0)
    targets = torch.stack(targets, 0)
    return images, targets


def get_ava_data_loaders(
    csv_path=None,
    image_dir=None,
    batch_size=64,
    num_workers=0,
    cache_size=1000,
):
    """
    Convenience function to create train/val/test DataLoaders.

    Args:
        csv_path: Path to the CSV annotation file.
        image_dir: Directory with images.
        batch_size: Batch size per loader.
        num_workers: Number of subprocesses for data loading.
                     Set >0 on Windows for parallel loading (e.g. 2).
        cache_size: Max raw images to keep in memory (LRU).
                    0 = no caching, larger = more RAM but fewer disk reads.

    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    # Resolve default paths relative to this file's location
    _base = Path(__file__).resolve().parent
    if csv_path is None:
        csv_path = str(_base / "AVA Datasets" / "minimal_dataset_for_ava.csv")
    if image_dir is None:
        image_dir = str(_base / "AVA Datasets" / "AVA")

    from torch.utils.data import DataLoader
    from torchvision import transforms

    # Image statistics from ImageNet (used with pretrained ResNet)
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    # Training transforms: augmentations + normalization
    train_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    # Val/Test transforms: fixed resize + center crop
    eval_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    train_dataset = AVADataset(csv_path, image_dir, "train",
                               transform=train_transform, cache_size=cache_size)
    val_dataset = AVADataset(csv_path, image_dir, "val",
                             transform=eval_transform, cache_size=cache_size,
                             tensor_cache=True)
    test_dataset = AVADataset(csv_path, image_dir, "test",
                              transform=eval_transform, cache_size=cache_size,
                              tensor_cache=True)

    # Only use pin_memory when CUDA is available (avoids warning on CPU)
    use_pin = _is_cuda_available()
    if not use_pin:
        print("[DataLoader] pin_memory disabled (CPU mode)")

    loader_kwargs = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=use_pin,
        pin_memory_device="cuda" if use_pin else "",
    )

    # Add prefetch_factor only when num_workers > 0
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = 2

    train_loader = DataLoader(
        train_dataset, shuffle=True, collate_fn=_skip_bad_collate, **loader_kwargs,
    )
    val_loader = DataLoader(
        val_dataset, shuffle=False, collate_fn=_skip_bad_collate, **loader_kwargs,
    )
    test_loader = DataLoader(
        test_dataset, shuffle=False, collate_fn=_skip_bad_collate, **loader_kwargs,
    )

    return train_loader, val_loader, test_loader
