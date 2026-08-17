from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image, ImageFile
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset
from torchvision import transforms


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
ImageFile.LOAD_TRUNCATED_IMAGES = True


def build_transforms(image_size: int, is_train: bool) -> transforms.Compose:
    if is_train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize(int(image_size * 1.14)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )


def load_samples_from_json(json_path: str | Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    json_path = Path(json_path)
    data = json.loads(json_path.read_text(encoding="utf-8"))
    empty_classes = sorted([class_name for class_name, paths in data.items() if not paths])
    class_names = sorted([class_name for class_name, paths in data.items() if paths])
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}

    samples: list[dict[str, Any]] = []
    for class_name in class_names:
        for image_path in data[class_name]:
            path = Path(image_path)
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            samples.append(
                {
                    "image_path": str(path),
                    "label_name": class_name,
                    "label": class_to_idx[class_name],
                }
            )

    if not samples:
        raise ValueError(f"No valid image samples found in {json_path}")

    return samples, class_to_idx, empty_classes


def load_split_samples_from_jsons(
    train_json: str | Path,
    val_json: str | Path,
    test_json: str | Path,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, int], list[str]]:
    split_paths = {
        "train": Path(train_json),
        "val": Path(val_json),
        "test": Path(test_json),
    }

    split_data = {
        split_name: json.loads(path.read_text(encoding="utf-8"))
        for split_name, path in split_paths.items()
    }
    all_classes = sorted({class_name for data in split_data.values() for class_name in data.keys()})
    class_names = sorted(
        {
            class_name
            for data in split_data.values()
            for class_name, paths in data.items()
            if paths
        }
    )
    empty_classes = sorted([class_name for class_name in all_classes if class_name not in class_names])
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}

    splits: dict[str, list[dict[str, Any]]] = {}
    for split_name, data in split_data.items():
        split_samples: list[dict[str, Any]] = []
        for class_name in class_names:
            for image_path in data.get(class_name, []):
                path = Path(image_path)
                if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                split_samples.append(
                    {
                        "image_path": str(path),
                        "label_name": class_name,
                        "label": class_to_idx[class_name],
                    }
                )
        if not split_samples:
            raise ValueError(f"No valid image samples found in {split_paths[split_name]}")
        splits[split_name] = split_samples

    return splits, class_to_idx, empty_classes


def split_samples(
    samples: list[dict[str, Any]],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, list[dict[str, Any]]]:
    total = train_ratio + val_ratio + test_ratio
    if abs(total - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    labels = [item["label"] for item in samples]
    label_counts = Counter(labels)
    use_stratify = min(label_counts.values()) >= 3

    indices = list(range(len(samples)))
    stratify_labels = labels if use_stratify else None

    train_indices, temp_indices = train_test_split(
        indices,
        test_size=(1.0 - train_ratio),
        random_state=seed,
        stratify=stratify_labels,
    )

    temp_labels = [labels[idx] for idx in temp_indices]
    temp_val_ratio = val_ratio / (val_ratio + test_ratio)
    use_temp_stratify = use_stratify and min(Counter(temp_labels).values()) >= 2

    val_indices, test_indices = train_test_split(
        temp_indices,
        test_size=(1.0 - temp_val_ratio),
        random_state=seed,
        stratify=temp_labels if use_temp_stratify else None,
    )

    return {
        "train": [samples[idx] for idx in train_indices],
        "val": [samples[idx] for idx in val_indices],
        "test": [samples[idx] for idx in test_indices],
    }


def compute_class_weights(samples: list[dict[str, Any]], num_classes: int) -> torch.Tensor:
    counts = Counter(item["label"] for item in samples)
    total = sum(counts.values())
    weights = []
    for class_idx in range(num_classes):
        count = counts.get(class_idx, 1)
        weights.append(total / (num_classes * count))
    return torch.tensor(weights, dtype=torch.float32)


class JsonClassificationDataset(Dataset):
    def __init__(self, samples: list[dict[str, Any]], transform: transforms.Compose | None = None) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, str]:
        sample = self.samples[index]
        image = Image.open(sample["image_path"]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, sample["label"], sample["image_path"]
