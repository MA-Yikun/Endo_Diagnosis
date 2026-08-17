#!/usr/bin/env python3
from __future__ import annotations

import json
import random
import shutil
from pathlib import Path


SEED = 20260718
PROJECT_ROOT = Path("/VisCom-HDD-1/HuaWei_Endo_Project/classification_project")
DATASET_ROOT = PROJECT_ROOT / "datasets"
SOURCE_ROOT = Path("/VisCom-HDD-1/HuaWei_Endo_Project")


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def split_classwise(data: dict[str, list[str]], seed: int = SEED) -> tuple[dict, dict, dict, dict]:
    rng = random.Random(seed)
    train_data = {}
    val_data = {}
    test_data = {}
    summary = {}

    for class_name, paths in sorted(data.items()):
        unique_paths = sorted(set(paths))
        rng.shuffle(unique_paths)
        total = len(unique_paths)
        train_n = int(total * 0.6)
        val_n = int(total * 0.2)
        test_n = total - train_n - val_n

        train_data[class_name] = unique_paths[:train_n]
        val_data[class_name] = unique_paths[train_n:train_n + val_n]
        test_data[class_name] = unique_paths[train_n + val_n:]
        summary[class_name] = {
            "total": total,
            "train": train_n,
            "val": val_n,
            "test": test_n,
        }

    return train_data, val_data, test_data, summary


def generate_classwise_split_dataset(source_json: Path, prefix: str) -> dict:
    data = load_json(source_json)
    train_data, val_data, test_data, summary = split_classwise(data)

    save_json(DATASET_ROOT / f"{prefix}_train.json", train_data)
    save_json(DATASET_ROOT / f"{prefix}_val.json", val_data)
    save_json(DATASET_ROOT / f"{prefix}_test.json", test_data)
    return summary


def copy_split_dataset(source_prefix: Path, output_prefix: str) -> dict:
    summary = {}
    for split in ["train", "val", "test"]:
        src = source_prefix.parent / f"{source_prefix.name}_{split}.json"
        dst = DATASET_ROOT / f"{output_prefix}_{split}.json"
        shutil.copyfile(src, dst)
        data = load_json(dst)
        summary[split] = {class_name: len(paths) for class_name, paths in data.items()}
    return summary


def main() -> None:
    PROJECT_ROOT.mkdir(parents=True, exist_ok=True)
    DATASET_ROOT.mkdir(parents=True, exist_ok=True)

    summary = {
        "seed": SEED,
        "datasets": {},
    }

    summary["datasets"]["anatomy_dataset"] = {
        "type": "classwise_6_2_2",
        "counts": generate_classwise_split_dataset(
            SOURCE_ROOT / "kvasir-capsule-labeled-images" / "anatomy_dataset.json",
            "anatomy_dataset",
        ),
    }
    summary["datasets"]["disease_dataset"] = {
        "type": "classwise_6_2_2",
        "counts": generate_classwise_split_dataset(
            SOURCE_ROOT / "kvasir-capsule-labeled-images" / "disease_dataset.json",
            "disease_dataset",
        ),
    }
    summary["datasets"]["anomalies_combined"] = {
        "type": "classwise_6_2_2",
        "counts": generate_classwise_split_dataset(
            SOURCE_ROOT / "VCE-AnomalyNet Dataset" / "anomalies_combined.json",
            "anomalies_combined",
        ),
    }

    summary["datasets"]["galar_anatomy"] = {
        "type": "copied_existing_split",
        "counts": copy_split_dataset(SOURCE_ROOT / "galar_anatomy", "galar_anatomy"),
    }
    summary["datasets"]["galar_anatomy_image"] = {
        "type": "copied_existing_split",
        "counts": copy_split_dataset(SOURCE_ROOT / "galar_anatomy_image", "galar_anatomy_image"),
    }
    summary["datasets"]["galar_disease"] = {
        "type": "copied_existing_split",
        "counts": copy_split_dataset(SOURCE_ROOT / "galar_disease", "galar_disease"),
    }

    save_json(DATASET_ROOT / "dataset_split_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
