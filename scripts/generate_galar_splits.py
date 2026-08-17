#!/usr/bin/env python3
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd


BASE_DIR = Path("/VisCom-HDD-1/HuaWei_Endo_Project")
IMAGE_ROOT = BASE_DIR / "Galar"
LABEL_ROOT = BASE_DIR / "Galar_Labels_Updated"

ANATOMY_CLASSES = [
    "z-line",
    "pylorus",
    "ileocecal valve",
    "mouth",
    "esophagus",
    "stomach",
    "small intestine",
    "colon",
]

DISEASE_CLASSES = [
    "ulcer",
    "polyp",
    "active bleeding",
    "blood",
    "erythema",
    "erosion",
    "angiectasia",
    "foreign body",
    "hematin",
    "cancer",
    "lymphangioectasis",
]

ANATOMY_SPLIT_PATIENTS = {
    "train": ["3", "8", "61", "62", "63", "64", "66", "67", "68", "69", "71", "72", "73", "75", "76", "77", "78", "79"],
    "val": ["2", "4", "5", "10", "70", "80"],
    "test": ["1", "6", "7", "9", "65", "74"],
}

SEED = 20260718


def image_path(patient_id: str, frame_value) -> Path:
    frame_int = int(frame_value)
    return IMAGE_ROOT / str(patient_id) / f"frame_{frame_int:06d}.PNG"


def load_patient_rows():
    patient_rows = {}
    for csv_path in sorted(LABEL_ROOT.glob("*.csv"), key=lambda p: int(p.stem)):
        df = pd.read_csv(csv_path)
        patient_rows[csv_path.stem] = df
    return patient_rows


def generate_anatomy(patient_rows):
    split_data = {split: {cls: [] for cls in ANATOMY_CLASSES} for split in ANATOMY_SPLIT_PATIENTS}
    missing_files = []

    for split, patients in ANATOMY_SPLIT_PATIENTS.items():
        for patient_id in patients:
            df = patient_rows[patient_id]
            available_classes = [cls for cls in ANATOMY_CLASSES if cls in df.columns]
            class_matrix = df[available_classes].fillna(0).astype(int).to_numpy()
            frame_values = df["frame"].to_numpy()
            for idx, frame_value in enumerate(frame_values):
                labels = [cls for cls, value in zip(available_classes, class_matrix[idx]) if value == 1]
                if not labels:
                    continue
                path = image_path(patient_id, frame_value)
                if not path.exists():
                    missing_files.append(str(path))
                    continue
                for cls in labels:
                    split_data[split][cls].append(str(path))

    counts = {
        split: {cls: len(paths) for cls, paths in cls_map.items()}
        for split, cls_map in split_data.items()
    }
    return split_data, counts, missing_files


def build_anatomy_samples(patient_rows):
    samples = []
    missing_files = []

    for patient_id, df in patient_rows.items():
        available_classes = [cls for cls in ANATOMY_CLASSES if cls in df.columns]
        class_matrix = df[available_classes].fillna(0).astype(int).to_numpy()
        frame_values = df["frame"].to_numpy()
        for idx, frame_value in enumerate(frame_values):
            labels = [cls for cls, value in zip(available_classes, class_matrix[idx]) if value == 1]
            if len(labels) != 1:
                continue
            path = image_path(patient_id, frame_value)
            if not path.exists():
                missing_files.append(str(path))
                continue
            samples.append({"path": str(path), "label": labels[0]})

    return samples, missing_files


def build_disease_samples(patient_rows):
    samples = []
    missing_files = []

    for patient_id, df in patient_rows.items():
        available_classes = [cls for cls in DISEASE_CLASSES if cls in df.columns]
        class_matrix = df[available_classes].fillna(0).astype(int).to_numpy()
        frame_values = df["frame"].to_numpy()
        for idx, frame_value in enumerate(frame_values):
            labels = tuple(cls for cls, value in zip(available_classes, class_matrix[idx]) if value == 1)
            if not labels:
                continue
            path = image_path(patient_id, frame_value)
            if not path.exists():
                missing_files.append(str(path))
                continue
            samples.append({"path": str(path), "labels": labels})

    return samples, missing_files


def stratified_multilabel_split(samples):
    random.seed(SEED)
    n = len(samples)
    target_sizes = {
        "train": int(n * 0.6),
        "val": int(n * 0.2),
    }
    target_sizes["test"] = n - target_sizes["train"] - target_sizes["val"]

    label_totals = Counter()
    for sample in samples:
        label_totals.update(sample["labels"])

    target_label_counts = {
        "train": {cls: round(label_totals[cls] * 0.6) for cls in DISEASE_CLASSES},
        "val": {cls: round(label_totals[cls] * 0.2) for cls in DISEASE_CLASSES},
    }
    target_label_counts["test"] = {
        cls: label_totals[cls] - target_label_counts["train"][cls] - target_label_counts["val"][cls]
        for cls in DISEASE_CLASSES
    }

    split_sizes = Counter()
    split_label_counts = {split: Counter() for split in ["train", "val", "test"]}
    split_samples = {split: [] for split in ["train", "val", "test"]}
    assigned = set()

    label_to_indices = defaultdict(list)
    for idx, sample in enumerate(samples):
        for label in sample["labels"]:
            label_to_indices[label].append(idx)

    # Reserve at least one example for each split when the class frequency allows it.
    for label in sorted(DISEASE_CLASSES, key=lambda cls: label_totals[cls]):
        indices = label_to_indices[label]
        if len(indices) < 3:
            continue
        for split in ["val", "test", "train"]:
            if split_label_counts[split][label] > 0:
                continue
            candidates = [idx for idx in indices if idx not in assigned and split_sizes[split] < target_sizes[split]]
            if not candidates:
                continue
            chosen_idx = min(candidates, key=lambda idx: len(samples[idx]["labels"]))
            sample = samples[chosen_idx]
            split_samples[split].append(sample)
            split_sizes[split] += 1
            split_label_counts[split].update(sample["labels"])
            assigned.add(chosen_idx)

    ordered = sorted(
        [sample for idx, sample in enumerate(samples) if idx not in assigned],
        key=lambda s: (
            min(label_totals[label] for label in s["labels"]),
            len(s["labels"]),
            random.random(),
        ),
    )

    for sample in ordered:
        best_split = None
        best_score = None
        for split in ["train", "val", "test"]:
            if split_sizes[split] >= target_sizes[split]:
                continue

            size_gap = target_sizes[split] - split_sizes[split]
            label_gap = sum(
                max(0, target_label_counts[split][label] - split_label_counts[split][label])
                for label in sample["labels"]
            )
            overflow_penalty = sum(
                max(0, split_label_counts[split][label] + 1 - target_label_counts[split][label])
                for label in sample["labels"]
            )

            score = (label_gap, size_gap, -overflow_penalty, random.random())
            if best_score is None or score > best_score:
                best_score = score
                best_split = split

        if best_split is None:
            best_split = min(["train", "val", "test"], key=lambda s: split_sizes[s] / target_sizes[s])

        split_samples[best_split].append(sample)
        split_sizes[best_split] += 1
        split_label_counts[best_split].update(sample["labels"])

    split_data = {split: {cls: [] for cls in DISEASE_CLASSES} for split in ["train", "val", "test"]}
    for split, items in split_samples.items():
        for sample in items:
            for cls in sample["labels"]:
                split_data[split][cls].append(sample["path"])

    counts = {
        split: {cls: len(paths) for cls, paths in cls_map.items()}
        for split, cls_map in split_data.items()
    }
    image_counts = {split: len(items) for split, items in split_samples.items()}
    return split_data, counts, image_counts


def classwise_ratio_split(class_to_paths, classes):
    random.seed(SEED)
    split_data = {split: {cls: [] for cls in classes} for split in ["train", "val", "test"]}

    for cls in classes:
        paths = sorted(set(class_to_paths.get(cls, [])))
        random.shuffle(paths)
        total = len(paths)
        train_n = int(total * 0.6)
        val_n = int(total * 0.2)
        test_n = total - train_n - val_n

        split_data["train"][cls] = paths[:train_n]
        split_data["val"][cls] = paths[train_n:train_n + val_n]
        split_data["test"][cls] = paths[train_n + val_n:train_n + val_n + test_n]

    counts = {
        split: {cls: len(split_data[split][cls]) for cls in classes}
        for split in ["train", "val", "test"]
    }
    return split_data, counts


def stratified_singlelabel_split(samples, classes):
    random.seed(SEED)
    split_names = ["train", "val", "test"]
    n = len(samples)
    target_sizes = {
        "train": int(n * 0.6),
        "val": int(n * 0.2),
    }
    target_sizes["test"] = n - target_sizes["train"] - target_sizes["val"]

    class_totals = Counter(sample["label"] for sample in samples)
    target_class_counts = {
        "train": {cls: round(class_totals[cls] * 0.6) for cls in classes},
        "val": {cls: round(class_totals[cls] * 0.2) for cls in classes},
    }
    target_class_counts["test"] = {
        cls: class_totals[cls] - target_class_counts["train"][cls] - target_class_counts["val"][cls]
        for cls in classes
    }

    split_sizes = Counter()
    split_class_counts = {split: Counter() for split in split_names}
    split_samples = {split: [] for split in split_names}
    assigned = set()

    class_to_indices = defaultdict(list)
    for idx, sample in enumerate(samples):
        class_to_indices[sample["label"]].append(idx)

    for cls in sorted(classes, key=lambda name: class_totals[name]):
        indices = class_to_indices[cls]
        if len(indices) < 3:
            continue
        shuffled = indices[:]
        random.shuffle(shuffled)
        for split in ["val", "test", "train"]:
            if split_class_counts[split][cls] > 0:
                continue
            candidates = [idx for idx in shuffled if idx not in assigned and split_sizes[split] < target_sizes[split]]
            if not candidates:
                continue
            chosen_idx = candidates[0]
            sample = samples[chosen_idx]
            split_samples[split].append(sample)
            split_sizes[split] += 1
            split_class_counts[split][cls] += 1
            assigned.add(chosen_idx)

    remaining = [sample for idx, sample in enumerate(samples) if idx not in assigned]
    random.shuffle(remaining)
    remaining.sort(key=lambda s: (class_totals[s["label"]], random.random()))

    for sample in remaining:
        label = sample["label"]
        best_split = None
        best_score = None
        for split in split_names:
            if split_sizes[split] >= target_sizes[split]:
                continue
            class_gap = max(0, target_class_counts[split][label] - split_class_counts[split][label])
            size_gap = target_sizes[split] - split_sizes[split]
            overflow_penalty = max(0, split_class_counts[split][label] + 1 - target_class_counts[split][label])
            score = (class_gap, size_gap, -overflow_penalty, random.random())
            if best_score is None or score > best_score:
                best_score = score
                best_split = split

        if best_split is None:
            best_split = min(split_names, key=lambda split: split_sizes[split] / target_sizes[split])

        split_samples[best_split].append(sample)
        split_sizes[best_split] += 1
        split_class_counts[best_split][label] += 1

    split_data = {split: {cls: [] for cls in classes} for split in split_names}
    for split, items in split_samples.items():
        for sample in items:
            split_data[split][sample["label"]].append(sample["path"])

    counts = {
        split: {cls: len(paths) for cls, paths in cls_map.items()}
        for split, cls_map in split_data.items()
    }
    image_counts = {split: len(items) for split, items in split_samples.items()}
    return split_data, counts, image_counts


def write_json(path: Path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    patient_rows = load_patient_rows()
    anatomy_data, anatomy_counts, anatomy_missing = generate_anatomy(patient_rows)
    anatomy_image_samples, anatomy_image_missing = build_anatomy_samples(patient_rows)
    anatomy_image_data, anatomy_image_counts, anatomy_image_split_counts = stratified_singlelabel_split(
        anatomy_image_samples,
        ANATOMY_CLASSES,
    )
    disease_samples, disease_missing = build_disease_samples(patient_rows)
    disease_data, disease_counts, disease_image_counts = stratified_multilabel_split(disease_samples)

    output_files = {
        "galar_anatomy_train.json": anatomy_data["train"],
        "galar_anatomy_val.json": anatomy_data["val"],
        "galar_anatomy_test.json": anatomy_data["test"],
        "galar_anatomy_image_train.json": anatomy_image_data["train"],
        "galar_anatomy_image_val.json": anatomy_image_data["val"],
        "galar_anatomy_image_test.json": anatomy_image_data["test"],
        "galar_disease_train.json": disease_data["train"],
        "galar_disease_val.json": disease_data["val"],
        "galar_disease_test.json": disease_data["test"],
    }
    for name, data in output_files.items():
        write_json(BASE_DIR / name, data)

    summary = {
        "notes": {
            "anatomy": "Patient-level split. 'ampulla of vater' removed entirely. Train/val/test all contain the remaining anatomy classes.",
            "anatomy_image": "Image-level 6:2:2 split. 'ampulla of vater' removed entirely. Each image belongs to exactly one anatomy class.",
            "disease": "Global image-level 6:2:2 split, not patient-level. Multi-label images stay within a single split and contribute to each positive disease class.",
            "seed": SEED,
        },
        "anatomy_classes": ANATOMY_CLASSES,
        "disease_classes": DISEASE_CLASSES,
        "anatomy_split_patients": ANATOMY_SPLIT_PATIENTS,
        "anatomy_counts": anatomy_counts,
        "anatomy_image_counts": anatomy_image_counts,
        "anatomy_image_split_counts": anatomy_image_split_counts,
        "disease_counts": disease_counts,
        "disease_image_counts": disease_image_counts,
        "anatomy_missing_files": sorted(set(anatomy_missing)),
        "anatomy_image_missing_files": sorted(set(anatomy_image_missing)),
        "disease_missing_files": sorted(set(disease_missing)),
    }
    write_json(BASE_DIR / "galar_split_summary.json", summary)

    print("Generated files:")
    for name in output_files:
        print(BASE_DIR / name)
    print(BASE_DIR / "galar_split_summary.json")
    print()
    print("Anatomy counts:")
    print(json.dumps(anatomy_counts, ensure_ascii=False, indent=2))
    print()
    print("Anatomy image split counts:")
    print(json.dumps(anatomy_image_split_counts, ensure_ascii=False, indent=2))
    print()
    print("Anatomy image class counts:")
    print(json.dumps(anatomy_image_counts, ensure_ascii=False, indent=2))
    print()
    print("Disease image counts:")
    print(json.dumps(disease_image_counts, ensure_ascii=False, indent=2))
    print()
    print("Disease class counts:")
    print(json.dumps(disease_counts, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
