from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from dataset import (
    JsonClassificationDataset,
    build_transforms,
    load_samples_from_json,
    load_split_samples_from_jsons,
    split_samples,
)
from dataset import compute_class_weights
from losses import build_criterion
from models import build_model
from utils import load_yaml, resolve_mode_tag, save_confusion_matrix_figure, save_csv, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device)

    checkpoint_cfg = checkpoint.get("config", {})
    cli_cfg = load_yaml(args.config) if args.config else {}
    cfg = dict(checkpoint_cfg)
    cfg.update(cli_cfg)

    if not cfg:
        raise ValueError("No config found. Provide --config or use a checkpoint that contains training config.")

    freeze_tag = resolve_mode_tag(cfg)
    print(
        f"[Eval] checkpoint={args.checkpoint} | "
        f"task={cfg.get('task_name')} | model={cfg.get('model_name')} | mode={freeze_tag}"
    )

    if all(key in cfg for key in ["train_json", "val_json", "test_json"]):
        splits, class_to_idx, empty_classes = load_split_samples_from_jsons(
            train_json=cfg["train_json"],
            val_json=cfg["val_json"],
            test_json=cfg["test_json"],
        )
    else:
        samples, class_to_idx, empty_classes = load_samples_from_json(cfg["dataset_json"])
        splits = split_samples(
            samples=samples,
            train_ratio=cfg["train_ratio"],
            val_ratio=cfg["val_ratio"],
            test_ratio=cfg["test_ratio"],
            seed=cfg["seed"],
        )
    idx_to_class = {idx: name for name, idx in class_to_idx.items()}
    split_class_counts: dict[str, dict[str, int]] = {}
    for split_name, split_samples in splits.items():
        counts = Counter(sample["label_name"] for sample in split_samples)
        split_class_counts[split_name] = {
            class_name: counts.get(class_name, 0) for class_name in idx_to_class.values()
        }

    print("[Dataset] class_to_idx:")
    for idx in sorted(idx_to_class):
        class_name = idx_to_class[idx]
        print(
            f"  idx={idx} class={class_name} "
            f"| train={split_class_counts['train'][class_name]} "
            f"| val={split_class_counts['val'][class_name]} "
            f"| test={split_class_counts['test'][class_name]}"
        )
    if empty_classes:
        print(f"[Dataset] Skipped empty classes: {empty_classes}")

    dataset = JsonClassificationDataset(
        splits[args.split], transform=build_transforms(cfg["image_size"], is_train=False)
    )
    loader = DataLoader(
        dataset,
        batch_size=cfg["batch_size"],
        shuffle=False,
        num_workers=cfg["num_workers"],
        pin_memory=True,
    )

    model = build_model(
        model_name=cfg["model_name"],
        num_classes=len(class_to_idx),
        pretrained=cfg.get("pretrained", True),
        checkpoint_path=cfg.get("checkpoint_path"),
        freeze_backbone=cfg.get("freeze_backbone", False),
        checkpoint_branch=cfg.get("checkpoint_branch", "teacher"),
        config=cfg,
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    class_weights = None
    if cfg.get("use_class_weight", False):
        class_weights = compute_class_weights(splits["train"], len(class_to_idx)).to(device)
    criterion = build_criterion(cfg, class_weights=class_weights)
    total_loss = 0.0
    total_count = 0
    targets = []
    preds = []

    for images, labels, _ in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        outputs = model(images)
        if isinstance(outputs, dict):
            logits = outputs["logits"]
            loss = criterion(logits, labels)
            aux_loss_weight = float(cfg.get("moe_aux_loss_weight", 0.0))
            if aux_loss_weight > 0.0:
                if "resnet_logits" in outputs:
                    loss = loss + aux_loss_weight * criterion(outputs["resnet_logits"], labels)
                if "gastronet_logits" in outputs:
                    loss = loss + aux_loss_weight * criterion(outputs["gastronet_logits"], labels)
        else:
            logits = outputs
            loss = criterion(logits, labels)

        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_count += batch_size
        targets.extend(labels.cpu().tolist())
        preds.extend(logits.argmax(dim=1).cpu().tolist())

    report = classification_report(
        targets,
        preds,
        target_names=[idx_to_class[i] for i in range(len(idx_to_class))],
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(targets, preds)

    per_class_rows = []
    for idx in range(len(idx_to_class)):
        class_name = idx_to_class[idx]
        total = int(cm[idx].sum())
        correct = int(cm[idx, idx])
        per_class_accuracy = (correct / total) if total > 0 else 0.0
        per_class_rows.append(
            {
                "class_id": idx,
                "class_name": class_name,
                "correct": correct,
                "total": total,
                "accuracy": per_class_accuracy,
            }
        )

    metrics = {
        "checkpoint_path": str(args.checkpoint),
        "task_name": cfg.get("task_name"),
        "model_name": cfg.get("model_name"),
        "freeze_backbone": cfg.get("freeze_backbone", False),
        "mode": freeze_tag,
        "loss": total_loss / max(total_count, 1),
        "accuracy": accuracy_score(targets, preds),
        "macro_f1": f1_score(targets, preds, average="macro"),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }

    output_path = Path(args.checkpoint).with_name(f"eval_{freeze_tag}_{args.split}.json")
    cm_png_path = Path(args.checkpoint).with_name(f"confusion_matrix_{freeze_tag}_{args.split}.png")
    per_class_csv_path = Path(args.checkpoint).with_name(f"per_class_accuracy_{freeze_tag}_{args.split}.csv")

    save_json(metrics, output_path)
    save_csv(per_class_rows, per_class_csv_path)
    save_confusion_matrix_figure(
        cm=cm,
        class_names=[idx_to_class[i] for i in range(len(idx_to_class))],
        path=cm_png_path,
        title=f"Confusion Matrix ({args.split})",
    )
    print(metrics)
    print(f"Saved evaluation to {output_path}")
    print(f"Saved confusion matrix figure to {cm_png_path}")
    print(f"Saved per-class accuracy table to {per_class_csv_path}")


if __name__ == "__main__":
    main()
