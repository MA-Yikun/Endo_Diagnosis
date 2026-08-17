from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_yaml(path: str | Path) -> dict[str, Any]:
    import yaml

    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_json(data: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def save_csv(rows: list[dict[str, Any]], path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_confusion_matrix_figure(
    cm: np.ndarray,
    class_names: list[str],
    path: str | Path,
    title: str = "Confusion Matrix",
) -> None:
    import matplotlib.pyplot as plt

    path = Path(path)
    ensure_dir(path.parent)

    fig_w = max(8, len(class_names) * 0.8)
    fig_h = max(6, len(class_names) * 0.6)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True label",
        xlabel="Predicted label",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    threshold = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                f"{cm[i, j]}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > threshold else "black",
            )

    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def format_seconds(seconds: float) -> str:
    total_seconds = max(int(seconds), 0)
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def resolve_mode_tag(cfg: dict[str, Any]) -> str:
    model_name = str(cfg.get("model_name", "")).lower()
    if model_name == "moe_resnet50_gastronet":
        gate_type = str(cfg.get("moe_gate_type", "sample")).lower()
        resnet_tag = "frozen" if cfg.get("freeze_resnet_backbone", False) else "unfrozen"
        gastronet_tag = "frozen" if cfg.get("freeze_gastronet_backbone", False) else "unfrozen"
        mode_tag = f"{gate_type}_resnet_{resnet_tag}_gastronet_{gastronet_tag}"
        gastronet_last_n = int(cfg.get("gastronet_unfreeze_last_n_blocks", 0))
        resnet_stages = int(cfg.get("resnet_unfreeze_stages", 0))
        if gate_type == "group":
            mode_tag += f"_g{int(cfg.get('moe_num_groups', 8))}"
        if cfg.get("freeze_gastronet_backbone", False) and gastronet_last_n > 0:
            mode_tag += f"_glast{gastronet_last_n}"
        if cfg.get("freeze_resnet_backbone", False) and resnet_stages > 0:
            mode_tag += f"_rlast{resnet_stages}"
        experiment_name = str(cfg.get("experiment_name", "")).strip()
        if experiment_name:
            mode_tag += f"_{experiment_name}"
        return mode_tag
    mode_tag = "frozen" if cfg.get("freeze_backbone", False) else "unfrozen"
    experiment_name = str(cfg.get("experiment_name", "")).strip()
    if experiment_name:
        mode_tag += f"_{experiment_name}"
    return mode_tag


class AverageMeter:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.sum = 0.0
        self.count = 0

    @property
    def avg(self) -> float:
        return self.sum / max(self.count, 1)

    def update(self, value: float, n: int = 1) -> None:
        self.sum += value * n
        self.count += n
