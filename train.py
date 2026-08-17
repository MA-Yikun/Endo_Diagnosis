from __future__ import annotations

import argparse
import math
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from dataset import (
    JsonClassificationDataset,
    build_transforms,
    compute_class_weights,
    load_samples_from_json,
    load_split_samples_from_jsons,
    split_samples,
)
from losses import build_criterion
from models import _set_resnet_trainable_stages, _unfreeze_vit_last_n_blocks, build_model
from utils import AverageMeter, ensure_dir, format_seconds, load_yaml, resolve_mode_tag, save_csv, save_json, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    return parser.parse_args()


def unpack_model_outputs(outputs: torch.Tensor | dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    if isinstance(outputs, dict):
        if "logits" not in outputs:
            raise ValueError(f"Fusion model output missing 'logits' key: {list(outputs.keys())}")
        aux_outputs = {key: value for key, value in outputs.items() if key != "logits"}
        return outputs["logits"], aux_outputs
    return outputs, {}


def compute_loss(
    outputs: torch.Tensor | dict[str, torch.Tensor],
    labels: torch.Tensor,
    criterion: torch.nn.Module,
    cfg: dict,
) -> torch.Tensor:
    logits, aux_outputs = unpack_model_outputs(outputs)
    if isinstance(outputs, dict) and outputs.get("branch_pretraining", False):
        resnet_weight = float(cfg.get("stage1_resnet_loss_weight", 1.0))
        gastronet_weight = float(cfg.get("stage1_gastronet_loss_weight", 1.0))
        weight_sum = max(resnet_weight + gastronet_weight, 1e-12)
        loss = (
            resnet_weight * criterion(outputs["resnet_logits"], labels)
            + gastronet_weight * criterion(outputs["gastronet_logits"], labels)
        ) / weight_sum
        alignment_weight = float(cfg.get("moe_feature_alignment_weight", 0.0))
        if alignment_weight > 0.0:
            alignment_loss = 1.0 - F.cosine_similarity(
                F.normalize(outputs["resnet_features"], dim=1),
                F.normalize(outputs["gastronet_features"], dim=1),
                dim=1,
            ).mean()
            loss = loss + alignment_weight * alignment_loss
        return loss

    loss = criterion(logits, labels)
    if isinstance(outputs, dict) and outputs.get("training_phase") == "stage3":
        resnet_aux_weight = float(cfg.get("moe_resnet_aux_loss_weight", 0.0))
        gastronet_aux_weight = float(cfg.get("moe_gastronet_aux_loss_weight", 0.0))
        loss = loss + resnet_aux_weight * criterion(outputs["resnet_logits"], labels)
        loss = loss + gastronet_aux_weight * criterion(outputs["gastronet_logits"], labels)
        alignment_weight = float(cfg.get("moe_feature_alignment_weight", 0.0))
        if alignment_weight > 0.0:
            alignment_loss = 1.0 - F.cosine_similarity(
                F.normalize(outputs["resnet_features"], dim=1),
                F.normalize(outputs["gastronet_features"], dim=1),
                dim=1,
            ).mean()
            loss = loss + alignment_weight * alignment_loss
    return loss


def build_optimizer(model: torch.nn.Module, cfg: dict) -> torch.optim.Optimizer:
    if cfg.get("model_name", "").lower() == "moe_resnet50_gastronet":
        fusion_lr = float(cfg.get("fusion_lr", cfg["lr"]))
        resnet_lr = float(cfg.get("resnet_lr", cfg["lr"]))
        gastronet_lr = float(cfg.get("gastronet_lr", cfg["lr"]))
        weight_decay = float(cfg["weight_decay"])

        param_groups = []
        seen_param_ids: set[int] = set()
        named_groups = [
            ("resnet_backbone", resnet_lr),
            ("gastronet_backbone", gastronet_lr),
        ]

        for prefix, group_lr in named_groups:
            params = [
                param
                for name, param in model.named_parameters()
                if name.startswith(prefix) and param.requires_grad
            ]
            if params:
                seen_param_ids.update(id(param) for param in params)
                param_groups.append({"params": params, "lr": group_lr, "weight_decay": weight_decay})

        fusion_params = [
            param
            for param in model.parameters()
            if param.requires_grad and id(param) not in seen_param_ids
        ]
        if fusion_params:
            param_groups.append({"params": fusion_params, "lr": fusion_lr, "weight_decay": weight_decay})

        print(
            "[Optim] Param-group learning rates: "
            f"resnet_lr={resnet_lr}, gastronet_lr={gastronet_lr}, fusion_lr={fusion_lr}"
        )
        return torch.optim.AdamW(param_groups)

    return torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg["lr"],
        weight_decay=cfg["weight_decay"],
    )


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    cfg: dict,
    epochs_override: int | None = None,
) -> torch.optim.lr_scheduler._LRScheduler:
    scheduler_name = str(cfg.get("scheduler_name", "cosine")).lower()
    epochs = int(epochs_override if epochs_override is not None else cfg["epochs"])
    if scheduler_name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    if scheduler_name == "warmup_cosine":
        warmup_epochs = max(int(cfg.get("warmup_epochs", 0)), 0)
        min_lr_ratio = float(cfg.get("min_lr_ratio", 0.0))
        if warmup_epochs <= 0:
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=epochs,
                eta_min=min_lr_ratio,
            )

        def lr_lambda(current_epoch: int) -> float:
            if current_epoch < warmup_epochs:
                return float(current_epoch + 1) / float(max(warmup_epochs, 1))
            progress = (current_epoch - warmup_epochs) / float(max(epochs - warmup_epochs, 1))
            cosine = 0.5 * (1.0 + math.cos(progress * math.pi))
            return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    raise ValueError(f"Unsupported scheduler_name: {scheduler_name}")


def set_module_trainable(module: torch.nn.Module, trainable: bool) -> None:
    for param in module.parameters():
        param.requires_grad = trainable


def save_branch_checkpoint(
    model: torch.nn.Module,
    path: Path,
    prefixes: tuple[str, ...],
    metric: float,
    epoch: int,
) -> None:
    branch_state = {
        key: value
        for key, value in model.state_dict().items()
        if key.startswith(prefixes)
    }
    torch.save({"model": branch_state, "metric": metric, "epoch": epoch}, path)


def load_branch_checkpoint(model: torch.nn.Module, path: Path, device: torch.device) -> dict:
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model"], strict=False)
    return checkpoint


def apply_moe_phase(model: torch.nn.Module, cfg: dict, phase_name: str) -> None:
    if cfg.get("model_name", "").lower() != "moe_resnet50_gastronet":
        return

    prefix = f"{phase_name}_"
    freeze_resnet_backbone = bool(cfg.get(f"{prefix}freeze_resnet_backbone", cfg.get("freeze_resnet_backbone", False)))
    freeze_gastronet_backbone = bool(cfg.get(f"{prefix}freeze_gastronet_backbone", cfg.get("freeze_gastronet_backbone", False)))
    resnet_unfreeze_stages = int(cfg.get(f"{prefix}resnet_unfreeze_stages", 0))
    gastronet_unfreeze_last_n_blocks = int(cfg.get(f"{prefix}gastronet_unfreeze_last_n_blocks", 0))
    branch_pretraining = bool(
        cfg.get(f"{prefix}branch_pretrain", phase_name == "stage1" and cfg.get("stage1_branch_pretrain", False))
    )

    if hasattr(model, "set_branch_pretraining"):
        model.set_branch_pretraining(branch_pretraining)
    if hasattr(model, "set_training_phase"):
        model.set_training_phase(phase_name)

    set_module_trainable(model.resnet_backbone, not freeze_resnet_backbone)
    set_module_trainable(model.gastronet_backbone, not freeze_gastronet_backbone)

    if freeze_resnet_backbone:
        if hasattr(model.resnet_backbone, "backbone"):
            _set_resnet_trainable_stages(
                model.resnet_backbone.backbone,
                resnet_unfreeze_stages,
            )
    if freeze_gastronet_backbone:
        _unfreeze_vit_last_n_blocks(
            model.gastronet_backbone,
            gastronet_unfreeze_last_n_blocks,
        )

    train_projections = bool(cfg.get(f"{prefix}train_projections", True))
    train_expert_heads = bool(cfg.get(f"{prefix}train_expert_heads", branch_pretraining))
    train_fused_head = bool(cfg.get(f"{prefix}train_fused_head", not branch_pretraining))

    set_module_trainable(model.resnet_proj, train_projections)
    set_module_trainable(model.gastronet_proj, train_projections)
    if getattr(model, "separate_expert_heads", False):
        set_module_trainable(model.resnet_head, train_expert_heads)
        set_module_trainable(model.gastronet_head, train_expert_heads)
    set_module_trainable(model.gate, not branch_pretraining)
    set_module_trainable(model.fused_head, train_fused_head)
    set_module_trainable(model.dropout, True)

    print(
        "[Phase] "
        f"{phase_name}: freeze_resnet_backbone={freeze_resnet_backbone} "
        f"freeze_gastronet_backbone={freeze_gastronet_backbone} "
        f"resnet_unfreeze_stages={resnet_unfreeze_stages} "
        f"gastronet_unfreeze_last_n_blocks={gastronet_unfreeze_last_n_blocks} "
        f"branch_pretraining={branch_pretraining} "
        f"train_projections={train_projections} "
        f"train_expert_heads={train_expert_heads} train_fused_head={train_fused_head}"
    )


def build_phase_cfg(cfg: dict, phase_name: str, phase_epochs: int) -> dict:
    phase_cfg = dict(cfg)
    prefix = f"{phase_name}_"
    phase_cfg["epochs"] = phase_epochs
    for key in [
        "lr",
        "fusion_lr",
        "resnet_lr",
        "gastronet_lr",
        "scheduler_name",
        "warmup_epochs",
        "min_lr_ratio",
        "weight_decay",
    ]:
        phase_key = f"{prefix}{key}"
        if phase_key in cfg:
            phase_cfg[key] = cfg[phase_key]
    return phase_cfg


def build_training_stages(cfg: dict) -> list[tuple[str, int]]:
    if cfg.get("model_name", "").lower() != "moe_resnet50_gastronet":
        return [("single", int(cfg["epochs"]))]

    stages: list[tuple[str, int]] = []
    remaining = int(cfg["epochs"])
    stage_names = ["stage1", "stage2"] if cfg.get("two_stage_training", False) else ["stage1", "stage2", "stage3"]
    for stage_name in stage_names:
        stage_epochs = int(cfg.get(f"{stage_name}_epochs", 0))
        if stage_epochs <= 0:
            continue
        stage_epochs = min(stage_epochs, remaining)
        if stage_epochs <= 0:
            continue
        stages.append((stage_name, stage_epochs))
        remaining -= stage_epochs

    if not stages:
        return [("single", int(cfg["epochs"]))]

    if remaining > 0:
        last_stage_name = stages[-1][0]
        stages[-1] = (last_stage_name, stages[-1][1] + remaining)
    return stages


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: torch.nn.Module,
    cfg: dict,
) -> dict[str, float]:
    model.eval()
    losses = AverageMeter()
    targets = []
    preds = []
    resnet_preds = []
    gastronet_preds = []

    for images, labels, _ in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        outputs = model(images)
        logits, _ = unpack_model_outputs(outputs)
        loss = compute_loss(outputs, labels, criterion, cfg)
        losses.update(loss.item(), images.size(0))

        predictions = logits.argmax(dim=1)
        targets.extend(labels.cpu().tolist())
        preds.extend(predictions.cpu().tolist())
        if isinstance(outputs, dict) and "resnet_logits" in outputs:
            resnet_preds.extend(outputs["resnet_logits"].argmax(dim=1).cpu().tolist())
            gastronet_preds.extend(outputs["gastronet_logits"].argmax(dim=1).cpu().tolist())

    metrics = {
        "loss": losses.avg,
        "accuracy": accuracy_score(targets, preds),
        "macro_f1": f1_score(targets, preds, average="macro"),
    }
    if resnet_preds:
        metrics.update(
            {
                "resnet_accuracy": accuracy_score(targets, resnet_preds),
                "resnet_macro_f1": f1_score(targets, resnet_preds, average="macro"),
                "gastronet_accuracy": accuracy_score(targets, gastronet_preds),
                "gastronet_macro_f1": f1_score(targets, gastronet_preds, average="macro"),
            }
        )
    return metrics


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    set_seed(cfg["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

    train_dataset = JsonClassificationDataset(
        splits["train"], transform=build_transforms(cfg["image_size"], is_train=True)
    )
    val_dataset = JsonClassificationDataset(
        splits["val"], transform=build_transforms(cfg["image_size"], is_train=False)
    )
    test_dataset = JsonClassificationDataset(
        splits["test"], transform=build_transforms(cfg["image_size"], is_train=False)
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

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=cfg["num_workers"],
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg["batch_size"],
        shuffle=False,
        num_workers=cfg["num_workers"],
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset,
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
    )
    warmstart_path = cfg.get("moe_warmstart_checkpoint")
    if warmstart_path:
        warmstart = torch.load(warmstart_path, map_location="cpu")
        warmstart_state = warmstart.get("model", warmstart)
        target_state = model.state_dict()
        exclude_gate = bool(cfg.get("moe_warmstart_exclude_gate", True))
        compatible_state = {
            key: value
            for key, value in warmstart_state.items()
            if (not exclude_gate or not key.startswith("gate."))
            and key in target_state
            and target_state[key].shape == value.shape
        }
        missing, unexpected = model.load_state_dict(compatible_state, strict=False)
        print(
            f"[Model] MoE warm-start loaded: {warmstart_path} "
            f"| matched={len(compatible_state)} missing={len(missing)} unexpected={len(unexpected)} "
            f"| gate={'reinitialized' if exclude_gate else 'loaded'}"
        )
    model = model.to(device)

    class_weights = None
    if cfg.get("use_class_weight", False):
        class_weights = compute_class_weights(splits["train"], len(class_to_idx)).to(device)
    criterion = build_criterion(cfg, class_weights=class_weights)

    stages = build_training_stages(cfg)
    total_epochs = int(cfg["epochs"])
    current_stage_idx = 0
    current_phase, current_phase_epochs = stages[current_stage_idx]
    current_phase_epoch_start = 1
    current_phase_epoch_end = current_phase_epochs
    if current_phase != "single":
        apply_moe_phase(model, cfg, current_phase)
        phase_cfg = build_phase_cfg(cfg, current_phase, current_phase_epochs)
        optimizer = build_optimizer(model, phase_cfg)
        scheduler = build_scheduler(optimizer, phase_cfg, epochs_override=current_phase_epochs)
        print(
            "[Scheduler] "
            f"phase={current_phase} name={phase_cfg.get('scheduler_name', 'cosine')} "
            f"| warmup_epochs={phase_cfg.get('warmup_epochs', 0)} "
            f"| min_lr_ratio={phase_cfg.get('min_lr_ratio', 0.0)}"
        )
    else:
        optimizer = build_optimizer(model, cfg)
        scheduler = build_scheduler(optimizer, cfg)
        print(
            "[Scheduler] "
            f"name={cfg.get('scheduler_name', 'cosine')} "
            f"| warmup_epochs={cfg.get('warmup_epochs', 0)} "
            f"| min_lr_ratio={cfg.get('min_lr_ratio', 0.0)}"
        )
    scaler = GradScaler(enabled=cfg.get("use_amp", True) and device.type == "cuda")
    freeze_tag = resolve_mode_tag(cfg)

    run_dir = ensure_dir(
        Path(cfg["output_root"])
        / cfg["task_name"]
        / cfg["model_name"]
        / freeze_tag
    )
    print(f"[Output] run_dir={run_dir}")

    save_json(
        {
            "config": cfg,
            "class_to_idx": class_to_idx,
            "split_sizes": {name: len(items) for name, items in splits.items()},
            "mode": freeze_tag,
        },
        run_dir / "run_config.json",
    )

    history = []
    best_val_f1 = -1.0
    phase_best_val_f1 = -1.0
    best_stage1_resnet_f1 = -1.0
    best_stage1_gastronet_f1 = -1.0
    train_start_time = time.time()

    for epoch in range(1, cfg["epochs"] + 1):
        if epoch > current_phase_epoch_end and current_stage_idx + 1 < len(stages):
            separate_stage1 = (
                current_phase == "stage1"
                and getattr(model, "separate_expert_heads", False)
                and cfg.get("stage1_branch_pretrain", False)
            )
            if separate_stage1:
                resnet_checkpoint = load_branch_checkpoint(
                    model, run_dir / "best_stage1_resnet.pth", device
                )
                gastronet_checkpoint = load_branch_checkpoint(
                    model, run_dir / "best_stage1_gastronet.pth", device
                )
                model.initialize_fused_head_from_gastronet()
                torch.save(
                    {
                        "model": model.state_dict(),
                        "class_to_idx": class_to_idx,
                        "config": cfg,
                        "phase": "stage1_combined_best",
                    },
                    run_dir / "combined_stage1_best.pth",
                )
                print(
                    "[Phase] Loaded independent stage1 branch best checkpoints "
                    f"| resnet_epoch={resnet_checkpoint['epoch']} "
                    f"resnet_macro_f1={resnet_checkpoint['metric']:.6f} "
                    f"| gastronet_epoch={gastronet_checkpoint['epoch']} "
                    f"gastronet_macro_f1={gastronet_checkpoint['metric']:.6f} "
                    "| fused_head=gastronet_head"
                )
            elif cfg.get("load_phase_best", cfg.get("load_stage1_best", False)):
                stage_checkpoint_path = run_dir / f"best_{current_phase}.pth"
                if stage_checkpoint_path.exists():
                    stage_checkpoint = torch.load(stage_checkpoint_path, map_location=device)
                    model.load_state_dict(stage_checkpoint["model"])
                    print(
                        f"[Phase] Loaded {current_phase} best checkpoint "
                        f"(val_macro_f1={stage_checkpoint['val_metrics']['macro_f1']:.6f})"
                    )
            current_stage_idx += 1
            current_phase, current_phase_epochs = stages[current_stage_idx]
            phase_best_val_f1 = -1.0
            current_phase_epoch_start = epoch
            current_phase_epoch_end = epoch + current_phase_epochs - 1
            if current_phase != "single":
                apply_moe_phase(model, cfg, current_phase)
                phase_cfg = build_phase_cfg(cfg, current_phase, current_phase_epochs)
                optimizer = build_optimizer(model, phase_cfg)
                scheduler = build_scheduler(optimizer, phase_cfg, epochs_override=current_phase_epochs)
                print(
                    "[Scheduler] "
                    f"phase={current_phase} name={phase_cfg.get('scheduler_name', 'cosine')} "
                    f"| warmup_epochs={phase_cfg.get('warmup_epochs', 0)} "
                    f"| min_lr_ratio={phase_cfg.get('min_lr_ratio', 0.0)}"
                )

        epoch_start_time = time.time()
        model.train()
        train_losses = AverageMeter()
        train_targets = []
        train_preds = []
        train_resnet_preds = []
        train_gastronet_preds = []

        for images, labels, _ in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=cfg.get("use_amp", True) and device.type == "cuda"):
                outputs = model(images)
                logits, _ = unpack_model_outputs(outputs)
                loss = compute_loss(outputs, labels, criterion, cfg)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_losses.update(loss.item(), images.size(0))
            predictions = logits.argmax(dim=1)
            train_targets.extend(labels.cpu().tolist())
            train_preds.extend(predictions.cpu().tolist())
            if isinstance(outputs, dict) and "resnet_logits" in outputs:
                train_resnet_preds.extend(outputs["resnet_logits"].argmax(dim=1).detach().cpu().tolist())
                train_gastronet_preds.extend(outputs["gastronet_logits"].argmax(dim=1).detach().cpu().tolist())

        scheduler.step()
        train_elapsed = time.time() - epoch_start_time

        train_metrics = {
            "loss": train_losses.avg,
            "accuracy": accuracy_score(train_targets, train_preds),
            "macro_f1": f1_score(train_targets, train_preds, average="macro"),
        }
        if train_resnet_preds:
            train_metrics.update(
                {
                    "resnet_accuracy": accuracy_score(train_targets, train_resnet_preds),
                    "resnet_macro_f1": f1_score(train_targets, train_resnet_preds, average="macro"),
                    "gastronet_accuracy": accuracy_score(train_targets, train_gastronet_preds),
                    "gastronet_macro_f1": f1_score(train_targets, train_gastronet_preds, average="macro"),
                }
            )
        val_start_time = time.time()
        val_metrics = evaluate(model, val_loader, device, criterion, cfg)
        val_elapsed = time.time() - val_start_time
        epoch_elapsed = time.time() - epoch_start_time
        total_elapsed = time.time() - train_start_time
        average_epoch_time = total_elapsed / epoch
        remaining_epochs = cfg["epochs"] - epoch
        eta_seconds = average_epoch_time * remaining_epochs

        row = {
            "epoch": epoch,
            "phase": current_phase,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "train_resnet_macro_f1": train_metrics.get("resnet_macro_f1"),
            "train_gastronet_macro_f1": train_metrics.get("gastronet_macro_f1"),
            "val_resnet_macro_f1": val_metrics.get("resnet_macro_f1"),
            "val_gastronet_macro_f1": val_metrics.get("gastronet_macro_f1"),
            "lr": scheduler.get_last_lr()[0],
            "train_time_sec": round(train_elapsed, 2),
            "val_time_sec": round(val_elapsed, 2),
            "epoch_time_sec": round(epoch_elapsed, 2),
            "elapsed_sec": round(total_elapsed, 2),
            "eta_sec": round(eta_seconds, 2),
        }
        history.append(row)
        # Persist progress every epoch so detached/long-running jobs remain observable.
        save_csv(history, run_dir / "train_log.csv")
        print(row)
        print(
            f"[Time] Epoch {epoch}/{cfg['epochs']} ({current_phase}) "
            f"| train={format_seconds(train_elapsed)} "
            f"| val={format_seconds(val_elapsed)} "
            f"| epoch={format_seconds(epoch_elapsed)} "
            f"| elapsed={format_seconds(total_elapsed)} "
            f"| eta={format_seconds(eta_seconds)}"
        )

        is_phase_best = val_metrics["macro_f1"] > phase_best_val_f1
        if is_phase_best:
            phase_best_val_f1 = val_metrics["macro_f1"]

        eligible_for_global_best = not getattr(model, "branch_pretraining", False)
        is_best = eligible_for_global_best and val_metrics["macro_f1"] > best_val_f1
        if is_best:
            best_val_f1 = val_metrics["macro_f1"]

        if getattr(model, "branch_pretraining", False) and getattr(model, "separate_expert_heads", False):
            resnet_f1 = float(val_metrics["resnet_macro_f1"])
            gastronet_f1 = float(val_metrics["gastronet_macro_f1"])
            if resnet_f1 > best_stage1_resnet_f1:
                best_stage1_resnet_f1 = resnet_f1
                save_branch_checkpoint(
                    model,
                    run_dir / "best_stage1_resnet.pth",
                    ("resnet_backbone.", "resnet_proj.", "resnet_head."),
                    resnet_f1,
                    epoch,
                )
            if gastronet_f1 > best_stage1_gastronet_f1:
                best_stage1_gastronet_f1 = gastronet_f1
                save_branch_checkpoint(
                    model,
                    run_dir / "best_stage1_gastronet.pth",
                    ("gastronet_backbone.", "gastronet_proj.", "gastronet_head."),
                    gastronet_f1,
                    epoch,
                )

        checkpoint = {
            "model": model.state_dict(),
            "class_to_idx": class_to_idx,
            "config": cfg,
            "epoch": epoch,
            "phase": current_phase,
            "best_val_macro_f1": best_val_f1,
            "val_metrics": val_metrics,
        }
        torch.save(checkpoint, run_dir / "last.pth")
        if is_phase_best:
            torch.save(checkpoint, run_dir / f"best_{current_phase}.pth")
        if is_best:
            torch.save(
                checkpoint,
                run_dir / "best.pth",
            )

    save_csv(history, run_dir / "train_log.csv")

    best_checkpoint = torch.load(run_dir / "best.pth", map_location=device)
    model.load_state_dict(best_checkpoint["model"])
    test_metrics = evaluate(model, test_loader, device, criterion, cfg)
    save_json(
        {
            "best_val_macro_f1": best_val_f1,
            "test_metrics": test_metrics,
            "class_to_idx": class_to_idx,
        },
        run_dir / "metrics.json",
    )
    print({"best_val_macro_f1": best_val_f1, "test_metrics": test_metrics, "run_dir": str(run_dir)})


if __name__ == "__main__":
    main()
