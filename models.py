from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torchvision.models as tv_models
import timm


def _pool_backbone_features(features: Any) -> torch.Tensor:
    if isinstance(features, dict):
        if "x_norm_clstoken" in features:
            features = features["x_norm_clstoken"]
        elif "x_norm_patchtokens" in features:
            features = features["x_norm_patchtokens"].mean(dim=1)
        else:
            raise ValueError(f"Unsupported feature dict keys: {list(features.keys())}")
    if isinstance(features, (list, tuple)):
        features = features[-1]
    if features.ndim > 2:
        features = features.mean(dim=tuple(range(2, features.ndim)))
    return features


class LinearProbeModel(nn.Module):
    def __init__(self, backbone: nn.Module, feature_dim: int, num_classes: int) -> None:
        super().__init__()
        self.backbone = backbone
        self.classifier = nn.Linear(feature_dim, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return _pool_backbone_features(features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.forward_features(x))


def _load_checkpoint_state_dict(checkpoint_path: str | Path) -> dict[str, Any]:
    state_dict = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]
    if isinstance(state_dict, dict) and "model" in state_dict:
        state_dict = state_dict["model"]
    return state_dict


def _freeze_backbone(backbone: nn.Module) -> None:
    for param in backbone.parameters():
        param.requires_grad = False


def _unfreeze_vit_last_n_blocks(backbone: nn.Module, num_blocks: int) -> None:
    if num_blocks <= 0 or not hasattr(backbone, "blocks"):
        return

    blocks = list(backbone.blocks)
    for block in blocks[-num_blocks:]:
        for param in block.parameters():
            param.requires_grad = True
    for attr_name in ["norm", "fc_norm", "head"]:
        if hasattr(backbone, attr_name):
            for param in getattr(backbone, attr_name).parameters():
                param.requires_grad = True


def _freeze_resnet_backbone(model: nn.Module) -> None:
    for name, param in model.named_parameters():
        if not name.startswith("fc."):
            param.requires_grad = False


def _set_resnet_trainable_stages(backbone: nn.Module, num_stages: int) -> None:
    if num_stages <= 0:
        return
    stage_order = ["layer4", "layer3", "layer2", "layer1"]
    for stage_name in stage_order[:num_stages]:
        if hasattr(backbone, stage_name):
            for param in getattr(backbone, stage_name).parameters():
                param.requires_grad = True


def _strip_prefix_if_present(key: str, prefix: str) -> str:
    if key.startswith(prefix):
        return key[len(prefix) :]
    return key


def _load_backbone_weights(
    backbone: nn.Module,
    checkpoint_path: str | Path,
    removable_prefixes: tuple[str, ...] = ("module.", "backbone."),
    skip_prefixes: tuple[str, ...] = ("classifier.", "fc.", "head."),
) -> tuple[int, int, int]:
    state_dict = _load_checkpoint_state_dict(checkpoint_path)
    target_state = backbone.state_dict()
    renamed: dict[str, Any] = {}

    for key, value in state_dict.items():
        if not isinstance(key, str):
            continue
        if any(key.startswith(prefix) for prefix in skip_prefixes):
            continue

        name = key
        for prefix in removable_prefixes:
            name = _strip_prefix_if_present(name, prefix)

        if name in target_state and target_state[name].shape == value.shape:
            renamed[name] = value

    missing, unexpected = backbone.load_state_dict(renamed, strict=False)
    return len(renamed), len(missing), len(unexpected)


def _load_linear_head_weights(
    layer: nn.Linear,
    checkpoint_path: str | Path,
    weight_key: str,
    bias_key: str,
) -> bool:
    state_dict = _load_checkpoint_state_dict(checkpoint_path)
    if weight_key not in state_dict or bias_key not in state_dict:
        return False
    weight = state_dict[weight_key]
    bias = state_dict[bias_key]
    if tuple(layer.weight.shape) != tuple(weight.shape) or tuple(layer.bias.shape) != tuple(bias.shape):
        return False
    with torch.no_grad():
        layer.weight.copy_(weight)
        layer.bias.copy_(bias)
    return True


def _initialize_gate_bias(linear: nn.Linear, gate_type: str, projection_dim: int, num_groups: int, prior: str, strength: float) -> None:
    if strength <= 0:
        return
    prior = prior.lower()
    if prior not in {"balanced", "resnet", "gastronet"}:
        return
    with torch.no_grad():
        linear.bias.zero_()
        if prior == "balanced":
            return
        if gate_type == "sample":
            if prior == "resnet":
                linear.bias[0] = strength
                linear.bias[1] = -strength
            else:
                linear.bias[0] = -strength
                linear.bias[1] = strength
            return
        num_pairs = num_groups if gate_type == "group" else projection_dim
        for i in range(num_pairs):
            base = i * 2
            if prior == "resnet":
                linear.bias[base] = strength
                linear.bias[base + 1] = -strength
            else:
                linear.bias[base] = -strength
                linear.bias[base + 1] = strength


def _freeze_module(module: nn.Module) -> None:
    for param in module.parameters():
        param.requires_grad = False


def _load_endofm_style_backbone_checkpoint(
    backbone: nn.Module,
    checkpoint_path: str | Path,
    checkpoint_branch: str = "teacher",
) -> tuple[int, int, int]:
    state_dict = _load_checkpoint_state_dict(checkpoint_path)

    if isinstance(state_dict, dict) and checkpoint_branch in state_dict:
        state_dict = state_dict[checkpoint_branch]

    renamed: dict[str, Any] = {}
    target_state = backbone.state_dict()
    for key, value in state_dict.items():
        if not isinstance(key, str):
            continue

        name = key
        if name.startswith("module."):
            name = name[len("module.") :]
        if name.startswith("backbone."):
            name = name[len("backbone.") :]

        if name in target_state and target_state[name].shape == value.shape:
            renamed[name] = value

    missing, unexpected = backbone.load_state_dict(renamed, strict=False)
    return len(renamed), len(missing), len(unexpected)


class ResNetFeatureExtractor(nn.Module):
    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)
        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)
        x = self.backbone.avgpool(x)
        return torch.flatten(x, 1)


class MoEFusionModel(nn.Module):
    def __init__(
        self,
        resnet_backbone: nn.Module,
        gastronet_backbone: nn.Module,
        num_classes: int,
        projection_dim: int = 512,
        dropout: float = 0.1,
        gate_type: str = "sample",
        num_groups: int = 8,
        separate_expert_heads: bool = False,
    ) -> None:
        super().__init__()
        self.resnet_backbone = resnet_backbone
        self.gastronet_backbone = gastronet_backbone
        self.gate_type = gate_type.lower()
        self.num_groups = int(num_groups)
        self.projection_dim = int(projection_dim)
        self.branch_pretraining = False
        self.training_phase = "fusion"
        self.separate_expert_heads = bool(separate_expert_heads)

        if self.gate_type not in {"sample", "group", "element"}:
            raise ValueError(f"Unsupported gate_type: {gate_type}")
        if self.gate_type == "group":
            if self.num_groups <= 0:
                raise ValueError("num_groups must be positive for group-wise MoE")
            if self.projection_dim % self.num_groups != 0:
                raise ValueError(
                    f"projection_dim ({self.projection_dim}) must be divisible by num_groups ({self.num_groups})"
                )
            self.group_dim = self.projection_dim // self.num_groups
        else:
            self.group_dim = self.projection_dim

        self.resnet_proj = nn.Sequential(
            nn.Linear(2048, projection_dim),
            nn.LayerNorm(projection_dim),
            nn.GELU(),
        )
        self.gastronet_proj = nn.Sequential(
            nn.Linear(384, projection_dim),
            nn.LayerNorm(projection_dim),
            nn.GELU(),
        )
        self.gate = nn.Sequential(
            nn.Linear(projection_dim * 2, projection_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(
                projection_dim,
                2
                if self.gate_type == "sample"
                else (2 * self.num_groups if self.gate_type == "group" else 2 * self.projection_dim),
            ),
        )
        self.dropout = nn.Dropout(dropout)
        self.fused_head = nn.Linear(projection_dim, num_classes)
        if self.separate_expert_heads:
            self.resnet_head = nn.Linear(projection_dim, num_classes)
            self.gastronet_head = nn.Linear(projection_dim, num_classes)

    def set_branch_pretraining(self, enabled: bool) -> None:
        self.branch_pretraining = bool(enabled)

    def set_training_phase(self, phase_name: str) -> None:
        self.training_phase = str(phase_name)

    def initialize_fused_head_from_gastronet(self) -> None:
        if not self.separate_expert_heads:
            return
        self.fused_head.load_state_dict(self.gastronet_head.state_dict())

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        resnet_raw = self.resnet_backbone(x)
        gastronet_raw = _pool_backbone_features(self.gastronet_backbone(x))
        resnet_features = self.resnet_proj(resnet_raw)
        gastronet_features = self.gastronet_proj(gastronet_raw)
        if self.separate_expert_heads:
            resnet_logits = self.resnet_head(self.dropout(resnet_features))
            gastronet_logits = self.gastronet_head(self.dropout(gastronet_features))
        else:
            resnet_logits = self.fused_head(self.dropout(resnet_features))
            gastronet_logits = self.fused_head(self.dropout(gastronet_features))

        if self.branch_pretraining:
            fused_features = 0.5 * (resnet_features + gastronet_features)
            return {
                "logits": 0.5 * (resnet_logits + gastronet_logits),
                "resnet_logits": resnet_logits,
                "gastronet_logits": gastronet_logits,
                "resnet_features": resnet_features,
                "gastronet_features": gastronet_features,
                "fused_features": fused_features,
                "branch_pretraining": True,
                "training_phase": self.training_phase,
            }

        gate_logits = self.gate(torch.cat([resnet_features, gastronet_features], dim=1))
        if self.gate_type == "sample":
            gate_weights = torch.softmax(gate_logits, dim=1)
            fused_features = (
                gate_weights[:, 0:1] * resnet_features
                + gate_weights[:, 1:2] * gastronet_features
            )
        elif self.gate_type == "group":
            gate_weights = gate_logits.view(-1, self.num_groups, 2)
            gate_weights = torch.softmax(gate_weights, dim=-1)
            resnet_groups = resnet_features.view(-1, self.num_groups, self.group_dim)
            gastronet_groups = gastronet_features.view(-1, self.num_groups, self.group_dim)
            fused_groups = (
                gate_weights[:, :, 0:1] * resnet_groups
                + gate_weights[:, :, 1:2] * gastronet_groups
            )
            fused_features = fused_groups.reshape(-1, self.projection_dim)
        else:
            gate_weights = gate_logits.view(-1, self.projection_dim, 2)
            gate_weights = torch.softmax(gate_weights, dim=-1)
            fused_features = (
                gate_weights[:, :, 0] * resnet_features
                + gate_weights[:, :, 1] * gastronet_features
            )
        fused_features = self.dropout(fused_features)
        logits = self.fused_head(fused_features)
        return {
            "logits": logits,
            "resnet_logits": resnet_logits,
            "gastronet_logits": gastronet_logits,
            "resnet_features": resnet_features,
            "gastronet_features": gastronet_features,
            "fused_features": fused_features,
            "gate_weights": gate_weights,
            "branch_pretraining": False,
            "training_phase": self.training_phase,
            "gate_type": torch.tensor(
                0 if self.gate_type == "sample" else (1 if self.gate_type == "group" else 2),
                device=logits.device,
            ),
        }


def build_model(
    model_name: str,
    num_classes: int,
    pretrained: bool = True,
    checkpoint_path: str | None = None,
    freeze_backbone: bool = False,
    checkpoint_branch: str = "teacher",
    config: dict[str, Any] | None = None,
) -> nn.Module:
    model_name = model_name.lower()
    config = config or {}

    if model_name == "resnet50":
        weights = tv_models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        print(
            f"[Model] Building resnet50 | pretrained={'ImageNet1K_V2' if pretrained else 'False'} "
            f"| freeze_backbone={freeze_backbone}"
        )
        model = tv_models.resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        if freeze_backbone:
            _freeze_resnet_backbone(model)
        print("[Model] ResNet50 ready.")
        return model

    if model_name == "dinov2_vitb14":
        print(
            f"[Model] Building dinov2_vitb14 | pretrained=True (torch.hub) "
            f"| freeze_backbone={freeze_backbone}"
        )
        backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")
        if freeze_backbone:
            _freeze_backbone(backbone)
        print("[Model] DINOv2 ViT-B/14 ready.")
        return LinearProbeModel(backbone=backbone, feature_dim=768, num_classes=num_classes)

    if model_name == "dinov3_vitb16":
        print(
            f"[Model] Building dinov3_vitb16 | pretrained=False (timm init) "
            f"| checkpoint_path={checkpoint_path or 'None'} "
            f"| checkpoint_branch={checkpoint_branch} "
            f"| freeze_backbone={freeze_backbone}"
        )
        backbone = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=0)
        if checkpoint_path:
            matched, missing, unexpected = _load_endofm_style_backbone_checkpoint(
                backbone=backbone,
                checkpoint_path=checkpoint_path,
                checkpoint_branch=checkpoint_branch,
            )
            print(
                f"[Model] DINOv3 checkpoint loaded successfully: "
                f"matched={matched}, missing={missing}, unexpected={unexpected}"
            )
        else:
            print("[Model] DINOv3 checkpoint_path is empty, using randomly initialized ViT-B backbone.")
        if freeze_backbone:
            _freeze_backbone(backbone)
        print("[Model] DINOv3 ViT-B/16 ready.")
        return LinearProbeModel(backbone=backbone, feature_dim=768, num_classes=num_classes)

    if model_name == "gastronet_vits":
        print(
            f"[Model] Building gastronet_vits | pretrained=False (timm init) "
            f"| checkpoint_path={checkpoint_path or 'None'} "
            f"| freeze_backbone={freeze_backbone}"
        )
        backbone = timm.create_model("vit_small_patch16_224", pretrained=False, num_classes=0)
        if not checkpoint_path:
            raise ValueError("checkpoint_path is required for gastronet_vits")
        state_dict = _load_checkpoint_state_dict(checkpoint_path)
        missing, unexpected = backbone.load_state_dict(state_dict, strict=False)
        print(
            f"[Model] GastroNet checkpoint loaded successfully: "
            f"matched=partial, missing={len(missing)}, unexpected={len(unexpected)}"
        )
        if freeze_backbone:
            _freeze_backbone(backbone)
        print("[Model] GastroNet ViT-S ready.")
        return LinearProbeModel(backbone=backbone, feature_dim=384, num_classes=num_classes)

    if model_name == "moe_resnet50_gastronet":
        resnet_pretrained = bool(config.get("resnet_pretrained", True))
        gastronet_checkpoint_path = config.get("gastronet_checkpoint_path") or checkpoint_path
        if not gastronet_checkpoint_path:
            raise ValueError("gastronet_checkpoint_path is required for moe_resnet50_gastronet")

        print(
            "[Model] Building moe_resnet50_gastronet "
            f"| resnet_pretrained={resnet_pretrained} "
            f"| freeze_resnet_backbone={config.get('freeze_resnet_backbone', False)} "
            f"| freeze_gastronet_backbone={config.get('freeze_gastronet_backbone', True)} "
            f"| gastronet_unfreeze_last_n_blocks={config.get('gastronet_unfreeze_last_n_blocks', 0)} "
            f"| resnet_unfreeze_stages={config.get('resnet_unfreeze_stages', 4)} "
            f"| moe_gate_type={config.get('moe_gate_type', 'sample')} "
            f"| moe_num_groups={config.get('moe_num_groups', 8)}"
        )

        resnet_weights = tv_models.ResNet50_Weights.IMAGENET1K_V2 if resnet_pretrained else None
        resnet_model = tv_models.resnet50(weights=resnet_weights)
        resnet_backbone = ResNetFeatureExtractor(resnet_model)
        resnet_source_checkpoint = config.get("resnet_source_checkpoint")
        if resnet_source_checkpoint:
            matched, missing, unexpected = _load_backbone_weights(
                backbone=resnet_model,
                checkpoint_path=resnet_source_checkpoint,
            )
            print(
                "[Model] ResNet branch checkpoint loaded successfully: "
                f"matched={matched}, missing={missing}, unexpected={unexpected}"
            )

        gastronet_backbone = timm.create_model("vit_small_patch16_224", pretrained=False, num_classes=0)
        matched, missing, unexpected = _load_backbone_weights(
            backbone=gastronet_backbone,
            checkpoint_path=gastronet_checkpoint_path,
        )
        print(
            "[Model] GastroNet branch checkpoint loaded successfully: "
            f"matched={matched}, missing={missing}, unexpected={unexpected}"
        )

        if config.get("freeze_resnet_backbone", False):
            _freeze_backbone(resnet_backbone)
            _set_resnet_trainable_stages(
                resnet_backbone.backbone,
                int(config.get("resnet_unfreeze_stages", 0)),
            )
        if config.get("freeze_gastronet_backbone", True):
            _freeze_backbone(gastronet_backbone)
            _unfreeze_vit_last_n_blocks(
                gastronet_backbone,
                int(config.get("gastronet_unfreeze_last_n_blocks", 0)),
            )

        model = MoEFusionModel(
            resnet_backbone=resnet_backbone,
            gastronet_backbone=gastronet_backbone,
            num_classes=num_classes,
            projection_dim=int(config.get("fusion_projection_dim", 512)),
            dropout=float(config.get("fusion_dropout", 0.1)),
            gate_type=str(config.get("moe_gate_type", "sample")),
            num_groups=int(config.get("moe_num_groups", 8)),
            separate_expert_heads=bool(config.get("moe_separate_expert_heads", False)),
        )
        gate_prior = str(config.get("moe_gate_init_prior", "balanced"))
        gate_strength = float(config.get("moe_gate_init_strength", 0.0))
        gate_output_linear = model.gate[-1]
        if isinstance(gate_output_linear, nn.Linear):
            _initialize_gate_bias(
                linear=gate_output_linear,
                gate_type=model.gate_type,
                projection_dim=model.projection_dim,
                num_groups=model.num_groups,
                prior=gate_prior,
                strength=gate_strength,
            )
            print(
                "[Model] Gate bias initialized: "
                f"prior={gate_prior} strength={gate_strength}"
            )
        print("[Model] MoE ResNet50 + GastroNet ready.")
        return model

    raise ValueError(f"Unsupported model_name: {model_name}")
