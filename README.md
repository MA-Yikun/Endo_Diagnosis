# Capsule Classification Project

This project trains image classifiers for:

- anatomy classification with fixed split files such as `datasets/anatomy_dataset_train.json`
- disease classification with fixed split files such as `datasets/disease_dataset_train.json`
- anomaly classification with fixed split files such as `datasets/anomalies_combined_train.json`
- Galar anatomy classification with `datasets/galar_anatomy_train.json`
- Galar anatomy-image classification with `datasets/galar_anatomy_image_train.json`
- Galar disease classification with `datasets/galar_disease_train.json`

Supported backbones:

- `resnet50`
- `dinov2_vitb14`
- `dinov3_vitb16`
- `gastronet_vits`

Supported losses:

- `cross_entropy`

## Project Layout

```text
classification_project/
├── configs/
├── dataset.py
├── eval.py
├── models.py
├── outputs/
├── requirements.txt
├── train.py
└── utils.py
```

## Dataset Format

Each split JSON file should use:

```json
{
  "class_name": [
    "/absolute/path/to/image1.jpg",
    "/absolute/path/to/image2.jpg"
  ]
}
```

## Models

### ResNet50

Uses ImageNet pretrained weights from `torchvision`.

### DINOv2 ViT-B/14

Loads `dinov2_vitb14` from `torch.hub`.
The first run may download weights from the DINOv2 repository.

### DINOv3 ViT-B/16

Loads a `vit_base_patch16_224` backbone and then optionally applies a local DINOv3-style checkpoint.

Compatible checkpoint styles:

- top-level `teacher` / `student` branch
- keys prefixed with `backbone.`
- keys prefixed with `module.backbone.`

If `checkpoint_path` is empty, the model will still build, but the ViT-B backbone will be randomly initialized.

### GastroNet ViT-S

Example:

```bash
cd /VisCom-HDD-1/HuaWei_Endo_Project/classification_project
python train.py --config configs/anatomy_gastronet_frozen.yaml
```

Or:

```bash
python train.py --config configs/disease_dinov2_frozen.yaml
```

Or:

```bash
python train.py --config configs/disease_dinov3_unfrozen.yaml
```

Or:

```bash
python train.py --config configs/anomalies_combined_gastronet_frozen.yaml
```

Or for Galar:

```bash
python train.py --config configs/galar_anatomy_resnet50_frozen.yaml
python train.py --config configs/galar_disease_dinov2_unfrozen.yaml
python train.py --config configs/galar_anatomy_image_gastronet_frozen.yaml
```

Training outputs are saved to:

```text
outputs/{task_name}/{model_name}/{frozen|unfrozen}/
```

Each run writes:

- `best.pth`
- `last.pth`
- `metrics.json`
- `train_log.csv`
- `run_config.json`

## Config Policy

Every config now follows the same setup:

- `loss_name: cross_entropy`
- `use_class_weight: true`
- fixed `train_json / val_json / test_json` inputs

And every task-backbone pair keeps only two comparison configs:

- `*_frozen.yaml`
- `*_unfrozen.yaml`

Meaning:

- `frozen`: freeze the backbone and train only the classification head
- `unfrozen`: finetune the whole model

## Evaluation

```bash
python eval.py \
  --config configs/disease_gastronet_frozen.yaml \
  --checkpoint outputs/disease_dataset/gastronet_vits/frozen/best.pth
```

## Recommended Experiment Order

1. `anatomy_resnet50_frozen.yaml`
2. `anatomy_resnet50_unfrozen.yaml`
3. `anatomy_dinov2_frozen.yaml`
4. `anatomy_dinov2_unfrozen.yaml`
5. `anatomy_dinov3_frozen.yaml`
6. `anatomy_dinov3_unfrozen.yaml`
7. `anatomy_gastronet_frozen.yaml`
8. `anatomy_gastronet_unfrozen.yaml`
9. `disease_resnet50_frozen.yaml`
10. `disease_resnet50_unfrozen.yaml`
11. `disease_dinov2_frozen.yaml`
12. `disease_dinov2_unfrozen.yaml`
13. `disease_dinov3_frozen.yaml`
14. `disease_dinov3_unfrozen.yaml`
15. `disease_gastronet_frozen.yaml`
16. `disease_gastronet_unfrozen.yaml`
17. `anomalies_combined_resnet50_frozen.yaml`
18. `anomalies_combined_resnet50_unfrozen.yaml`
19. `anomalies_combined_dinov2_frozen.yaml`
20. `anomalies_combined_dinov2_unfrozen.yaml`
21. `anomalies_combined_dinov3_frozen.yaml`
22. `anomalies_combined_dinov3_unfrozen.yaml`
23. `anomalies_combined_gastronet_frozen.yaml`
24. `anomalies_combined_gastronet_unfrozen.yaml`
## Notes

- `disease_dataset.json` already includes a downsampled `normal_clean_mucosa`.
- `classification_project/datasets/dataset_split_summary.json` records the generated split statistics.
- `use_class_weight: true` is enabled for every config.
- `DINOv3` configs support `checkpoint_branch`, which defaults to `teacher`.
- `DINOv3` frozen configs are only meaningful after you provide a real DINOv3 checkpoint path.
