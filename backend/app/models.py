from pathlib import Path

import timm
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"

GRADE_LABELS = {
    0: "No DR",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
    4: "Proliferative DR",
}

# CORAL was trained after the notebook switched the data loaders to 384 px,
# so its checkpoint is evaluated at that resolution.
MODEL_REGISTRY = {
    "baseline_224": {
        "filename": "retinaguard_baseline_224_corrected.pth",
        "architecture": "classification",
        "input_size": 224,
        "dr_outputs": 5,
        "label": "Corrected baseline, 224 px",
        "validation_qwk": 0.8926,
        "default": True,
    },
    "exp01_384": {
        "filename": "retinaguard_exp01_384.pth",
        "architecture": "classification",
        "input_size": 384,
        "dr_outputs": 5,
        "label": "Experiment 01, 384 px",
        "validation_qwk": 0.8881,
        "default": False,
    },
    "exp02_coral": {
        "filename": "retinaguard_exp02_coral.pth",
        "architecture": "coral",
        "input_size": 384,
        "dr_outputs": 4,
        "label": "Experiment 02, CORAL",
        "validation_qwk": 0.8949,
        "default": False,
    },
}

DEFAULT_MODEL = "baseline_224"


class RetinaGuardModel(nn.Module):
    """EfficientNet-B0 with a 5-class DR head and a secondary abnormality head."""

    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model("efficientnet_b0", pretrained=False, num_classes=0)
        nf = self.backbone.num_features
        self.dr_head = nn.Linear(nf, 5)
        self.other_head = nn.Linear(nf, 1)

    def forward(self, x):
        features = self.backbone(x)
        return self.dr_head(features), self.other_head(features)


class RetinaGuardCORAL(nn.Module):
    """EfficientNet-B0 with 4 cumulative CORAL logits and a secondary abnormality head."""

    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model("efficientnet_b0", pretrained=False, num_classes=0)
        nf = self.backbone.num_features
        self.dr_head = nn.Linear(nf, 4)
        self.other_head = nn.Linear(nf, 1)

    def forward(self, x):
        features = self.backbone(x)
        return self.dr_head(features), self.other_head(features)


def build_model(architecture: str) -> nn.Module:
    if architecture == "coral":
        return RetinaGuardCORAL()
    if architecture == "classification":
        return RetinaGuardModel()
    raise ValueError(f"Unknown architecture: {architecture}")


def load_checkpoint(model_id: str, device: torch.device) -> nn.Module:
    spec = MODEL_REGISTRY[model_id]
    path = CHECKPOINT_DIR / spec["filename"]
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    model = build_model(spec["architecture"])
    state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=True)

    head_outputs = model.dr_head.out_features
    if head_outputs != spec["dr_outputs"]:
        raise RuntimeError(
            f"{spec['filename']} has {head_outputs} DR outputs, expected {spec['dr_outputs']}"
        )

    model.to(device)
    model.eval()
    return model
