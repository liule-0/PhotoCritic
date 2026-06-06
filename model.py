"""
Model definition for AVA aesthetic score regression.
Supports multiple backbones: ResNet50, EfficientNet, ConvNeXt.
Optimized for CPU inference with MKLDNN, channels_last, and optional JIT.
"""

import torch
import torch.nn as nn
import torchvision.models as models


# ============================================================
# 骨干网络注册表
# ============================================================

BACKBONE_REGISTRY = {
    "resnet50": {
        "builder": models.resnet50,
        "weights": models.ResNet50_Weights.IMAGENET1K_V2,  # V2 is better for ResNet50
        "in_features": 2048,
        "classifier_attr": "fc",
        "description": "ResNet50 (baseline, 25.6M params)",
    },
    "efficientnet_b0": {
        "builder": models.efficientnet_b0,
        "weights": models.EfficientNet_B0_Weights.IMAGENET1K_V1,
        "in_features": 1280,
        "classifier_attr": "classifier",
        "description": "EfficientNet-B0 (5.3M params, fast)",
    },
    "efficientnet_b1": {
        "builder": models.efficientnet_b1,
        "weights": models.EfficientNet_B1_Weights.IMAGENET1K_V1,
        "in_features": 1280,
        "classifier_attr": "classifier",
        "description": "EfficientNet-B1 (7.8M params)",
    },
    "efficientnet_b2": {
        "builder": models.efficientnet_b2,
        "weights": models.EfficientNet_B2_Weights.IMAGENET1K_V1,
        "in_features": 1408,
        "classifier_attr": "classifier",
        "description": "EfficientNet-B2 (9.2M params)",
    },
    "efficientnet_b3": {
        "builder": models.efficientnet_b3,
        "weights": models.EfficientNet_B3_Weights.IMAGENET1K_V1,
        "in_features": 1536,
        "classifier_attr": "classifier",
        "description": "EfficientNet-B3 (12M params, recommended)",
    },
    "efficientnet_b4": {
        "builder": models.efficientnet_b4,
        "weights": models.EfficientNet_B4_Weights.IMAGENET1K_V1,
        "in_features": 1792,
        "classifier_attr": "classifier",
        "description": "EfficientNet-B4 (19M params)",
    },
    "convnext_tiny": {
        "builder": models.convnext_tiny,
        "weights": models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1,
        "in_features": 768,
        "classifier_attr": "classifier",
        "description": "ConvNeXt-Tiny (28M params, modern CNN)",
    },
    "convnext_small": {
        "builder": models.convnext_small,
        "weights": models.ConvNeXt_Small_Weights.IMAGENET1K_V1,
        "in_features": 768,
        "classifier_attr": "classifier",
        "description": "ConvNeXt-Small (50M params)",
    },
    "convnext_base": {
        "builder": models.convnext_base,
        "weights": models.ConvNeXt_Base_Weights.IMAGENET1K_V1,
        "in_features": 1024,
        "classifier_attr": "classifier",
        "description": "ConvNeXt-Base (89M params, powerful)",
    },
}

# Default backbone (for backward compatibility)
DEFAULT_BACKBONE = "resnet50"


def list_available_backbones():
    """Return a formatted string of available backbones."""
    lines = ["Available backbones:"]
    for name, info in BACKBONE_REGISTRY.items():
        lines.append(f"  {name:24s} - {info['description']}")
    return "\n".join(lines)


# ============================================================
# 回归头（自定义全连接层）
# ============================================================

class RegressionHead(nn.Sequential):
    """Custom regression head for aesthetic score prediction.
    
    Uses BatchNorm between linear layers for faster convergence
    and better gradient flow, especially when backbone is frozen.
    """

    def __init__(self, in_features: int):
        super().__init__(
            nn.Flatten(),
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
        )


# ============================================================
# 统一美学评分模型
# ============================================================

class AestheticModel(nn.Module):
    """
    Unified aesthetic score prediction model with swappable backbones.

    Args:
        backbone_name: Name of the backbone architecture (see BACKBONE_REGISTRY).
        pretrained: Whether to load ImageNet-pretrained weights.
        freeze_backbone: Whether to freeze backbone parameters (only train head).

    The model outputs a single scalar representing the predicted mean
    aesthetic score (range ~[1, 10]).
    """

    def __init__(self, backbone_name=DEFAULT_BACKBONE, pretrained=True, freeze_backbone=False):
        super().__init__()

        if backbone_name not in BACKBONE_REGISTRY:
            raise ValueError(
                f"Unknown backbone '{backbone_name}'. "
                f"Available: {list(BACKBONE_REGISTRY.keys())}"
            )

        info = BACKBONE_REGISTRY[backbone_name]
        in_features = info["in_features"]
        classifier_attr = info["classifier_attr"]

        # Build backbone
        weights = info["weights"] if pretrained else None
        self.backbone = info["builder"](weights=weights)

        # Replace classifier with our regression head
        setattr(self.backbone, classifier_attr, RegressionHead(in_features))

        # Store the classifier attribute name for freeze/unfreeze
        self._classifier_attr = classifier_attr

        if freeze_backbone:
            self._apply_freeze()

        # Memory format flag (set by convert_to_channels_last)
        self._channels_last = False

    def _apply_freeze(self):
        """Freeze all backbone parameters except the regression head."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        # Unfreeze the regression head
        head = getattr(self.backbone, self._classifier_attr)
        for param in head.parameters():
            param.requires_grad = True

    def unfreeze_last_stages(self, num_stages=2):
        """
        Partially unfreeze the backbone: freeze early layers, train last stages + head.
        
        For ResNet50, stages are: conv1, layer1, layer2, layer3, layer4.
        With num_stages=2: freezes conv1..layer2, trains layer3..layer4 + head.
        With num_stages=1: freezes conv1..layer3, trains layer4 + head.
        With num_stages=4: freezes conv1..layer1, trains layer2..layer4 + head.
        
        Args:
            num_stages: Number of LAST stages to unfreeze (default=2, i.e. layer3+layer4).
                        Set to 0 to freeze everything (only head trains).
        """
        # First freeze everything
        for param in self.backbone.parameters():
            param.requires_grad = False
        
        # Unfreeze the regression head
        head = getattr(self.backbone, self._classifier_attr)
        for param in head.parameters():
            param.requires_grad = True
        
        # For ResNet/EfficientNet/ConvNeXt: unfreeze the last N named children
        # Named children in order: conv1, bn1, layer1, layer2, layer3, layer4, fc
        children = list(self.backbone.named_children())
        # Filter out the classifier itself (already unfrozen)
        backbone_children = [(n, m) for n, m in children if n != self._classifier_attr]
        
        # Unfreeze last `num_stages` backbone stages
        num_stages = min(num_stages, len(backbone_children))
        stages_to_unfreeze = backbone_children[-num_stages:] if num_stages > 0 else []
        for name, module in stages_to_unfreeze:
            for param in module.parameters():
                param.requires_grad = True
        
        unfrozen_names = [n for n, _ in stages_to_unfreeze]
        print(f"[Freeze] Frozen up to stage '{backbone_children[-num_stages-1][0] if num_stages < len(backbone_children) else 'none'}' "
              f"| Unfrozen stages: {unfrozen_names} + regression head")

    def forward(self, x):
        # If model is in channels_last format, ensure input matches
        if self._channels_last and not x.is_contiguous(memory_format=torch.channels_last):
            x = x.contiguous(memory_format=torch.channels_last)
        return self.backbone(x).squeeze(1)


# ============================================================
# CPU 优化
# ============================================================

def optimize_for_cpu(model: nn.Module, use_jit: bool = False):
    """
    Apply CPU-specific optimizations to the model.

    1. Enables MKLDNN (Intel Math Kernel Library for Deep Neural Networks)
    2. Converts to channels_last memory format (NHWC) for conv-net speedup
    3. Optionally JIT-scripts the model for fused graph execution

    Args:
        model: The model to optimize.
        use_jit: If True, apply torch.jit.script for additional speedup.

    Returns:
        Optimized model.
    """
    # Enable MKLDNN if available (Intel CPU optimization)
    if torch.backends.mkldnn.is_available():
        torch.backends.mkldnn.enabled = True
        print("[CPU Opt] MKLDNN enabled")

    # Convert to channels_last memory format (NHWC) — speeds up conv layers
    model = model.to(memory_format=torch.channels_last)
    model._channels_last = True
    print("[CPU Opt] Converted to channels_last memory format")

    # Optionally apply JIT scripting for fused kernel execution
    if use_jit:
        try:
            example_input = torch.randn(1, 3, 224, 224).contiguous(memory_format=torch.channels_last)
            model = torch.jit.script(model)
            # Run once to warm up
            model(example_input)
            print("[CPU Opt] JIT scripting applied")
        except Exception as e:
            print(f"[CPU Opt] JIT scripting failed (falling back to eager mode): {e}")

    return model


# ============================================================
# 工厂函数
# ============================================================

def create_model(backbone=DEFAULT_BACKBONE, pretrained=True, freeze_backbone=False, device="cpu"):
    """Create and move the model to the specified device.

    Args:
        backbone: Backbone architecture name (e.g., 'resnet50', 'efficientnet_b3', 'convnext_tiny').
        pretrained: Whether to load ImageNet-pretrained weights.
        freeze_backbone: Whether to freeze backbone parameters.
        device: Target device ('cpu' or 'cuda').

    Returns:
        AestheticModel instance on the specified device.
    """
    model = AestheticModel(
        backbone_name=backbone,
        pretrained=pretrained,
        freeze_backbone=freeze_backbone,
    )
    model = model.to(device)
    print(f"[Model] Created '{backbone}' on {device} "
          f"(pretrained={pretrained}, freeze_backbone={freeze_backbone})")
    return model
