
import os
import sys
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from torchvision import transforms


# ============================================================
# 工具函数
# ============================================================

def get_device():
    """获取可用设备（CUDA / CPU）。"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] {device}")
    return device


def load_model_from_checkpoint(checkpoint_path, device, backbone="resnet50"):
    """
    从 checkpoint 加载指定骨干网络的模型。
    兼容 train.py 保存的完整 checkpoint 和纯 state_dict 两种格式。
    """
    from model import create_model

    model = create_model(backbone=backbone, pretrained=False, device=device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
        epoch = checkpoint.get("epoch", "?")
        print(f"[Checkpoint] Loaded from {checkpoint_path} (epoch {epoch})")
    else:
        model.load_state_dict(checkpoint)
        print(f"[Checkpoint] Loaded state_dict from {checkpoint_path}")

    model.eval()
    return model


# ============================================================
# 标准图像预处理（与训练 / 评估保持一致）
# ============================================================

def get_eval_transform():
    """评估 / 预测时使用的图像变换：Resize(256) + CenterCrop(224) + Normalize."""
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


# ============================================================
# 子命令 1: train
# ============================================================

def register_train_subparser(subparsers):
    parser = subparsers.add_parser("train", help="Train the model")
    parser.add_argument("--batch-size", type=int, default=32,
                        help="Batch size (CPU: 16-32, GPU: 64+)")
    parser.add_argument("--epochs", type=int, default=30, help="Number of epochs (default: 30)")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-5, help="Weight decay")
    parser.add_argument("--num-workers", type=int, default=0,
                        help="Data loading workers (CPU: 2-4 recommended)")
    freeze_group = parser.add_mutually_exclusive_group()
    freeze_group.add_argument("--freeze-backbone", action="store_true", default=None,
                              help="Freeze backbone layers (default on CPU)")
    freeze_group.add_argument("--no-freeze-backbone", action="store_true", default=None,
                              help="Train full model (do not freeze backbone)")
    parser.add_argument("--output-dir", type=str, default="checkpoints", help="Model save directory")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint path")
    parser.add_argument("--accumulation-steps", type=int, default=2,
                        help="Gradient accumulation steps (effective batch = batch_size * steps)")
    parser.add_argument("--cache-size", type=int, default=2000,
                        help="Image cache size in memory (0 = no cache)")
    parser.add_argument("--backbone", type=str, default="resnet50",
                        help="Backbone architecture: resnet50, efficientnet_b3, convnext_tiny, etc.")
    parser.add_argument("--warmup-epochs", type=int, default=3,
                        help="Number of linear warmup epochs (default: 3)")
    parser.add_argument("--patience", type=int, default=20,
                        help="Early stopping patience (default: 20)")
    parser.add_argument("--min-epochs", type=int, default=10,
                        help="Minimum epochs before early stopping triggers (default: 10)")
    return parser


def run_train(args):
    """直接调用 train.run_training()，不走 sys.argv。"""
    import train
    train.run_training(batch_size=args.batch_size, epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay,
                       num_workers=args.num_workers, freeze_backbone=args.freeze_backbone,
                       no_freeze_backbone=args.no_freeze_backbone, output_dir=args.output_dir, resume=args.resume,
                       accumulation_steps=args.accumulation_steps, cache_size=args.cache_size, backbone=args.backbone,
                       warmup_epochs=args.warmup_epochs, patience=args.patience, min_epochs=args.min_epochs)


# ============================================================
# 子命令 2: evaluate
# ============================================================

def register_evaluate_subparser(subparsers):
    parser = subparsers.add_parser("evaluate", help="Evaluate the model")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--num-workers", type=int, default=0, help="Data loading workers")
    parser.add_argument("--cache-size", type=int, default=2000,
                        help="Tensor cache size for val/test (multi-epoch speedup)")
    parser.add_argument("--output-dir", type=str, default="evaluation", help="Output directory for results")
    parser.add_argument("--backbone", type=str, default="resnet50",
                        help="Backbone architecture: resnet50, efficientnet_b3, convnext_tiny, etc.")
    return parser


def run_evaluate(args):
    """直接调用 evaluate.run_evaluation()，不走 sys.argv。"""
    import evaluate
    evaluate.run_evaluation(
        checkpoint=args.checkpoint,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        cache_size=args.cache_size,
        output_dir=args.output_dir,
        backbone=args.backbone,
    )


# ============================================================
# 子命令 3: predict（单图推理）
# ============================================================

def register_predict_subparser(subparsers):
    parser = subparsers.add_parser("predict", help="Predict aesthetic score for a single image")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument("--output", type=str, default=None, help="Path to save prediction result (optional)")
    parser.add_argument("--backbone", type=str, default="resnet50",
                        help="Backbone architecture (must match training)")
    return parser


@torch.inference_mode()
def run_predict(args):
    """
    对单张图片进行推理，输出预测的美学评分。
    评分范围与 AVA 数据集一致，归一化后映射回 [1, 10]。
    """
    device = get_device()

    # CPU 优化：MKLDNN + channels_last
    if device.type == "cpu":
        from model import optimize_for_cpu
        import multiprocessing
        torch.set_num_threads(max(1, multiprocessing.cpu_count() - 1))

    model = load_model_from_checkpoint(args.checkpoint, device, backbone=args.backbone)
    if device.type == "cpu":
        model = optimize_for_cpu(model, use_jit=False)
    transform = get_eval_transform()

    image_path = Path(args.image)
    if not image_path.exists():
        print(f"[Error] 图片不存在: {image_path}")
        sys.exit(1)

    # 加载并预处理图片
    image = Image.open(image_path).convert("RGB")
    input_tensor = transform(image).unsqueeze(0).to(device)  # [1, 3, 224, 224]

    # 推理
    pred_score = model(input_tensor).item()  # 模型直接输出 [1, 10] 范围的美学评分（训练目标为 CSV 中的 mean_score）

    # 训练时 mean_score 来自 CSV 原始值 [1, 10]，所以预测值也在 [1, 10] 范围
    print(f"\n{'='*45}")
    print(f"  图片: {image_path.name}")
    print(f"  美学评分: {pred_score:.4f}  (范围 1.0 - 10.0)")
    print(f"{'='*45}\n")

    # 可选：保存结果到文件
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(f"image: {image_path.resolve()}\n")
            f.write(f"aesthetic_score: {pred_score:.4f}\n")
        print(f"[Output] 结果已保存至 {output_path}")


# ============================================================
# 子命令 4: predict-batch（批量推理）
# ============================================================

def register_predict_batch_subparser(subparsers):
    parser = subparsers.add_parser("predict-batch", help="Predict aesthetic scores for multiple images")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--image-dir", type=str, default=None,
                        help="Directory of images (all jpg/png will be processed)")
    parser.add_argument("--image-list", type=str, default=None,
                        help="Image list file (one path per line)")
    parser.add_argument("--output", type=str, default="batch_predictions.txt", help="Output file")
    parser.add_argument("--batch-size", type=int, default=32, help="Inference batch size")
    parser.add_argument("--backbone", type=str, default="resnet50",
                        help="Backbone architecture (must match training)")
    return parser


@torch.inference_mode()
def run_predict_batch(args):
    """
    批量推理：支持从目录或文件列表读取图片，输出所有预测结果。
    """
    device = get_device()

    # CPU 优化：MKLDNN + channels_last
    if device.type == "cpu":
        from model import optimize_for_cpu
        import multiprocessing
        torch.set_num_threads(max(1, multiprocessing.cpu_count() - 1))

    model = load_model_from_checkpoint(args.checkpoint, device, backbone=args.backbone)
    if device.type == "cpu":
        model = optimize_for_cpu(model, use_jit=False)
    transform = get_eval_transform()

    # 收集图片路径
    image_paths = []
    if args.image_dir:
        img_dir = Path(args.image_dir)
        if not img_dir.is_dir():
            print(f"[Error] 目录不存在: {img_dir}")
            sys.exit(1)
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"):
            image_paths.extend(sorted(img_dir.glob(ext)))
        print(f"[Batch] 从目录 {img_dir} 找到 {len(image_paths)} 张图片")

    if args.image_list:
        list_path = Path(args.image_list)
        if not list_path.exists():
            print(f"[Error] 文件列表不存在: {list_path}")
            sys.exit(1)
        with open(list_path, "r") as f:
            for line in f:
                line = line.strip()
                if line:
                    image_paths.append(Path(line))

    if not image_paths:
        print("[Error] 未找到任何图片，请提供 --image-dir 或 --image-list")
        sys.exit(1)

    # 去重并保持顺序
    seen = set()
    unique_paths = []
    for p in image_paths:
        if p.resolve() not in seen:
            seen.add(p.resolve())
            unique_paths.append(p)
    image_paths = unique_paths

    print(f"[Batch] 待处理图片总数: {len(image_paths)}")

    # 分批推理
    results = []  # [(path_str, score), ...]
    for i in range(0, len(image_paths), args.batch_size):
        batch_paths = image_paths[i:i + args.batch_size]
        batch_tensors = []

        for img_path in batch_paths:
            try:
                image = Image.open(img_path).convert("RGB")
                tensor = transform(image)
                batch_tensors.append(tensor)
            except Exception as e:
                print(f"[Warn] 跳过 {img_path}: {e}")
                continue

        if not batch_tensors:
            continue

        batch_input = torch.stack(batch_tensors).to(device)
        preds = model(batch_input).cpu().numpy()

        for img_path, score in zip(batch_paths, preds):
            results.append((str(img_path.resolve()), float(score)))

        print(f"[Batch] 进度 {min(i + args.batch_size, len(image_paths))}/{len(image_paths)}")

    # 输出结果
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(f"{'Image Path':<80} {'Score':>8}\n")
        f.write("=" * 90 + "\n")
        for path_str, score in results:
            f.write(f"{path_str:<80} {score:>8.4f}\n")

    print(f"\n[Batch] 完成！共处理 {len(results)} 张图片")
    print(f"[Batch] 结果已保存至 {output_path}")
    print(f"\n{'='*50}")
    print(f"  平均评分: {np.mean([s for _, s in results]):.4f}")
    print(f"  最高评分: {np.max([s for _, s in results]):.4f}")
    print(f"  最低评分: {np.min([s for _, s in results]):.4f}")
    print(f"{'='*50}")


# ============================================================
# 主入口
# ============================================================

def _pause_if_interactive():
    """交互式运行时暂停（防双击一闪而过），非交互时自动跳过。"""
    if sys.stdin is not None and sys.stdin.isatty():
        try:
            if sys.platform == "win32":
                os.system("pause")
            else:
                input("按 Enter 键退出...")
        except (EOFError, KeyboardInterrupt):
            pass


def main():
    parser = argparse.ArgumentParser(
        description="PhotoCritic - Aesthetic Score Predictor (AVA + ResNet50/EfficientNet/ConvNeXt)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  # Train with EfficientNet-B3 (CPU)
  python main.py train --backbone efficientnet_b3 --epochs 10 --batch-size 16 --accumulation-steps 2

  # Train with ConvNeXt-Tiny (GPU)
  python main.py train --backbone convnext_tiny --epochs 20 --batch-size 64 --no-freeze-backbone --lr 5e-5

  # Evaluate
  python main.py evaluate --checkpoint checkpoints/best_model.pth --backbone efficientnet_b3

  # Single image prediction
  python main.py predict --checkpoint checkpoints/best_model.pth --backbone resnet50 --image my_photo.jpg

  # Batch prediction
  python main.py predict-batch --checkpoint checkpoints/best_model.pth --backbone resnet50 --image-dir ./test_photos
        """,
    )

    subparsers = parser.add_subparsers(dest="command", title="Available Commands", metavar="")

    register_train_subparser(subparsers)
    register_evaluate_subparser(subparsers)
    register_predict_subparser(subparsers)
    register_predict_batch_subparser(subparsers)

    args = parser.parse_args()

    if args.command == "train":
        run_train(args)
    elif args.command == "evaluate":
        run_evaluate(args)
    elif args.command == "predict":
        run_predict(args)
    elif args.command == "predict-batch":
        run_predict_batch(args)
    else:
        parser.print_help()
        _pause_if_interactive()


if __name__ == "__main__":
    main()


