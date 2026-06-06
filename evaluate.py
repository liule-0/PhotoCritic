"""
Evaluation script for AVA aesthetic score regression model.
Loads a trained model and evaluates on test set with detailed metrics + visualizations.
Optimized for CPU: MKLDNN, channels_last, inference_mode, tensor caching.
"""

import os
import argparse

import torch
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

from dataset import get_ava_data_loaders
from model import create_model, optimize_for_cpu


def setup_cpu():
    """Auto-configure PyTorch for optimal CPU performance during evaluation."""
    import multiprocessing
    cpu_count = multiprocessing.cpu_count()
    thread_count = max(1, cpu_count - 1)
    torch.set_num_threads(thread_count)
    if hasattr(torch, 'set_num_interop_threads'):
        try:
            torch.set_num_interop_threads(min(4, thread_count))
        except RuntimeError:
            pass
    device = torch.device("cpu")
    print(f"[CPU Opt] Using {thread_count}/{cpu_count} threads for compute")
    return device


@torch.inference_mode()  # faster than torch.no_grad() — disables view tracking too
def evaluate_model(model, loader, device, split="test"):
    """Run evaluation and return predictions, targets, and metrics."""
    from tqdm import tqdm

    model.eval()
    all_preds = []
    all_targets = []

    for batch in tqdm(loader, desc=f"Evaluating {split}", unit="batch"):
        if batch is None:
            continue  # skip entirely corrupted batch
        images, targets = batch
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        outputs = model(images)
        all_preds.append(outputs.cpu().numpy())
        all_targets.append(targets.cpu().numpy())

    all_preds = np.concatenate(all_preds)
    all_targets = np.concatenate(all_targets)

    # Regression metrics
    mae = np.mean(np.abs(all_preds - all_targets))
    rmse = np.sqrt(np.mean((all_preds - all_targets) ** 2))

    # PLCC
    pred_mean = np.mean(all_preds)
    target_mean = np.mean(all_targets)
    numerator = np.sum((all_preds - pred_mean) * (all_targets - target_mean))
    denom = np.sqrt(np.sum((all_preds - pred_mean) ** 2) * np.sum((all_targets - target_mean) ** 2))
    plcc = numerator / denom if denom > 0 else 0.0

    # SRCC
    srcc, _ = spearmanr(all_preds, all_targets)

    return all_preds, all_targets, {
        "mae": mae,
        "rmse": rmse,
        "plcc": plcc,
        "srcc": srcc,
    }


def plot_scatter(preds, targets, save_path):
    """Scatter plot: predicted vs ground truth."""
    plt.figure(figsize=(8, 6))
    plt.scatter(targets, preds, alpha=0.3, s=2, c="#2196F3")
    plt.plot([1, 10], [1, 10], "r--", linewidth=1.5, label="Perfect Prediction")
    plt.xlabel("Ground Truth Mean Score", fontsize=12)
    plt.ylabel("Predicted Mean Score", fontsize=12)
    plt.title("Predicted vs Ground Truth Aesthetic Scores", fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Scatter plot saved to {save_path}")
    plt.close()


def plot_error_distribution(preds, targets, save_path):
    """Histogram of prediction errors."""
    errors = preds - targets
    plt.figure(figsize=(8, 5))
    plt.hist(errors, bins=80, alpha=0.7, color="#4CAF50", edgecolor="white", linewidth=0.5)
    plt.axvline(0, color="red", linestyle="--", linewidth=1.5)
    plt.xlabel("Prediction Error (Predicted - Ground Truth)", fontsize=12)
    plt.ylabel("Frequency", fontsize=12)
    plt.title("Distribution of Prediction Errors", fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Error distribution saved to {save_path}")
    plt.close()


def run_evaluation(
    checkpoint,
    batch_size=64,
    num_workers=0,
    cache_size=2000,
    output_dir="evaluation",
    backbone="resnet50",
):
    """
    Core evaluation logic. Can be called directly from main.py.

    Args:
        checkpoint: Path to model checkpoint (.pth). If None, auto-selects the latest
                    checkpoint from the "outputs" directory.
        batch_size: Batch size for evaluation.
        num_workers: Data loading workers.
        cache_size: Tensor cache size for val/test data.
        output_dir: Directory for metrics and plots.
    """
    if checkpoint is None:
        base_dir = os.path.dirname(__file__)
        search_dirs = [os.path.join(base_dir, d) for d in ("checkpoints", "outputs")]
        pth_files = []
        for ckpt_dir in search_dirs:
            pth_files.extend(
                sorted(
                    [os.path.join(root, f) for root, _, files in os.walk(ckpt_dir) for f in files if f.endswith(".pth")],
                    key=os.path.getmtime, reverse=True
                )
            )
        if not pth_files:
            raise FileNotFoundError(
                "No --checkpoint specified and no .pth files found under checkpoints/ or outputs/. "
                "Please provide --checkpoint explicitly."
            )
        checkpoint = pth_files[0]
        print(f"Auto-selected checkpoint: {checkpoint}")
    # ========== Device setup ==========
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using device: {device}")
        use_cpu_opt = False
    else:
        device = setup_cpu()
        use_cpu_opt = True

    os.makedirs(output_dir, exist_ok=True)

    # ========== Load data ==========
    print("Loading data...")
    _, _, test_loader = get_ava_data_loaders(
        batch_size=batch_size,
        num_workers=num_workers,
        cache_size=cache_size,
    )

    # ========== Load model ==========
    print("Loading model...")
    model = create_model(backbone=backbone, pretrained=False, device=device)
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)

    if "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"Loaded checkpoint from epoch {ckpt.get('epoch', '?')}")
    else:
        model.load_state_dict(ckpt)

    if use_cpu_opt:
        model = optimize_for_cpu(model, use_jit=False)

    # ========== Evaluate ==========
    print("Evaluating on test set...")
    preds, targets, metrics = evaluate_model(model, test_loader, device)

    print(f"\n{'='*50}")
    print("Test Set Results")
    print(f"{'='*50}")
    print(f"  MAE : {metrics['mae']:.4f}")
    print(f"  RMSE: {metrics['rmse']:.4f}")
    print(f"  PLCC: {metrics['plcc']:.4f}")
    print(f"  SRCC: {metrics['srcc']:.4f}")
    print(f"{'='*50}")

    # Save metrics
    metrics_path = os.path.join(output_dir, "test_metrics.txt")
    with open(metrics_path, "w") as f:
        for key, value in metrics.items():
            f.write(f"{key}: {value:.6f}\n")
    print(f"Metrics saved to {metrics_path}")

    # Generate plots
    plot_scatter(preds, targets, os.path.join(output_dir, "scatter_plot.png"))
    plot_error_distribution(preds, targets, os.path.join(output_dir, "error_distribution.png"))

    print("Evaluation complete!")


def main():
    parser = argparse.ArgumentParser(description="Evaluate AVA aesthetic regression model")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to model checkpoint (.pth). Will use latest checkpoint from outputs/ if not specified.")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--cache-size", type=int, default=2000)
    parser.add_argument("--output-dir", type=str, default="evaluation")
    parser.add_argument("--backbone", type=str, default="resnet50",
                        help="Backbone architecture (resnet50, efficientnet_b3, convnext_tiny, etc.)")
    args = parser.parse_args()

    run_evaluation(
        checkpoint=args.checkpoint,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        cache_size=args.cache_size,
        output_dir=args.output_dir,
        backbone=args.backbone,
    )


if __name__ == "__main__":
    main()
