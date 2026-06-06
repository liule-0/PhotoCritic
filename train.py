"""
Training script for AVA aesthetic score regression with ResNet50.
Optimized for CPU: MKLDNN, channels_last, gradient accumulation, multi-threading.
"""

import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from tqdm import tqdm

from dataset import get_ava_data_loaders
from model import create_model, optimize_for_cpu

# ---------- Safe import for scipy (SRCC) ----------
try:
    from scipy.stats import spearmanr
except ImportError:
    spearmanr = None
    print("[Warning] scipy not installed, SRCC will be set to 0.0")


# ---------- CPU optimization ----------
def setup_cpu():
    """
    Auto-configure PyTorch for optimal CPU performance.

    - Sets thread count to match physical cores
    - Enables MKLDNN
    - Returns the compute device
    """
    import multiprocessing
    cpu_count = multiprocessing.cpu_count()
    # Use all but 1 core to leave room for data loading
    thread_count = max(1, cpu_count - 1)

    torch.set_num_threads(thread_count)
    if hasattr(torch, 'set_num_interop_threads'):
        try:
            torch.set_num_interop_threads(min(4, thread_count))
        except RuntimeError:
            pass  # already set

    device = torch.device("cpu")
    print(f"[CPU Opt] Using {thread_count}/{cpu_count} threads for compute")
    return device


# ---------- Training utilities ----------
def train_epoch(model, loader, criterion, optimizer, device, epoch,
                accumulation_steps=1):
    """
    Train for one epoch with optional gradient accumulation.

    Gradient accumulation allows larger effective batch sizes on CPU
    without OOM: effective_batch = batch_size * accumulation_steps.
    """
    model.train()
    total_loss = 0.0
    num_batches = len(loader)
    if num_batches == 0:
        print(f"[Warning] No batches in loader for epoch {epoch}. Skipping.")
        return 0.0

    optimizer.zero_grad()
    pbar = tqdm(loader, desc=f"Train Epoch {epoch}", leave=False)
    batch_idx = 0
    for batch_idx, batch in enumerate(pbar, 1):
        if batch is None:
            continue  # skip entirely corrupted batch
        images, targets = batch
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        outputs = model(images)
        loss = criterion(outputs, targets)
        loss = loss / accumulation_steps  # normalize for accumulation
        loss.backward()

        # Step optimizer every accumulation_steps batches
        if batch_idx % accumulation_steps == 0:
            optimizer.step()
            optimizer.zero_grad()

        total_loss += loss.item() * accumulation_steps
        pbar.set_postfix({"loss": f"{loss.item() * accumulation_steps:.4f}"})

    # Handle remaining gradients if accumulation doesn't divide evenly
    if batch_idx % accumulation_steps != 0:
        optimizer.step()
        optimizer.zero_grad()

    return total_loss / num_batches


@torch.inference_mode()
def evaluate(model, loader, criterion, device, split="val"):
    """Evaluate the model on a validation/test split."""
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_targets = []

    pbar = tqdm(loader, desc=f"{split.capitalize()} Eval", leave=False)
    for batch in pbar:
        if batch is None:
            continue
        images, targets = batch
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        outputs = model(images)
        loss = criterion(outputs, targets)

        total_loss += loss.item()
        all_preds.append(outputs.cpu().numpy())
        all_targets.append(targets.cpu().numpy())

    avg_loss = total_loss / len(loader)
    all_preds = np.concatenate(all_preds)
    all_targets = np.concatenate(all_targets)

    # Regression metrics
    mae = np.mean(np.abs(all_preds - all_targets))
    rmse = np.sqrt(np.mean((all_preds - all_targets) ** 2))

    # PLCC
    pred_mean = np.mean(all_preds)
    target_mean = np.mean(all_targets)
    numerator = np.sum((all_preds - pred_mean) * (all_targets - target_mean))
    denom = np.sqrt(np.sum((all_preds - pred_mean) ** 2) *
                    np.sum((all_targets - target_mean) ** 2))
    plcc = numerator / denom if denom > 0 else 0.0

    # SRCC
    if spearmanr is not None:
        srcc, _ = spearmanr(all_preds, all_targets)
    else:
        srcc = 0.0

    return avg_loss, mae, rmse, plcc, srcc


def safe_freeze_backbone(model, freeze_choice, use_cpu_opt):
    """
    Safely apply freeze/unfreeze strategies. Handles missing methods.
    """
    if freeze_choice == "unfreeze_all":
        print("[Freeze] Full model training (--no-freeze-backbone)")
        # all parameters already trainable by default
        return
    elif freeze_choice == "freeze_all":
        print("[Freeze] Full backbone frozen (--freeze-backbone): only regression head trains")
        if hasattr(model, '_apply_freeze'):
            model._apply_freeze()
        else:
            # Manual freeze: freeze everything, then unfreeze last layer(s)
            for param in model.parameters():
                param.requires_grad = False
            # Try to find classification/regression head
            if hasattr(model, 'fc'):
                for param in model.fc.parameters():
                    param.requires_grad = True
            elif hasattr(model, 'classifier'):
                for param in model.classifier.parameters():
                    param.requires_grad = True
            else:
                # Unfreeze last two layers (common in ResNet)
                for name, param in model.named_parameters():
                    if 'fc' in name or 'head' in name or 'classifier' in name:
                        param.requires_grad = True
    elif use_cpu_opt and freeze_choice is None:
        print("[Freeze] CPU default: freeze early layers, train last 2 stages (layer3+layer4) + head")
        if hasattr(model, 'unfreeze_last_stages'):
            model.unfreeze_last_stages(num_stages=2)
        else:
            # Manual: unfreeze layers containing 'layer3', 'layer4', 'fc'
            for name, param in model.named_parameters():
                if 'layer3' in name or 'layer4' in name or 'fc' in name or 'head' in name:
                    param.requires_grad = True
                else:
                    param.requires_grad = False


# ---------- Main training routine ----------
def run_training(
        batch_size: int = 32,
        epochs: int = 30,
        lr: float = 1e-4,
        weight_decay: float = 1e-5,
        num_workers: int = 0,
        freeze_backbone: bool | None = None,
        no_freeze_backbone: bool | None = None,
        output_dir: str = "checkpoints",
        resume: str | None = None,
        accumulation_steps: int = 2,
        cache_size: int = 2000,
        backbone: str = "resnet50",
        warmup_epochs: int = 3,
        patience: int = 20,
        min_epochs: int = 10,

) -> None:
    """
    Core training logic. Can be called directly from main.py
    without going through argparse / sys.argv.
    """
    # ========== Device setup ==========
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using device: {device}")
        use_cpu_opt = False
    else:
        device = setup_cpu()
        use_cpu_opt = True

    # ========== Output directory ==========
    os.makedirs(output_dir, exist_ok=True)

    # ========== Data loaders ==========
    print("Loading data...")
    train_loader, val_loader, test_loader = get_ava_data_loaders(
        batch_size=batch_size,
        num_workers=num_workers,
        cache_size=cache_size,
    )

    # Validate data loaders
    if train_loader is None or val_loader is None or test_loader is None:
        raise RuntimeError("DataLoader creation failed. Check dataset configuration.")
    if len(train_loader) == 0:
        raise RuntimeError("Training set is empty. Verify dataset path and AVA file.")
    if len(val_loader) == 0:
        raise RuntimeError("Validation set is empty.")
    if len(test_loader) == 0:
        raise RuntimeError("Test set is empty.")

    # ========== Model ==========
    print("Creating model...")
    model = create_model(
        backbone=backbone,
        pretrained=True,
        freeze_backbone=False,  # We'll apply freeze/unfreeze manually below
        device=device,
    )

    # Determine freeze strategy
    if no_freeze_backbone:
        freeze_choice = "unfreeze_all"
    elif freeze_backbone:
        freeze_choice = "freeze_all"
    else:
        freeze_choice = None  # auto (CPU default if use_cpu_opt)
    safe_freeze_backbone(model, freeze_choice, use_cpu_opt)

    if use_cpu_opt:
        model = optimize_for_cpu(model, use_jit=False)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}  "
          f"({100 * trainable_params / total_params:.1f}% of total)")

    # ========== Loss, optimizer, scheduler ==========
    criterion = nn.MSELoss()
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
        weight_decay=weight_decay,
    )

    # Warmup + Cosine Annealing scheduler
    warmup_epochs = min(warmup_epochs, epochs // 5)
    cosine_epochs = epochs - warmup_epochs
    if warmup_epochs > 0 and cosine_epochs > 0:
        warmup_scheduler = LinearLR(optimizer, start_factor=0.1, total_iters=warmup_epochs)
        cosine_scheduler = CosineAnnealingLR(optimizer, T_max=cosine_epochs)
        scheduler = SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[warmup_epochs],
        )
        print(f"[LR] Warmup: {warmup_epochs} epochs linear → Cosine: {cosine_epochs} epochs")
    else:
        scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
        print(f"[LR] CosineAnnealing: {epochs} epochs (no warmup)")

    start_epoch = 1
    best_val_loss = float("inf")
    best_epoch = 0
    early_stop_counter = 0
    early_stop_patience = patience

    # ========== Resume from checkpoint (safe) ==========
    if resume:
        try:
            checkpoint = torch.load(resume, map_location=device, weights_only=False)
            model.load_state_dict(checkpoint["model_state_dict"])
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            start_epoch = checkpoint.get("epoch", 0) + 1
            best_val_loss = checkpoint.get("best_val_loss", float("inf"))
            print(f"Resumed from {resume} (epoch {start_epoch - 1})")
        except (FileNotFoundError, KeyError, RuntimeError) as e:
            print(f"[Warning] Failed to load checkpoint: {e}. Starting from scratch.")

    # ========== Training loop ==========
    effective_batch = batch_size * accumulation_steps
    print(f"\n{'=' * 60}")
    print(f"Starting training: {epochs} epochs")
    print(f"  Batch size: {batch_size}  |  Accumulation steps: {accumulation_steps}")
    print(f"  Effective batch size: {effective_batch}")
    print(f"{'=' * 60}")

    for epoch in range(start_epoch, start_epoch + epochs):
        epoch_start = time.time()

        train_loss = train_epoch(
            model, train_loader, criterion, optimizer, device, epoch,
            accumulation_steps=accumulation_steps,
        )
        val_loss, val_mae, val_rmse, val_plcc, val_srcc = evaluate(
            model, val_loader, criterion, device, "val"
        )

        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]
        epoch_time = time.time() - epoch_start

        print(f"\nEpoch {epoch}/{start_epoch + epochs - 1} "
              f"| Time: {epoch_time:.1f}s "
              f"| LR: {current_lr:.2e}")
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Val   Loss: {val_loss:.4f} | MAE: {val_mae:.4f} "
              f"| RMSE: {val_rmse:.4f} | PLCC: {val_plcc:.4f} | SRCC: {val_srcc:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            early_stop_counter = 0
            checkpoint_path = os.path.join(output_dir, "best_model.pth")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_loss": best_val_loss,
                "val_mae": val_mae,
                "val_plcc": val_plcc,
                "val_srcc": val_srcc,
            }, checkpoint_path)
            print(f"  [OK] Saved best model to {checkpoint_path}")
        else:
            early_stop_counter += 1
            if early_stop_counter >= early_stop_patience and epoch >= min_epochs:
                print(f"\n[Early Stopping] Val loss did not improve for {early_stop_patience} epochs. "
                      f"Stopping at epoch {epoch} (best was epoch {best_epoch}, loss={best_val_loss:.4f})")
                break

