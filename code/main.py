"""
Train and evaluate MLP, VGG16, ResNet-50 and EfficientNet-B0 on EuroSAT.

Files needed in the same folder:
    dataset.py  -> create_dataloaders, DATASET_BASE_PATH
    models.py   -> get_model, MODEL_NAMES, DISPLAY_NAMES

All models share exactly the same hyperparameters, data split and seed.

Outputs:
    checkpoints/<model>.pt                 final weights + metadata (see save_checkpoint)
    results/training_history.csv           loss / accuracy for every epoch
    results/training_summary.csv           final metrics for every model
    results/report_<model>.txt             per-class precision / recall / F1
    results/*.png                          charts

Run from the project root:
    python code/main.py
(Change the settings in the CONFIG section below.)
"""

import csv
import os
import random
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score)

from dataset import DATASET_BASE_PATH, IMAGENET_MEAN, IMAGENET_STD, create_dataloaders
from models import DISPLAY_NAMES, get_model

MODELS_TO_TRAIN = ["mlp", "vgg16", "resnet50", "efficientnet_b0"]

# Shared by every model -> fair comparison
IMG_SIZE = 64
BATCH_SIZE = 128
EPOCHS = 20
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4

PRETRAINED = True         
FREEZE_BACKBONE = False
USE_AMP = True
NUM_WORKERS = 2
SEED = 42

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT_DIR = "results"
CKPT_DIR = "checkpoints"

COLORS = {"mlp": "#2a78d6", "vgg16": "#eb6834", "resnet50": "#1baf7a", "efficientnet_b0": "#eda100"}
INK, INK_2, AXIS, GRID, SURFACE = "#0b0b0b", "#52514e", "#c3c2b7", "#e1e0d9", "#fcfcfb"
BLUE_RAMP = ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"]

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def hyperparameters():
    return {"img_size": IMG_SIZE, "batch_size": BATCH_SIZE, "epochs": EPOCHS,
            "lr": LEARNING_RATE, "weight_decay": WEIGHT_DECAY, "optimizer": "AdamW",
            "scheduler": "CosineAnnealingLR", "pretrained": PRETRAINED,
            "freeze_backbone": FREEZE_BACKBONE, "amp": USE_AMP, "seed": SEED}

def save_checkpoint(model, name, classes, summary, path):
    """Weights plus everything needed to rebuild and use the model later:
        ckpt = torch.load(path)
        model = get_model(ckpt["model_name"], num_classes=len(ckpt["classes"]),
                          pretrained=False, input_size=ckpt["img_size"])
        model.load_state_dict(ckpt["state_dict"])
    """
    torch.save({
        "model_name": name,
        "state_dict": model.state_dict(),
        "classes": classes,
        "img_size": IMG_SIZE,
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "hyperparameters": hyperparameters(),
        "metrics": {"test_accuracy": summary["test_accuracy"], "macro_f1": summary["macro_f1"]},
    }, path)

def train_one_epoch(model, loader, criterion, optimizer, scaler, device, use_amp):
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * labels.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        n += labels.size(0)
    return total_loss / n, correct / n

@torch.inference_mode()
def evaluate(model, loader, criterion, device, use_amp):
    model.eval()
    total_loss, n = 0.0, 0
    y_true, y_pred = [], []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            outputs = model(images)
            loss = criterion(outputs, labels)
        total_loss += loss.item() * labels.size(0)
        n += labels.size(0)
        y_true.append(labels.cpu())
        y_pred.append(outputs.argmax(dim=1).cpu())
    y_true = torch.cat(y_true).numpy()
    y_pred = torch.cat(y_pred).numpy()
    return total_loss / n, accuracy_score(y_true, y_pred), y_true, y_pred


def train_model(name, train_loader, test_loader, classes, device):
    use_amp = USE_AMP and device.type == "cuda"
    model = get_model(name, num_classes=len(classes), pretrained=PRETRAINED,
                      freeze_backbone=FREEZE_BACKBONE, input_size=IMG_SIZE).to(device)

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in model.parameters())

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(trainable, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    print(f"\n=== {DISPLAY_NAMES[name]} | {IMG_SIZE}x{IMG_SIZE} | "
          f"params {n_total/1e6:.2f}M (trainable {n_trainable/1e6:.2f}M) ===")

    history = []
    start = time.time()
    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion,
                                          optimizer, scaler, device, use_amp)
        te_loss, te_acc, _, _ = evaluate(model, test_loader, criterion, device, use_amp)
        scheduler.step()

        history.append({"model": name, "epoch": epoch,
                        "train_loss": tr_loss, "train_acc": tr_acc,
                        "test_loss": te_loss, "test_acc": te_acc,
                        "epoch_time_s": time.time() - t0})
        print(f"Epoch {epoch:>2}/{EPOCHS} | train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
              f"test loss {te_loss:.4f} acc {te_acc:.4f} | {time.time() - t0:.1f}s")
    train_time = time.time() - start

    _, acc, y_true, y_pred = evaluate(model, test_loader, criterion, device, use_amp)
    macro_f1 = f1_score(y_true, y_pred, average="macro")

    report = classification_report(y_true, y_pred, target_names=classes, digits=4)
    with open(os.path.join(OUT_DIR, f"report_{name}.txt"), "w") as f:
        f.write(report)
    print(report)

    summary = {"model": name, "img_size": IMG_SIZE,
               "total_params": n_total, "trainable_params": n_trainable,
               "test_accuracy": acc, "macro_f1": macro_f1,
               "train_time_min": train_time / 60, "epochs": EPOCHS}

    save_checkpoint(model, name, classes, summary, os.path.join(CKPT_DIR, f"{name}.pt"))

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary, history, y_true, y_pred

def _style(ax, grid_axis="y"):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=10)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)

def plot_curves(histories, key, title, ylabel, path, percent=False):
    """One line per model across epochs, labelled at the line end."""
    fig, ax = plt.subplots(figsize=(8, 4.5), facecolor=SURFACE)
    _style(ax)
    for name, hist in histories.items():
        epochs = [h["epoch"] for h in hist]
        values = [h[key] * (100 if percent else 1) for h in hist]
        ax.plot(epochs, values, color=COLORS[name], linewidth=2, label=DISPLAY_NAMES[name])
        ax.annotate(DISPLAY_NAMES[name], (epochs[-1], values[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", color=INK, fontsize=9)
    ax.set_xlim(1, EPOCHS + max(2, EPOCHS * 0.2))
    ax.set_xlabel("Epoch", color=INK_2)
    ax.set_ylabel(ylabel, color=INK_2)
    ax.set_title(title, loc="left", color=INK, fontsize=13, fontweight="bold")
    ax.legend(frameon=False, labelcolor=INK, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)

def plot_accuracy_comparison(summaries, baseline, path):
    """Test accuracy per model with the majority-class baseline as reference."""
    names = [s["model"] for s in summaries]
    accs = [s["test_accuracy"] * 100 for s in summaries]

    fig, ax = plt.subplots(figsize=(8, 3.8), facecolor=SURFACE)
    _style(ax, grid_axis="x")
    y = range(len(names))
    ax.barh(y, accs, height=0.6, color=[COLORS[n] for n in names],
            edgecolor=SURFACE, linewidth=2)
    ax.set_yticks(list(y))
    ax.set_yticklabels([DISPLAY_NAMES[n] for n in names], color=INK)
    ax.invert_yaxis()

    for i, s in enumerate(summaries):
        ax.text(accs[i] + 1, i, f"{accs[i]:.2f}%  ·  F1 {s['macro_f1']:.3f}",
                va="center", color=INK, fontsize=10)

    ax.axvline(baseline * 100, color=INK_2, linestyle="--", linewidth=1.2)
    ax.text(baseline * 100 + 1, len(names) - 0.45,
            f"Majority-class baseline ({baseline*100:.1f}%)", color=INK_2, fontsize=9)

    ax.set_xlim(0, 125)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("Test accuracy (%)", color=INK_2)
    ax.set_title("Test accuracy on EuroSAT", loc="left", color=INK,
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def plot_training_time(summaries, path):
    names = [s["model"] for s in summaries]
    times = [s["train_time_min"] for s in summaries]

    fig, ax = plt.subplots(figsize=(8, 3.6), facecolor=SURFACE)
    _style(ax, grid_axis="x")
    y = range(len(names))
    ax.barh(y, times, height=0.6, color=[COLORS[n] for n in names],
            edgecolor=SURFACE, linewidth=2)
    ax.set_yticks(list(y))
    ax.set_yticklabels([DISPLAY_NAMES[n] for n in names], color=INK)
    ax.invert_yaxis()
    for i, t in enumerate(times):
        ax.text(t + max(times) * 0.01, i, f"{t:.1f} min", va="center", color=INK, fontsize=10)
    ax.set_xlim(0, max(times) * 1.18)
    ax.set_xlabel("minutes", color=INK_2)
    ax.set_title(f"Total training time ({EPOCHS} epochs, {DEVICE.upper()})",
                 loc="left", color=INK, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def plot_confusion_matrix(y_true, y_pred, classes, name, path):
    """Row-normalized confusion matrix (diagonal = per-class recall)."""
    cm = confusion_matrix(y_true, y_pred, labels=range(len(classes)), normalize="true")
    cmap = LinearSegmentedColormap.from_list("seq_blue", BLUE_RAMP)

    fig, ax = plt.subplots(figsize=(8.5, 7.5), facecolor=SURFACE)
    ax.imshow(cm, cmap=cmap, vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            v = cm[i, j]
            if v >= 0.005:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                        color="#ffffff" if v > 0.55 else INK)
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right", color=INK_2, fontsize=9)
    ax.set_yticklabels(classes, color=INK_2, fontsize=9)
    ax.set_xlabel("Predicted", color=INK_2)
    ax.set_ylabel("True", color=INK_2)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(f"Confusion matrix · {DISPLAY_NAMES[name]}", loc="left",
                 color=INK, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def write_csv(rows, path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    device = torch.device(DEVICE)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(CKPT_DIR, exist_ok=True)
    print(f"Device: {device}")
    print(f"Hyperparameters (shared by all models): {hyperparameters()}")

    # One set of loaders for every model -> same split, same transforms
    train_loader, test_loader, classes = create_dataloaders(
        DATASET_BASE_PATH, img_size=IMG_SIZE, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS)
    histories, summaries, all_history = {}, [], []
    baseline = None

    for name in MODELS_TO_TRAIN:

        set_seed(SEED)  # same starting conditions for every model
        summary, history, y_true, y_pred = train_model(name, train_loader, test_loader,
                                                       classes, device)
        summaries.append(summary)
        histories[name] = history
        all_history.extend(history)

        if baseline is None:
            counts = np.bincount(y_true, minlength=len(classes))
            baseline = counts.max() / counts.sum()

        plot_confusion_matrix(y_true, y_pred, classes, name,
                              os.path.join(OUT_DIR, f"confusion_matrix_{name}.png"))

        # Save after every model, so finished results survive a crash
        write_csv(all_history, os.path.join(OUT_DIR, "training_history.csv"))
        write_csv(summaries, os.path.join(OUT_DIR, "training_summary.csv"))

    # Comparison charts
    plot_accuracy_comparison(summaries, baseline,
                             os.path.join(OUT_DIR, "accuracy_comparison.png"))
    plot_training_time(summaries, os.path.join(OUT_DIR, "training_time.png"))
    plot_curves(histories, "test_acc", "Test accuracy per epoch", "Accuracy (%)",
                os.path.join(OUT_DIR, "test_accuracy_curves.png"), percent=True)
    plot_curves(histories, "train_loss", "Training loss per epoch", "Cross-entropy loss",
                os.path.join(OUT_DIR, "train_loss_curves.png"))

    print("\n=== Summary ===")
    print(f"{'Majority-class baseline':<24} acc {baseline*100:6.2f}%")
    for s in summaries:
        print(f"{DISPLAY_NAMES[s['model']]:<24} acc {s['test_accuracy']*100:6.2f}% | "
              f"macro F1 {s['macro_f1']:.4f} | {s['train_time_min']:.1f} min")
    print(f"\nResults -> {OUT_DIR}/   Weights -> {CKPT_DIR}/")


if __name__ == "__main__":
    main()