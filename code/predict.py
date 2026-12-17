import csv
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from dataset import DATASET_BASE_PATH, create_dataloaders
from models import DISPLAY_NAMES, MODEL_NAMES, get_model

IMG_SIZE = 64
BATCH_SIZE = 128
NUM_WORKERS = 2
N_RANDOM = 12
N_EXAMPLES = 6         # images in each per-model grid (mistakes / correct)
N_HARD = 12
SEED = 42

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CKPT_DIR = "checkpoints"
OUT_DIR = os.path.join("results", "predictions")
WRONG_DIR = os.path.join(OUT_DIR, "misclassified")     # per model: wrong predictions
CORRECT_DIR = os.path.join(OUT_DIR, "correct")         # per model: right predictions
COMPARE_DIR = os.path.join(OUT_DIR, "all_models")      # same images, every model side by side

CORRECT, WRONG = "#1baf7a", "#d03b3b"
INK, SURFACE = "#0b0b0b", "#fcfcfb"

def load_model(name, device):
    ckpt = torch.load(os.path.join(CKPT_DIR, f"{name}.pt"), map_location=device, weights_only=True)
    model = get_model(name, num_classes=len(ckpt["classes"]), pretrained=False, input_size=ckpt["img_size"])
    model.load_state_dict(ckpt["state_dict"])

    return model.to(device).eval(), ckpt

@torch.inference_mode()
def predict(model, loader, device):
    y_true, probs = [], []
    for images, labels in loader:
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(images.to(device, non_blocking=True))
        probs.append(torch.softmax(logits.float(), dim=1).cpu())
        y_true.append(labels)
    return torch.cat(y_true).numpy(), torch.cat(probs).numpy()

def test_image_paths(test_loader):
    subset = test_loader.dataset
    return [subset.dataset.samples[i][0] for i in subset.indices]

def show_image(ax, path):
    with Image.open(path) as img:
        ax.imshow(img.convert("RGB"))
    ax.axis("off")

def image_grid(n, cols = 4, cell_w=2.8, cell_h = 3.0):
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * cell_w, rows * cell_h), facecolor=SURFACE, squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    return fig, axes.flat

def plot_examples(name, y_true, probs, paths, classes, path, correct, mode):
    """One model's predictions on a few test images.

    correct=False -> pick from the mistakes, correct=True -> pick from the right answers.
    mode="confident": highest confidence first
    mode="uncertain": lowest confidence first (barely right / barely wrong)
    mode="random":    random pick (fixed seed -> same images every run)
    """
    y_pred = probs.argmax(axis=1)
    pool = np.where((y_pred == y_true) == correct)[0]
    kind = "correct predictions" if correct else "mistakes"
    if len(pool) == 0:
        print(f"{DISPLAY_NAMES[name]}: no {kind}, nothing to plot")
        return

    confidence = probs[pool, y_pred[pool]]
    if mode == "confident":
        chosen = pool[np.argsort(-confidence)][:N_EXAMPLES]
    elif mode == "uncertain":
        chosen = pool[np.argsort(confidence)][:N_EXAMPLES]
    else:
        rng = np.random.default_rng(SEED)
        chosen = rng.choice(pool, size=min(N_EXAMPLES, len(pool)), replace=False)

    fig, axes = image_grid(len(chosen), cell_h=3.4)   # extra height for the 2-line titles
    for ax, i in zip(axes, chosen):
        show_image(ax, paths[i])
        ax.set_title(f"True: {classes[y_true[i]]}\n"
                     f"Pred: {classes[y_pred[i]]} ({probs[i, y_pred[i]]:.2f})",
                     fontsize=8, color=CORRECT if correct else WRONG)
    fig.suptitle(f"{DISPLAY_NAMES[name]} · {mode} {kind} "
                 f"({len(pool)} of {len(y_true)})",
                 color=INK, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)

def plot_all_models(indices, y_true, all_probs, paths, classes, title, path):
    fig, axes = image_grid(len(indices), cell_w=3.0, cell_h=3.0 + 0.2 * len(all_probs))
    for ax, i in zip(axes, indices):
        show_image(ax, paths[i])
        ax.set_title(f"True: {classes[y_true[i]]}", fontsize=9, fontweight="bold", color=INK)
        for k, (name, probs) in enumerate(all_probs.items()):
            pred = probs[i].argmax()
            ax.annotate(f"{DISPLAY_NAMES[name]}: {classes[pred]} ({probs[i, pred]:.2f})", xy=(0, 0), xycoords="axes fraction", xytext=(0, -4 - 11 * k), textcoords="offset points", va="top", fontsize=8, color=CORRECT if pred == y_true[i] else WRONG)
    fig.suptitle(title, color=INK, fontsize=13, fontweight="bold"),
    fig.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.08, wspace=0.15, hspace=0.25 + 0.12 * len(all_probs))
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)

def write_predictions_csv(paths, y_true, all_probs, classes, path):
    header = ["image", "true"]
    for name in all_probs:
        header += [f"{name}_pred", f"{name}_conf"]

    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i, p in enumerate(paths):
            row = [os.path.relpath(p), classes[y_true[i]]]
            for probs in all_probs.values():
                pred = probs[i].argmax()
                row += [classes[pred], f"{probs[i, pred]:.4f}"]
            writer.writerow(row)

def main():
    device = torch.device(DEVICE)
    for folder in (OUT_DIR, WRONG_DIR, CORRECT_DIR, COMPARE_DIR):
        os.makedirs(folder, exist_ok=True)

    _, test_loader, classes = create_dataloaders(DATASET_BASE_PATH, img_size=IMG_SIZE, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS)
    paths = test_image_paths(test_loader)

    all_probs, y_true = {}, None
    for name in MODEL_NAMES:
        if not os.path.exists(os.path.join(CKPT_DIR, f"{name}.pt")):
            print(f"[skip] {DISPLAY_NAMES[name]}: no checkpoint in {CKPT_DIR}/")
            continue

        model, ckpt = load_model(name, device)
        assert ckpt["classes"] == classes and ckpt["img_size"] == IMG_SIZE

        y_true, probs = predict(model, test_loader, device)
        all_probs[name] = probs

        n_wrong = (probs.argmax(axis=1) != y_true).sum()
        print(f"{DISPLAY_NAMES[name]:<16} acc {(1 - n_wrong / len(y_true)) * 100:6.2f}% | "
              f"wrong {n_wrong} / {len(y_true)}")

        # Mistakes: the most confident ones + a random sample
        plot_examples(name, y_true, probs, paths, classes,
                      os.path.join(WRONG_DIR, f"{name}_confident.png"), correct=False, mode="confident")
        plot_examples(name, y_true, probs, paths, classes,
                      os.path.join(WRONG_DIR, f"{name}_random.png"), correct=False, mode="random")

        # Correct answers: the barely-right ones + a random sample
        plot_examples(name, y_true, probs, paths, classes,
                      os.path.join(CORRECT_DIR, f"{name}_uncertain.png"), correct=True, mode="uncertain")
        plot_examples(name, y_true, probs, paths, classes,
                      os.path.join(CORRECT_DIR, f"{name}_random.png"), correct=True, mode="random")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if not all_probs:
        print("No checkpoints found. Run main.py first.")
        return

    wrong_count = sum((p.argmax(axis=1) != y_true).astype(int) for p in all_probs.values())
    print()
    for k in range(len(all_probs) + 1):
        print(f"Wrong by {k} model(s): {(wrong_count == k).sum()} images")

    true_prob = np.mean([p[np.arange(len(y_true)), y_true] for p in all_probs.values()], axis=0)
    order = np.lexsort((true_prob, -wrong_count))
    hard = [i for i in order if wrong_count[i] > 0][:N_HARD]

    write_predictions_csv(paths, y_true, all_probs, classes,
                          os.path.join(OUT_DIR, "predictions.csv"))

    rng = np.random.default_rng(SEED)
    random_idx = rng.choice(len(paths), size=N_RANDOM, replace=False)
    plot_all_models(random_idx, y_true, all_probs, paths, classes,
                    "Random test images · every model's prediction",
                    os.path.join(COMPARE_DIR, "random_predictions.png"))

    if hard:
        plot_all_models(hard, y_true, all_probs, paths, classes,
                        "Hardest test images · wrong for most models",
                        os.path.join(COMPARE_DIR, "hard_examples.png"))

    print(f"\nResults -> {OUT_DIR}/")

if __name__ == "__main__":
    main()