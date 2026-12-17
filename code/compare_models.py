import csv
import os
import time

import matplotlib.pyplot as plt
import torch
from torch.utils.flop_counter import FlopCounterMode

from models import DISPLAY_NAMES, MODEL_NAMES, get_model

INPUT_SIZES = [64, 224]   # image sizes to test (first one must be 64 so the MLP is included)
BATCH_SIZE = 32           
WARMUP_RUNS = 10         
TIMED_RUNS = 30           
DEVICE = "cuda"           
OUT_DIR = "results"  

MLP_INPUT_SIZE = 64  

COLORS = {
    "mlp": "#2a78d6",
    "vgg16": "#eb6834",
    "resnet50": "#1baf7a",
    "efficientnet_b0": "#eda100",
}
INK = "#0b0b0b"
INK_2 = "#52514e"
AXIS = "#c3c2b7"
GRID = "#e1e0d9"
SURFACE = "#fcfcfb"

def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable

def model_size_mb(model):
    size = sum(p.numel() * p.element_size() for p in model.parameters())
    size += sum(b.numel() * b.element_size() for b in model.buffers())
    return size / 1024**2

@torch.no_grad()  # not inference_mode: FlopCounterMode counts 0 FLOPs under it
def count_gflops(model, input_size, device):
    x = torch.randn(1, 3, input_size, input_size, device=device)
    with FlopCounterMode(display=False) as counter:
        model(x)
    return counter.get_total_flops() / 1e9

def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()

@torch.inference_mode()
def measure_latency(model, input_size, device, batch_size , warmup=WARMUP_RUNS, runs=TIMED_RUNS):
    x = torch.randn(batch_size, 3, input_size, input_size, device=device)

    for _ in range(warmup):
        model(x)
    _sync(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    times = []
    for _ in range(runs):
        start = time.perf_counter()
        model(x)
        _sync(device)
        times.append(time.perf_counter() - start)

    ms_per_batch = 1000 * sum(times) / len(times)
    ms_per_image = ms_per_batch / batch_size
    throughput = 1000 / ms_per_image
    peak_mb = (
        torch.cuda.max_memory_allocated(device) / 1024**2
        if device.type == "cuda"
        else float("nan")
    )
    return ms_per_batch, ms_per_image, throughput, peak_mb

def _style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=10)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)

def _fmt(v):
    if v >= 100:
        return f"{v:,.0f}"
    if v >= 10:
        return f"{v:.1f}"
    if v >= 0.1:
        return f"{v:.2f}"
    return f"{v:.3f}"

def bar_chart(rows, key, title, xlabel, path, log=False):
    names = [r["model"] for r in rows]
    values = [r[key] for r in rows]

    fig, ax = plt.subplots(figsize=(8, 3.6), facecolor=SURFACE)
    _style(ax)
    y = range(len(names))
    ax.barh(y, values, height=0.6, color=[COLORS[n] for n in names],
            edgecolor=SURFACE, linewidth=2)
    ax.set_yticks(list(y))
    ax.set_yticklabels([DISPLAY_NAMES[n] for n in names], color=INK)
    ax.invert_yaxis()
    if log:
        ax.set_xscale("log")

    vmax = max(values)
    for i, v in enumerate(values):
        x_text = v * 1.15 if log else v + vmax * 0.01
        ax.text(x_text, i, _fmt(v), va="center", ha="left", color=INK, fontsize=10)

    if log:
        ax.set_xlim(right=vmax * 6)
    else:
        ax.set_xlim(0, vmax * 1.15)

    ax.set_title(title, loc="left", color=INK, fontsize=13, fontweight="bold")
    ax.set_xlabel(xlabel, color=INK_2)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)

def scatter_params_vs_flops(rows, input_size, path):
    fig, ax = plt.subplots(figsize=(7, 5), facecolor=SURFACE)
    _style(ax)
    ax.grid(axis="both", color=GRID, linewidth=0.8)

    for r in rows:
        x, y = r["total_params"] / 1e6, r["gflops"]
        ax.scatter(x, y, s=120, color=COLORS[r["model"]],
                   edgecolor=SURFACE, linewidth=2, zorder=3)
        ax.annotate(DISPLAY_NAMES[r["model"]], (x, y), xytext=(8, 6),
                    textcoords="offset points", color=INK, fontsize=10)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Parameters (millions, log scale)", color=INK_2)
    ax.set_ylabel("GFLOPs per image (log scale)", color=INK_2)
    ax.set_title(f"Model size vs. compute ({input_size}×{input_size} input)",
                 loc="left", color=INK, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)

device = torch.device(DEVICE)
if device.type == "cuda":
    torch.backends.cudnn.benchmark = True

os.makedirs(OUT_DIR, exist_ok=True)
print(f"Device: {device}\n")

all_rows = []
for size in INPUT_SIZES:
    rows = []
    for name in MODEL_NAMES:
        if name == "mlp" and size != MLP_INPUT_SIZE:
            print(f"[skip] MLP is defined for {MLP_INPUT_SIZE}x{MLP_INPUT_SIZE} only "
                    f"(not run at {size}x{size})")
            continue

        model = get_model(name, pretrained=False, input_size=size).to(device).eval()
        total, trainable = count_params(model)
        size_mb = model_size_mb(model)
        gflops = count_gflops(model, size, device)
        ms_batch, ms_img, ips, peak_mb = measure_latency(
            model, size, device, BATCH_SIZE, runs=TIMED_RUNS)

        row = {
            "model": name,
            "input_size": size,
            "total_params": total,
            "trainable_params": trainable,
            "size_mb": size_mb,
            "gflops": gflops,
            "ms_per_batch": ms_batch,
            "ms_per_image": ms_img,
            "images_per_sec": ips,
            "peak_gpu_mb": peak_mb,
        }
        rows.append(row)
        print(f"{DISPLAY_NAMES[name]:<16} {size:>3}px | params {total/1e6:7.2f}M | "
                f"{size_mb:7.1f} MB | {gflops:8.3f} GFLOPs | "
                f"{ms_img:7.3f} ms/img | {ips:9.1f} img/s")

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    all_rows.extend(rows)
    print()

    # Per-input-size charts
    bar_chart(rows, "gflops", f"Compute per image ({size}×{size} input)",
                "GFLOPs (log scale)", os.path.join(OUT_DIR, f"gflops_{size}.png"), log=True)
    bar_chart(rows, "ms_per_image", f"Inference latency on {device.type.upper()} "
                f"({size}x{size}, batch {BATCH_SIZE})",
                "ms per image", os.path.join(OUT_DIR, f"latency_{size}.png"))
    bar_chart(rows, "images_per_sec", f"Throughput on {device.type.upper()} "
                f"({size}x{size}, batch {BATCH_SIZE})",
                "images per second", os.path.join(OUT_DIR, f"throughput_{size}.png"))
    scatter_params_vs_flops(rows, size, os.path.join(OUT_DIR, f"params_vs_flops_{size}.png"))

base = [r for r in all_rows if r["input_size"] == INPUT_SIZES[0]]
bar_chart([{**r, "params_m": r["total_params"] / 1e6} for r in base], "params_m",
            "Number of parameters", "millions", os.path.join(OUT_DIR, "params.png"))
bar_chart(base, "size_mb", "Model size (fp32 weights)", "MB",
            os.path.join(OUT_DIR, "model_size.png"))

csv_path = os.path.join(OUT_DIR, "model_comparison.csv")
with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
    writer.writeheader()
    writer.writerows(all_rows)

print(f"Saved table  -> {csv_path}")
print(f"Saved charts -> {OUT_DIR}/*.png")