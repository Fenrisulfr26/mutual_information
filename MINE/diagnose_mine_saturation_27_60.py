from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


PROJECT_ROOT = Path(r"F:\OneDrive\foam_imaging_project")
STRICT_JSON = PROJECT_ROOT / "calculating_MI" / "MINE" / "strict_mine_recheck_5_15_27_60mm.json"
OUTPUT_DIR = PROJECT_ROOT / "calculating_MI" / "MINE" / "diagnostic_saturation"
OUTPUT_JSON = OUTPUT_DIR / "mine_saturation_diagnostic_27_60.json"
OUTPUT_PNG = OUTPUT_DIR / "mine_saturation_diagnostic_27_60.png"

TARGET_SPACINGS = [27.0, 60.0]
SEEDS = [42, 52, 62]
BASE_SEED = 42
EPOCHS = 30
TRAIN_BATCH_SIZE = 256
EVAL_BATCH_SIZE = 1024
LR = 2e-4
WEIGHT_DECAY = 1e-4


if hasattr(torch, "set_float32_matmul_precision"):
    torch.set_float32_matmul_precision("high")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_dataset_dirs() -> Dict[float, str]:
    data = json.loads(STRICT_JSON.read_text(encoding="utf-8"))
    return {float(item["grid_spacing_mm"]): item["dataset_dir"] for item in data["results"]}


def preprocess_measurements(arr: np.ndarray):
    arr = arr.astype(np.float32, copy=True)
    max_val = max(float(arr.max()), 1e-12)
    arr = arr / max_val
    offset = 0.0
    arr_min = float(arr.min())
    if arr_min <= 0.0:
        offset = -arr_min + 1e-6
        arr = arr + offset
    arr = np.log1p(arr)
    mean = arr.mean(axis=0, keepdims=True)
    std = arr.std(axis=0, keepdims=True) + 1e-6
    arr = (arr - mean) / std
    return arr.astype(np.float32), {"offset": offset, "max_val_before_norm": max_val}


def normalize_measurement_layout(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32, copy=False)
    if arr.ndim == 5 and arr.shape[1] == 1:
        arr = arr[:, 0]
    if arr.ndim != 4:
        raise ValueError(f"Unexpected analytical measurement shape: {arr.shape}")
    if arr.shape[1:4] == (3, 3, 121):
        return arr
    if arr.shape[1:4] == (121, 3, 3):
        return np.transpose(arr, (0, 2, 3, 1))
    raise ValueError(f"Analytical measurement shape is not recognized: {arr.shape}")


def load_dataset(dataset_dir: str):
    dataset_dir = Path(dataset_dir)
    imgs = np.load(dataset_dir / "ana_imgs_5x5cm_50x50.npy").astype(np.float32)
    meas = np.load(dataset_dir / "ana_sim_results.npy").astype(np.float32)

    if imgs.ndim == 4 and imgs.shape[1] == 1:
        imgs = imgs[:, 0]
    meas = normalize_measurement_layout(meas)
    meas_norm, preprocess_info = preprocess_measurements(meas)

    indices = np.arange(len(imgs))
    rng = np.random.default_rng(BASE_SEED)
    rng.shuffle(indices)
    split = int(0.8 * len(indices))
    return {
        "imgs": imgs,
        "meas_norm": meas_norm,
        "train_idx": indices[:split],
        "val_idx": indices[split:],
        "all_idx": indices,
        "preprocess_info": preprocess_info,
    }


class MaskEncoder(nn.Module):
    def __init__(self, out_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(16),
            nn.GELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(96),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(96, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class MeasurementEncoder(nn.Module):
    def __init__(self, out_dim=128):
        super().__init__()
        self.spatio_temporal = nn.Sequential(
            nn.Conv3d(1, 16, kernel_size=(1, 1, 7), padding=(0, 0, 3)),
            nn.BatchNorm3d(16),
            nn.GELU(),
            nn.Conv3d(16, 32, kernel_size=(3, 3, 5), padding=(0, 0, 2)),
            nn.BatchNorm3d(32),
            nn.GELU(),
        )
        self.temporal = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(64, 64, kernel_size=5, padding=2),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Linear(64, out_dim)

    def forward(self, y):
        y = self.spatio_temporal(y)
        y = y.squeeze(2).squeeze(2)
        y = self.temporal(y).squeeze(-1)
        return self.head(y)


class ContrastiveMIModel(nn.Module):
    def __init__(self, embed_dim=128):
        super().__init__()
        self.mask_encoder = MaskEncoder(out_dim=embed_dim)
        self.measurement_encoder = MeasurementEncoder(out_dim=embed_dim)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0), dtype=torch.float32))

    def encode_mask(self, x):
        z = self.mask_encoder(x)
        return nn.functional.normalize(z, dim=1)

    def encode_measurement(self, y):
        z = self.measurement_encoder(y)
        return nn.functional.normalize(z, dim=1)

    def similarity(self, x, y):
        zx = self.encode_mask(x)
        zy = self.encode_measurement(y)
        scale = self.logit_scale.exp().clamp(max=100.0)
        return scale * (zx @ zy.T)


def infonce_loss_and_bound(logits):
    labels = torch.arange(logits.size(0), device=logits.device)
    loss_xy = nn.functional.cross_entropy(logits, labels)
    loss_yx = nn.functional.cross_entropy(logits.T, labels)
    loss = 0.5 * (loss_xy + loss_yx)
    mi_lb = math.log(logits.size(0)) - loss
    return loss, mi_lb


def make_loader(dataset, indices, seed, batch_size, shuffle_measurements=False):
    x = torch.from_numpy(dataset["imgs"][indices][:, None, :, :].astype(np.float32))
    y = torch.from_numpy(dataset["meas_norm"][indices][:, None, :, :, :].astype(np.float32))
    if shuffle_measurements:
        perm_rng = np.random.default_rng(seed + 1000)
        perm = perm_rng.permutation(len(indices))
        y = y[perm]
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=True, drop_last=False, generator=generator)


def evaluate(model, loader):
    model.eval()
    values = []
    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            logits = model.similarity(x_batch, y_batch)
            _, mi_lb = infonce_loss_and_bound(logits)
            values.append(float(mi_lb.detach().cpu()))
    return float(np.mean(values))


def run_once(dataset, seed):
    set_seed(seed)
    model = ContrastiveMIModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    train_loader = make_loader(dataset, dataset["train_idx"], seed, TRAIN_BATCH_SIZE, shuffle_measurements=False)
    val_loader = make_loader(dataset, dataset["val_idx"], seed, EVAL_BATCH_SIZE, shuffle_measurements=False)
    full_loader = make_loader(dataset, dataset["all_idx"], seed, EVAL_BATCH_SIZE, shuffle_measurements=False)

    best_val = -1e9
    best_state = None
    history = []
    start = time.time()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_vals = []
        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model.similarity(x_batch, y_batch)
            loss, mi_lb = infonce_loss_and_bound(logits)
            loss.backward()
            optimizer.step()
            train_vals.append(float(mi_lb.detach().cpu()))

        train_mi = float(np.mean(train_vals))
        val_mi = evaluate(model, val_loader)
        history.append({"epoch": epoch, "train_mi_lb_nats": train_mi, "val_mi_lb_nats": val_mi})
        print(f"seed={seed} epoch={epoch:02d}/{EPOCHS} train={train_mi:.6f} val={val_mi:.6f}")
        if val_mi > best_val:
            best_val = val_mi
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    full_mi = evaluate(model, full_loader)
    return {
        "seed": seed,
        "epochs": EPOCHS,
        "train_batch_size": TRAIN_BATCH_SIZE,
        "eval_batch_size": EVAL_BATCH_SIZE,
        "eval_ceiling_nats": float(math.log(EVAL_BATCH_SIZE)),
        "best_val_mi_lb_nats": float(best_val),
        "full_dataset_mi_lb_nats": float(full_mi),
        "elapsed_sec": float(time.time() - start),
        "history": history,
    }


def make_plot(bundle: Dict[str, object]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    palette = {27.0: "#1b9e77", 60.0: "#d95f02"}

    ax = axes[0, 0]
    for row in bundle["results"]:
        spacing = row["grid_spacing_mm"]
        for run in row["runs"]:
            epochs = [h["epoch"] for h in run["history"]]
            vals = [h["val_mi_lb_nats"] for h in run["history"]]
            ax.plot(epochs, vals, color=palette[spacing], alpha=0.35, linewidth=1.5)
    ax.axhline(math.log(256.0), color="#666666", linestyle=":", linewidth=1.5, label="Old eval ceiling ln(256)")
    ax.axhline(math.log(EVAL_BATCH_SIZE), color="#000000", linestyle="--", linewidth=1.5, label=f"New eval ceiling ln({EVAL_BATCH_SIZE})")
    ax.set_title("A. Validation MI Curves With Higher Ceiling")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MI lower bound (nats)")
    ax.grid(alpha=0.25)
    ax.plot([], [], color=palette[27.0], label="27 mm")
    ax.plot([], [], color=palette[60.0], label="60 mm")
    ax.legend(frameon=False)

    ax = axes[0, 1]
    spacings = [row["grid_spacing_mm"] for row in bundle["results"]]
    old = [row["old_strict_mi_mean_nats"] for row in bundle["results"]]
    new = [row["new_mean_mi_lb_nats"] for row in bundle["results"]]
    new_std = [row["new_std_mi_lb_nats"] for row in bundle["results"]]
    ax.plot(spacings, old, marker="o", linewidth=2.0, color="#7570b3", label="Old strict MINE (eval 256)")
    ax.errorbar(spacings, new, yerr=new_std, marker="o", linewidth=2.2, capsize=4, color="#1b9e77", label=f"New diagnostic MINE (eval {EVAL_BATCH_SIZE})")
    for s, y in zip(spacings, new):
        ax.text(s, y + 0.04, f"{y:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_title("B. Old vs New MI Estimates")
    ax.set_xlabel("Grid spacing (mm)")
    ax.set_ylabel("MI lower bound (nats)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)

    ax = axes[1, 0]
    fractions = [row["fraction_of_new_ceiling"] for row in bundle["results"]]
    ax.bar([str(int(s)) for s in spacings], fractions, color=[palette[s] for s in spacings], alpha=0.8)
    ax.axhline(1.0, color="#000000", linestyle="--", linewidth=1.2)
    ax.set_title("C. Fraction Of New Ceiling")
    ax.set_xlabel("Grid spacing (mm)")
    ax.set_ylabel("MI / ln(eval_batch)")
    ax.grid(alpha=0.25, axis="y")

    ax = axes[1, 1]
    deltas = [row["new_mean_mi_lb_nats"] - row["old_strict_mi_mean_nats"] for row in bundle["results"]]
    ax.bar([str(int(s)) for s in spacings], deltas, color=[palette[s] for s in spacings], alpha=0.8)
    ax.set_title("D. Lift Above Old Saturated Estimate")
    ax.set_xlabel("Grid spacing (mm)")
    ax.set_ylabel("New - old MI (nats)")
    ax.grid(alpha=0.25, axis="y")

    fig.suptitle("InfoNCE Saturation Diagnostic For 27 mm and 60 mm", fontsize=16, y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUTPUT_PNG, dpi=180, bbox_inches="tight")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    dataset_dirs = load_dataset_dirs()
    strict_rows = json.loads(STRICT_JSON.read_text(encoding="utf-8"))["results"]
    old_map = {float(item["grid_spacing_mm"]): float(item["strict_summary"]["aligned_mean_mi_lb_nats"]) for item in strict_rows}

    results: List[Dict[str, object]] = []
    for spacing in TARGET_SPACINGS:
        print("=" * 80)
        print(f"Running higher-ceiling diagnostic for spacing {spacing:.0f} mm")
        dataset = load_dataset(dataset_dirs[spacing])
        runs = [run_once(dataset, seed) for seed in SEEDS]
        vals = np.array([r["full_dataset_mi_lb_nats"] for r in runs], dtype=float)
        results.append(
            {
                "grid_spacing_mm": float(spacing),
                "old_strict_mi_mean_nats": float(old_map[spacing]),
                "new_mean_mi_lb_nats": float(vals.mean()),
                "new_std_mi_lb_nats": float(vals.std()),
                "new_eval_ceiling_nats": float(math.log(EVAL_BATCH_SIZE)),
                "fraction_of_new_ceiling": float(vals.mean() / math.log(EVAL_BATCH_SIZE)),
                "runs": runs,
            }
        )

    bundle = {
        "device": str(device),
        "epochs": EPOCHS,
        "train_batch_size": TRAIN_BATCH_SIZE,
        "eval_batch_size": EVAL_BATCH_SIZE,
        "old_eval_ceiling_nats_ln256": float(math.log(256.0)),
        "new_eval_ceiling_nats": float(math.log(EVAL_BATCH_SIZE)),
        "target_spacings_mm": TARGET_SPACINGS,
        "seeds": SEEDS,
        "results": results,
        "notes": [
            "Old strict MINE used eval_batch_size=256, so the InfoNCE lower bound was capped by ln(256).",
            "This diagnostic raises the evaluation ceiling to test whether 27 mm and 60 mm were previously saturating.",
        ],
    }
    OUTPUT_JSON.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    make_plot(bundle)
    print(f"Saved diagnostic JSON to: {OUTPUT_JSON}")
    print(f"Saved diagnostic figure to: {OUTPUT_PNG}")


if __name__ == "__main__":
    main()
