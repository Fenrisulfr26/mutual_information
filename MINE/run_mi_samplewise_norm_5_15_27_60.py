from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


PROJECT_ROOT = Path(r"F:\OneDrive\foam_imaging_project")
STRICT_JSON = PROJECT_ROOT / "calculating_MI" / "MINE" / "strict_mine_recheck_5_15_27_60mm.json"
OUTPUT_DIR = PROJECT_ROOT / "calculating_MI" / "MINE" / "samplewise_norm_5_15_27_60"
OUTPUT_JSON = OUTPUT_DIR / "mi_samplewise_norm_5_15_27_60.json"
OUTPUT_PNG = OUTPUT_DIR / "mi_samplewise_norm_5_15_27_60.png"

TARGET_SPACINGS = [5.0, 15.0, 27.0, 60.0]
BASE_SEED = 42
ALIGNED_SEEDS = [42, 52, 62]
SHUFFLED_SEEDS = [42, 52, 62]
EPOCHS = 40
TRAIN_BATCH_SIZE = 256
LR = 2e-4
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 5.0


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
    mapping = {}
    for item in data["results"]:
        mapping[float(item["grid_spacing_mm"])] = item["dataset_dir"]
    return mapping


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


def preprocess_measurements_samplewise(arr: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
    arr = arr.astype(np.float32, copy=True)
    sample_max = np.max(arr.reshape(arr.shape[0], -1), axis=1)
    sample_max = np.maximum(sample_max, 1e-12).astype(np.float32)
    arr = arr / sample_max[:, None, None, None]

    offset = 0.0
    arr_min = float(arr.min())
    if arr_min <= 0.0:
        offset = -arr_min + 1e-6
        arr = arr + offset

    arr = np.log1p(arr)
    mean = arr.mean(axis=0, keepdims=True)
    std = arr.std(axis=0, keepdims=True) + 1e-6
    arr = (arr - mean) / std

    return arr.astype(np.float32), {
        "sample_max_mean_before_norm": float(sample_max.mean()),
        "sample_max_std_before_norm": float(sample_max.std()),
        "sample_max_min_before_norm": float(sample_max.min()),
        "sample_max_max_before_norm": float(sample_max.max()),
        "offset": float(offset),
    }


def load_dataset(dataset_dir: str) -> Dict[str, object]:
    dataset_dir = Path(dataset_dir)
    imgs = np.load(dataset_dir / "ana_imgs_5x5cm_50x50.npy").astype(np.float32)
    meas = np.load(dataset_dir / "ana_sim_results.npy").astype(np.float32)

    if imgs.ndim == 4 and imgs.shape[1] == 1:
        imgs = imgs[:, 0]
    meas = normalize_measurement_layout(meas)
    meas_norm, preprocess_info = preprocess_measurements_samplewise(meas)

    indices = np.arange(len(imgs))
    rng = np.random.default_rng(BASE_SEED)
    rng.shuffle(indices)
    split = int(0.8 * len(indices))
    train_idx = indices[:split]
    val_idx = indices[split:]

    return {
        "dataset_dir": str(dataset_dir),
        "imgs": imgs,
        "meas_norm": meas_norm,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "all_idx": indices,
        "preprocess_info": preprocess_info,
        "num_samples": int(len(indices)),
    }


class MaskEncoder(nn.Module):
    def __init__(self, out_dim: int = 128):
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MeasurementEncoder(nn.Module):
    def __init__(self, out_dim: int = 128):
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

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        y = self.spatio_temporal(y)
        y = y.squeeze(2).squeeze(2)
        y = self.temporal(y).squeeze(-1)
        return self.head(y)


class ContrastiveMIModel(nn.Module):
    def __init__(self, embed_dim: int = 128):
        super().__init__()
        self.mask_encoder = MaskEncoder(out_dim=embed_dim)
        self.measurement_encoder = MeasurementEncoder(out_dim=embed_dim)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0), dtype=torch.float32))

    def encode_mask(self, x: torch.Tensor) -> torch.Tensor:
        z = self.mask_encoder(x)
        return nn.functional.normalize(z, dim=1)

    def encode_measurement(self, y: torch.Tensor) -> torch.Tensor:
        z = self.measurement_encoder(y)
        return nn.functional.normalize(z, dim=1)

    def similarity(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        zx = self.encode_mask(x)
        zy = self.encode_measurement(y)
        scale = self.logit_scale.exp().clamp(max=100.0)
        return scale * (zx @ zy.T)


def infonce_loss_and_bound(logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    labels = torch.arange(logits.size(0), device=logits.device)
    loss_xy = nn.functional.cross_entropy(logits, labels)
    loss_yx = nn.functional.cross_entropy(logits.T, labels)
    loss = 0.5 * (loss_xy + loss_yx)
    mi_lb = math.log(logits.size(0)) - loss
    return loss, mi_lb


def tensors_from_indices(dataset: Dict[str, object], indices: np.ndarray, shuffle_measurements: bool, seed: int):
    x = torch.from_numpy(dataset["imgs"][indices][:, None, :, :].astype(np.float32))
    y = torch.from_numpy(dataset["meas_norm"][indices][:, None, :, :, :].astype(np.float32))
    if shuffle_measurements:
        perm_rng = np.random.default_rng(seed + 1000)
        perm = perm_rng.permutation(len(indices))
        y = y[perm]
    return x, y


def make_loader(dataset: Dict[str, object], indices: np.ndarray, seed: int, batch_size: int, shuffle_measurements: bool):
    x, y = tensors_from_indices(dataset, indices, shuffle_measurements=shuffle_measurements, seed=seed)
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=True, drop_last=False, generator=generator)


def evaluate(model: ContrastiveMIModel, x: torch.Tensor, y: torch.Tensor) -> float:
    model.eval()
    with torch.no_grad():
        logits = model.similarity(x.to(device), y.to(device))
        _, mi_lb = infonce_loss_and_bound(logits)
    return float(mi_lb.detach().cpu())


def run_once(dataset: Dict[str, object], seed: int, shuffle_measurements: bool) -> Dict[str, object]:
    set_seed(seed)
    model = ContrastiveMIModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    train_loader = make_loader(
        dataset,
        dataset["train_idx"],
        seed=seed,
        batch_size=TRAIN_BATCH_SIZE,
        shuffle_measurements=shuffle_measurements,
    )
    val_x, val_y = tensors_from_indices(dataset, dataset["val_idx"], shuffle_measurements=shuffle_measurements, seed=seed)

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
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            train_vals.append(float(mi_lb.detach().cpu()))

        train_mi = float(np.mean(train_vals))
        val_mi = evaluate(model, val_x, val_y)
        history.append({"epoch": epoch, "train_mi_lb_nats": train_mi, "val_mi_lb_nats": val_mi})
        print(
            f"shuffle={shuffle_measurements} seed={seed} "
            f"epoch={epoch:02d}/{EPOCHS} train={train_mi:.6f} val={val_mi:.6f}"
        )
        if val_mi > best_val:
            best_val = val_mi
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    selected_val = evaluate(model, val_x, val_y)
    return {
        "seed": seed,
        "shuffle_measurements": shuffle_measurements,
        "epochs": EPOCHS,
        "train_batch_size": TRAIN_BATCH_SIZE,
        "eval_batch_size": int(val_x.shape[0]),
        "eval_ceiling_nats": float(math.log(max(1, int(val_x.shape[0])))),
        "best_val_mi_lb_nats": float(best_val),
        "selected_model_val_mi_lb_nats": float(selected_val),
        "elapsed_sec": float(time.time() - start),
        "history": history,
    }


def summarize_runs(runs: List[Dict[str, object]]) -> Dict[str, float]:
    values = [float(run["selected_model_val_mi_lb_nats"]) for run in runs]
    return {
        "mean_mi_lb_nats": float(np.mean(values)),
        "std_mi_lb_nats": float(np.std(values, ddof=0)),
        "min_mi_lb_nats": float(np.min(values)),
        "max_mi_lb_nats": float(np.max(values)),
    }


def plot_results(results: List[Dict[str, object]]) -> None:
    spacings = [item["grid_spacing_mm"] for item in results]
    aligned_means = [item["aligned_summary"]["mean_mi_lb_nats"] for item in results]
    aligned_stds = [item["aligned_summary"]["std_mi_lb_nats"] for item in results]
    shuffled_means = [item["shuffled_summary"]["mean_mi_lb_nats"] for item in results]
    gaps = [item["gap_vs_shuffle_nats"] for item in results]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    ax = axes[0]
    ax.errorbar(spacings, aligned_means, yerr=aligned_stds, marker="o", linewidth=2.2, capsize=4, label="Aligned")
    ax.plot(spacings, shuffled_means, marker="s", linewidth=1.8, linestyle="--", label="Shuffled")
    ax.set_title("Sample-Wise Normalized MINE")
    ax.set_xlabel("Grid spacing (mm)")
    ax.set_ylabel("MI lower bound (nats)")
    ax.grid(alpha=0.25)
    ax.legend()

    ax = axes[1]
    ax.bar([str(int(s)) for s in spacings], gaps, color="#1b9e77")
    ax.set_title("Aligned - Shuffled Gap")
    ax.set_xlabel("Grid spacing (mm)")
    ax.set_ylabel("Gap (nats)")
    ax.grid(alpha=0.25, axis="y")

    fig.tight_layout()
    fig.savefig(OUTPUT_PNG, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    dataset_dirs = load_dataset_dirs()
    results = []

    for spacing in TARGET_SPACINGS:
        print(f"\n=== Running sample-wise normalized MINE for {spacing:.0f} mm ===")
        dataset = load_dataset(dataset_dirs[spacing])
        aligned_runs = [run_once(dataset, seed=seed, shuffle_measurements=False) for seed in ALIGNED_SEEDS]
        shuffled_runs = [run_once(dataset, seed=seed, shuffle_measurements=True) for seed in SHUFFLED_SEEDS]

        aligned_summary = summarize_runs(aligned_runs)
        shuffled_summary = summarize_runs(shuffled_runs)
        results.append(
            {
                "grid_spacing_mm": spacing,
                "dataset_dir": dataset["dataset_dir"],
                "num_samples": dataset["num_samples"],
                "preprocess_info": dataset["preprocess_info"],
                "aligned_runs": aligned_runs,
                "shuffled_runs": shuffled_runs,
                "aligned_summary": aligned_summary,
                "shuffled_summary": shuffled_summary,
                "gap_vs_shuffle_nats": aligned_summary["mean_mi_lb_nats"] - shuffled_summary["mean_mi_lb_nats"],
            }
        )

    payload = {
        "device": str(device),
        "normalization": "sample-wise max normalization over each 3x3x121 measurement, then log1p and dataset-wise z-score",
        "target_spacings_mm": TARGET_SPACINGS,
        "aligned_seeds": ALIGNED_SEEDS,
        "shuffled_seeds": SHUFFLED_SEEDS,
        "epochs": EPOCHS,
        "train_batch_size": TRAIN_BATCH_SIZE,
        "lr": LR,
        "weight_decay": WEIGHT_DECAY,
        "results": results,
    }
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    plot_results(results)
    print(f"\nSaved JSON to: {OUTPUT_JSON}")
    print(f"Saved figure to: {OUTPUT_PNG}")


if __name__ == "__main__":
    main()
