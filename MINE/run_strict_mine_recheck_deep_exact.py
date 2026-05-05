from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


PROJECT_ROOT = Path(r"F:\OneDrive\foam_imaging_project")
SUMMARY_JSON = PROJECT_ROOT / "calculating_MI" / "MINE" / "grid_spacing_mine_scan_summary.json"
OUTPUT_JSON = PROJECT_ROOT / "calculating_MI" / "MINE" / "strict_mine_recheck_5_15_27_60mm_deep_exact.json"
OUTPUT_CONVERGENCE = PROJECT_ROOT / "calculating_MI" / "MINE" / "strict_mine_recheck_5_15_27_60mm_deep_exact_convergence.png"
OUTPUT_SUMMARY = PROJECT_ROOT / "calculating_MI" / "MINE" / "strict_mine_recheck_5_15_27_60mm_deep_exact_summary.png"

def env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    return default if value is None else int(value)


def env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    return default if value is None else float(value)


def env_float_list(name: str, default: list[float]) -> list[float]:
    value = os.getenv(name)
    if not value:
        return default
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def env_int_list(name: str, default: list[int]) -> list[int]:
    value = os.getenv(name)
    if not value:
        return default
    return [int(item.strip()) for item in value.split(",") if item.strip()]


TARGET_SPACINGS = env_float_list("MINE_TARGET_SPACINGS", [5.0, 15.0, 27.0, 60.0])
BASE_SEED = 42
ALIGNED_SEEDS = env_int_list("MINE_ALIGNED_SEEDS", [42, 52, 62, 72, 82])
SHUFFLED_SEEDS = env_int_list("MINE_SHUFFLED_SEEDS", [42, 52, 62])
EPOCHS = env_int("MINE_EPOCHS", 80)
TRAIN_BATCH_SIZE = env_int("MINE_TRAIN_BATCH_SIZE", 256)
ENCODE_BATCH_SIZE = env_int("MINE_ENCODE_BATCH_SIZE", 256)
EVAL_EVERY = env_int("MINE_EVAL_EVERY", 5)
LR = env_float("MINE_LR", 1.5e-4)
MIN_LR = env_float("MINE_MIN_LR", 3e-5)
WEIGHT_DECAY = env_float("MINE_WEIGHT_DECAY", 1e-4)
GRAD_CLIP = env_float("MINE_GRAD_CLIP", 5.0)
EMBED_DIM = env_int("MINE_EMBED_DIM", 192)
PROJ_DIM = env_int("MINE_PROJ_DIM", 160)

if hasattr(torch, "set_float32_matmul_precision"):
    torch.set_float32_matmul_precision("high")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_selected_metadata() -> dict[float, dict[str, object]]:
    data = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    selected = {}
    for entry in data:
        spacing = float(entry["grid_spacing_mm"])
        if spacing in TARGET_SPACINGS:
            selected[spacing] = {
                "dataset_dir": entry["dataset_dir"].replace("\\\\", "\\"),
                "quick_mean_mi_lb_nats": float(entry["summary"]["mean_mi_lb_nats"]),
                "quick_mean_mi_lb_bits": float(entry["summary"]["mean_mi_lb_bits"]),
                "quick_epochs": int(entry["runs"][0]["epochs"]),
            }
    return selected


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


def preprocess_measurements(arr: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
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
    return ((arr - mean) / std).astype(np.float32), {"offset": offset, "max_val_before_norm": max_val}


def load_dataset(dataset_dir: str) -> dict[str, object]:
    dataset_dir = Path(dataset_dir)
    imgs = np.load(dataset_dir / "ana_imgs_5x5cm_50x50.npy").astype(np.float32)
    meas = normalize_measurement_layout(np.load(dataset_dir / "ana_sim_results.npy").astype(np.float32))
    if imgs.ndim == 4 and imgs.shape[1] == 1:
        imgs = imgs[:, 0]
    meas_norm, preprocess_info = preprocess_measurements(meas)
    indices = np.arange(len(imgs))
    np.random.default_rng(BASE_SEED).shuffle(indices)
    split = int(0.8 * len(indices))
    return {
        "dataset_dir": str(dataset_dir),
        "imgs": imgs,
        "meas_norm": meas_norm,
        "num_samples": int(len(imgs)),
        "train_idx": indices[:split],
        "val_idx": indices[split:],
        "all_idx": indices,
        "preprocess_info": preprocess_info,
    }


def make_tensors(dataset: dict[str, object], indices: np.ndarray, seed: int, shuffle_measurements: bool):
    x = torch.from_numpy(dataset["imgs"][indices][:, None, :, :].astype(np.float32))
    y = torch.from_numpy(dataset["meas_norm"][indices][:, None, :, :, :].astype(np.float32))
    if shuffle_measurements:
        y = y[np.random.default_rng(seed + 1000).permutation(len(indices))]
    return x, y


class ResBlock2d(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.act = nn.GELU()
        self.skip = nn.Identity() if (cin == cout and stride == 1) else nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride=stride, bias=False), nn.BatchNorm2d(cout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r = self.skip(x)
        x = self.act(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return self.act(x + r)


class ResBlock3d(nn.Module):
    def __init__(self, cin: int, cout: int, stride=(1, 1, 1), dilation=(1, 1, 1)):
        super().__init__()
        pad = tuple(d * (k - 1) // 2 for d, k in zip(dilation, (3, 3, 5)))
        self.conv1 = nn.Conv3d(cin, cout, (3, 3, 5), stride=stride, padding=pad, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm3d(cout)
        self.conv2 = nn.Conv3d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(cout)
        self.act = nn.GELU()
        self.skip = nn.Identity() if (cin == cout and stride == (1, 1, 1)) else nn.Sequential(
            nn.Conv3d(cin, cout, 1, stride=stride, bias=False), nn.BatchNorm3d(cout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r = self.skip(x)
        x = self.act(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return self.act(x + r)


class ContrastiveMIModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.mask_encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.GELU(),
            ResBlock2d(32, 32), ResBlock2d(32, 64, 2), ResBlock2d(64, 96, 2),
            ResBlock2d(96, 128, 2), ResBlock2d(128, 160, 2),
            nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.Linear(160, EMBED_DIM), nn.LayerNorm(EMBED_DIM),
        )
        self.measurement_backbone = nn.Sequential(
            nn.Conv3d(1, 24, (3, 3, 7), padding=(1, 1, 3), bias=False), nn.BatchNorm3d(24), nn.GELU(),
            ResBlock3d(24, 24), ResBlock3d(24, 48, (1, 1, 2)), ResBlock3d(48, 48, dilation=(1, 1, 2)),
            ResBlock3d(48, 72, (1, 1, 2)),
        )
        self.measurement_head = nn.Sequential(
            nn.Conv1d(72, 96, 5, padding=2, bias=False), nn.BatchNorm1d(96), nn.GELU(),
            nn.Conv1d(96, 128, 3, padding=2, dilation=2, bias=False), nn.BatchNorm1d(128), nn.GELU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(128, EMBED_DIM), nn.LayerNorm(EMBED_DIM),
        )
        self.mask_proj = nn.Sequential(nn.Linear(EMBED_DIM, EMBED_DIM), nn.GELU(), nn.Dropout(0.1), nn.Linear(EMBED_DIM, PROJ_DIM))
        self.measurement_proj = nn.Sequential(nn.Linear(EMBED_DIM, EMBED_DIM), nn.GELU(), nn.Dropout(0.1), nn.Linear(EMBED_DIM, PROJ_DIM))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(8.0), dtype=torch.float32))

    def encode_mask(self, x: torch.Tensor) -> torch.Tensor:
        return nn.functional.normalize(self.mask_proj(self.mask_encoder(x)), dim=1)

    def encode_measurement(self, y: torch.Tensor) -> torch.Tensor:
        y = self.measurement_backbone(y).mean(dim=(2, 3))
        y = self.measurement_head(y)
        return nn.functional.normalize(self.measurement_proj(y), dim=1)

    def similarity(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.scale_value() * (self.encode_mask(x) @ self.encode_measurement(y).T)

    def scale_value(self) -> torch.Tensor:
        return self.logit_scale.exp().clamp(max=100.0)


def infonce_loss_and_bound(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    labels = torch.arange(logits.size(0), device=logits.device)
    loss_xy = nn.functional.cross_entropy(logits, labels)
    loss_yx = nn.functional.cross_entropy(logits.T, labels)
    loss = 0.5 * (loss_xy + loss_yx)
    return loss, math.log(logits.size(0)) - loss


def exact_infonce_eval(model: ContrastiveMIModel, x: torch.Tensor, y: torch.Tensor) -> float:
    model.eval()
    zx_parts, zy_parts = [], []
    with torch.no_grad():
        for start in range(0, len(x), ENCODE_BATCH_SIZE):
            stop = start + ENCODE_BATCH_SIZE
            zx_parts.append(model.encode_mask(x[start:stop].to(device)).cpu())
            zy_parts.append(model.encode_measurement(y[start:stop].to(device)).cpu())
    zx = torch.cat(zx_parts, dim=0)
    zy = torch.cat(zy_parts, dim=0)
    scale = float(model.scale_value().detach().cpu())
    try:
        logits = scale * (zx.to(device) @ zy.to(device).T)
    except RuntimeError as exc:
        if "out of memory" not in str(exc).lower():
            raise
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logits = scale * (zx @ zy.T)
    _, mi_lb = infonce_loss_and_bound(logits)
    return float(mi_lb.detach().cpu())


def run_once(dataset: dict[str, object], seed: int, shuffle_measurements: bool) -> dict[str, object]:
    set_seed(seed)
    model = ContrastiveMIModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=MIN_LR)
    train_x, train_y = make_tensors(dataset, dataset["train_idx"], seed, shuffle_measurements)
    val_x, val_y = make_tensors(dataset, dataset["val_idx"], seed, shuffle_measurements)
    full_x, full_y = make_tensors(dataset, dataset["all_idx"], seed, shuffle_measurements)
    train_loader = DataLoader(TensorDataset(train_x, train_y), batch_size=TRAIN_BATCH_SIZE, shuffle=True, drop_last=True)
    best_val, best_epoch, best_state = -1e9, -1, None
    history = []
    start = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_vals = []
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss, mi_lb = infonce_loss_and_bound(model.similarity(xb, yb))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            train_vals.append(float(mi_lb.detach().cpu()))
        scheduler.step()
        train_mi = float(np.mean(train_vals))
        should_eval = (epoch % EVAL_EVERY == 0) or (epoch == EPOCHS)
        if should_eval:
            val_mi = exact_infonce_eval(model, val_x, val_y)
            history.append({"epoch": epoch, "train_mi_lb_nats": train_mi, "val_mi_lb_nats": val_mi, "lr": float(optimizer.param_groups[0]["lr"])})
            print(f"seed={seed} shuffle={shuffle_measurements} epoch={epoch:02d}/{EPOCHS} train={train_mi:.4f} val={val_mi:.4f}")
            if val_mi > best_val:
                best_val, best_epoch = val_mi, epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            print(f"seed={seed} shuffle={shuffle_measurements} epoch={epoch:02d}/{EPOCHS} train={train_mi:.4f}")
    model.load_state_dict(best_state)
    full_mi = exact_infonce_eval(model, full_x, full_y)
    return {
        "seed": seed,
        "shuffle_measurements": shuffle_measurements,
        "best_epoch": best_epoch,
        "best_val_mi_lb_nats": float(best_val),
        "full_dataset_mi_lb_nats": float(full_mi),
        "full_dataset_mi_lb_bits": float(full_mi / math.log(2.0)),
        "full_dataset_exact_ceiling_nats": float(math.log(len(full_x))),
        "epochs": EPOCHS,
        "elapsed_sec": float(time.time() - start),
        "history": history,
    }


def summarize_histories(runs: list[dict[str, object]]) -> dict[str, object]:
    epochs = [h["epoch"] for h in runs[0]["history"]]
    train_arr = np.array([[h["train_mi_lb_nats"] for h in run["history"]] for run in runs], dtype=np.float32)
    val_arr = np.array([[h["val_mi_lb_nats"] for h in run["history"]] for run in runs], dtype=np.float32)
    tail_delta = 0.0 if len(epochs) < 2 else float(np.mean(val_arr[:, -1] - val_arr[:, -1 - min(5, len(epochs) - 1)]))
    return {
        "epochs": epochs,
        "train_mean": train_arr.mean(axis=0).tolist(),
        "train_std": train_arr.std(axis=0).tolist(),
        "val_mean": val_arr.mean(axis=0).tolist(),
        "val_std": val_arr.std(axis=0).tolist(),
        "best_epoch_mean": float(np.mean([run["best_epoch"] for run in runs])),
        "tail_val_delta_mean": tail_delta,
    }


def run_spacing(spacing: float, meta: dict[str, object]) -> dict[str, object]:
    dataset = load_dataset(meta["dataset_dir"])
    aligned_runs = [run_once(dataset, seed, False) for seed in ALIGNED_SEEDS]
    shuffled_runs = [run_once(dataset, seed, True) for seed in SHUFFLED_SEEDS]
    aligned_vals = np.array([r["full_dataset_mi_lb_nats"] for r in aligned_runs], dtype=np.float32)
    shuffled_vals = np.array([r["full_dataset_mi_lb_nats"] for r in shuffled_runs], dtype=np.float32)
    exact_ceiling = float(math.log(dataset["num_samples"]))
    return {
        "grid_spacing_mm": spacing,
        "dataset_dir": meta["dataset_dir"],
        "quick_scan_reference": {
            "mean_mi_lb_nats": meta["quick_mean_mi_lb_nats"],
            "mean_mi_lb_bits": meta["quick_mean_mi_lb_bits"],
            "epochs": meta["quick_epochs"],
        },
        "strict_config": {
            "epochs": EPOCHS, "train_batch_size": TRAIN_BATCH_SIZE, "encode_batch_size": ENCODE_BATCH_SIZE, "eval_every": EVAL_EVERY,
            "aligned_seeds": ALIGNED_SEEDS, "shuffled_seeds": SHUFFLED_SEEDS, "lr": LR, "min_lr": MIN_LR,
            "weight_decay": WEIGHT_DECAY, "embed_dim": EMBED_DIM, "proj_dim": PROJ_DIM, "eval_mode": "exact_full_set_infonce",
        },
        "num_samples": dataset["num_samples"],
        "train_samples": int(len(dataset["train_idx"])),
        "val_samples": int(len(dataset["val_idx"])),
        "preprocess_info": dataset["preprocess_info"],
        "aligned_runs": aligned_runs,
        "shuffled_runs": shuffled_runs,
        "aligned_history_summary": summarize_histories(aligned_runs),
        "shuffled_history_summary": summarize_histories(shuffled_runs),
        "strict_summary": {
            "aligned_mean_mi_lb_nats": float(aligned_vals.mean()),
            "aligned_std_mi_lb_nats": float(aligned_vals.std()),
            "aligned_mean_mi_lb_bits": float(aligned_vals.mean() / math.log(2.0)),
            "shuffled_mean_mi_lb_nats": float(shuffled_vals.mean()),
            "shuffled_std_mi_lb_nats": float(shuffled_vals.std()),
            "gap_vs_shuffle_nats": float(aligned_vals.mean() - shuffled_vals.mean()),
            "delta_vs_quick_scan_nats": float(aligned_vals.mean() - meta["quick_mean_mi_lb_nats"]),
            "exact_eval_ceiling_nats": exact_ceiling,
            "aligned_fraction_of_exact_ceiling": float(aligned_vals.mean() / exact_ceiling),
        },
    }


def make_plots(results: list[dict[str, object]]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), sharex=True)
    axes = axes.ravel()
    for ax, result in zip(axes, results):
        epochs = result["aligned_history_summary"]["epochs"]
        val_mean = np.array(result["aligned_history_summary"]["val_mean"])
        val_std = np.array(result["aligned_history_summary"]["val_std"])
        train_mean = np.array(result["aligned_history_summary"]["train_mean"])
        ax.plot(epochs, train_mean, color="#d95f02", linewidth=2.0, label="train mean")
        ax.plot(epochs, val_mean, color="#1b9e77", linewidth=2.2, label="val mean")
        ax.fill_between(epochs, val_mean - val_std, val_mean + val_std, color="#1b9e77", alpha=0.18)
        ax.axhline(result["strict_summary"]["shuffled_mean_mi_lb_nats"], color="#7570b3", linestyle="--", linewidth=1.5, label="shuffled mean")
        ax.axhline(result["strict_summary"]["exact_eval_ceiling_nats"], color="#111111", linestyle=":", linewidth=1.1, label="ln(N)")
        ax.set_title(f"{int(round(result['grid_spacing_mm']))} mm")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MI lower bound (nats)")
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT_CONVERGENCE, dpi=180, bbox_inches="tight")

    spacings = [r["grid_spacing_mm"] for r in results]
    quick = [r["quick_scan_reference"]["mean_mi_lb_nats"] for r in results]
    strict = [r["strict_summary"]["aligned_mean_mi_lb_nats"] for r in results]
    strict_std = [r["strict_summary"]["aligned_std_mi_lb_nats"] for r in results]
    shuffle = [r["strict_summary"]["shuffled_mean_mi_lb_nats"] for r in results]
    plt.figure(figsize=(10, 6))
    plt.plot(spacings, quick, marker="o", linewidth=1.8, color="#777777", label="quick scan")
    plt.errorbar(spacings, strict, yerr=strict_std, marker="o", linewidth=2.2, capsize=4, color="#1b9e77", label="deep exact recheck")
    plt.plot(spacings, shuffle, marker="s", linewidth=1.8, color="#7570b3", label="shuffled baseline")
    plt.grid(alpha=0.25)
    plt.xlabel("Grid spacing (mm)")
    plt.ylabel("MI lower bound (nats)")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(OUTPUT_SUMMARY, dpi=180, bbox_inches="tight")


def main() -> None:
    print("device =", device)
    selected = load_selected_metadata()
    results = [run_spacing(spacing, selected[spacing]) for spacing in TARGET_SPACINGS]
    bundle = {
        "device": str(device),
        "model_family": "deep_residual_infonce_exact_eval",
        "epochs": EPOCHS,
        "eval_every": EVAL_EVERY,
        "aligned_seeds": ALIGNED_SEEDS,
        "shuffled_seeds": SHUFFLED_SEEDS,
        "results": results,
    }
    OUTPUT_JSON.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    make_plots(results)
    print("saved:", OUTPUT_JSON)
    print("saved:", OUTPUT_CONVERGENCE)
    print("saved:", OUTPUT_SUMMARY)


if __name__ == "__main__":
    main()
