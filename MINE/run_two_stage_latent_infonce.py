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


def env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    return default if value is None else int(value)


def env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    return default if value is None else float(value)


def env_float_list(name: str, default: list[float]) -> list[float]:
    value = os.getenv(name)
    return default if not value else [float(x.strip()) for x in value.split(",") if x.strip()]


def env_int_list(name: str, default: list[int]) -> list[int]:
    value = os.getenv(name)
    return default if not value else [int(x.strip()) for x in value.split(",") if x.strip()]


TARGET_SPACINGS = env_float_list("MINE_TARGET_SPACINGS", [5.0, 15.0, 27.0, 60.0])
TARGET_SPACINGS = sorted(TARGET_SPACINGS)
OUTPUT_TAG = os.getenv("MINE_OUTPUT_TAG", "5_15_27_60")
OUTPUT_JSON = PROJECT_ROOT / "calculating_MI" / "MINE" / f"two_stage_latent_infonce_{OUTPUT_TAG}.json"
OUTPUT_PNG = PROJECT_ROOT / "calculating_MI" / "MINE" / f"two_stage_latent_infonce_{OUTPUT_TAG}.png"
REPLOT_JSON = os.getenv("MINE_REPLOT_JSON")
BASE_SEED = 42
LATENT_DIM = env_int("MINE_LATENT_DIM", 128)
IMG_AE_EPOCHS = env_int("MINE_IMG_AE_EPOCHS", 80)
MEAS_AE_EPOCHS = env_int("MINE_MEAS_AE_EPOCHS", 100)
MI_EPOCHS = env_int("MINE_MI_EPOCHS", 80)
MI_EVAL_EVERY = env_int("MINE_MI_EVAL_EVERY", 5)
AE_BATCH_SIZE = env_int("MINE_AE_BATCH_SIZE", 256)
MI_BATCH_SIZE = env_int("MINE_MI_BATCH_SIZE", 512)
ENCODE_BATCH_SIZE = env_int("MINE_ENCODE_BATCH_SIZE", 512)
ALIGNED_SEEDS = env_int_list("MINE_ALIGNED_SEEDS", [42, 52, 62])
SHUFFLED_SEEDS = env_int_list("MINE_SHUFFLED_SEEDS", [42, 52])
AE_LR = env_float("MINE_AE_LR", 2e-3)
MI_LR = env_float("MINE_MI_LR", 6e-4)
WEIGHT_DECAY = env_float("MINE_WEIGHT_DECAY", 1e-4)

if hasattr(torch, "set_float32_matmul_precision"):
    torch.set_float32_matmul_precision("high")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_measurement_layout(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 5 and arr.shape[1] == 1:
        arr = arr[:, 0]
    if arr.shape[1:4] == (3, 3, 121):
        return arr.astype(np.float32, copy=False)
    if arr.shape[1:4] == (121, 3, 3):
        return np.transpose(arr, (0, 2, 3, 1)).astype(np.float32, copy=False)
    raise ValueError(f"Unexpected measurement shape: {arr.shape}")


def preprocess_measurements(arr: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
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
        "offset": offset,
        "sample_max_mean_before_norm": float(sample_max.mean()),
        "sample_max_std_before_norm": float(sample_max.std()),
        "sample_max_min_before_norm": float(sample_max.min()),
        "sample_max_max_before_norm": float(sample_max.max()),
    }


def load_metadata() -> dict[float, dict[str, object]]:
    rows = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    result = {}
    for row in rows:
        spacing = float(row["grid_spacing_mm"])
        if spacing in TARGET_SPACINGS:
            result[spacing] = {
                "dataset_dir": row["dataset_dir"].replace("\\\\", "\\"),
                "quick_mean_mi_lb_nats": float(row["summary"]["mean_mi_lb_nats"]),
            }
    return result


def load_shared_images(dataset_dir: str) -> np.ndarray:
    imgs = np.load(Path(dataset_dir) / "ana_imgs_5x5cm_50x50.npy").astype(np.float32)
    return imgs[:, None, :, :] if imgs.ndim == 3 else imgs.astype(np.float32)


def load_measurements(dataset_dir: str) -> tuple[np.ndarray, dict[str, float]]:
    meas = normalize_measurement_layout(np.load(Path(dataset_dir) / "ana_sim_results.npy"))
    meas_norm, info = preprocess_measurements(meas)
    return meas_norm.reshape(len(meas_norm), -1), info


def split_indices(n: int) -> tuple[np.ndarray, np.ndarray]:
    idx = np.arange(n)
    np.random.default_rng(BASE_SEED).shuffle(idx)
    split = int(0.8 * n)
    return idx[:split], idx[split:]


class ImageAutoencoder(nn.Module):
    def __init__(self, latent_dim: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GELU(),
            nn.Flatten(), nn.Linear(64 * 7 * 7, latent_dim),
        )
        self.decoder_fc = nn.Linear(latent_dim, 64 * 7 * 7)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.GELU(),
            nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1), nn.GELU(),
            nn.ConvTranspose2d(16, 1, 4, stride=2, padding=1),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        y = self.decoder_fc(z).view(-1, 64, 7, 7)
        y = self.decoder(y)[:, :, :50, :50]
        return y, z


class MeasurementAutoencoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 512), nn.GELU(),
            nn.Linear(512, 256), nn.GELU(),
            nn.Linear(256, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 256), nn.GELU(),
            nn.Linear(256, 512), nn.GELU(),
            nn.Linear(512, input_dim),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        return self.decoder(z), z


class LatentInfoNCE(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.img_proj = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.meas_proj = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(8.0), dtype=torch.float32))

    def encode_img(self, x: torch.Tensor) -> torch.Tensor:
        return nn.functional.normalize(self.img_proj(x), dim=1)

    def encode_meas(self, y: torch.Tensor) -> torch.Tensor:
        return nn.functional.normalize(self.meas_proj(y), dim=1)

    def similarity(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.logit_scale.exp().clamp(max=100.0) * (self.encode_img(x) @ self.encode_meas(y).T)


def infonce_loss_and_bound(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    labels = torch.arange(logits.size(0), device=logits.device)
    loss = 0.5 * (
        nn.functional.cross_entropy(logits, labels) +
        nn.functional.cross_entropy(logits.T, labels)
    )
    return loss, math.log(logits.size(0)) - loss


def train_autoencoder(model: nn.Module, train_x: torch.Tensor, val_x: torch.Tensor, epochs: int, binary: bool) -> dict[str, object]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=AE_LR, weight_decay=WEIGHT_DECAY)
    train_loader = DataLoader(TensorDataset(train_x), batch_size=AE_BATCH_SIZE, shuffle=True, drop_last=False)
    best_val, best_state, history = 1e18, None, []
    for epoch in range(1, epochs + 1):
        model.train()
        for (xb,) in train_loader:
            xb = xb.to(device)
            optimizer.zero_grad(set_to_none=True)
            recon, _ = model(xb)
            loss = nn.functional.binary_cross_entropy_with_logits(recon, xb) if binary else nn.functional.mse_loss(recon, xb)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            recon_train, _ = model(train_x[: min(len(train_x), 512)].to(device))
            recon_val, _ = model(val_x.to(device))
            train_loss = nn.functional.binary_cross_entropy_with_logits(recon_train, train_x[: min(len(train_x), 512)].to(device)).item() if binary else nn.functional.mse_loss(recon_train, train_x[: min(len(train_x), 512)].to(device)).item()
            val_loss = nn.functional.binary_cross_entropy_with_logits(recon_val, val_x.to(device)).item() if binary else nn.functional.mse_loss(recon_val, val_x.to(device)).item()
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        print(f"ae epoch={epoch:03d}/{epochs} train={train_loss:.6f} val={val_loss:.6f}")
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return {"best_val_loss": float(best_val), "history": history}


def encode_latents(model: nn.Module, x: torch.Tensor) -> np.ndarray:
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(x), ENCODE_BATCH_SIZE):
            xb = x[start : start + ENCODE_BATCH_SIZE].to(device)
            _, z = model(xb)
            outputs.append(z.cpu())
    return torch.cat(outputs, dim=0).numpy().astype(np.float32)


def exact_latent_eval(model: LatentInfoNCE, img_lat: torch.Tensor, meas_lat: torch.Tensor) -> float:
    model.eval()
    with torch.no_grad():
        logits = model.similarity(img_lat.to(device), meas_lat.to(device))
        _, mi_lb = infonce_loss_and_bound(logits)
    return float(mi_lb.detach().cpu())


def run_latent_mi(img_lat_np: np.ndarray, meas_lat_np: np.ndarray, train_idx: np.ndarray, val_idx: np.ndarray, seed: int, shuffle_meas: bool) -> dict[str, object]:
    set_seed(seed)
    img_lat = torch.from_numpy(img_lat_np.astype(np.float32))
    meas_lat = torch.from_numpy(meas_lat_np.astype(np.float32))
    if shuffle_meas:
        meas_lat = meas_lat[np.random.default_rng(seed + 1000).permutation(len(meas_lat))]
    train_loader = DataLoader(TensorDataset(img_lat[train_idx], meas_lat[train_idx]), batch_size=MI_BATCH_SIZE, shuffle=True, drop_last=False)
    model = LatentInfoNCE(LATENT_DIM).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=MI_LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MI_EPOCHS, eta_min=MI_LR * 0.2)
    best_val, best_epoch, best_state, history = -1e9, -1, None, []
    val_img, val_meas = img_lat[val_idx], meas_lat[val_idx]
    full_img, full_meas = img_lat, meas_lat
    for epoch in range(1, MI_EPOCHS + 1):
        model.train()
        train_vals = []
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss, mi_lb = infonce_loss_and_bound(model.similarity(xb, yb))
            loss.backward()
            optimizer.step()
            train_vals.append(float(mi_lb.detach().cpu()))
        scheduler.step()
        if epoch % MI_EVAL_EVERY == 0 or epoch == MI_EPOCHS:
            val_mi = exact_latent_eval(model, val_img, val_meas)
            history.append({"epoch": epoch, "train_mi_lb_nats": float(np.mean(train_vals)), "val_mi_lb_nats": val_mi})
            print(f"latent seed={seed} shuffle={shuffle_meas} epoch={epoch:03d}/{MI_EPOCHS} train={history[-1]['train_mi_lb_nats']:.4f} val={val_mi:.4f}")
            if val_mi > best_val:
                best_val, best_epoch = val_mi, epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            print(f"latent seed={seed} shuffle={shuffle_meas} epoch={epoch:03d}/{MI_EPOCHS} train={float(np.mean(train_vals)):.4f}")
    model.load_state_dict(best_state)
    full_mi = exact_latent_eval(model, full_img, full_meas)
    return {
        "seed": seed,
        "shuffle_measurements": shuffle_meas,
        "best_epoch": best_epoch,
        "best_val_mi_lb_nats": float(best_val),
        "full_dataset_mi_lb_nats": float(full_mi),
        "history": history,
    }


def summarize_runs(runs: list[dict[str, object]]) -> dict[str, object]:
    aligned = np.array([r["full_dataset_mi_lb_nats"] for r in runs], dtype=np.float32)
    epochs = [h["epoch"] for h in runs[0]["history"]]
    val_arr = np.array([[h["val_mi_lb_nats"] for h in r["history"]] for r in runs], dtype=np.float32)
    return {
        "mean_mi_lb_nats": float(aligned.mean()),
        "std_mi_lb_nats": float(aligned.std()),
        "epochs": epochs,
        "val_mean": val_arr.mean(axis=0).tolist(),
        "val_std": val_arr.std(axis=0).tolist(),
    }


def build_plot(results: list[dict[str, object]]) -> None:
    spacings = [r["grid_spacing_mm"] for r in results]
    aligned = [r["strict_summary"]["aligned_mean_mi_lb_nats"] for r in results]
    aligned_std = [r["strict_summary"]["aligned_std_mi_lb_nats"] for r in results]
    shuffle = [r["strict_summary"]["shuffled_mean_mi_lb_nats"] for r in results]
    gap = [r["strict_summary"]["gap_vs_shuffle_nats"] for r in results]
    img_ae = [r["shared_image_ae"]["best_val_loss"] for r in results]
    meas_ae = [r["measurement_ae"]["best_val_loss"] for r in results]
    gap_arr = np.array(gap, dtype=np.float32)
    aligned_arr = np.array(aligned, dtype=np.float32)
    relative = (gap_arr - gap_arr.min()) / max(float(gap_arr.max() - gap_arr.min()), 1e-12)
    delta_gap = np.diff(gap_arr)
    delta_mid = 0.5 * (np.array(spacings[1:], dtype=np.float32) + np.array(spacings[:-1], dtype=np.float32))

    fig_width = max(16, 0.42 * len(spacings) + 7)
    fig, axes = plt.subplots(2, 2, figsize=(fig_width, 9))
    xtick_step = 1 if len(spacings) <= 16 else 2
    xticks = spacings[::xtick_step]
    peak_idx = int(np.argmax(gap_arr))
    low_idx = int(np.argmin(gap_arr))

    ax = axes[0, 0]
    ax.errorbar(spacings, aligned, yerr=aligned_std, marker="o", capsize=3, linewidth=2.0, color="#1b9e77", label="Aligned MI")
    ax.plot(spacings, shuffle, marker="s", linewidth=1.6, color="#7570b3", alpha=0.85, label="Shuffled baseline")
    ax.scatter([spacings[peak_idx]], [aligned[peak_idx]], color="#d95f02", s=65, zorder=4, label="Peak")
    ax.scatter([spacings[low_idx]], [aligned[low_idx]], color="#b22222", s=65, zorder=4, label="Lowest")
    raw_margin = max(0.015, 0.08 * float(aligned_arr.max() - aligned_arr.min()))
    ax.set_ylim(float(aligned_arr.min() - raw_margin), float(aligned_arr.max() + raw_margin))
    ax.set_title("A. Raw MI With Tight Y-Range")
    ax.set_xlabel("Grid spacing (mm)")
    ax.set_ylabel("MI lower bound (nats)")
    ax.set_xticks(xticks)
    ax.tick_params(axis="x", rotation=60)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, ncol=2)

    ax = axes[0, 1]
    ax.plot(spacings, gap, marker="o", linewidth=2.3, color="#d95f02", label="Aligned - shuffled")
    ax.fill_between(spacings, gap_arr.min(), gap_arr, color="#d95f02", alpha=0.14)
    gap_margin = max(0.015, 0.08 * float(gap_arr.max() - gap_arr.min()))
    ax.set_ylim(float(gap_arr.min() - gap_margin), float(gap_arr.max() + gap_margin))
    ax.set_title("B. Baseline-Corrected Information")
    ax.set_xlabel("Grid spacing (mm)")
    ax.set_ylabel("Gap vs shuffled (nats)")
    ax.set_xticks(xticks)
    ax.tick_params(axis="x", rotation=60)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)

    ax = axes[1, 0]
    colors = plt.cm.viridis(relative)
    ax.bar(spacings, relative, width=1.4 if len(spacings) > 10 else 0.8, color=colors, edgecolor="white", linewidth=0.6)
    ax.plot(spacings, relative, color="#1f2937", linewidth=1.4, alpha=0.8)
    ax.set_title("C. Relative Contrast Score")
    ax.set_xlabel("Grid spacing (mm)")
    ax.set_ylabel("Normalized gap (0-1)")
    ax.set_ylim(-0.02, 1.05)
    ax.set_xticks(xticks)
    ax.tick_params(axis="x", rotation=60)
    ax.grid(alpha=0.25, axis="y")

    ax = axes[1, 1]
    bar_colors = ["#1b9e77" if x >= 0 else "#b22222" for x in delta_gap]
    ax.bar(delta_mid, delta_gap, width=1.5 if len(spacings) > 10 else 0.9, color=bar_colors, alpha=0.85)
    ax.axhline(0.0, color="#222222", linewidth=1.0)
    ax.set_title("D. Change From One Spacing To The Next")
    ax.set_xlabel("Midpoint between adjacent spacings (mm)")
    ax.set_ylabel("Delta gap (nats)")
    ax.set_xticks(xticks)
    ax.tick_params(axis="x", rotation=60)
    ax.grid(alpha=0.25, axis="y")

    fig.suptitle("Two-Stage Sample-Wise Latent InfoNCE Trend", fontsize=15, y=0.98)
    fig.tight_layout()
    fig.savefig(OUTPUT_PNG, dpi=180, bbox_inches="tight")


def main() -> None:
    print("device =", device)
    if REPLOT_JSON:
        bundle = json.loads(Path(REPLOT_JSON).read_text(encoding="utf-8"))
        build_plot(bundle["results"])
        print("replotted from:", REPLOT_JSON)
        print("saved:", OUTPUT_PNG)
        return
    meta = load_metadata()
    first_spacing = TARGET_SPACINGS[0]
    shared_imgs = load_shared_images(meta[first_spacing]["dataset_dir"])
    train_idx, val_idx = split_indices(len(shared_imgs))
    img_train = torch.from_numpy(shared_imgs[train_idx].astype(np.float32))
    img_val = torch.from_numpy(shared_imgs[val_idx].astype(np.float32))
    image_ae = ImageAutoencoder(LATENT_DIM).to(device)
    print("training shared image autoencoder")
    image_ae_info = train_autoencoder(image_ae, img_train, img_val, IMG_AE_EPOCHS, binary=True)
    img_latents = encode_latents(image_ae, torch.from_numpy(shared_imgs.astype(np.float32)))

    results = []
    for spacing in TARGET_SPACINGS:
        print("=" * 80)
        print(f"spacing {spacing:.0f} mm")
        meas_np, preprocess_info = load_measurements(meta[spacing]["dataset_dir"])
        meas_train = torch.from_numpy(meas_np[train_idx].astype(np.float32))
        meas_val = torch.from_numpy(meas_np[val_idx].astype(np.float32))
        meas_ae = MeasurementAutoencoder(meas_np.shape[1], LATENT_DIM).to(device)
        print("training measurement autoencoder")
        meas_ae_info = train_autoencoder(meas_ae, meas_train, meas_val, MEAS_AE_EPOCHS, binary=False)
        meas_latents = encode_latents(meas_ae, torch.from_numpy(meas_np.astype(np.float32)))

        aligned_runs = [run_latent_mi(img_latents, meas_latents, train_idx, val_idx, seed, False) for seed in ALIGNED_SEEDS]
        shuffled_runs = [run_latent_mi(img_latents, meas_latents, train_idx, val_idx, seed, True) for seed in SHUFFLED_SEEDS]
        aligned_summary = summarize_runs(aligned_runs)
        shuffled_summary = summarize_runs(shuffled_runs)
        results.append(
            {
                "grid_spacing_mm": spacing,
                "dataset_dir": meta[spacing]["dataset_dir"],
                "preprocess_info": preprocess_info,
                "quick_scan_reference": {"mean_mi_lb_nats": meta[spacing]["quick_mean_mi_lb_nats"]},
                "shared_image_ae": image_ae_info,
                "measurement_ae": meas_ae_info,
                "aligned_runs": aligned_runs,
                "shuffled_runs": shuffled_runs,
                "strict_summary": {
                    "aligned_mean_mi_lb_nats": aligned_summary["mean_mi_lb_nats"],
                    "aligned_std_mi_lb_nats": aligned_summary["std_mi_lb_nats"],
                    "shuffled_mean_mi_lb_nats": shuffled_summary["mean_mi_lb_nats"],
                    "shuffled_std_mi_lb_nats": shuffled_summary["std_mi_lb_nats"],
                    "gap_vs_shuffle_nats": aligned_summary["mean_mi_lb_nats"] - shuffled_summary["mean_mi_lb_nats"],
                    "delta_vs_quick_scan_nats": aligned_summary["mean_mi_lb_nats"] - meta[spacing]["quick_mean_mi_lb_nats"],
                },
                "aligned_history_summary": aligned_summary,
                "shuffled_history_summary": shuffled_summary,
            }
        )

    bundle = {
        "device": str(device),
        "method": "two_stage_autoencoder_plus_latent_infonce",
        "latent_dim": LATENT_DIM,
        "img_ae_epochs": IMG_AE_EPOCHS,
        "meas_ae_epochs": MEAS_AE_EPOCHS,
        "mi_epochs": MI_EPOCHS,
        "aligned_seeds": ALIGNED_SEEDS,
        "shuffled_seeds": SHUFFLED_SEEDS,
        "results": results,
    }
    OUTPUT_JSON.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    build_plot(results)
    print("saved:", OUTPUT_JSON)
    print("saved:", OUTPUT_PNG)


if __name__ == "__main__":
    main()
