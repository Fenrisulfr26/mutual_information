from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


PROJECT_ROOT = Path(r"F:\OneDrive\foam_imaging_project")
SUMMARY_JSON = PROJECT_ROOT / "calculating_MI" / "MINE" / "grid_spacing_mine_scan_summary.json"
OUTPUT_DIR = PROJECT_ROOT / "calculating_MI" / "VSD_MI"


# 定义环境变量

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


def env_str_list(name: str, default: list[str]) -> list[str]:
    value = os.getenv(name)
    return default if not value else [x.strip() for x in value.split("|") if x.strip()]


TARGET_SPACINGS = sorted(env_float_list("VSD_TARGET_SPACINGS", [5.0, 15.0, 27.0, 59.0]))
CUSTOM_DATASET_DIRS = env_str_list("VSD_CUSTOM_DATASET_DIRS", [])
CUSTOM_DATASET_LABELS = env_str_list("VSD_CUSTOM_DATASET_LABELS", [])
APPEND_CUSTOM_DATASETS = bool(env_int("VSD_APPEND_CUSTOM_DATASETS", 0))
OUTPUT_TAG = os.getenv("VSD_OUTPUT_TAG", "5_15_27_59")
OUTPUT_JSON = OUTPUT_DIR / f"variational_distillation_scan_{OUTPUT_TAG}.json"
OUTPUT_PNG = OUTPUT_DIR / f"variational_distillation_scan_{OUTPUT_TAG}.png"

BASE_SEED = 42
DETERMINISTIC_AE = bool(env_int("VSD_DETERMINISTIC_AE", 1))
LATENT_DIM = env_int("VSD_LATENT_DIM", 128)
IMG_AE_EPOCHS = env_int("VSD_IMG_AE_EPOCHS", 40)
MEAS_AE_EPOCHS = env_int("VSD_MEAS_AE_EPOCHS", 50)
DISTILL_EPOCHS = env_int("VSD_DISTILL_EPOCHS", 60)
DISTILL_EVAL_EVERY = env_int("VSD_DISTILL_EVAL_EVERY", 5)
AE_BATCH_SIZE = env_int("VSD_AE_BATCH_SIZE", 512)
DISTILL_BATCH_SIZE = env_int("VSD_DISTILL_BATCH_SIZE", 512)
ENCODE_BATCH_SIZE = env_int("VSD_ENCODE_BATCH_SIZE", 1024)
ALIGNED_SEEDS = env_int_list("VSD_ALIGNED_SEEDS", [42, 52, 62])
SHUFFLED_SEEDS = env_int_list("VSD_SHUFFLED_SEEDS", [42, 52, 62])
AE_LR = env_float("VSD_AE_LR", 2e-3)
DISTILL_LR = env_float("VSD_DISTILL_LR", 8e-4)
WEIGHT_DECAY = env_float("VSD_WEIGHT_DECAY", 1e-4)
VIB_BETA = env_float("VSD_BETA", 1e-3)

if hasattr(torch, "set_float32_matmul_precision"):
    torch.set_float32_matmul_precision("high")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def split_indices(n: int) -> tuple[np.ndarray, np.ndarray]:
    idx = np.arange(n)
    np.random.default_rng(BASE_SEED).shuffle(idx)
    split = int(0.8 * n)
    return idx[:split], idx[split:]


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
    missing = [x for x in TARGET_SPACINGS if x not in result]
    if missing:
        raise ValueError(f"Missing spacing metadata for: {missing}")
    return result


def load_scan_items() -> list[dict[str, object]]:
    if CUSTOM_DATASET_DIRS and not APPEND_CUSTOM_DATASETS:
        if CUSTOM_DATASET_LABELS and len(CUSTOM_DATASET_LABELS) != len(CUSTOM_DATASET_DIRS):
            raise ValueError("VSD_CUSTOM_DATASET_LABELS must match VSD_CUSTOM_DATASET_DIRS length.")
        labels = CUSTOM_DATASET_LABELS or [f"custom_{i + 1}" for i in range(len(CUSTOM_DATASET_DIRS))]
        return [
            {
                "plot_x": float(i + 1),
                "plot_label": label,
                "dataset_label": label,
                "dataset_dir": dataset_dir,
                "quick_mean_mi_lb_nats": None,
            }
            for i, (label, dataset_dir) in enumerate(zip(labels, CUSTOM_DATASET_DIRS))
        ]

    meta = load_metadata()
    items = [
        {
            "grid_spacing_mm": spacing,
            "plot_x": spacing,
            "plot_label": f"{spacing:g}",
            "dataset_label": f"{spacing:g} mm",
            "dataset_dir": meta[spacing]["dataset_dir"],
            "quick_mean_mi_lb_nats": meta[spacing]["quick_mean_mi_lb_nats"],
        }
        for spacing in TARGET_SPACINGS
    ]
    if CUSTOM_DATASET_DIRS:
        if CUSTOM_DATASET_LABELS and len(CUSTOM_DATASET_LABELS) != len(CUSTOM_DATASET_DIRS):
            raise ValueError("VSD_CUSTOM_DATASET_LABELS must match VSD_CUSTOM_DATASET_DIRS length.")
        labels = CUSTOM_DATASET_LABELS or [f"custom_{i + 1}" for i in range(len(CUSTOM_DATASET_DIRS))]
        max_x = max(float(item["plot_x"]) for item in items) if items else 0.0
        for i, (label, dataset_dir) in enumerate(zip(labels, CUSTOM_DATASET_DIRS)):
            items.append(
                {
                    "plot_x": max_x + 2.0 * (i + 1),
                    "plot_label": label,
                    "dataset_label": label,
                    "dataset_dir": dataset_dir,
                    "quick_mean_mi_lb_nats": None,
                }
            )
    return items


def load_shared_images(dataset_dir: str) -> np.ndarray:
    imgs = np.load(Path(dataset_dir) / "ana_imgs_5x5cm_50x50.npy").astype(np.float32)
    return imgs[:, None, :, :] if imgs.ndim == 3 else imgs.astype(np.float32)


def load_measurements(dataset_dir: str) -> tuple[np.ndarray, dict[str, float]]:
    meas = normalize_measurement_layout(np.load(Path(dataset_dir) / "ana_sim_results.npy"))
    meas_norm, info = preprocess_measurements(meas)
    return meas_norm.reshape(len(meas_norm), -1), info

# 自编码器压缩图像至低维特征
class ImageAutoencoder(nn.Module):
    def __init__(self, latent_dim: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GELU(),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, latent_dim),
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

# 自编码器压缩测量值至低维特征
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


class VariationalDistiller(nn.Module):
    def __init__(self, latent_dim: int):
        super().__init__()
        # 接收完整的图像特征并且经历两个线性层
        self.teacher_proj = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
        )
        # 收3x3x121的测量数据
        self.student_mu = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
        )
        self.student_logvar = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
        )

    def teacher_target(self, img_lat: torch.Tensor) -> torch.Tensor:
        return self.teacher_proj(img_lat) # 调用上面模块然后运行

    # 接收测量数据特征然后输出到高斯分布的均值和对数方差
    def student_posterior(self, meas_lat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mu = self.student_mu(meas_lat)
        logvar = self.student_logvar(meas_lat).clamp(min=-6.0, max=4.0)
        return mu, logvar

    def aligned_terms(self, img_lat: torch.Tensor, meas_lat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        target = self.teacher_target(img_lat).detach()
        mu, logvar = self.student_posterior(meas_lat)
        inv_var = torch.exp(-logvar)
        nll = 0.5 * (((target - mu) ** 2) * inv_var + logvar + math.log(2.0 * math.pi))
        nll = nll.sum(dim=1).mean()
        kl = 0.5 * (torch.exp(logvar) + mu.pow(2) - 1.0 - logvar).sum(dim=1).mean()
        elbo = -(nll + VIB_BETA * kl)
        return elbo, nll, kl


def train_autoencoder(model: nn.Module, train_x: torch.Tensor, val_x: torch.Tensor, epochs: int, binary: bool) -> dict[str, object]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=AE_LR, weight_decay=WEIGHT_DECAY)
    train_loader = DataLoader(TensorDataset(train_x), batch_size=AE_BATCH_SIZE, shuffle=True, drop_last=False)
    best_val = 1e18
    best_state = None
    history = []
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
            if binary:
                train_loss = nn.functional.binary_cross_entropy_with_logits(recon_train, train_x[: min(len(train_x), 512)].to(device)).item()
                val_loss = nn.functional.binary_cross_entropy_with_logits(recon_val, val_x.to(device)).item()
            else:
                train_loss = nn.functional.mse_loss(recon_train, train_x[: min(len(train_x), 512)].to(device)).item()
                val_loss = nn.functional.mse_loss(recon_val, val_x.to(device)).item()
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


def evaluate_distiller(model: VariationalDistiller, img_lat: torch.Tensor, meas_lat: torch.Tensor) -> dict[str, float]:
    model.eval()
    with torch.no_grad():
        elbo, nll, kl = model.aligned_terms(img_lat.to(device), meas_lat.to(device))
    return {
        "elbo_nats": float(elbo.detach().cpu()),
        "nll_nats": float(nll.detach().cpu()),
        "kl_nats": float(kl.detach().cpu()),
    }


def run_vsd(
    img_lat_np: np.ndarray,
    meas_lat_np: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    seed: int,
    shuffle_meas: bool,
) -> dict[str, object]:
    set_seed(seed)
    img_lat = torch.from_numpy(img_lat_np.astype(np.float32))
    meas_lat = torch.from_numpy(meas_lat_np.astype(np.float32))
    if shuffle_meas:
        meas_lat = meas_lat[np.random.default_rng(seed + 1000).permutation(len(meas_lat))]

    train_loader = DataLoader(
        TensorDataset(img_lat[train_idx], meas_lat[train_idx]),
        batch_size=DISTILL_BATCH_SIZE,
        shuffle=True,
        drop_last=False,
    )
    model = VariationalDistiller(LATENT_DIM).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=DISTILL_LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=DISTILL_EPOCHS, eta_min=DISTILL_LR * 0.2)

    best_val = -1e18
    best_epoch = -1
    best_state = None
    history = []
    val_img = img_lat[val_idx]
    val_meas = meas_lat[val_idx]
    full_img = img_lat
    full_meas = meas_lat

    for epoch in range(1, DISTILL_EPOCHS + 1):
        model.train()
        train_elbos = []
        train_nlls = []
        train_kls = []
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            elbo, nll, kl = model.aligned_terms(xb, yb)
            loss = -elbo
            loss.backward()
            optimizer.step()
            train_elbos.append(float(elbo.detach().cpu()))
            train_nlls.append(float(nll.detach().cpu()))
            train_kls.append(float(kl.detach().cpu()))
        scheduler.step()

        if epoch % DISTILL_EVAL_EVERY == 0 or epoch == DISTILL_EPOCHS:
            val_metrics = evaluate_distiller(model, val_img, val_meas)
            history.append(
                {
                    "epoch": epoch,
                    "train_elbo_nats": float(np.mean(train_elbos)),
                    "train_nll_nats": float(np.mean(train_nlls)),
                    "train_kl_nats": float(np.mean(train_kls)),
                    "val_elbo_nats": val_metrics["elbo_nats"],
                    "val_nll_nats": val_metrics["nll_nats"],
                    "val_kl_nats": val_metrics["kl_nats"],
                }
            )
            print(
                f"vsd seed={seed} shuffle={shuffle_meas} epoch={epoch:03d}/{DISTILL_EPOCHS} "
                f"train_elbo={history[-1]['train_elbo_nats']:.4f} val_elbo={val_metrics['elbo_nats']:.4f}"
            )
            if val_metrics["elbo_nats"] > best_val:
                best_val = val_metrics["elbo_nats"]
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            print(
                f"vsd seed={seed} shuffle={shuffle_meas} epoch={epoch:03d}/{DISTILL_EPOCHS} "
                f"train_elbo={float(np.mean(train_elbos)):.4f}"
            )

    model.load_state_dict(best_state)
    full_metrics = evaluate_distiller(model, full_img, full_meas)
    return {
        "seed": seed,
        "shuffle_measurements": shuffle_meas,
        "best_epoch": best_epoch,
        "best_val_elbo_nats": float(best_val),
        "full_dataset_elbo_nats": full_metrics["elbo_nats"],
        "full_dataset_nll_nats": full_metrics["nll_nats"],
        "full_dataset_kl_nats": full_metrics["kl_nats"],
        "history": history,
    }


def summarize_runs(runs: list[dict[str, object]]) -> dict[str, object]:
    elbo_arr = np.array([r["full_dataset_elbo_nats"] for r in runs], dtype=np.float32)
    nll_arr = np.array([r["full_dataset_nll_nats"] for r in runs], dtype=np.float32)
    kl_arr = np.array([r["full_dataset_kl_nats"] for r in runs], dtype=np.float32)
    epochs = [h["epoch"] for h in runs[0]["history"]]
    val_arr = np.array([[h["val_elbo_nats"] for h in r["history"]] for r in runs], dtype=np.float32)
    return {
        "mean_elbo_nats": float(elbo_arr.mean()),
        "std_elbo_nats": float(elbo_arr.std()),
        "mean_nll_nats": float(nll_arr.mean()),
        "mean_kl_nats": float(kl_arr.mean()),
        "epochs": epochs,
        "val_mean": val_arr.mean(axis=0).tolist(),
        "val_std": val_arr.std(axis=0).tolist(),
        "full_values": elbo_arr.tolist(),
    }


def build_plot(results: list[dict[str, object]]) -> None:
    x_values = [r["plot_x"] for r in results]
    labels = [r["plot_label"] for r in results]
    aligned = np.array([r["relative_information"]["aligned_mean_elbo_nats"] for r in results], dtype=np.float32)
    shuffle = np.array([r["relative_information"]["shuffled_mean_elbo_nats"] for r in results], dtype=np.float32)
    gap = np.array([r["relative_information"]["gap_vs_shuffle_nats"] for r in results], dtype=np.float32)
    aligned_std = np.array([r["relative_information"]["aligned_std_elbo_nats"] for r in results], dtype=np.float32)

    fig_width = max(14, 0.42 * len(results) + 6)
    rotate_ticks = len(results) > 16 or bool(CUSTOM_DATASET_DIRS)
    fig, axes = plt.subplots(1, 3, figsize=(fig_width, 4.8))

    ax = axes[0]
    ax.errorbar(x_values, aligned, yerr=aligned_std, marker="o", linewidth=2.0, capsize=4, color="#1b9e77", label="Aligned VSD score")
    ax.plot(x_values, shuffle, marker="s", linewidth=1.7, color="#b22222", label="Shuffled baseline")
    ax.set_title("A. Variational Distillation Score")
    ax.set_xlabel("Dataset / grid spacing" if CUSTOM_DATASET_DIRS else "Grid spacing (mm)")
    ax.set_ylabel("ELBO-like score (nats)")
    ax.set_xticks(x_values, labels, rotation=60 if rotate_ticks else 0, ha="right" if rotate_ticks else "center")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)

    ax = axes[1]
    ax.plot(x_values, gap, marker="o", linewidth=2.2, color="#d95f02")
    ax.fill_between(x_values, 0.0, gap, color="#d95f02", alpha=0.16)
    ax.set_title("B. Relative Information Gap")
    ax.set_xlabel("Dataset / grid spacing" if CUSTOM_DATASET_DIRS else "Grid spacing (mm)")
    ax.set_ylabel("Aligned - shuffled (nats)")
    ax.set_xticks(x_values, labels, rotation=60 if rotate_ticks else 0, ha="right" if rotate_ticks else "center")
    ax.grid(alpha=0.25)

    ax = axes[2]
    rel = (gap - gap.min()) / max(float(gap.max() - gap.min()), 1e-12)
    bars = ax.bar(labels, rel, color=plt.cm.viridis(rel), edgecolor="white")
    for bar, val in zip(bars, gap):
        ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 0.02, f"{val:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0.0, 1.1)
    ax.set_title("C. Normalized Relative Score")
    ax.set_xlabel("Dataset / grid spacing" if CUSTOM_DATASET_DIRS else "Grid spacing (mm)")
    ax.set_ylabel("0-1 normalized")
    ax.tick_params(axis="x", rotation=60 if rotate_ticks else 0)
    ax.grid(alpha=0.25, axis="y")

    fig.suptitle("Sample-Wise Two-Stage Variational Distillation Scan", fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(OUTPUT_PNG, dpi=180, bbox_inches="tight")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("device =", device)
    print("target_spacings =", TARGET_SPACINGS)
    print("custom_dataset_dirs =", CUSTOM_DATASET_DIRS)
    print("append_custom_datasets =", APPEND_CUSTOM_DATASETS)
    scan_items = load_scan_items()

    shared_imgs = load_shared_images(str(scan_items[0]["dataset_dir"]))
    train_idx, val_idx = split_indices(len(shared_imgs))
    img_train = torch.from_numpy(shared_imgs[train_idx].astype(np.float32))
    img_val = torch.from_numpy(shared_imgs[val_idx].astype(np.float32))
    if DETERMINISTIC_AE:
        set_seed(BASE_SEED)
    image_ae = ImageAutoencoder(LATENT_DIM).to(device)

    print("training shared image autoencoder")
    image_ae_info = train_autoencoder(image_ae, img_train, img_val, IMG_AE_EPOCHS, binary=True)
    img_latents = encode_latents(image_ae, torch.from_numpy(shared_imgs.astype(np.float32)))

    results = []
    for item in scan_items:
        print("=" * 80)
        print(f"dataset {item['dataset_label']}")
        meas_np, preprocess_info = load_measurements(str(item["dataset_dir"]))
        meas_train = torch.from_numpy(meas_np[train_idx].astype(np.float32))
        meas_val = torch.from_numpy(meas_np[val_idx].astype(np.float32))
        if DETERMINISTIC_AE:
            set_seed(BASE_SEED)
        meas_ae = MeasurementAutoencoder(meas_np.shape[1], LATENT_DIM).to(device)

        print("training measurement autoencoder")
        meas_ae_info = train_autoencoder(meas_ae, meas_train, meas_val, MEAS_AE_EPOCHS, binary=False)
        meas_latents = encode_latents(meas_ae, torch.from_numpy(meas_np.astype(np.float32)))

        aligned_runs = [run_vsd(img_latents, meas_latents, train_idx, val_idx, seed, False) for seed in ALIGNED_SEEDS]
        shuffled_runs = [run_vsd(img_latents, meas_latents, train_idx, val_idx, seed, True) for seed in SHUFFLED_SEEDS]
        aligned_summary = summarize_runs(aligned_runs)
        shuffled_summary = summarize_runs(shuffled_runs)

        results.append(
            {
                "grid_spacing_mm": item.get("grid_spacing_mm"),
                "plot_x": item["plot_x"],
                "plot_label": item["plot_label"],
                "dataset_label": item["dataset_label"],
                "dataset_dir": item["dataset_dir"],
                "preprocess_info": preprocess_info,
                "quick_scan_reference": {"mean_mi_lb_nats": item["quick_mean_mi_lb_nats"]},
                "shared_image_ae": image_ae_info,
                "measurement_ae": meas_ae_info,
                "aligned_runs": aligned_runs,
                "shuffled_runs": shuffled_runs,
                "aligned_summary": aligned_summary,
                "shuffled_summary": shuffled_summary,
                "relative_information": {
                    "aligned_mean_elbo_nats": aligned_summary["mean_elbo_nats"],
                    "aligned_std_elbo_nats": aligned_summary["std_elbo_nats"],
                    "shuffled_mean_elbo_nats": shuffled_summary["mean_elbo_nats"],
                    "shuffled_std_elbo_nats": shuffled_summary["std_elbo_nats"],
                    "gap_vs_shuffle_nats": aligned_summary["mean_elbo_nats"] - shuffled_summary["mean_elbo_nats"],
                },
            }
        )

    bundle = {
        "device": str(device),
        "method": "two_stage_variational_self_distillation_relative_information",
        "note": "This is a relative information score from a variational distillation objective, not a strict absolute MI estimator.",
        "latent_dim": LATENT_DIM,
        "img_ae_epochs": IMG_AE_EPOCHS,
        "meas_ae_epochs": MEAS_AE_EPOCHS,
        "distill_epochs": DISTILL_EPOCHS,
        "vib_beta": VIB_BETA,
        "base_seed": BASE_SEED,
        "deterministic_ae": DETERMINISTIC_AE,
        "aligned_seeds": ALIGNED_SEEDS,
        "shuffled_seeds": SHUFFLED_SEEDS,
        "custom_dataset_mode": bool(CUSTOM_DATASET_DIRS),
        "append_custom_datasets": APPEND_CUSTOM_DATASETS,
        "results": results,
    }
    OUTPUT_JSON.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    build_plot(results)
    print("saved:", OUTPUT_JSON)
    print("saved:", OUTPUT_PNG)


if __name__ == "__main__":
    main()
