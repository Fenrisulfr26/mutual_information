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
DEFAULT_DIR_A = PROJECT_ROOT / "my_analytical_model" / "ana_sims_results" / "ana_sims_results260408_201821_TH0.00"
DEFAULT_DIR_B = PROJECT_ROOT / "my_analytical_model" / "ana_sims_results" / "ana_sims_results260408_194029_TH0.00"


def env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    return default if value is None else int(value)


def env_int_list(name: str, default: list[int]) -> list[int]:
    value = os.getenv(name)
    return default if not value else [int(x.strip()) for x in value.split(",") if x.strip()]


DIR_A = Path(os.getenv("MINE_DATASET_DIR_A", str(DEFAULT_DIR_A)))
DIR_B = Path(os.getenv("MINE_DATASET_DIR_B", str(DEFAULT_DIR_B)))
OUTPUT_TAG = os.getenv("MINE_OUTPUT_TAG", f"{DIR_A.name}_vs_{DIR_B.name}")
OUTPUT_JSON = PROJECT_ROOT / "calculating_MI" / "MINE" / f"two_measurement_dirs_latent_infonce_{OUTPUT_TAG}.json"
OUTPUT_PNG = PROJECT_ROOT / "calculating_MI" / "MINE" / f"two_measurement_dirs_latent_infonce_{OUTPUT_TAG}.png"

BASE_SEED = 42
LATENT_DIM = env_int("MINE_LATENT_DIM", 128)
AE_EPOCHS = env_int("MINE_MEAS_AE_EPOCHS", 60)
MI_EPOCHS = env_int("MINE_MI_EPOCHS", 80)
MI_EVAL_EVERY = env_int("MINE_MI_EVAL_EVERY", 5)
AE_BATCH_SIZE = env_int("MINE_AE_BATCH_SIZE", 512)
MI_BATCH_SIZE = env_int("MINE_MI_BATCH_SIZE", 1024)
ENCODE_BATCH_SIZE = env_int("MINE_ENCODE_BATCH_SIZE", 1024)
ALIGNED_SEEDS = env_int_list("MINE_ALIGNED_SEEDS", [42, 52, 62, 72, 82])
SHUFFLED_SEEDS = env_int_list("MINE_SHUFFLED_SEEDS", [42, 52, 62, 72, 82])
AE_LR = float(os.getenv("MINE_AE_LR", "2e-3"))
MI_LR = float(os.getenv("MINE_MI_LR", "6e-4"))
WEIGHT_DECAY = float(os.getenv("MINE_WEIGHT_DECAY", "1e-4"))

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


def read_note(dataset_dir: Path) -> str | None:
    txt_files = sorted(dataset_dir.glob("*.txt"))
    if not txt_files:
        return None
    return txt_files[0].read_text(encoding="utf-8", errors="ignore").strip()


def load_measurements(dataset_dir: Path) -> tuple[np.ndarray, dict[str, float], tuple[int, ...]]:
    meas = normalize_measurement_layout(np.load(dataset_dir / "ana_sim_results.npy"))
    raw_shape = tuple(int(x) for x in meas.shape)
    meas_norm, info = preprocess_measurements(meas)
    return meas_norm.reshape(len(meas_norm), -1), info, raw_shape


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
        self.a_proj = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.b_proj = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(8.0), dtype=torch.float32))

    def encode_a(self, x: torch.Tensor) -> torch.Tensor:
        return nn.functional.normalize(self.a_proj(x), dim=1)

    def encode_b(self, y: torch.Tensor) -> torch.Tensor:
        return nn.functional.normalize(self.b_proj(y), dim=1)

    def similarity(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        scale = self.logit_scale.exp().clamp(max=100.0)
        return scale * (self.encode_a(x) @ self.encode_b(y).T)


def infonce_loss_and_bound(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    labels = torch.arange(logits.size(0), device=logits.device)
    loss = 0.5 * (
        nn.functional.cross_entropy(logits, labels) +
        nn.functional.cross_entropy(logits.T, labels)
    )
    return loss, math.log(logits.size(0)) - loss


def train_autoencoder(model: nn.Module, train_x: torch.Tensor, val_x: torch.Tensor, label: str) -> dict[str, object]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=AE_LR, weight_decay=WEIGHT_DECAY)
    train_loader = DataLoader(TensorDataset(train_x), batch_size=AE_BATCH_SIZE, shuffle=True, drop_last=False)
    best_val = 1e18
    best_state = None
    history = []
    for epoch in range(1, AE_EPOCHS + 1):
        model.train()
        for (xb,) in train_loader:
            xb = xb.to(device)
            optimizer.zero_grad(set_to_none=True)
            recon, _ = model(xb)
            loss = nn.functional.mse_loss(recon, xb)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            recon_train, _ = model(train_x[: min(len(train_x), 512)].to(device))
            recon_val, _ = model(val_x.to(device))
            train_loss = nn.functional.mse_loss(recon_train, train_x[: min(len(train_x), 512)].to(device)).item()
            val_loss = nn.functional.mse_loss(recon_val, val_x.to(device)).item()
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        print(f"{label} ae epoch={epoch:03d}/{AE_EPOCHS} train={train_loss:.6f} val={val_loss:.6f}")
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


def exact_latent_eval(model: LatentInfoNCE, a_lat: torch.Tensor, b_lat: torch.Tensor) -> float:
    model.eval()
    with torch.no_grad():
        logits = model.similarity(a_lat.to(device), b_lat.to(device))
        _, mi_lb = infonce_loss_and_bound(logits)
    return float(mi_lb.detach().cpu())


def run_latent_mi(
    a_lat_np: np.ndarray,
    b_lat_np: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    seed: int,
    shuffle_b: bool,
) -> dict[str, object]:
    set_seed(seed)
    a_lat = torch.from_numpy(a_lat_np.astype(np.float32))
    b_lat = torch.from_numpy(b_lat_np.astype(np.float32))
    if shuffle_b:
        b_lat = b_lat[np.random.default_rng(seed + 1000).permutation(len(b_lat))]
    train_loader = DataLoader(
        TensorDataset(a_lat[train_idx], b_lat[train_idx]),
        batch_size=MI_BATCH_SIZE,
        shuffle=True,
        drop_last=False,
    )
    model = LatentInfoNCE(LATENT_DIM).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=MI_LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MI_EPOCHS, eta_min=MI_LR * 0.2)
    best_val = -1e9
    best_epoch = -1
    best_state = None
    history = []
    val_a = a_lat[val_idx]
    val_b = b_lat[val_idx]
    full_a = a_lat
    full_b = b_lat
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
            val_mi = exact_latent_eval(model, val_a, val_b)
            history.append(
                {
                    "epoch": epoch,
                    "train_mi_lb_nats": float(np.mean(train_vals)),
                    "val_mi_lb_nats": val_mi,
                }
            )
            print(
                f"latent seed={seed} shuffle={shuffle_b} "
                f"epoch={epoch:03d}/{MI_EPOCHS} train={history[-1]['train_mi_lb_nats']:.4f} val={val_mi:.4f}"
            )
            if val_mi > best_val:
                best_val = val_mi
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            print(f"latent seed={seed} shuffle={shuffle_b} epoch={epoch:03d}/{MI_EPOCHS} train={float(np.mean(train_vals)):.4f}")
    model.load_state_dict(best_state)
    full_mi = exact_latent_eval(model, full_a, full_b)
    return {
        "seed": seed,
        "shuffle_measurements_b": shuffle_b,
        "best_epoch": best_epoch,
        "best_val_mi_lb_nats": float(best_val),
        "full_dataset_mi_lb_nats": float(full_mi),
        "history": history,
    }


def summarize_runs(runs: list[dict[str, object]]) -> dict[str, object]:
    full_arr = np.array([r["full_dataset_mi_lb_nats"] for r in runs], dtype=np.float32)
    epochs = [h["epoch"] for h in runs[0]["history"]]
    val_arr = np.array([[h["val_mi_lb_nats"] for h in r["history"]] for r in runs], dtype=np.float32)
    return {
        "mean_mi_lb_nats": float(full_arr.mean()),
        "std_mi_lb_nats": float(full_arr.std()),
        "epochs": epochs,
        "val_mean": val_arr.mean(axis=0).tolist(),
        "val_std": val_arr.std(axis=0).tolist(),
        "full_values": full_arr.tolist(),
    }


def build_plot(bundle: dict[str, object]) -> None:
    aligned = bundle["aligned_summary"]
    shuffled = bundle["shuffled_summary"]
    aligned_runs = bundle["aligned_runs"]
    shuffled_runs = bundle["shuffled_runs"]

    aligned_vals = np.array(aligned["full_values"], dtype=np.float32)
    shuffled_vals = np.array(shuffled["full_values"], dtype=np.float32)
    aligned_hist = np.array([[h["val_mi_lb_nats"] for h in run["history"]] for run in aligned_runs], dtype=np.float32)
    shuffled_hist = np.array([[h["val_mi_lb_nats"] for h in run["history"]] for run in shuffled_runs], dtype=np.float32)
    epochs = aligned["epochs"]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    ax = axes[0, 0]
    ax.plot(epochs, aligned_hist.mean(axis=0), color="#1b9e77", linewidth=2.2, label="Aligned")
    ax.fill_between(
        epochs,
        aligned_hist.mean(axis=0) - aligned_hist.std(axis=0),
        aligned_hist.mean(axis=0) + aligned_hist.std(axis=0),
        color="#1b9e77",
        alpha=0.16,
    )
    ax.plot(epochs, shuffled_hist.mean(axis=0), color="#b22222", linewidth=2.0, label="Shuffled baseline")
    ax.fill_between(
        epochs,
        shuffled_hist.mean(axis=0) - shuffled_hist.std(axis=0),
        shuffled_hist.mean(axis=0) + shuffled_hist.std(axis=0),
        color="#b22222",
        alpha=0.14,
    )
    ax.set_title("A. Validation MI During Training")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MI lower bound (nats)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)

    ax = axes[0, 1]
    labels = ["Aligned", "Shuffled"]
    means = [aligned["mean_mi_lb_nats"], shuffled["mean_mi_lb_nats"]]
    stds = [aligned["std_mi_lb_nats"], shuffled["std_mi_lb_nats"]]
    colors = ["#1b9e77", "#b22222"]
    ax.bar(labels, means, yerr=stds, capsize=4, color=colors, alpha=0.85)
    ax.set_title("B. Full-Dataset MI Estimate")
    ax.set_ylabel("MI lower bound (nats)")
    ax.grid(alpha=0.25, axis="y")

    ax = axes[1, 0]
    for idx, val in enumerate(aligned_vals, start=1):
        ax.scatter(1, float(val), color="#1b9e77", s=46, alpha=0.85)
        ax.text(1.03, float(val), f"s{idx}", fontsize=8, va="center")
    for idx, val in enumerate(shuffled_vals, start=1):
        ax.scatter(2, float(val), color="#b22222", s=46, alpha=0.85)
        ax.text(2.03, float(val), f"s{idx}", fontsize=8, va="center")
    ax.set_xlim(0.6, 2.55)
    ax.set_xticks([1, 2], ["Aligned", "Shuffled"])
    ax.set_ylabel("Per-seed full MI (nats)")
    ax.set_title("C. Seed-by-Seed Stability")
    ax.grid(alpha=0.25, axis="y")

    ax = axes[1, 1]
    preprocess_a = bundle["dataset_a"]["preprocess_info"]
    preprocess_b = bundle["dataset_b"]["preprocess_info"]
    raw_means = [preprocess_a["sample_max_mean_before_norm"], preprocess_b["sample_max_mean_before_norm"]]
    raw_stds = [preprocess_a["sample_max_std_before_norm"], preprocess_b["sample_max_std_before_norm"]]
    ax.bar(["A sample max", "B sample max"], raw_means, yerr=raw_stds, capsize=4, color=["#4c78a8", "#f58518"], alpha=0.88)
    ax.set_title("D. Sample-Wise Norm Scale Before Division")
    ax.set_ylabel("Per-sample max (raw units)")
    ax.grid(alpha=0.25, axis="y")

    gap = aligned["mean_mi_lb_nats"] - shuffled["mean_mi_lb_nats"]
    fig.suptitle(f"Two-Stage Sample-Wise Latent InfoNCE\nAligned minus shuffled = {gap:.4f} nats", fontsize=14, y=0.98)
    fig.tight_layout()
    fig.savefig(OUTPUT_PNG, dpi=180, bbox_inches="tight")


def main() -> None:
    print("device =", device)
    print("dataset A =", DIR_A)
    print("dataset B =", DIR_B)

    a_np, a_preprocess, a_shape = load_measurements(DIR_A)
    b_np, b_preprocess, b_shape = load_measurements(DIR_B)
    if len(a_np) != len(b_np):
        raise ValueError(f"Dataset size mismatch: {len(a_np)} vs {len(b_np)}")

    train_idx, val_idx = split_indices(len(a_np))
    a_train = torch.from_numpy(a_np[train_idx].astype(np.float32))
    a_val = torch.from_numpy(a_np[val_idx].astype(np.float32))
    b_train = torch.from_numpy(b_np[train_idx].astype(np.float32))
    b_val = torch.from_numpy(b_np[val_idx].astype(np.float32))

    ae_a = MeasurementAutoencoder(a_np.shape[1], LATENT_DIM).to(device)
    ae_b = MeasurementAutoencoder(b_np.shape[1], LATENT_DIM).to(device)

    print("training measurement autoencoder A")
    ae_a_info = train_autoencoder(ae_a, a_train, a_val, "A")
    print("training measurement autoencoder B")
    ae_b_info = train_autoencoder(ae_b, b_train, b_val, "B")

    a_latents = encode_latents(ae_a, torch.from_numpy(a_np.astype(np.float32)))
    b_latents = encode_latents(ae_b, torch.from_numpy(b_np.astype(np.float32)))

    aligned_runs = [run_latent_mi(a_latents, b_latents, train_idx, val_idx, seed, False) for seed in ALIGNED_SEEDS]
    shuffled_runs = [run_latent_mi(a_latents, b_latents, train_idx, val_idx, seed, True) for seed in SHUFFLED_SEEDS]
    aligned_summary = summarize_runs(aligned_runs)
    shuffled_summary = summarize_runs(shuffled_runs)

    bundle = {
        "device": str(device),
        "method": "two_stage_measurement_autoencoder_plus_latent_infonce",
        "latent_dim": LATENT_DIM,
        "ae_epochs": AE_EPOCHS,
        "mi_epochs": MI_EPOCHS,
        "aligned_seeds": ALIGNED_SEEDS,
        "shuffled_seeds": SHUFFLED_SEEDS,
        "dataset_a": {
            "dataset_dir": str(DIR_A),
            "measurement_shape": a_shape,
            "note": read_note(DIR_A),
            "preprocess_info": a_preprocess,
            "autoencoder": ae_a_info,
        },
        "dataset_b": {
            "dataset_dir": str(DIR_B),
            "measurement_shape": b_shape,
            "note": read_note(DIR_B),
            "preprocess_info": b_preprocess,
            "autoencoder": ae_b_info,
        },
        "aligned_runs": aligned_runs,
        "shuffled_runs": shuffled_runs,
        "aligned_summary": aligned_summary,
        "shuffled_summary": shuffled_summary,
        "strict_summary": {
            "aligned_mean_mi_lb_nats": aligned_summary["mean_mi_lb_nats"],
            "aligned_std_mi_lb_nats": aligned_summary["std_mi_lb_nats"],
            "shuffled_mean_mi_lb_nats": shuffled_summary["mean_mi_lb_nats"],
            "shuffled_std_mi_lb_nats": shuffled_summary["std_mi_lb_nats"],
            "gap_vs_shuffle_nats": aligned_summary["mean_mi_lb_nats"] - shuffled_summary["mean_mi_lb_nats"],
        },
    }
    OUTPUT_JSON.write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")
    build_plot(bundle)
    print("saved:", OUTPUT_JSON)
    print("saved:", OUTPUT_PNG)


if __name__ == "__main__":
    main()
