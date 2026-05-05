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
CVAE_JSON = (
    PROJECT_ROOT
    / "MF_forward"
    / "CVAE_recon"
    / "executed_grid_spacing_runs"
    / "diagnostic_best_checkpoint"
    / "cvae_best_checkpoint_diagnostic.json"
)
OUTPUT_DIR = PROJECT_ROOT / "calculating_MI" / "MINE" / "crosscheck_27_60"
OUTPUT_JSON = OUTPUT_DIR / "mi_crosscheck_27_60.json"
OUTPUT_PNG = OUTPUT_DIR / "mi_crosscheck_27_60.png"

TARGET_SPACINGS = [27.0, 60.0]
BASE_SEED = 42
SEEDS = [42, 52, 62]

INFO_NCE_EPOCHS = 35
INFO_NCE_TRAIN_BATCH_SIZE = 256
INFO_NCE_EVAL_BATCH_SIZE = 1000
INFO_NCE_LR = 2e-4
INFO_NCE_WEIGHT_DECAY = 1e-4

NWJ_EPOCHS = 45
NWJ_BATCH_SIZE = 256
NWJ_LR = 1e-4
NWJ_WEIGHT_DECAY = 1e-4
NWJ_EVAL_SHUFFLES = 8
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
    return {float(item["grid_spacing_mm"]): item["dataset_dir"] for item in data["results"]}


def load_cvae_summary() -> Dict[float, Dict[str, float]]:
    data = json.loads(CVAE_JSON.read_text(encoding="utf-8"))
    summary = {}
    for key, value in data["spacing_summary"].items():
        spacing = float(key)
        summary[spacing] = {
            "best_val_mean": float(value["best_val_mean"]),
            "best_val_std": float(value["best_val_std"]),
            "best_epoch_mean": float(value["best_epoch_mean"]),
        }
    return summary


def preprocess_measurements(arr: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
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


def load_dataset(dataset_dir: str) -> Dict[str, object]:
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


class NWJCriticModel(nn.Module):
    def __init__(self, embed_dim: int = 128, hidden_dim: int = 256):
        super().__init__()
        self.mask_encoder = MaskEncoder(out_dim=embed_dim)
        self.measurement_encoder = MeasurementEncoder(out_dim=embed_dim)
        self.critic = nn.Sequential(
            nn.Linear(embed_dim * 4, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def encode(self, x: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        zx = self.mask_encoder(x)
        zy = self.measurement_encoder(y)
        return zx, zy

    def score_from_embeds(self, zx: torch.Tensor, zy: torch.Tensor) -> torch.Tensor:
        feats = torch.cat([zx, zy, zx - zy, zx * zy], dim=1)
        return self.critic(feats).squeeze(1)

    def score(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        zx, zy = self.encode(x, y)
        return self.score_from_embeds(zx, zy)


def infonce_loss_and_bound(logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    labels = torch.arange(logits.size(0), device=logits.device)
    loss_xy = nn.functional.cross_entropy(logits, labels)
    loss_yx = nn.functional.cross_entropy(logits.T, labels)
    loss = 0.5 * (loss_xy + loss_yx)
    mi_lb = math.log(logits.size(0)) - loss
    return loss, mi_lb


def nwj_loss_and_bound(joint_scores: torch.Tensor, marginal_scores: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    joint_mean = joint_scores.mean()
    marginal_term = torch.exp(marginal_scores - 1.0).mean()
    mi_lb = joint_mean - marginal_term
    return -mi_lb, mi_lb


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


def evaluate_infonce(model: ContrastiveMIModel, x: torch.Tensor, y: torch.Tensor) -> float:
    model.eval()
    with torch.no_grad():
        logits = model.similarity(x.to(device), y.to(device))
        _, mi_lb = infonce_loss_and_bound(logits)
    return float(mi_lb.detach().cpu())


def evaluate_nwj(model: NWJCriticModel, x: torch.Tensor, y: torch.Tensor, shuffles: int, seed: int) -> float:
    model.eval()
    with torch.no_grad():
        x = x.to(device)
        y = y.to(device)
        zx, zy = model.encode(x, y)
        joint_scores = model.score_from_embeds(zx, zy)
        values = []
        for rep in range(shuffles):
            gen = torch.Generator(device=device if device.type == "cuda" else "cpu")
            gen.manual_seed(seed + 10000 + rep)
            perm = torch.randperm(zy.size(0), generator=gen, device=zy.device)
            marginal_scores = model.score_from_embeds(zx, zy[perm])
            _, mi_lb = nwj_loss_and_bound(joint_scores, marginal_scores)
            values.append(float(mi_lb.detach().cpu()))
    return float(np.mean(values))


def run_infonce(dataset: Dict[str, object], seed: int, shuffle_measurements: bool) -> Dict[str, object]:
    set_seed(seed)
    model = ContrastiveMIModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=INFO_NCE_LR, weight_decay=INFO_NCE_WEIGHT_DECAY)
    train_loader = make_loader(
        dataset,
        dataset["train_idx"],
        seed=seed,
        batch_size=INFO_NCE_TRAIN_BATCH_SIZE,
        shuffle_measurements=shuffle_measurements,
    )
    val_x, val_y = tensors_from_indices(dataset, dataset["val_idx"], shuffle_measurements=shuffle_measurements, seed=seed)
    history = []
    best_val = -1e9
    best_state = None
    start = time.time()

    for epoch in range(1, INFO_NCE_EPOCHS + 1):
        model.train()
        train_values = []
        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model.similarity(x_batch, y_batch)
            loss, mi_lb = infonce_loss_and_bound(logits)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            train_values.append(float(mi_lb.detach().cpu()))

        train_mi = float(np.mean(train_values))
        val_mi = evaluate_infonce(model, val_x, val_y)
        history.append({"epoch": epoch, "train_mi_lb_nats": train_mi, "val_mi_lb_nats": val_mi})
        print(
            f"[InfoNCE] shuffle={shuffle_measurements} seed={seed} "
            f"epoch={epoch:02d}/{INFO_NCE_EPOCHS} train={train_mi:.6f} val={val_mi:.6f}"
        )
        if val_mi > best_val:
            best_val = val_mi
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    full_x, full_y = tensors_from_indices(dataset, dataset["all_idx"], shuffle_measurements=shuffle_measurements, seed=seed)
    full_eval_x = full_x[dataset["val_idx"].shape[0] * 0 : len(full_x)]  # keep type stable
    del full_eval_x
    full_mi = evaluate_infonce(model, val_x, val_y)
    return {
        "seed": seed,
        "shuffle_measurements": shuffle_measurements,
        "epochs": INFO_NCE_EPOCHS,
        "train_batch_size": INFO_NCE_TRAIN_BATCH_SIZE,
        "eval_batch_size": int(val_x.shape[0]),
        "eval_ceiling_nats": float(math.log(max(1, int(val_x.shape[0])))),
        "best_val_mi_lb_nats": float(best_val),
        "selected_model_val_mi_lb_nats": float(full_mi),
        "elapsed_sec": float(time.time() - start),
        "history": history,
    }


def run_nwj(dataset: Dict[str, object], seed: int, shuffle_measurements: bool) -> Dict[str, object]:
    set_seed(seed)
    model = NWJCriticModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=NWJ_LR, weight_decay=NWJ_WEIGHT_DECAY)
    train_loader = make_loader(
        dataset,
        dataset["train_idx"],
        seed=seed,
        batch_size=NWJ_BATCH_SIZE,
        shuffle_measurements=shuffle_measurements,
    )
    val_x, val_y = tensors_from_indices(dataset, dataset["val_idx"], shuffle_measurements=shuffle_measurements, seed=seed)
    history = []
    best_val = -1e9
    best_state = None
    start = time.time()

    for epoch in range(1, NWJ_EPOCHS + 1):
        model.train()
        train_values = []
        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            joint_scores = model.score(x_batch, y_batch)
            perm = torch.randperm(y_batch.size(0), device=y_batch.device)
            marginal_scores = model.score(x_batch, y_batch[perm])
            loss, mi_lb = nwj_loss_and_bound(joint_scores, marginal_scores)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            train_values.append(float(mi_lb.detach().cpu()))

        train_mi = float(np.mean(train_values))
        val_mi = evaluate_nwj(model, val_x, val_y, shuffles=NWJ_EVAL_SHUFFLES, seed=seed)
        history.append({"epoch": epoch, "train_mi_lb_nats": train_mi, "val_mi_lb_nats": val_mi})
        print(
            f"[NWJ] shuffle={shuffle_measurements} seed={seed} "
            f"epoch={epoch:02d}/{NWJ_EPOCHS} train={train_mi:.6f} val={val_mi:.6f}"
        )
        if val_mi > best_val:
            best_val = val_mi
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    selected_val = evaluate_nwj(model, val_x, val_y, shuffles=NWJ_EVAL_SHUFFLES, seed=seed)
    return {
        "seed": seed,
        "shuffle_measurements": shuffle_measurements,
        "epochs": NWJ_EPOCHS,
        "train_batch_size": NWJ_BATCH_SIZE,
        "eval_size": int(val_x.shape[0]),
        "eval_shuffles": NWJ_EVAL_SHUFFLES,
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


def plot_summary(results: List[Dict[str, object]], cvae_summary: Dict[float, Dict[str, float]]) -> None:
    spacings = [item["grid_spacing_mm"] for item in results]
    infonce_means = [item["estimators"]["infonce"]["aligned_summary"]["mean_mi_lb_nats"] for item in results]
    infonce_stds = [item["estimators"]["infonce"]["aligned_summary"]["std_mi_lb_nats"] for item in results]
    nwj_means = [item["estimators"]["nwj"]["aligned_summary"]["mean_mi_lb_nats"] for item in results]
    nwj_stds = [item["estimators"]["nwj"]["aligned_summary"]["std_mi_lb_nats"] for item in results]
    cvae_vals = [cvae_summary[s]["best_val_mean"] for s in spacings]
    cvae_stds = [cvae_summary[s]["best_val_std"] for s in spacings]

    x = np.arange(len(spacings), dtype=np.float32)
    width = 0.24

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    ax = axes[0]
    ax.bar(x - width / 2, infonce_means, width=width, yerr=infonce_stds, capsize=4, label="InfoNCE (aligned)")
    ax.bar(x + width / 2, nwj_means, width=width, yerr=nwj_stds, capsize=4, label="NWJ (aligned)")
    ax.set_xticks(x, [f"{int(s)} mm" for s in spacings])
    ax.set_ylabel("MI Lower Bound (nats)")
    ax.set_title("27 mm vs 60 mm: Two MI Estimators")
    ax.grid(alpha=0.25, axis="y")
    ax.legend()

    ax2 = axes[1]
    ax2.errorbar(spacings, infonce_means, yerr=infonce_stds, marker="o", linewidth=2.0, capsize=4, label="InfoNCE")
    ax2.errorbar(spacings, nwj_means, yerr=nwj_stds, marker="s", linewidth=2.0, capsize=4, label="NWJ")
    ax2.set_xlabel("Grid Spacing (mm)")
    ax2.set_ylabel("MI Lower Bound (nats)")
    ax2.grid(alpha=0.25)
    ax2.set_title("MI Cross-Check vs CVAE Difficulty")

    ax3 = ax2.twinx()
    ax3.errorbar(
        spacings,
        cvae_vals,
        yerr=cvae_stds,
        marker="^",
        linestyle="--",
        linewidth=2.0,
        color="black",
        capsize=4,
        label="CVAE best val loss",
    )
    ax3.set_ylabel("CVAE Best Val Loss")

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax3.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper center")

    plt.tight_layout()
    fig.savefig(OUTPUT_PNG, dpi=180)
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    dataset_dirs = load_dataset_dirs()
    cvae_summary = load_cvae_summary()

    all_results = []
    for spacing in TARGET_SPACINGS:
        print(f"\n=== Loading dataset for spacing {spacing:.0f} mm ===")
        dataset = load_dataset(dataset_dirs[spacing])
        spacing_result = {
            "grid_spacing_mm": spacing,
            "dataset_dir": dataset["dataset_dir"],
            "num_samples": dataset["num_samples"],
            "preprocess_info": dataset["preprocess_info"],
            "estimators": {
                "infonce": {"aligned_runs": [], "shuffled_runs": []},
                "nwj": {"aligned_runs": [], "shuffled_runs": []},
            },
        }

        for seed in SEEDS:
            spacing_result["estimators"]["infonce"]["aligned_runs"].append(
                run_infonce(dataset, seed=seed, shuffle_measurements=False)
            )
        for seed in SEEDS:
            spacing_result["estimators"]["infonce"]["shuffled_runs"].append(
                run_infonce(dataset, seed=seed, shuffle_measurements=True)
            )

        for seed in SEEDS:
            spacing_result["estimators"]["nwj"]["aligned_runs"].append(
                run_nwj(dataset, seed=seed, shuffle_measurements=False)
            )
        for seed in SEEDS:
            spacing_result["estimators"]["nwj"]["shuffled_runs"].append(
                run_nwj(dataset, seed=seed, shuffle_measurements=True)
            )

        for estimator_name in ("infonce", "nwj"):
            est = spacing_result["estimators"][estimator_name]
            est["aligned_summary"] = summarize_runs(est["aligned_runs"])
            est["shuffled_summary"] = summarize_runs(est["shuffled_runs"])
            est["gap_vs_shuffle_nats"] = (
                est["aligned_summary"]["mean_mi_lb_nats"] - est["shuffled_summary"]["mean_mi_lb_nats"]
            )

        if spacing in cvae_summary:
            spacing_result["cvae_reference"] = cvae_summary[spacing]

        all_results.append(spacing_result)

    payload = {
        "device": str(device),
        "target_spacings_mm": TARGET_SPACINGS,
        "seeds": SEEDS,
        "configs": {
            "infonce": {
                "epochs": INFO_NCE_EPOCHS,
                "train_batch_size": INFO_NCE_TRAIN_BATCH_SIZE,
                "eval_batch_size": INFO_NCE_EVAL_BATCH_SIZE,
                "lr": INFO_NCE_LR,
                "weight_decay": INFO_NCE_WEIGHT_DECAY,
            },
            "nwj": {
                "epochs": NWJ_EPOCHS,
                "train_batch_size": NWJ_BATCH_SIZE,
                "eval_shuffles": NWJ_EVAL_SHUFFLES,
                "lr": NWJ_LR,
                "weight_decay": NWJ_WEIGHT_DECAY,
            },
        },
        "results": all_results,
        "notes": [
            "InfoNCE is re-evaluated on the entire validation split to reduce the previous batch-size ceiling issue.",
            "NWJ is added as a second lower-bound estimator without the same explicit log(batch) cap.",
            "CVAE best-validation-loss diagnostics are overlaid only as task-level reference.",
        ],
    }
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    plot_summary(all_results, cvae_summary)
    print(f"\nSaved JSON to: {OUTPUT_JSON}")
    print(f"Saved figure to: {OUTPUT_PNG}")


if __name__ == "__main__":
    main()
