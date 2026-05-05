from pathlib import Path
import nbformat as nbf


NOTEBOOK_PATH = Path(
    r"F:\OneDrive\foam_imaging_project\calculating_MI\MINE\strict_mine_recheck_5_15_27_60mm.ipynb"
)


def main() -> None:
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(
        nbf.v4.new_markdown_cell(
            """# Strict MINE Recheck For 5 mm, 15 mm, 27 mm, 60 mm

This notebook re-checks the previous MINE-style mutual-information comparison under a stricter training budget.

- target spacings: `5`, `15`, `27`, `60` mm
- longer training: `50` epochs
- repeated aligned seeds: `5`
- repeated shuffled-pair seeds: `3`
- outputs:
  - strict per-dataset results JSON
  - convergence plot
  - final spacing-vs-MI comparison plot

Important: the reported values are still **neural lower bounds** rather than exact closed-form MI."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """import json
import math
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


SUMMARY_JSON = Path(r"F:\\OneDrive\\foam_imaging_project\\calculating_MI\\MINE\\grid_spacing_mine_scan_summary.json")
RESULT_JSON = Path(r"F:\\OneDrive\\foam_imaging_project\\calculating_MI\\MINE\\strict_mine_recheck_5_15_27_60mm.json")
CONVERGENCE_PNG = Path(r"F:\\OneDrive\\foam_imaging_project\\calculating_MI\\MINE\\strict_mine_recheck_5_15_27_60mm_convergence.png")
COMPARISON_PNG = Path(r"F:\\OneDrive\\foam_imaging_project\\calculating_MI\\MINE\\strict_mine_recheck_5_15_27_60mm_summary.png")

TARGET_SPACINGS = [5.0, 15.0, 27.0, 60.0]
BASE_SEED = 42
ALIGNED_SEEDS = [42, 52, 62, 72, 82]
SHUFFLED_SEEDS = [42, 52, 62]
STRICT_EPOCHS = 50
TRAIN_BATCH_SIZE = 128
EVAL_BATCH_SIZE = 256
LR = 2e-4
WEIGHT_DECAY = 1e-4

if hasattr(torch, "set_float32_matmul_precision"):
    torch.set_float32_matmul_precision("high")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device =", device)
print("strict_epochs =", STRICT_EPOCHS)
print("aligned_seeds =", ALIGNED_SEEDS)
print("shuffled_seeds =", SHUFFLED_SEEDS)"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """summary_data = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
dataset_lookup = {}
for entry in summary_data:
    spacing = float(entry["grid_spacing_mm"])
    dataset_lookup[spacing] = {
        "dataset_dir": entry["dataset_dir"].replace("\\\\\\\\", "\\\\"),
        "quick_mean_mi_lb_nats": float(entry["summary"]["mean_mi_lb_nats"]),
        "quick_mean_mi_lb_bits": float(entry["summary"]["mean_mi_lb_bits"]),
        "quick_epochs": int(entry["runs"][0]["epochs"]),
    }

selected = {spacing: dataset_lookup[spacing] for spacing in TARGET_SPACINGS}
selected"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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
    img_path = dataset_dir / "ana_imgs_5x5cm_50x50.npy"
    meas_path = dataset_dir / "ana_sim_results.npy"

    imgs = np.load(img_path).astype(np.float32)
    meas = np.load(meas_path).astype(np.float32)

    if imgs.ndim == 4 and imgs.shape[1] == 1:
        imgs = imgs[:, 0]
    if imgs.ndim != 3:
        raise ValueError(f"Unexpected image shape: {imgs.shape}")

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
        "img_path": str(img_path),
        "meas_path": str(meas_path),
        "imgs": imgs,
        "meas_norm": meas_norm,
        "num_samples": int(len(imgs)),
        "train_idx": train_idx,
        "val_idx": val_idx,
        "all_idx": indices,
        "preprocess_info": preprocess_info,
    }"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """class MaskEncoder(nn.Module):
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
    return loss, mi_lb"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """def make_loader(dataset, indices, seed, shuffle_measurements=False, batch_size=128, drop_last=False):
    imgs = dataset["imgs"]
    meas_norm = dataset["meas_norm"]
    x = torch.from_numpy(imgs[indices][:, None, :, :].astype(np.float32))
    y = torch.from_numpy(meas_norm[indices][:, None, :, :, :].astype(np.float32))
    if shuffle_measurements:
        perm_rng = np.random.default_rng(seed + 1000)
        perm = perm_rng.permutation(len(indices))
        y = y[perm]
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        TensorDataset(x, y),
        batch_size=batch_size,
        shuffle=True,
        drop_last=drop_last,
        generator=generator,
    )


def evaluate_infonce(model, loader):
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


def summarize_histories(runs):
    epochs = [h["epoch"] for h in runs[0]["history"]]
    train_arr = np.array([[h["train_mi_lb_nats"] for h in run["history"]] for run in runs], dtype=np.float32)
    val_arr = np.array([[h["val_mi_lb_nats"] for h in run["history"]] for run in runs], dtype=np.float32)
    return {
        "epochs": epochs,
        "train_mean": train_arr.mean(axis=0).tolist(),
        "train_std": train_arr.std(axis=0).tolist(),
        "val_mean": val_arr.mean(axis=0).tolist(),
        "val_std": val_arr.std(axis=0).tolist(),
        "last_val_mean": float(val_arr[:, -1].mean()),
        "tail_val_delta_mean": float(np.mean(val_arr[:, -1] - val_arr[:, -5])),
    }


def run_once(dataset, seed, shuffle_measurements=False, epochs=STRICT_EPOCHS):
    set_seed(seed)
    model = ContrastiveMIModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    train_loader = make_loader(dataset, dataset["train_idx"], seed, shuffle_measurements=shuffle_measurements, batch_size=TRAIN_BATCH_SIZE, drop_last=True)
    val_loader = make_loader(dataset, dataset["val_idx"], seed, shuffle_measurements=shuffle_measurements, batch_size=EVAL_BATCH_SIZE, drop_last=False)
    full_loader = make_loader(dataset, dataset["all_idx"], seed, shuffle_measurements=shuffle_measurements, batch_size=EVAL_BATCH_SIZE, drop_last=False)

    best_val = -1e9
    best_state = None
    history = []
    start_time = time.time()

    for epoch in range(1, epochs + 1):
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
        val_mi = evaluate_infonce(model, val_loader)
        history.append({"epoch": epoch, "train_mi_lb_nats": train_mi, "val_mi_lb_nats": val_mi})
        print(
            f"seed={seed} shuffle={shuffle_measurements} "
            f"epoch={epoch:02d}/{epochs} train_lb={train_mi:.6f} val_lb={val_mi:.6f}"
        )
        if val_mi > best_val:
            best_val = val_mi
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    full_mi = evaluate_infonce(model, full_loader)
    return {
        "seed": seed,
        "shuffle_measurements": shuffle_measurements,
        "best_val_mi_lb_nats": float(best_val),
        "full_dataset_mi_lb_nats": float(full_mi),
        "full_dataset_mi_lb_bits": float(full_mi / math.log(2.0)),
        "epochs": epochs,
        "elapsed_sec": float(time.time() - start_time),
        "history": history,
    }


def strict_recheck_for_spacing(spacing_mm, meta):
    print("=" * 80)
    print(f"Strict recheck for grid spacing {spacing_mm:.0f} mm")
    print(meta["dataset_dir"])
    dataset = load_dataset(meta["dataset_dir"])
    print("num_samples =", dataset["num_samples"], "preprocess_info =", dataset["preprocess_info"])

    aligned_runs = [run_once(dataset, seed, shuffle_measurements=False, epochs=STRICT_EPOCHS) for seed in ALIGNED_SEEDS]
    shuffled_runs = [run_once(dataset, seed, shuffle_measurements=True, epochs=STRICT_EPOCHS) for seed in SHUFFLED_SEEDS]

    aligned_vals = np.array([r["full_dataset_mi_lb_nats"] for r in aligned_runs], dtype=np.float32)
    shuffled_vals = np.array([r["full_dataset_mi_lb_nats"] for r in shuffled_runs], dtype=np.float32)

    aligned_hist = summarize_histories(aligned_runs)
    shuffled_hist = summarize_histories(shuffled_runs)

    strict_summary = {
        "aligned_mean_mi_lb_nats": float(aligned_vals.mean()),
        "aligned_std_mi_lb_nats": float(aligned_vals.std()),
        "aligned_mean_mi_lb_bits": float(aligned_vals.mean() / math.log(2.0)),
        "shuffled_mean_mi_lb_nats": float(shuffled_vals.mean()),
        "shuffled_std_mi_lb_nats": float(shuffled_vals.std()),
        "shuffled_mean_mi_lb_bits": float(shuffled_vals.mean() / math.log(2.0)),
        "gap_vs_shuffle_nats": float(aligned_vals.mean() - shuffled_vals.mean()),
        "delta_vs_quick_scan_nats": float(aligned_vals.mean() - meta["quick_mean_mi_lb_nats"]),
        "ranking_signal_over_shuffle_std": float(
            (aligned_vals.mean() - shuffled_vals.mean()) / max(float(shuffled_vals.std()), 1e-6)
        ),
    }

    result = {
        "grid_spacing_mm": float(spacing_mm),
        "dataset_dir": meta["dataset_dir"],
        "quick_scan_reference": {
            "mean_mi_lb_nats": meta["quick_mean_mi_lb_nats"],
            "mean_mi_lb_bits": meta["quick_mean_mi_lb_bits"],
            "epochs": meta["quick_epochs"],
        },
        "strict_config": {
            "aligned_seeds": ALIGNED_SEEDS,
            "shuffled_seeds": SHUFFLED_SEEDS,
            "epochs": STRICT_EPOCHS,
            "train_batch_size": TRAIN_BATCH_SIZE,
            "eval_batch_size": EVAL_BATCH_SIZE,
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
        },
        "num_samples": dataset["num_samples"],
        "train_samples": int(len(dataset["train_idx"])),
        "val_samples": int(len(dataset["val_idx"])),
        "preprocess_info": dataset["preprocess_info"],
        "aligned_runs": aligned_runs,
        "shuffled_runs": shuffled_runs,
        "aligned_history_summary": aligned_hist,
        "shuffled_history_summary": shuffled_hist,
        "strict_summary": strict_summary,
    }
    return result"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """all_results = []
for spacing in TARGET_SPACINGS:
    all_results.append(strict_recheck_for_spacing(spacing, selected[spacing]))

all_results"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """result_bundle = {
    "device": str(device),
    "target_spacings_mm": TARGET_SPACINGS,
    "strict_epochs": STRICT_EPOCHS,
    "aligned_seeds": ALIGNED_SEEDS,
    "shuffled_seeds": SHUFFLED_SEEDS,
    "results": all_results,
}

RESULT_JSON.write_text(json.dumps(result_bundle, indent=2), encoding="utf-8")
print(f"Saved strict recheck JSON to: {RESULT_JSON}")"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """fig, axes = plt.subplots(2, 2, figsize=(16, 10), sharex=True, sharey=False)
axes = axes.ravel()

for ax, result in zip(axes, all_results):
    spacing = result["grid_spacing_mm"]
    aligned_runs = result["aligned_runs"]
    epochs = result["aligned_history_summary"]["epochs"]
    mean_train = np.array(result["aligned_history_summary"]["train_mean"])
    std_train = np.array(result["aligned_history_summary"]["train_std"])
    mean_val = np.array(result["aligned_history_summary"]["val_mean"])
    std_val = np.array(result["aligned_history_summary"]["val_std"])

    for run in aligned_runs:
        ax.plot(
            epochs,
            [h["val_mi_lb_nats"] for h in run["history"]],
            color="#b8c7e0",
            linewidth=1.0,
            alpha=0.55,
        )

    ax.plot(epochs, mean_train, color="#d95f02", label="Aligned train mean", linewidth=2.0)
    ax.fill_between(epochs, mean_train - std_train, mean_train + std_train, color="#d95f02", alpha=0.15)
    ax.plot(epochs, mean_val, color="#1b9e77", label="Aligned val mean", linewidth=2.3)
    ax.fill_between(epochs, mean_val - std_val, mean_val + std_val, color="#1b9e77", alpha=0.18)
    ax.axhline(
        result["strict_summary"]["shuffled_mean_mi_lb_nats"],
        color="#7570b3",
        linestyle="--",
        linewidth=1.5,
        label="Shuffled mean",
    )
    ax.axhline(
        result["quick_scan_reference"]["mean_mi_lb_nats"],
        color="#666666",
        linestyle=":",
        linewidth=1.5,
        label="Quick scan mean",
    )
    ax.set_title(f"{int(round(spacing))} mm")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MI Lower Bound (nats)")
    ax.grid(alpha=0.25)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False)
fig.suptitle("Strict Recheck Convergence Across Grid Spacings", y=1.02, fontsize=15)
fig.tight_layout()
fig.savefig(CONVERGENCE_PNG, dpi=180, bbox_inches="tight")
plt.show()

print(f"Saved convergence plot to: {CONVERGENCE_PNG}")"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """spacings = [r["grid_spacing_mm"] for r in all_results]
quick_means = [r["quick_scan_reference"]["mean_mi_lb_nats"] for r in all_results]
strict_means = [r["strict_summary"]["aligned_mean_mi_lb_nats"] for r in all_results]
strict_stds = [r["strict_summary"]["aligned_std_mi_lb_nats"] for r in all_results]
shuffle_means = [r["strict_summary"]["shuffled_mean_mi_lb_nats"] for r in all_results]
shuffle_stds = [r["strict_summary"]["shuffled_std_mi_lb_nats"] for r in all_results]

plt.figure(figsize=(10, 6))
plt.plot(spacings, quick_means, marker="o", linewidth=1.8, color="#777777", label="Quick scan (12 epochs, 1 seed)")
plt.errorbar(
    spacings,
    strict_means,
    yerr=strict_stds,
    marker="o",
    linewidth=2.2,
    capsize=4,
    color="#1b9e77",
    label="Strict aligned recheck (50 epochs, 5 seeds)",
)
plt.errorbar(
    spacings,
    shuffle_means,
    yerr=shuffle_stds,
    marker="s",
    linewidth=1.8,
    capsize=4,
    color="#7570b3",
    label="Strict shuffled baseline (50 epochs, 3 seeds)",
)

for x, y in zip(spacings, strict_means):
    plt.text(x, y + 0.03, f"{y:.3f}", ha="center", va="bottom", fontsize=9)

plt.title("Strict MINE Recheck: Mutual Information vs Grid Spacing")
plt.xlabel("Grid Spacing (mm)")
plt.ylabel("MI Lower Bound (nats)")
plt.grid(alpha=0.25)
plt.legend(frameon=False)
plt.tight_layout()
plt.savefig(COMPARISON_PNG, dpi=180, bbox_inches="tight")
plt.show()

print(f"Saved summary plot to: {COMPARISON_PNG}")"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """compact_summary = []
for result in all_results:
    compact_summary.append(
        {
            "grid_spacing_mm": result["grid_spacing_mm"],
            "quick_scan_mean_nats": result["quick_scan_reference"]["mean_mi_lb_nats"],
            "strict_aligned_mean_nats": result["strict_summary"]["aligned_mean_mi_lb_nats"],
            "strict_aligned_std_nats": result["strict_summary"]["aligned_std_mi_lb_nats"],
            "strict_shuffled_mean_nats": result["strict_summary"]["shuffled_mean_mi_lb_nats"],
            "delta_vs_quick_scan_nats": result["strict_summary"]["delta_vs_quick_scan_nats"],
            "tail_val_delta_mean_nats": result["aligned_history_summary"]["tail_val_delta_mean"],
        }
    )

compact_summary"""
        )
    )

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "diffusion",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.10"},
    }
    NOTEBOOK_PATH.write_text(nbf.writes(nb), encoding="utf-8")
    print(f"Wrote notebook to: {NOTEBOOK_PATH}")


if __name__ == "__main__":
    main()
