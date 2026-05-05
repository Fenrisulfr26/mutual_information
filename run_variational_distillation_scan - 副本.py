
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
