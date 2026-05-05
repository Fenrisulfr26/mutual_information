# VSD_MI

This folder contains the Variational Self-Distillation style relative-information experiments, kept separate from the MINE / InfoNCE results in `calculating_MI/MINE`.

## Files

- `run_variational_distillation_scan.py`: two-stage sample-wise VSD scan script.
- `variational_distillation_scan_5_15_27_59.json`: pilot scan for 5, 15, 27, and 59 mm.
- `variational_distillation_scan_5_15_27_59.png`: pilot scan plot.
- `variational_distillation_scan_all_30_scan.json`: full 30-spacing VSD scan.
- `variational_distillation_scan_all_30_scan.png`: full 30-spacing trend plot.

## Method

The script keeps the same preprocessing principle used in the refined MINE experiments:

1. Per-sample measurement normalization by each sample's maximum value.
2. `log1p` transform.
3. Feature-wise standardization.
4. Separate autoencoders for image and measurement data.
5. Frozen 128-dimensional latents.
6. Variational distillation from measurement latent to image latent.

The reported score is a relative information proxy:

`relative_information = aligned ELBO-like score - shuffled ELBO-like score`

It should be used for spacing-wise trend comparison, not as a strict absolute mutual-information estimate in nats.

## Re-run Examples

Pilot scan:

```powershell
& 'D:\codings\anaconda\envs\diffusion\python.exe' 'F:\OneDrive\foam_imaging_project\calculating_MI\VSD_MI\run_variational_distillation_scan.py'
```

Full 30-spacing scan:

```powershell
$env:VSD_TARGET_SPACINGS='5,7,9,11,13,15,17,19,21,23,25,27,29,31,33,35,37,39,40,41,43,45,47,49,51,53,55,57,59,60'
$env:VSD_OUTPUT_TAG='all_30_scan'
& 'D:\codings\anaconda\envs\diffusion\python.exe' 'F:\OneDrive\foam_imaging_project\calculating_MI\VSD_MI\run_variational_distillation_scan.py'
```

Custom dataset comparison:

```powershell
$env:VSD_CUSTOM_DATASET_DIRS='F:\OneDrive\foam_imaging_project\my_analytical_model\ana_sims_results\ana_sims_results260408_194029_TH0.00|F:\OneDrive\foam_imaging_project\my_analytical_model\ana_sims_results\ana_sims_results260408_201821_TH0.00'
$env:VSD_CUSTOM_DATASET_LABELS='ring_194029|offcenter_201821'
$env:VSD_OUTPUT_TAG='custom_194029_vs_201821'
$env:VSD_DETERMINISTIC_AE='1'
& 'D:\codings\anaconda\envs\diffusion\python.exe' 'F:\OneDrive\foam_imaging_project\calculating_MI\VSD_MI\run_variational_distillation_scan.py'
```

## Current Full-Scan Trend

The full 30-spacing scan peaks at 15 mm and then gradually decreases. Spacings from roughly 51 to 60 mm form the lowest plateau.

Key relative-information gaps:

- 5 mm: 47.01
- 15 mm: 60.85
- 27 mm: 51.82
- 59 mm: 43.83
- 60 mm: 43.80

## Current Custom Dataset Comparison

The custom comparison uses the same VSD hyperparameters as the full scan and fixes AE initialization/shuffling with `BASE_SEED=42`.

- `ring_194029`: gap 51.42
- `offcenter_201821`: gap 45.81

Both datasets share the same 5000 images as the full 30-spacing scan; only the measurement data differ.

## Current 32-Group Comparable Scan

The 30 spacing datasets and the two custom datasets were rerun together in one deterministic VSD process. This uses one shared image autoencoder, the same train/validation split, `BASE_SEED=42`, aligned seeds `[42, 52, 62]`, and shuffled seeds `[42, 52, 62]`.

Outputs:

- `variational_distillation_scan_all_30_plus_custom_194029_201821.json`
- `variational_distillation_scan_all_30_plus_custom_194029_201821.png`
- `variational_distillation_scan_all_32_comparable_trend.png`

Key gaps from the 32-group comparable scan:

- 15 mm: 54.00
- `ring_194029`: 52.17
- 17 mm: 50.97
- `offcenter_201821`: 46.16
- 27 mm: 44.52
- 59 mm: 37.57
- 60 mm: 37.36
