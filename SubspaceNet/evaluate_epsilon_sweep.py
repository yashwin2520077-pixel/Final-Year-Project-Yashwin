import torch
import numpy as np
import os
from pathlib import Path
from torch.utils.data import DataLoader

from src.models import SubspaceNet
from src.criterions import RMSPELoss
from src.utils import device


# ============================================================
# CONFIGURATION
# ============================================================

M = 2
TAU = 8
RESIDUAL_SCALE = 0.61
BATCH_SIZE = 128

MODEL_PATH = Path(
    "data/weights/final_models/AdaptiveSubspaceNet_MixedSNR_SNRWeighted"
)

TEST_DIR = Path(
    "data/datasets/uniform_bias_spacing/test"
)


# ============================================================
# FIND ALL TEST DATASETS
# ============================================================

test_files = [
    f for f in os.listdir(TEST_DIR)
    if "SubspaceNet_DataSet" in f
    and "SNR=" in f
]

test_files = sorted(
    test_files,
    key=lambda f: int(
        f.split("SNR=")[1].split("_")[0]
    )
)

if len(test_files) != 4:
    raise RuntimeError(
        f"Expected 4 test datasets, found {len(test_files)}: {test_files}"
    )


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print(" RESIDUAL-STRENGTH c = 0.61 : ALL-SNR EVALUATION")
print("=" * 70)
print(f"Device: {device}")
print(f"Model: {MODEL_PATH}")
print(f"Residual scale: {RESIDUAL_SCALE}")
print()


# ============================================================
# LOAD MODEL
# ============================================================

model = SubspaceNet(
    tau=TAU,
    M=M,
    diff_method="root_music"
).to(device)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device
    )
)

model.eval()

criterion = RMSPELoss().to(device)

print("Model loaded successfully.")
print()


# ============================================================
# RESULTS
# ============================================================

print("=" * 70)
print(" RESULTS")
print("=" * 70)

print(
    "SNR(dB) | RMSE(deg) | RMSPE(rad) | Mean Alpha"
)
print(
    "--------|-----------|------------|-----------"
)


results = []


# ============================================================
# EVALUATE EACH SNR
# ============================================================

for fname in test_files:

    # --------------------------------------------------------
    # Extract SNR from filename
    # --------------------------------------------------------
    snr_value = int(
        fname.split("SNR=")[1].split("_")[0]
    )

    # --------------------------------------------------------
    # Load THIS dataset
    # --------------------------------------------------------
    test_dataset = torch.load(
        TEST_DIR / fname,
        weights_only=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        drop_last=False
    )

    # --------------------------------------------------------
    # Set fixed residual strength
    # --------------------------------------------------------
    model.residual_scale = RESIDUAL_SCALE

    rmse_list = []
    alpha_list = []

    # --------------------------------------------------------
    # Evaluate
    # --------------------------------------------------------
    with torch.no_grad():

        for data in test_loader:

            Rx_tau = data[0].to(device)
            doa_true = data[1].to(device)

            doa_pred, _, _, _ = model(Rx_tau)

            # RMSPELoss sums over samples in the batch,
            # so normalize by batch size.
            loss = (
                criterion(doa_pred, doa_true)
                / Rx_tau.shape[0]
            )

            rmse_list.append(loss.item())

            if model.last_alpha is not None:
                alpha_list.append(
                    model.last_alpha.mean().item()
                )

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------
    rmspe_rad = float(np.mean(rmse_list))
    rmse_deg = rmspe_rad * 180.0 / np.pi

    mean_alpha = (
        float(np.mean(alpha_list))
        if alpha_list
        else float("nan")
    )

    results.append(
        (
            snr_value,
            rmspe_rad,
            rmse_deg,
            mean_alpha
        )
    )

    print(
        f"{snr_value:>6}   | "
        f"{rmse_deg:>9.3f} | "
        f"{rmspe_rad:>10.4f} | "
        f"{mean_alpha:>10.3f}"
    )


# ============================================================
# SUMMARY
# ============================================================

print()
print("=" * 70)
print(" SUMMARY")
print("=" * 70)

for snr, rmspe, rmse, alpha in results:

    print(
        f"{snr:+3d} dB -> "
        f"RMSE = {rmse:.3f}°, "
        f"RMSPE = {rmspe:.4f} rad, "
        f"Alpha = {alpha:.3f}"
    )

print()
print("=" * 70)
print(" REFERENCE: c = 0.75")
print("=" * 70)

print("-10 dB -> 7.792°")
print("-5 dB  -> 5.912°")
print("+5 dB  -> 5.763°")
print("+10 dB -> 5.872°")

print()
print("=" * 70)
print(" END")
print("=" * 70)