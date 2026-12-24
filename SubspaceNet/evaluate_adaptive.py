"""""
Evaluate trained Adaptive SubspaceNet + generate comparative graphs.
Author: Yashwin R (3122254003016)

Baselines are REAL measured numbers from main.py evaluation runs (per-SNR
specialist SubspaceNet + classical Root-MUSIC), converted to degrees via
RMSPE_radians * 180/pi -- the SAME formula used for the adaptive model below,
so all three curves are measured identically.
"""
import torch
import numpy as np
import os
from pathlib import Path
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.models import SubspaceNet
from src.criterions import RMSPELoss
from src.utils import device

print("=" * 70)
print(" EVALUATING ADAPTIVE SUBSPACENET + COMPARATIVE GRAPHS")
print("=" * 70)
print(" Device: " + str(device))


M = 2
tau = 8
N = 8
MODEL_PATH = Path("data/weights/final_models/AdaptiveSubspaceNet_MixedSNR_SNRWeighted")
TEST_DIR = Path("data/datasets/ideal_wav_clean/test")


model = SubspaceNet(tau=tau, M=M, diff_method="root_music").to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()
print(" Loaded model: " + str(MODEL_PATH))

criterion = RMSPELoss().to(device)

test_files = [f for f in os.listdir(TEST_DIR) if "SubspaceNet_DataSet" in f]
test_files = sorted(test_files)
print(" Found " + str(len(test_files)) + " test datasets")

print("")
print("=" * 70)
print(" ADAPTIVE MODEL RESULTS")
print("=" * 70)
print("  " + "SNR(dB)".ljust(10) + "RMSPE(rad)".ljust(13) + "RMSE(deg)".ljust(12) + "Mean Alpha".ljust(12) + "Regime")
print("  " + "-"*10 + "-"*13 + "-"*12 + "-"*12 + "-"*20)

results = []

for fname in test_files:
    snr = "?"
    if "SNR=" in fname:
        snr = fname.split("SNR=")[1].split("_")[0]

    test_dataset = torch.load(TEST_DIR / fname, weights_only=False)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False, drop_last=False)

    rmse_list = []
    alpha_list = []
    with torch.no_grad():
        for data in test_loader:
            Rx_tau = data[0].to(device)
            doa_true = data[1].to(device)
            doa_pred, _, _, _ = model(Rx_tau)
            if len(rmse_list) == 0:
                print("TRUE DOA:", doa_true[0].detach().cpu().numpy() * 180 / np.pi)
                print("PRED DOA:", doa_pred[0].detach().cpu().numpy() * 180 / np.pi)
            loss = criterion(doa_pred, doa_true) / Rx_tau.shape[0]
            rmse_list.append(loss.item())
            if model.last_alpha is not None:
                alpha_list.append(model.last_alpha.mean().item())

    rmse_rad = np.mean(rmse_list)
    rmse_deg = rmse_rad * 180 / np.pi
    mean_alpha = np.mean(alpha_list) if alpha_list else 0

    if mean_alpha >= 0.9:
        regime = "PASS-THROUGH"
    elif mean_alpha >= 0.7:
        regime = "LIGHT DENOISE"
    elif mean_alpha >= 0.4:
        regime = "MODERATE"
    else:
        regime = "HEAVY DENOISE"

    print("  " + str(snr).ljust(10) + str(round(rmse_rad, 4)).ljust(13) + str(round(rmse_deg, 3)).ljust(12) +
          str(round(mean_alpha, 3)).ljust(12) + regime)
    results.append((int(float(snr)), rmse_deg, mean_alpha, rmse_rad))

results.sort(key=lambda r: r[0])
snr_vals = [r[0] for r in results]
adaptive_rmse = [r[1] for r in results]
alpha_vals = [r[2] for r in results]
adaptive_rmspe = [r[3] for r in results]

# ------------------------------------------------------------------
# REAL measured baselines from main.py (RMSPE radians -> degrees *57.2958).
# Vanilla = per-SNR specialist SubspaceNet (root_music).
# Classical = classical Root-MUSIC.
# NOTE: +5 dB baselines are PENDING (dataset not yet regenerated). Use None
#       so the line simply has a gap there instead of plotting a fake value.
# ------------------------------------------------------------------
RAD2DEG = 180.0 / np.pi
# vanilla SubspaceNet (root_music) test loss, RMSPE:
vanilla_rmspe   = {-10: 0.13640, -5: 0.10036, 5: 0.11114, 10: 0.13292}
classical_rmspe = {-10: 0.22770, -5: 0.12882, 5: 0.11678, 10: 0.11556}


def to_deg(d, s):
    v = d.get(s, None)
    return (v * RAD2DEG) if (v is not None) else np.nan

vanilla_list   = [to_deg(vanilla_rmspe, s) for s in snr_vals]
classical_list = [to_deg(classical_rmspe, s) for s in snr_vals]

# PLOT 1: RMSE vs SNR
fig, ax = plt.subplots(1, 1, figsize=(9, 6))
ax.plot(snr_vals, classical_list, 'r--o', linewidth=2, markersize=8, label='Classical Root-MUSIC')
ax.plot(snr_vals, vanilla_list, 'b-.s', linewidth=2, markersize=8, label='SubspaceNet (per-SNR specialist)')
ax.plot(snr_vals, adaptive_rmse, 'g-^', linewidth=2.5, markersize=10, label='Adaptive SubspaceNet (single blind model, Ours)')
ax.set_xlabel('SNR (dB)', fontsize=13, fontweight='bold')
ax.set_ylabel('RMSE (degrees)', fontsize=13, fontweight='bold')
ax.set_title('RMSE vs SNR - Adaptive vs Baselines (8-ULA, 2 Sources, NarrowBand)', fontsize=12, fontweight='bold')
ax.legend(fontsize=10, loc='upper right')
ax.grid(True, alpha=0.3)
ax.set_xticks(snr_vals)
plt.tight_layout()
plt.savefig("rmse_vs_snr_comparison.png", dpi=150, bbox_inches='tight')
plt.close()

# PLOT 2: Alpha vs SNR
fig2, ax2 = plt.subplots(1, 1, figsize=(9, 6))
colors = ['#E74C3C' if a < 0.4 else '#F39C12' if a < 0.7 else '#F1C40F' if a < 0.9 else '#2ECC71' for a in alpha_vals]
ax2.bar(snr_vals, alpha_vals, width=2.5, color=colors, edgecolor='black', linewidth=1)
for s, a in zip(snr_vals, alpha_vals):
    ax2.text(s, a + 0.02, str(round(a, 2)), ha='center', fontsize=11, fontweight='bold')
ax2.axhline(y=0.9, color='green', linestyle='--', alpha=0.6, label='Pass-through threshold')
ax2.axhline(y=0.4, color='red', linestyle='--', alpha=0.6, label='Heavy-denoise threshold')
ax2.set_xlabel('SNR (dB)', fontsize=13, fontweight='bold')
ax2.set_ylabel('Detected Alpha', fontsize=13, fontweight='bold')
ax2.set_title('Alpha vs SNR - Adaptive Behavior Proof', fontsize=13, fontweight='bold')
ax2.set_ylim([0, 1.1])
ax2.set_xticks(snr_vals)
ax2.legend(fontsize=10)
ax2.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig("alpha_vs_snr.png", dpi=150, bbox_inches='tight')
plt.close()

print("")
print("=" * 70)
print(" GRAPHS SAVED:")
print("   1. rmse_vs_snr_comparison.png")
print("   2. alpha_vs_snr.png")
print("=" * 70)
print("")
print(" COMPARISON TABLE (RMSPE in radians  |  RMSE in degrees = RMSPE*57.2958)")
print(" All three methods measured with the SAME formula.")
print("")
print(" | SNR | Adaptive RMSPE | Adaptive deg | Vanilla RMSPE | Vanilla deg | Classical RMSPE | Classical deg | Alpha |")
print(" |-----|----------------|--------------|---------------|-------------|-----------------|---------------|-------|")
for s, r_deg, a, r_rad in zip(snr_vals, adaptive_rmse, alpha_vals, adaptive_rmspe):
    vr = vanilla_rmspe.get(s, None)
    cr = classical_rmspe.get(s, None)
    vr_rad = ("%.4f" % vr) if vr is not None else "pending"
    vr_deg = ("%.3f" % (vr * RAD2DEG)) if vr is not None else "pending"
    cr_rad = ("%.4f" % cr) if cr is not None else "pending"
    cr_deg = ("%.3f" % (cr * RAD2DEG)) if cr is not None else "pending"
    print(" | " + str(s).ljust(3) + " | " + ("%.4f" % r_rad).ljust(14) + " | " + ("%.3f" % r_deg).ljust(12) +
          " | " + vr_rad.ljust(13) + " | " + vr_deg.ljust(11) +
          " | " + cr_rad.ljust(15) + " | " + cr_deg.ljust(13) + " | " + ("%.3f" % a).ljust(5) + " |")
