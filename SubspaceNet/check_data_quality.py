import torch
import numpy as np
import os
from pathlib import Path

print("=" * 70)
print(" DATA QUALITY CHECK - Eigengap Analysis")
print("=" * 70)

DATASET_DIR = Path("data/datasets/uniform_bias_spacing/train")

if not DATASET_DIR.exists():
    print("ERROR: Dataset folder not found at: " + str(DATASET_DIR))
    print("Adjust DATASET_DIR in this script to your actual path.")
    exit(1)

files = [f for f in os.listdir(DATASET_DIR) if "SubspaceNet_DataSet" in f]
files = sorted(files)

print("")
print("Found " + str(len(files)) + " training dataset files:")
print("")

N = 8
K = 2

print("  " + "SNR".ljust(8) + "Samples".ljust(10) + "MeanEigengap".ljust(15) + "Status")
print("  " + "-" * 8 + "-" * 10 + "-" * 15 + "-" * 20)

for fname in files:
    snr = "?"
    if "SNR=" in fname:
        try:
            snr = fname.split("SNR=")[1].split("_")[0]
        except:
            pass

    path = DATASET_DIR / fname
    try:
        data = torch.load(path, weights_only=False)
    except Exception as e:
        print("  " + str(snr).ljust(8) + "LOAD ERROR: " + str(e)[:40])
        continue

    eigengaps = []
    n_samples = 0

    try:
        for i in range(min(len(data), 500)):
            sample = data[i]
            if isinstance(sample, (list, tuple)):
                X = sample[0]
            else:
                X = sample

            if X.dim() == 3 and X.shape[-1] == N:
                R_real = X[0, :N, :]
                R_imag = X[0, N:, :]
                R = torch.complex(R_real, R_imag)
            elif X.dim() == 2 and X.shape[0] == N:
                R = (X @ X.conj().T) / X.shape[-1]
            else:
                continue

            if R.is_complex():
                ev = torch.linalg.eigvalsh(R.real)
            else:
                ev = torch.linalg.eigvalsh(R)
            ev = torch.flip(ev, dims=[0])
            eg = (ev[K - 1] / (ev[K] + 1e-10)).item()
            eigengaps.append(eg)
            n_samples += 1
    except Exception as e:
        print("  " + str(snr).ljust(8) + "PARSE ERROR: " + str(e)[:40])
        continue

    if len(eigengaps) > 0:
        mean_eg = float(np.mean(eigengaps))
        if mean_eg > 100:
            status = "BROKEN (too high)"
        elif mean_eg < 1.02:
            status = "SUSPICIOUS (too low)"
        else:
            status = "GOOD"
        print("  " + str(snr).ljust(8) + str(n_samples).ljust(10) + str(round(mean_eg, 4)).ljust(15) + status)
    else:
        print("  " + str(snr).ljust(8) + "no valid samples parsed")

print("")
print("=" * 70)
print(" INTERPRETATION:")
print("   GOOD       = eigengap ~1.05 to ~10 (usable)")
print("   BROKEN     = eigengap > 100 (data error, DO NOT use)")
print("   SUSPICIOUS = eigengap ~1.0 (all noise)")
print("=" * 70)
