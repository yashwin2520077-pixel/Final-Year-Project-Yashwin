"""
final_plot_with_bound.py
Computes the calibration-limited error bound for the dataset (bias = 0.05,
random per-source spacing error) and plots it with all methods.
Author: Yashwin R (3122254003016)
Needs only numpy + matplotlib. Takes about 1 minute.
No f-strings and no backslash-n inside strings (copy-paste safe).
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------- measured results (degrees) ----------------
SNRS = [-10, -5, 5, 10]
CLASSICAL = [13.046, 7.381, 6.691, 6.621]
VANILLA = [7.815, 5.750, 6.368, 7.616]
ADAPTIVE = [7.792, 5.912, 5.763, 5.872]

BIAS = 0.05
N_TRIALS = 200000


def wrap(e):
    return np.remainder(e + np.pi / 2, np.pi) - np.pi / 2


def pair_rmspe_deg(pred, true):
    e1 = np.sqrt(np.mean(wrap(pred - true) ** 2, axis=1))
    e2 = np.sqrt(np.mean(wrap(pred[:, ::-1] - true) ** 2, axis=1))
    return np.rad2deg(np.minimum(e1, e2))


def compute_bound(seed=0):
    rng = np.random.default_rng(seed)
    # DOA pairs exactly as in signal_creation.py (gap > 15 deg, rounded to 0.01 deg)
    D = np.round(rng.random((N_TRIALS * 2, 2)) * 180, 2) - 90
    D.sort(axis=1)
    gap = D[:, 1] - D[:, 0]
    D = D[(gap > 15) & (gap < 165)][:N_TRIALS]
    theta = np.deg2rad(D)
    # per-source random spacing bias, as in samples_creation (steering_vec per source)
    b = rng.uniform(-BIAS, BIAS, theta.shape)
    # noise-free electrical angle seen by a nominal lambda/2 array (with phase wrap)
    x = (1 + 2 * b) * np.sin(theta)
    x = np.remainder(x + 1, 2) - 1
    # best possible estimator of theta from x (wrap-aware, grid search per bin)
    bins = np.linspace(-1, 1, 2001)
    idx = np.clip(np.digitize(x, bins) - 1, 0, 1999)
    cand = np.deg2rad(np.linspace(-90, 90, 721))
    est = np.zeros_like(theta)
    for k in range(2000):
        m = idx == k
        if not m.any():
            continue
        t = theta[m][:, None]
        cost = np.abs(wrap(cand[None, :] - t)).mean(axis=0)
        est[m] = cand[np.argmin(cost)]
    return float(np.mean(pair_rmspe_deg(est, theta)))


if __name__ == "__main__":
    print("Computing calibration-limited bound (zero noise) ...")
    bound = compute_bound()
    print("Bound = " + ("%.2f" % bound) + " deg (approximate, about +/-0.15 deg; per-source estimator, zero noise)")

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axhspan(0, bound, color="grey", alpha=0.15)
    ax.axhline(bound, color="black", ls=":", lw=2,
               label="Approx. calibration-limited bound, zero noise (" + ("%.2f" % bound) + " deg)")
    ax.plot(SNRS, CLASSICAL, "r--o", lw=2, ms=8, label="Classical Root-MUSIC")
    ax.plot(SNRS, VANILLA, "b-.s", lw=2, ms=8, label="Vanilla SubspaceNet (per-SNR specialists)")
    ax.plot(SNRS, ADAPTIVE, "g-^", lw=3, ms=10, label="Adaptive SubspaceNet (single blind model, ours)")
    for s, v in zip(SNRS, ADAPTIVE):
        ax.annotate("%.2f" % v, (s, v), textcoords="offset points", xytext=(0, 10),
                    ha="center", fontsize=10, fontweight="bold", color="green")
    ax.text(SNRS[0] + 0.3, bound * 0.5, "Below approx. bound (limited by array spacing error)", fontsize=10, color="dimgray")
    ax.set_xlabel("SNR (dB)", fontsize=13, fontweight="bold")
    ax.set_ylabel("RMSE (degrees)", fontsize=13, fontweight="bold")
    ax.set_title("RMSE vs SNR with calibration-limited bound (8-ULA, M=2, T=200)",
                 fontsize=12, fontweight="bold")
    ax.set_xticks(SNRS)
    ax.set_ylim(0, max(CLASSICAL) + 1.5)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9, loc="upper right")
    plt.tight_layout()
    plt.savefig("final_rmse_with_bound.png", dpi=150)
    plt.close()

    print("")
    print(" SNR | Adaptive | Bound | Gap to bound")
    for s, v in zip(SNRS, ADAPTIVE):
        print(" " + str(s).ljust(4) + "| " + ("%.3f" % v).ljust(9) + "| " + ("%.2f" % bound).ljust(6)
              + "| " + ("%+.2f" % (v - bound)) + " deg")
    print("")
    print("Saved: final_rmse_with_bound.png")