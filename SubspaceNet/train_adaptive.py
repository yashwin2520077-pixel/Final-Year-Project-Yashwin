import os
import math
import torch
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset
from src.models import SubspaceNet
from src.utils import device
from src.criterions import RMSPELoss, permute_prediction




print("=" * 60)
print(" TRAINING ADAPTIVE SUBSPACENET (Mixed SNR, SNR-SUPERVISED)")
print("=" * 60)
print(" Device: " + str(device))

# ------------------------------------------------------------------
# Hyperparameters
# ------------------------------------------------------------------
M = 2
tau = 8
BATCH_SIZE = 128
EPOCHS = 30
LR = 3e-4
SUBSET_SIZE = 100000
PATIENCE = 8

# Auxiliary alpha-supervision settings
ALPHA_MAX = 0.85       # must match SNREstimatorNet.alpha_max in models.py
SNR_CENTER = -5.0      # sigmoid center (dB): alpha ~0.5*ALPHA_MAX here
SNR_SCALE = 5.0        # sigmoid width (dB)
AUX_WEIGHT = 0.5       # weight of alpha-supervision term (raised from 0.1: at 0.1
BETA = 1.0  # strength of low-SNR weighting                       # the DoA loss on easy high-SNR samples dominated and pulled
                       # alpha up to ~0.81, starving low-SNR denoising)

TRAIN_DIR = Path(__file__).resolve().parent / "data" / "datasets" / "ideal_wav_clean" / "train"

def target_alpha_from_snr(snr_db):
    def rmspe_per_sample(doa_predictions, doa):
        """Return one RMSPE value for each sample in the batch."""

        rmspe = []

        for i in range(doa_predictions.shape[0]):
            batch_predictions = doa_predictions[i].to(device)
            targets = doa[i].to(device)

            prediction_perm = permute_prediction(batch_predictions)

            rmspe_list = []

            for prediction in prediction_perm:
                error = (((prediction - targets) + (np.pi / 2)) % np.pi) - np.pi / 2
                rmspe_val = (1.0 / np.sqrt(len(targets))) * torch.linalg.norm(error)
                rmspe_list.append(rmspe_val)

            rmspe_tensor = torch.stack(rmspe_list, dim=0)
            rmspe_min = torch.min(rmspe_tensor)
            rmspe.append(rmspe_min)

        return torch.stack(rmspe, dim=0)
    def rmspe_per_sample(doa_predictions, doa):
        """Return one RMSPE value for each sample in the batch."""
        rmspe = []

        for i in range(doa_predictions.shape[0]):
            batch_predictions = doa_predictions[i].to(device)
            targets = doa[i].to(device)

            prediction_perm = permute_prediction(batch_predictions)

            rmspe_list = []

            for prediction in prediction_perm:
                error = (((prediction - targets) + (np.pi / 2)) % np.pi) - np.pi / 2
                rmspe_val = (1.0 / np.sqrt(len(targets))) * torch.linalg.norm(error)
                rmspe_list.append(rmspe_val)

            rmspe_tensor = torch.stack(rmspe_list, dim=0)
            rmspe_min = torch.min(rmspe_tensor)
            rmspe.append(rmspe_min)

        return torch.stack(rmspe, dim=0)
    # Physically-correct target: low SNR -> alpha near 0 (heavy denoise),
    # high SNR -> alpha near ALPHA_MAX (light denoise).
    return ALPHA_MAX * (1.0 / (1.0 + math.exp(-(snr_db - SNR_CENTER) / SNR_SCALE)))

# ------------------------------------------------------------------
# Load the 4 per-SNR files directly and TAG each sample with its SNR.
# (The pre-merged .h5 dropped SNR, so we load the source files instead.
#  No re-merge needed.)
# ------------------------------------------------------------------
print(" Loading per-SNR datasets and tagging SNR...")
files = [f for f in os.listdir(TRAIN_DIR) if "SubspaceNet_DataSet" in f]
files = sorted(files)
if len(files) == 0:
    print(" ERROR: no SubspaceNet_DataSet files found in " + str(TRAIN_DIR))
    raise SystemExit(1)

# Memory-safe: only keep up to PER_FILE_KEEP samples per SNR file, so we
# never hold all 400k stacked in RAM. 4 files * PER_FILE_KEEP ~= SUBSET_SIZE.
n_snr_files = max(1, len([f for f in files if "SNR=" in f]))
PER_FILE_KEEP = max(1, SUBSET_SIZE // n_snr_files)

X_list = []
Y_list = []
S_list = []
for fname in files:
    snr = None
    if "SNR=" in fname:
        try:
            snr = float(fname.split("SNR=")[1].split("_")[0])
        except Exception:
            snr = None
    if snr is None:
        print("   SKIP (no SNR in name): " + fname)
        continue

    data = torch.load(TRAIN_DIR / fname, weights_only=False)
    n = len(data)
    keep = min(PER_FILE_KEEP, n)
    sel = torch.randperm(n)[:keep].tolist()
    for i in sel:
        sample = data[i]
        X_list.append(sample[0])
        Y_list.append(sample[1])
        S_list.append(snr)
    del data
    print("   loaded SNR=" + str(snr) + " -> kept " + str(keep) + " / " + str(n) + " samples")

X_all = torch.stack([x.to(torch.float32) for x in X_list])
Y_all = torch.stack([y.to(torch.float64) for y in Y_list])
S_all = torch.tensor(S_list, dtype=torch.float32)
# Precompute target alpha per sample from its SNR
TA_all = torch.tensor([target_alpha_from_snr(s) for s in S_list], dtype=torch.float32)

dataset = TensorDataset(X_all, Y_all, S_all, TA_all)
print(" Total loaded (balanced across SNR): " + str(len(dataset)) + " samples")

# ------------------------------------------------------------------
# Train / val split
# ------------------------------------------------------------------
n_val = int(0.1 * len(dataset))
n_train = len(dataset) - n_val
train_set, val_set = torch.utils.data.random_split(dataset, [n_train, n_val])

train_loader = DataLoader(
    train_set,
    batch_size=BATCH_SIZE,
    shuffle=True,
    drop_last=True
)

val_loader = DataLoader(
    val_set,
    batch_size=BATCH_SIZE,
    shuffle=False,
    drop_last=True
)

print(" Train: " + str(n_train) + " | Val: " + str(n_val))

# ------------------------------------------------------------------
# Model / optimizer / losses
# ------------------------------------------------------------------
model = SubspaceNet(tau=tau, M=M, diff_method="root_music").to(device)
print(" Parameters: " + str(sum(p.numel() for p in model.parameters())))

optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-9)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
criterion = RMSPELoss().to(device)
alpha_criterion = torch.nn.MSELoss()
def rmspe_per_sample(doa_predictions, doa):
    rmspe = []

    for i in range(doa_predictions.shape[0]):
        batch_predictions = doa_predictions[i].to(device)
        targets = doa[i].to(device)

        prediction_perm = permute_prediction(batch_predictions)

        rmspe_list = []

        for prediction in prediction_perm:
            error = (((prediction - targets) + (np.pi / 2)) % np.pi) - np.pi / 2
            rmspe_val = (1.0 / np.sqrt(len(targets))) * torch.linalg.norm(error)
            rmspe_list.append(rmspe_val)

        rmspe_tensor = torch.stack(rmspe_list, dim=0)
        rmspe_min = torch.min(rmspe_tensor)
        rmspe.append(rmspe_min)

    return torch.stack(rmspe, dim=0)

print("")
print(" Starting training (LR=" + str(LR) + ", aux_weight=" + str(AUX_WEIGHT) + ", early stop patience=" + str(PATIENCE) + ")...")
print("=" * 60)

best_val = float('inf')
epochs_no_improve = 0
n_batches = len(train_loader)
skipped_batches = 0

for epoch in range(EPOCHS):
    model.train()
    train_losses = []
    doa_losses = []
    aux_losses = []
    alphas_seen = []

    for batch_idx, data in enumerate(train_loader):
        Rx_tau = data[0].to(device)
        doa_true = data[1].to(device)
        target_alpha = data[3].to(device).unsqueeze(-1)   # [batch, 1]

        # Root-MUSIC backprops through a COMPLEX eigendecomposition. When a
        # batch contains a near-degenerate covariance (very close sources or a
        # noisy sample), the eigenvectors are only defined up to a phase
        # e^{i*phi}, so linalg_eig_backward is mathematically ill-defined and
        # raises a RuntimeError. This is inherent to differentiating eig, NOT a
        # bug in our alpha/aux code. We skip such rare batches and continue.
        try:
            optimizer.zero_grad()
            doa_pred, _, _, _ = model(Rx_tau)

            # --------------------------------------------------------------
            # SNR-WEIGHTED DOA LOSS
            # Low-SNR samples receive larger weights.
            # --------------------------------------------------------------
            doa_per_sample = rmspe_per_sample(doa_pred, doa_true)

            weights = 1.0 + BETA * (1.0 - target_alpha.squeeze(-1))

            doa_loss = torch.sum(doa_per_sample * weights) / torch.sum(weights)

            weights = 1.0 + BETA * (1.0 - target_alpha.squeeze(-1))

            doa_loss = torch.sum(doa_per_sample * weights) / torch.sum(weights)

            # Auxiliary alpha-supervision. Use the GRAD-CONNECTED alpha
            # (last_alpha_grad), NOT last_alpha which is detached and would give
            # zero gradient to the SNR estimator.
            if getattr(model, "last_alpha_grad", None) is not None:
                pred_alpha = model.last_alpha_grad
                aux_loss = alpha_criterion(pred_alpha, target_alpha)
            else:
                aux_loss = torch.tensor(0.0, device=device)

            loss = doa_loss + AUX_WEIGHT * aux_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        except RuntimeError as e:
            msg = str(e)
            if "eig" in msg or "ill-defined" in msg or "eigenvectors" in msg:
                skipped_batches += 1
                optimizer.zero_grad()
                continue
            else:
                raise

        train_losses.append(loss.item())
        doa_losses.append(doa_loss.item())
        aux_losses.append(float(aux_loss.item()))
        if model.last_alpha is not None:
            alphas_seen.append(model.last_alpha.mean().item())
        if (batch_idx + 1) % 100 == 0:
            print("   epoch " + str(epoch+1) + " batch " + str(batch_idx+1) + "/" + str(n_batches) + " loss=" + str(round(loss.item(), 4)) + " doa=" + str(round(doa_loss.item(), 4)) + " aux=" + str(round(float(aux_loss.item()), 4)))

    scheduler.step()
    model.eval()
    val_losses = []
    with torch.no_grad():
        for data in val_loader:
            Rx_tau = data[0].to(device)
            doa_true = data[1].to(device)
            doa_pred, _, _, _ = model(Rx_tau)
            val_losses.append((criterion(doa_pred, doa_true) / Rx_tau.shape[0]).item())

    avg_train = np.mean(train_losses)
    avg_doa = np.mean(doa_losses)
    avg_aux = np.mean(aux_losses)
    avg_val = np.mean(val_losses)
    avg_alpha = np.mean(alphas_seen) if alphas_seen else 0
    current_lr = scheduler.get_last_lr()[0]

    print(" Epoch " + str(epoch+1).rjust(2) + "/" + str(EPOCHS) + " | Train: " + str(round(avg_train, 4)) + " | DoA: " + str(round(avg_doa, 4)) + " | Aux: " + str(round(avg_aux, 4)) + " | Val: " + str(round(avg_val, 4)) + " | Alpha: " + str(round(avg_alpha, 3)) + " | LR: " + str(round(current_lr, 6)) + " | Skipped: " + str(skipped_batches))

    if avg_val < best_val:
        best_val = avg_val
        epochs_no_improve = 0
        save_path = Path("data/weights/final_models/AdaptiveSubspaceNet_MixedSNR_SNRWeighted")
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), save_path)
        print("   New best model saved (Val=" + str(round(best_val, 4)) + ")")
    else:
        epochs_no_improve += 1
        print("   (no improvement for " + str(epochs_no_improve) + " epochs)")
        if epochs_no_improve >= PATIENCE:
            print("")
            print(" EARLY STOPPING at epoch " + str(epoch+1))
            break

print("=" * 60)
print(" TRAINING COMPLETE | Best Val: " + str(round(best_val, 4)))
print("=" * 60)
