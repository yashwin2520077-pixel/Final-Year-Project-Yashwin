"""
lowsnr_tools.py  -  Low-SNR improvements for Adaptive SubspaceNet
Author: Yashwin R (3122254003016)

1. forward_backward_torch(R)
   R_fb = 0.5 * (R + J conj(R) J), J = exchange matrix (flip both axes).
   Valid for a uniformly spaced ULA with non-coherent sources. Reduces the
   variance of the sample covariance (about 2x effective snapshots).

2. root_music_robust(Rz, M, batch_size, selection)
   Drop-in replacement for models.root_music (same outputs, same DOA convention).
   - uses an EXACT diagonal-sum polynomial (see sum_of_diags_correct)
   - uses torch.linalg.eigh (Rz is Hermitian PSD): stable gradients, no
     "linalg_eig_backward ill-defined" crashes
   - selection="standard": M roots closest to the unit circle (original rule)
   - selection="spectrum": among all roots inside the unit circle, pick the M
     whose angle gives the deepest MUSIC null a^H F a. At low SNR this rejects
     spurious roots that happen to lie close to the unit circle.
   Gradients flow through the chosen roots exactly as in the original.

No f-strings and no backslash-n inside strings (copy-paste safe).
"""
import numpy as np
import torch


def sum_of_diags_correct(F):
    # Polynomial coefficients: sums of diagonals with offsets -(N-1) ... +(N-1), ascending.
    # (The official sum_of_diags_torch uses linspace(-N+1, N+1, ...) with int casting,
    #  which skips offset -(N-2) and adds an empty offset N+1. This version is exact.)
    n_sens = F.shape[0]
    return torch.stack(
        [torch.sum(torch.diagonal(F, k)) for k in range(-n_sens + 1, n_sens)], dim=0
    )


def find_roots_companion(coefficients):
    # Roots via companion-matrix eigenvalues (same approach as find_roots_torch).
    n = coefficients.shape[0]
    A = torch.diag(torch.ones(n - 2, dtype=coefficients.dtype, device=coefficients.device), -1)
    A[0, :] = -coefficients[1:] / coefficients[0]
    return torch.linalg.eigvals(A)


def forward_backward_torch(R):
    # R: [batch, N, N] (or [N, N]) complex
    return 0.5 * (R + torch.flip(R.conj(), dims=[-2, -1]))


def _select_by_spectrum(cand_doa, F, M, min_sep_rad):
    n_sens = F.shape[0]
    with torch.no_grad():
        n = torch.arange(n_sens, device=F.device, dtype=cand_doa.dtype)
        phase = -np.pi * n.unsqueeze(1) * torch.sin(cand_doa.detach()).unsqueeze(0)
        a = torch.exp(1j * phase).to(F.dtype)                 # [N, K]
        null_vals = torch.real(torch.sum(a.conj() * (F.detach() @ a), dim=0))
        order = torch.argsort(null_vals).tolist()
        chosen = []
        for idx in order:
            ok = True
            for c in chosen:
                if abs(float(cand_doa[idx]) - float(cand_doa[c])) <= min_sep_rad:
                    ok = False
                    break
            if ok:
                chosen.append(idx)
            if len(chosen) == M:
                break
        while len(chosen) < M:
            chosen.append(order[0])
    idx_t = torch.tensor(chosen, device=cand_doa.device, dtype=torch.long)
    return cand_doa[idx_t]


def root_music_robust(Rz, M, batch_size, selection="spectrum", min_sep_deg=1.0, forward_backward=False):
    dist = 0.5
    f = 1
    min_sep_rad = min_sep_deg * np.pi / 180.0
    doa_batches = []
    doa_all_batches = []
    roots_to_return = None
    for b in range(batch_size):
        R = Rz[b]
        R = 0.5 * (R + R.conj().transpose(-1, -2))
        if forward_backward:
            R = forward_backward_torch(R)
        # eigh: ascending eigenvalues -> first N-M eigenvectors = noise subspace
        eigenvalues, eigenvectors = torch.linalg.eigh(R)
        n_sens = R.shape[0]
        Un = eigenvectors[:, : n_sens - M]
        F = Un @ Un.conj().transpose(-1, -2)
        diag_sum = sum_of_diags_correct(F)
        roots = find_roots_companion(diag_sum)
        roots_angels_all = torch.angle(roots)
        doa_pred_all = torch.arcsin((1 / (2 * np.pi * dist * f)) * roots_angels_all)
        doa_all_batches.append(doa_pred_all)
        roots_to_return = roots
        # sort by distance to unit circle, keep roots inside
        order = sorted(range(roots.shape[0]), key=lambda k: abs(abs(roots[k].item()) - 1))
        roots_sorted = roots[order]
        inside = roots_sorted[(torch.abs(roots_sorted) - 1) < 0]
        cand_doa = torch.arcsin((1 / (2 * np.pi * dist * f)) * torch.angle(inside))
        if selection == "spectrum" and cand_doa.shape[0] > M:
            doa_pred = _select_by_spectrum(cand_doa, F, M, min_sep_rad)
        else:
            doa_pred = cand_doa[:M]
        doa_batches.append(doa_pred)
    return (
        torch.stack(doa_batches, dim=0),
        torch.stack(doa_all_batches, dim=0),
        roots_to_return,
    )