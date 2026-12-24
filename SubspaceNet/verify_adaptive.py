import torch
import numpy as np
from src.models import SubspaceNet

print("=" * 60)
print(" VERIFYING ADAPTIVE SUBSPACENET")
print("=" * 60)

N = 8
M = 2
tau = 8
batch_size = 4

model = SubspaceNet(tau=tau, M=M, diff_method="root_music")
n_params = sum(p.numel() for p in model.parameters())
print("")
print("  Model created!")
print("  Total parameters: " + str(n_params))

Rx_tau = torch.randn(batch_size, tau, 2 * N, N)
print("")
print("  Input shape: " + str(tuple(Rx_tau.shape)))

print("")
print("  Running forward pass...")
model.train()
doa_pred, doa_all, roots, Rz = model(Rx_tau)
print("  Forward pass SUCCESS!")
print("    DOA prediction shape: " + str(tuple(doa_pred.shape)))
print("    Rz shape: " + str(tuple(Rz.shape)))

print("")
print("  Alpha detection:")
if model.last_alpha is not None:
    print("    Alpha shape: " + str(tuple(model.last_alpha.shape)))
    vals = [round(a, 4) for a in model.last_alpha.squeeze().tolist()]
    print("    Alpha values: " + str(vals))
else:
    print("    WARNING: last_alpha is None!")

print("")
print("  Adaptive epsilon check:")
test_alphas = torch.tensor([[1.0], [0.5], [0.0]])
eps_vals = model.adaptive_eps(test_alphas)
print("    alpha=1.0 -> epsilon=" + str(round(eps_vals[0].item(), 4)) + " (expect ~0.1)")
print("    alpha=0.5 -> epsilon=" + str(round(eps_vals[1].item(), 4)) + " (expect ~5.05)")
print("    alpha=0.0 -> epsilon=" + str(round(eps_vals[2].item(), 4)) + " (expect ~10.0)")

print("")
print("  Gradient flow check:")
loss = doa_pred.abs().mean()
loss.backward()
film_has_grad = model.film1.gamma_net.weight.grad is not None
snr_has_grad = any(p.grad is not None for p in model.snr_estimator.parameters())
print("    FiLM gradients flow: " + str(film_has_grad))
print("    SNR estimator gradients flow: " + str(snr_has_grad))
if film_has_grad and snr_has_grad:
    print("    Gradient flow SUCCESS! Model is trainable.")
else:
    print("    WARNING: Some gradients missing!")

print("")
print("=" * 60)
print(" VERIFICATION COMPLETE")
print("=" * 60)
