"""PLS soft sensor: infer reactor concentration from temperatures and flows."""
import _common  # noqa: F401
import os

import matplotlib.pyplot as plt
import numpy as np

from pmon import PLS, SHORT, cross_validate, simulate

Xtr, _ = simulate(1500, 0, seed=10)
Xte, _ = simulate(1000, 0, seed=77)
inputs = list(range(7))                      # everything except the CA analyzer
A, y = Xtr[:, inputs], Xtr[:, 7]
At, yt = Xte[:, inputs], Xte[:, 7]

rmsecv = cross_validate(A, y, 7)
for k, e in enumerate(rmsecv, 1):
    print(f"{k} latent variables: RMSECV = {e:.5f} mol/L")
model = PLS(3).fit(A, y)
pred = model.predict(At)
rmse = np.sqrt(np.mean((pred - yt) ** 2))
r2 = 1 - np.sum((pred - yt) ** 2) / np.sum((yt - yt.mean()) ** 2)
print(f"\n3-component PLS on new data: RMSEP = {rmse:.4f} mol/L (analyzer noise 0.010), R2 = {r2:.3f}")
print("VIP:", dict(zip(SHORT[:7], np.round(model.vip(), 2))))

fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
ax = axes[0]
t = np.arange(300) * 0.5
ax.plot(t, yt[:300], ".", color="0.6", ms=3, label="analyzer")
ax.plot(t, pred[:300], color="#1f5aa6", label="soft sensor")
ax.set_xlabel("Time [min]")
ax.set_ylabel("CA [mol/L]")
ax.set_title("Soft sensor vs. analyzer (new data)")
ax.legend(fontsize=8)
ax = axes[1]
ax.plot(yt, pred, ".", ms=3, alpha=0.5, color="#1f5aa6")
lo, hi = yt.min(), yt.max()
ax.plot([lo, hi], [lo, hi], "k--", lw=1)
ax.set_xlabel("Measured CA")
ax.set_ylabel("Predicted CA")
ax.set_title(f"Parity: RMSEP {rmse:.4f}, R² {r2:.2f}")
ax = axes[2]
ax.bar(SHORT[:7], model.vip(), color="#2e8b57")
ax.axhline(1.0, color="k", ls="--", lw=1)
ax.set_title("Variable importance (VIP > 1 = influential)")
for ax in axes:
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(_common.DOCS, "soft_sensor.png"), dpi=140)
