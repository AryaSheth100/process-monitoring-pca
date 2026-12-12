"""Train PCA and dynamic PCA monitors on normal plant data, then detect and diagnose six faults."""
import _common  # noqa: F401
import os

import matplotlib.pyplot as plt
import numpy as np

from pmon import FAULTS, SHORT, PCAMonitor, detection_stats, simulate

X_train, _ = simulate(3000, fault=0, seed=10)
pca = PCAMonitor(var_explained=0.90, alpha=0.01).fit(X_train)
dpca = PCAMonitor(var_explained=0.90, alpha=0.01, lags=2).fit(X_train)
print(f"PCA keeps {pca.k_} of 8 components; DPCA (2 lags) keeps {dpca.k_} of 24")

print(f"\n{'fault':34s} {'PCA det.':>8s} {'delay':>6s} {'DPCA det.':>9s} {'delay':>6s} {'false al.':>9s}")
runs = {}
for f in range(1, 7):
    X, lab = simulate(1000, fault=f, seed=20 + f)
    runs[f] = (X, lab)
    s0 = detection_stats(pca.monitor(X).alarms, lab)
    s2 = detection_stats(dpca.monitor(X).alarms, lab)
    print(f"{f}. {FAULTS[f]:31s} {s0['detection_rate']:7.1%} {s0['delay'] * 0.5:5.1f}m "
          f"{s2['detection_rate']:8.1%} {s2['delay'] * 0.5:5.1f}m {s2['false_alarm_rate']:8.1%}")

fig = plt.figure(figsize=(15, 8))
gs = fig.add_gridspec(2, 3)
for col, f in enumerate((1, 3)):
    X, lab = runs[f]
    r = dpca.monitor(X)
    t = np.arange(len(X)) * 0.5
    t0 = t[np.argmax(lab)]
    for row, (stat, lim, name) in enumerate(((r.T2, r.T2_lim, "T²"), (r.Q, r.Q_lim, "Q (SPE)"))):
        ax = fig.add_subplot(gs[row, col])
        ax.semilogy(t, stat, color="#1f5aa6", lw=0.8)
        ax.axhline(lim, color="#c2571a", ls="--", label="99% limit")
        ax.axvline(t0, color="k", lw=0.8, ls=":", label="fault starts")
        ax.set_ylabel(name)
        ax.set_title(f"Fault {f}: {FAULTS[f]}" if row == 0 else "", fontsize=10)
        if row == 1:
            ax.set_xlabel("Time [min]")
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(alpha=0.3)

# contribution plot for the sticking valve, averaged over 50 min after the fault
X, lab = runs[6]
start = int(np.argmax(lab))
cQ = np.mean([pca.contributions(X[:i + 1])[0] for i in range(start + 10, start + 110)], axis=0)
cT = np.mean([pca.contributions(X[:i + 1])[1] for i in range(start + 10, start + 110)], axis=0)
ax = fig.add_subplot(gs[0, 2])
ax.bar(SHORT, cQ, color="#2e8b57")
ax.set_title("Fault 6 (sticking coolant valve): Q contributions", fontsize=10)
ax.grid(alpha=0.3, axis="y")
ax = fig.add_subplot(gs[1, 2])
ax.bar(SHORT, cT, color="#7a4fb5")
ax.set_title("Fault 6: T² contributions", fontsize=10)
ax.grid(alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig(os.path.join(_common.DOCS, "fault_detection.png"), dpi=140)
