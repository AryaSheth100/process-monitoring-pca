"""A jacketed exothermic CSTR plant that generates realistic sensor data.

Reaction A -> B (first order, Arrhenius) in a CSTR cooled by a jacket.
Reactor temperature is held at its setpoint by a PI controller that moves
the coolant flow. Feed flow, feed concentration, feed temperature and
coolant inlet temperature wander as autocorrelated (AR(1)) disturbances,
and every sensor has noise, so the data look like real plant historian data:
correlated, autocorrelated and noisy.

Faults can be switched on at a chosen time to produce abnormal data:

  1 reactor temperature sensor bias  (+1.5 K; the controller is fooled)
  2 catalyst deactivation           (rate constant decays slowly)
  3 jacket fouling                   (UA decreases slowly)
  4 feed concentration step          (+10%)
  5 coolant inlet temperature step   (+4 K)
  6 coolant valve sticks             (flow frozen at its current value)
"""

from dataclasses import dataclass

import numpy as np

VARIABLES = ["F (L/min)", "CAf (mol/L)", "Tf (K)", "Tcin (K)", "T (K)", "Tj (K)",
             "Fc (L/min)", "CA (mol/L)"]
SHORT = ["F", "CAf", "Tf", "Tcin", "T", "Tj", "Fc", "CA"]

FAULTS = {
    0: "normal operation",
    1: "reactor temperature sensor bias",
    2: "catalyst deactivation",
    3: "jacket fouling",
    4: "feed concentration step",
    5: "coolant inlet temperature step",
    6: "sticking coolant valve",
}


@dataclass
class Params:
    V: float = 100.0          # L
    Vj: float = 20.0          # L, jacket
    k0: float = 7.2e10        # 1/min
    EoR: float = 8750.0       # K
    dH: float = -5.0e4        # J/mol
    rho_cp: float = 239.0     # J/(L K)
    UA: float = 1.0e5         # J/(min K)
    T_sp: float = 340.0       # K
    Kc: float = -20.0         # controller gain, (L/min)/K  (more cooling when hot)
    tauI: float = 5.0         # min
    Fc_nom: float = 190.0     # L/min


def simulate(n_samples=1000, fault=0, fault_time=None, dt_sample=0.5, seed=0, p=None):
    """Simulate the plant; returns (X, labels) with X of shape (n_samples, 8)
    and labels = 1 for samples after the fault starts."""
    p = p or Params()
    rng = np.random.default_rng(seed)
    fault_time = n_samples * dt_sample / 2 if fault_time is None else fault_time
    n_sub = 50                       # integration steps per sample (h = 0.01 min)
    h = dt_sample / n_sub

    # AR(1) disturbances: x_{k+1} = mean + phi (x_k - mean) + sigma e
    dist_mean = np.array([100.0, 1.0, 350.0, 280.0])
    dist_phi = np.array([0.95, 0.95, 0.95, 0.95])
    dist_sig = np.array([0.62, 0.0088, 0.39, 0.33])
    d = dist_mean.copy()

    # start near the closed-loop steady state
    CA, T, Tj, I = 0.68, p.T_sp, 321.0, p.Fc_nom
    noise = np.array([0.5, 0.005, 0.2, 0.2, 0.1, 0.2, 1.0, 0.01])
    X = np.zeros((n_samples, 8))
    labels = np.zeros(n_samples, dtype=int)
    Fc = p.Fc_nom
    burn = 400
    for k in range(-burn, n_samples):
        t = k * dt_sample
        on = fault != 0 and k >= 0 and t >= fault_time
        el = max(0.0, t - fault_time)
        d = dist_mean + dist_phi * (d - dist_mean) + dist_sig * rng.standard_normal(4)
        F, CAf, Tf, Tcin = d
        k0, UA = p.k0, p.UA
        bias = 0.0
        if on:
            if fault == 1:
                bias = 1.5
            elif fault == 2:
                k0 = p.k0 * np.exp(-el / 600.0)
            elif fault == 3:
                UA = p.UA * max(0.7, 1.0 - el / 800.0)
            elif fault == 4:
                CAf = CAf * 1.10
            elif fault == 5:
                Tcin = Tcin + 4.0
        for _ in range(n_sub):
            # PI controller on coolant flow, executed every integration step
            # (the open-loop plant is unstable at this operating point, so the
            # loop must be fast), with a clipped valve and a clamped integral
            if not (on and fault == 6):
                e = p.T_sp - (T + bias)
                I = float(np.clip(I + p.Kc * h / p.tauI * e, 0.0, 600.0))
                Fc = float(np.clip(p.Kc * e + I, 0.0, 600.0))

            def f(CA, T, Tj):
                r = k0 * np.exp(-p.EoR / T) * CA
                dCA = F / p.V * (CAf - CA) - r
                dT = F / p.V * (Tf - T) + (-p.dH) * r / p.rho_cp - UA * (T - Tj) / (p.V * p.rho_cp)
                dTj = Fc / p.Vj * (Tcin - Tj) + UA * (T - Tj) / (p.Vj * p.rho_cp)
                return np.array([dCA, dT, dTj])
            s = np.array([CA, T, Tj])
            k1 = f(*s)
            k2 = f(*(s + h * k1))
            CA, T, Tj = s + 0.5 * h * (k1 + k2)
        if k >= 0:
            true = np.array([F, CAf, Tf, Tcin, T + bias, Tj, Fc, CA])
            X[k] = true + noise * rng.standard_normal(8)
            labels[k] = int(on)
    return X, labels
