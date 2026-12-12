# process-monitoring-pca

[![tests](https://github.com/AryaSheth100/process-monitoring-pca/actions/workflows/tests.yml/badge.svg)](https://github.com/AryaSheth100/process-monitoring-pca/actions/workflows/tests.yml)

Multivariate statistical process monitoring (MSPC) and data-driven soft sensors for a chemical reactor. A simulated jacketed exothermic CSTR under PI temperature control generates realistic, correlated, noisy "historian" data. **PCA and dynamic PCA** monitors trained on normal operation then detect and diagnose six realistic faults with Hotelling's T², Q/SPE statistics and contribution plots, and a **PLS soft sensor** infers the reactor concentration from temperatures and flows.

![Fault detection](docs/fault_detection.png)

```text
$ python examples/fault_detection.py
PCA keeps 5 of 8 components; DPCA (2 lags) keeps 6 of 24

fault                              PCA det.  delay DPCA det.  delay false al.
1. reactor temperature sensor bias   71.6%   0.5m    96.2%   0.5m     0.8%
2. catalyst deactivation             87.6%  27.0m    89.6%  17.5m     1.4%
3. jacket fouling                    86.2%  34.0m    87.8%  24.0m     0.8%
4. feed concentration step           78.0%   0.0m    80.0%   0.0m     3.2%
5. coolant inlet temperature step    89.6%   0.0m    91.8%   0.0m     1.0%
6. sticking coolant valve            99.8%   0.5m    99.8%   0.5m     0.6%
```

## Features

- **Plant simulator** (`pmon/plant.py`): CSTR + cooling jacket mass and energy balances, PI control of reactor temperature through the coolant flow (the open-loop plant is unstable at this operating point), AR(1) feed and utility disturbances, sensor noise, and six switchable faults
- **PCA monitoring** (`pmon/pca.py`): autoscaling, SVD, component selection by explained variance, T² with an F-distribution limit, Q with the Jackson-Mudholkar limit, per-variable contributions
- **Dynamic PCA**: time-lagged data matrices to account for autocorrelation
- **Detection metrics**: false-alarm rate, detection rate and detection delay (with persistence)
- **PLS** (`pmon/pls.py`): NIPALS algorithm from scratch, block cross-validation, VIP scores

## Usage

```bash
pip install numpy scipy matplotlib scikit-learn pytest   # scikit-learn only for the cross-check tests
python -m pytest -q                       # 14 tests
python examples/fault_detection.py        # docs/fault_detection.png
python examples/soft_sensor.py            # docs/soft_sensor.png
```

```python
from pmon import simulate, PCAMonitor, detection_stats

X_normal, _ = simulate(3000, fault=0, seed=10)
mon = PCAMonitor(var_explained=0.90, alpha=0.01, lags=2).fit(X_normal)

X, labels = simulate(1000, fault=3, seed=1)        # jacket fouling starts halfway
r = mon.monitor(X)                                 # r.T2, r.Q, r.T2_lim, r.Q_lim, r.alarms
detection_stats(r.alarms, labels)
mon.contributions(X[:600])                         # which variables drive the alarm?
```

## How it works

### The plant

Reaction A → B runs in a 100 L CSTR at 340 K. At that temperature the open-loop reactor is **unstable**: the Jacobian has an eigenvalue of +1.9 min⁻¹, so it sits on the middle branch of an S-shaped steady-state curve. A PI controller holds the temperature by adjusting the coolant flow to the jacket. Feed flow, feed concentration, feed temperature and coolant inlet temperature drift as autocorrelated random processes, and all eight measured variables carry sensor noise. The result is data with the features that make real plant data hard: strong correlation between variables, autocorrelation in time, and noise.

The six faults are ones that happen in real reactors: a biased thermocouple, slow catalyst deactivation, slow jacket fouling, a feed upset, a utility upset, and a sticking control valve.

### PCA monitoring

Eight measurements, but only a few independent things are going on: the controller ties T, Tj, Fc and CA together, and the disturbances move through the mass and energy balances. PCA finds the few directions that capture the normal variation (5 of 8 here).

- **Hotelling's T²** is the Mahalanobis distance of a sample *inside* that model plane: an unusually large but otherwise normal-looking variation.
- **Q (SPE)** is the squared distance *off* the plane: the sample breaks the normal correlations. Its limit comes from Jackson and Mudholkar's approximation using the eigenvalues PCA discarded.

Fault 1 in the figure shows why both statistics matter. A +1.5 K thermocouple bias fools the controller into running the reactor 1.5 K colder. The measured temperature stays at setpoint and every variable stays in its normal range, so **T² sees nothing**. But the coolant flow, jacket temperature and concentration no longer agree with the reported reactor temperature, so **Q jumps immediately**.

### Dynamic PCA

Ordinary PCA treats each sample as independent, but process data are autocorrelated. Dynamic PCA augments each sample with its two previous values, so the model learns normal *dynamics* as well as normal correlations. That lifts sensor-bias detection from 72% to 96% and cuts the detection delay for slow drifts (catalyst deactivation, fouling) by about 10 minutes, with no increase in false alarms.

### Diagnosis with contributions

Once an alarm fires, contribution plots split T² and Q back onto the original variables. For the sticking coolant valve (right of the figure) the Q contributions point at the reactor concentration, jacket temperature and feed temperature. The feed temperature is still varying normally, but with the valve frozen the controller no longer compensates for it. T² contributions point at the reactor temperature, which is now drifting.

### PLS soft sensor

![Soft sensor](docs/soft_sensor.png)

Concentration analyzers are slow and expensive; temperatures and flows are cheap and fast. Partial least squares finds the latent directions in the measurements that covary most with concentration. The NIPALS implementation matches scikit-learn's to machine precision.

```text
3-component PLS on new data: RMSEP = 0.0104 mol/L (analyzer noise 0.010), R2 = 0.718
```

The prediction error equals the analyzer's own noise, so the soft sensor is as good as the analyzer it learned from. R² against the noisy analyzer readings is capped near 0.74 by that noise. The VIP scores show the model relies on feed concentration and jacket temperature, which matches the physics: at fixed reactor temperature, conversion is set by the feed, and the jacket temperature reflects how much heat the reaction is releasing.

## Validation

| Test | Check |
|---|---|
| PCA | loadings and eigenvalues match scikit-learn |
| Control limits | on i.i.d. data, T² and Q each give ≈ 1% false alarms at α = 0.01 |
| New normal plant data | < 3% combined false alarms |
| All six faults | > 75% detection rate with < 5% false alarms (dynamic PCA) |
| Dynamic vs static PCA | DPCA detects the sensor bias better |
| Diagnosis | contributions for the sticking valve point at the jacket and reactor variables |
| PLS | NIPALS predictions equal scikit-learn's PLSRegression to 1e-9 |
| Soft sensor | test RMSE within 20% of the analyzer noise |

## References

- J. E. Jackson and G. S. Mudholkar, "Control procedures for residuals associated with principal component analysis," *Technometrics* 21 (1979) 341–349.
- W. Ku, R. H. Storer, C. Georgakis, "Disturbance detection and isolation by dynamic principal component analysis," *Chemom. Intell. Lab. Syst.* 30 (1995) 179–196.
- P. Miller, R. E. Swanson, C. E. Heckler, "Contribution plots: a missing link in multivariate quality control," *Appl. Math. Comput. Sci.* 8 (1998) 775–792.
- S. Wold, M. Sjöström, L. Eriksson, "PLS-regression: a basic tool of chemometrics," *Chemom. Intell. Lab. Syst.* 58 (2001) 109–130.
- L. H. Chiang, E. L. Russell, R. D. Braatz, *Fault Detection and Diagnosis in Industrial Systems*, Springer.
