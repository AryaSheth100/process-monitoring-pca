import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA

from pmon import PCAMonitor, PLS, simulate, detection_stats, lagged, SHORT


@pytest.fixture(scope="module")
def trained():
    Xtr, _ = simulate(3000, 0, seed=10)
    return Xtr, PCAMonitor(var_explained=0.9).fit(Xtr), PCAMonitor(var_explained=0.9, lags=2).fit(Xtr)


def test_pca_matches_sklearn(trained):
    Xtr, mon, _ = trained
    Z = (Xtr - Xtr.mean(0)) / Xtr.std(0, ddof=1)
    sk = PCA(mon.k_).fit(Z)
    np.testing.assert_allclose(np.abs(mon.P_), np.abs(sk.components_.T), atol=1e-8)
    np.testing.assert_allclose(mon.lam_[:mon.k_], sk.explained_variance_, rtol=1e-8)


def test_control_limits_give_nominal_false_alarm_rate_on_iid_data():
    rng = np.random.default_rng(0)
    L = rng.normal(size=(3, 10))
    X = rng.normal(size=(20000, 3)) @ L + 0.3 * rng.normal(size=(20000, 10))
    mon = PCAMonitor(n_components=3, alpha=0.01).fit(X[:10000])
    r = mon.monitor(X[10000:])
    assert 0.006 < np.mean(r.T2 > r.T2_lim) < 0.015
    assert 0.006 < np.mean(r.Q > r.Q_lim) < 0.015


def test_low_false_alarms_on_new_normal_plant_data(trained):
    _, mon, _ = trained
    X, _ = simulate(1000, 0, seed=101)
    r = mon.monitor(X)
    assert np.mean(r.alarms) < 0.03


@pytest.mark.parametrize("fault", [1, 2, 3, 4, 5, 6])
def test_faults_are_detected(trained, fault):
    _, _, dmon = trained
    X, labels = simulate(1000, fault, seed=20 + fault)
    s = detection_stats(dmon.monitor(X).alarms, labels)
    assert s["detection_rate"] > 0.75
    assert s["false_alarm_rate"] < 0.05


def test_dynamic_pca_detects_sensor_bias_better(trained):
    _, mon, dmon = trained
    X, labels = simulate(1000, 1, seed=21)
    s0 = detection_stats(mon.monitor(X).alarms, labels)
    s2 = detection_stats(dmon.monitor(X).alarms, labels)
    assert s2["detection_rate"] > s0["detection_rate"]


def test_contributions_point_at_the_valve_fault(trained):
    _, mon, _ = trained
    X, labels = simulate(1000, 6, seed=26)
    start = int(np.argmax(labels))
    cQ = np.mean([mon.contributions(X[:i + 1])[0] for i in range(start + 20, start + 120)], axis=0)
    top = {SHORT[j] for j in np.argsort(cQ)[::-1][:3]}
    assert {"Tj", "T", "Fc", "CA"} & top


def test_lagged_matrix():
    X = np.arange(10.0).reshape(5, 2)
    L = lagged(X, 1)
    np.testing.assert_array_equal(L[0], [2, 3, 0, 1])
    assert L.shape == (4, 4)


def test_nipals_pls_matches_sklearn():
    X, _ = simulate(800, 0, seed=3)
    A, y = X[:, :7], X[:, 7]
    for k in (1, 3, 5):
        ours = PLS(k).fit(A, y).predict(A)
        ref = PLSRegression(k).fit(A, y).predict(A).ravel()
        np.testing.assert_allclose(ours, ref, atol=1e-9)


def test_soft_sensor_error_near_analyzer_noise():
    Xtr, _ = simulate(1500, 0, seed=10)
    Xte, _ = simulate(1000, 0, seed=77)
    m = PLS(3).fit(Xtr[:, :7], Xtr[:, 7])
    rmse = np.sqrt(np.mean((m.predict(Xte[:, :7]) - Xte[:, 7]) ** 2))
    assert rmse < 0.012          # analyzer noise sigma is 0.010 mol/L
