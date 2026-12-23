"""Minggu 1: Split CP + weighted conformal quantile (from scratch, NumPy only)."""
import numpy as np

# Toleransi floating-point saat membandingkan massa kumulatif dengan (1 - alpha).
# Dibutuhkan agar k/(n+1) vs 1-alpha tidak meleset karena pembulatan.
# Efek ke coverage ~1e-12 (diabaikan).
_TOL = 1e-12


def _check(alpha, scores=None, total_weight=None):
    if not (0 < alpha < 1):
        raise ValueError("alpha harus di antara 0 dan 1")
    if scores is not None:
        scores = np.asarray(scores, dtype=float)
        if scores.size == 0 or np.isnan(scores).any():
            raise ValueError("scores kosong atau mengandung NaN")
    if total_weight is not None and not total_weight > 0:
        raise ValueError("jumlah bobot (termasuk w_test) harus > 0")


def conformal_quantile(scores, alpha):
    """Kuantil Split CP standar: skor terkecil ke-ceil((n+1)(1-alpha)).
    Mengembalikan +inf jika k > n (sampel kalibrasi terlalu sedikit)."""
    _check(alpha, scores)
    s = np.sort(np.asarray(scores, dtype=float))
    n = len(s)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return np.inf if k > n else s[k - 1]


def weighted_conformal_quantile(scores, weights, w_test, alpha):
    """Kuantil terbobot ala Barber et al. (2023).

    Distribusi: sum_i p_i * delta(s_i) + p_{n+1} * delta(+inf), dengan
    p_i = w_i / (sum_j w_j + w_test),  p_{n+1} = w_test / (sum_j w_j + w_test).
    Mengembalikan kuantil level (1 - alpha); +inf jika massa finite < 1 - alpha.
    """
    s = np.asarray(scores, dtype=float)
    w = np.asarray(weights, dtype=float)
    if s.shape != w.shape:
        raise ValueError("scores dan weights harus berukuran sama")
    if np.any(w < 0) or w_test < 0:
        raise ValueError("bobot harus non-negatif")
    _check(alpha, s, w.sum() + w_test)
    p = w / (w.sum() + w_test)
    order = np.argsort(s, kind="stable")
    cum = np.cumsum(p[order])
    idx = np.searchsorted(cum, (1 - alpha) - _TOL, side="left")
    return np.inf if idx >= len(s) else s[order][idx]


def decay_weights(n, lam):
    """Bobot peluruhan eksponensial: sampel terbaru (indeks n-1) berbobot 1.
    w_i = lam ** (n - 1 - i). Bobot test point dipatok 1 (konvensi Barber et al.)."""
    return lam ** np.arange(n - 1, -1, -1, dtype=float)


def n_eff(weights):
    """Effective sample size: (sum w)^2 / sum w^2."""
    w = np.asarray(weights, dtype=float)
    return w.sum() ** 2 / np.sum(w ** 2)


def lambda_min(alpha):
    """Batas bawah lambda (n -> inf) agar kuantil terbobot finite, w_test = 1:
    1/(2-lam) >= 1-alpha  <=>  lam >= 2 - 1/(1-alpha)."""
    _check(alpha)
    return 2 - 1 / (1 - alpha)


class SplitCP:
    """Split CP untuk regresi, skor nonkonformitas |y - yhat|."""

    def __init__(self, alpha=0.1):
        _check(alpha)
        self.alpha = alpha
        self.q_ = None

    def calibrate(self, y_cal, yhat_cal, weights=None, w_test=1.0):
        scores = np.abs(np.asarray(y_cal) - np.asarray(yhat_cal))
        if weights is None:
            self.q_ = conformal_quantile(scores, self.alpha)
        else:
            self.q_ = weighted_conformal_quantile(scores, weights, w_test, self.alpha)
        return self

    def predict_interval(self, yhat):
        yhat = np.asarray(yhat, dtype=float)
        return yhat - self.q_, yhat + self.q_


# ----------------------------- tes numerik -----------------------------
def _raises(fn, *a):
    try:
        fn(*a)
    except ValueError:
        return True
    return False


def _test_validation():
    s = np.array([1.0, 2.0, 3.0])
    w = np.ones(3)
    assert _raises(conformal_quantile, s, 0.0)
    assert _raises(conformal_quantile, s, 1.0)      # dulu diam-diam mengembalikan s[-1]
    assert _raises(conformal_quantile, s, -0.1)
    assert _raises(conformal_quantile, np.array([]), 0.1)
    assert _raises(conformal_quantile, np.array([1.0, np.nan]), 0.1)
    assert _raises(weighted_conformal_quantile, s, np.zeros(3), 0.0, 0.1)   # total bobot 0
    assert _raises(weighted_conformal_quantile, s, -w, 1.0, 0.1)
    assert _raises(weighted_conformal_quantile, s, np.ones(2), 1.0, 0.1)
    # semua bobot 0 tapi w_test > 0 -> inf (konsisten secara logika)
    assert weighted_conformal_quantile(s, np.zeros(3), 1.0, 0.1) == np.inf
    print("OK  validasi input")


def _test_uniform_weights_match_standard():
    rng = np.random.default_rng(0)
    for n in (5, 20, 99, 500):
        s = rng.normal(size=n) ** 2
        for a in (0.05, 0.1, 0.2):
            assert conformal_quantile(s, a) == weighted_conformal_quantile(
                s, np.ones(n), 1.0, a), (n, a)
    print("OK  bobot seragam == kuantil Split CP standar")


def _test_finite_sample_coverage(alpha=0.1, n=50, trials=20000, seed=1):
    """Teorema: 1-a <= P(cover) <= 1-a + 1/(n+1) di bawah exchangeability."""
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(trials):
        s = np.abs(rng.normal(size=n + 1))
        hits += s[-1] <= conformal_quantile(s[:-1], alpha)
    cov = hits / trials
    lo, hi = 1 - alpha, 1 - alpha + 1 / (n + 1)
    se = np.sqrt(cov * (1 - cov) / trials)
    print(f"coverage empiris={cov:.4f}  batas teori=[{lo:.4f}, {hi:.4f}]  (se={se:.4f})")
    assert lo - 3 * se <= cov <= hi + 3 * se
    print("OK  coverage finite-sample sesuai batas")


def _test_fixed_weights_exchangeable(alpha=0.1, n=100, lam=0.97, trials=20000, seed=3):
    """Bobot tetap + data exchangeable (d_TV = 0): coverage harus tetap >= 1-alpha."""
    rng = np.random.default_rng(seed)
    w = decay_weights(n, lam)
    hits = 0
    for _ in range(trials):
        s = np.abs(rng.normal(size=n + 1))
        hits += s[-1] <= weighted_conformal_quantile(s[:-1], w, 1.0, alpha)
    cov = hits / trials
    se = np.sqrt(cov * (1 - cov) / trials)
    print(f"bobot tetap lam={lam}: coverage={cov:.4f} (target >= {1 - alpha:.2f}, se={se:.4f})")
    assert cov >= (1 - alpha) - 3 * se
    print("OK  coverage bobot tetap di bawah exchangeability")


def _test_lambda_threshold(alpha=0.1, n=500):
    """Verifikasi klaim: lam < lambda_min(alpha) -> q = inf; di atasnya finite."""
    s = np.abs(np.random.default_rng(0).normal(size=n))
    lm = lambda_min(alpha)
    print(f"lambda_min(alpha={alpha}) = {lm:.4f}")
    for lam in (0.85, 0.88, 0.89, 0.90, 0.95, 0.99):
        q = weighted_conformal_quantile(s, decay_weights(n, lam), 1.0, alpha)
        mass = 1 / (2 - lam)
        print(f"  lam={lam:.2f}  massa finite~{mass:.4f}  q={q}")
        if lam < lm - 1e-3:
            assert np.isinf(q)
        elif lam > lm + 1e-3:
            assert np.isfinite(q)
    print("OK  ambang lambda_min")


def _test_neff():
    assert abs(n_eff(np.ones(100)) - 100) < 1e-9
    for lam in (0.85, 0.95, 0.99):
        print(f"lam={lam}: N_eff(n=500) = {n_eff(decay_weights(500, lam)):.1f} "
              f"(limit teori ~ {(1 + lam) / (1 - lam):.1f})")
    print("OK  N_eff")


def _test_drift_breaks_standard():
    """Preview Minggu 2 (satu q tetap; versi sekuensial ada di runner.py nanti)."""
    rng = np.random.default_rng(2)
    n, alpha = 300, 0.1
    cal = np.abs(rng.normal(0, 1, n))
    test = np.abs(rng.normal(0, 3, 5000))
    cov_std = np.mean(test <= conformal_quantile(cal, alpha))
    print(f"setelah shift: coverage Split CP = {cov_std:.3f} (target 0.90)")


if __name__ == "__main__":
    _test_validation()
    _test_uniform_weights_match_standard()
    _test_finite_sample_coverage()
    _test_fixed_weights_exchangeable()
    _test_lambda_threshold()
    _test_neff()
    _test_drift_breaks_standard()